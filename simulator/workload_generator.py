"""
Workload Generator — produces realistic traffic patterns (diurnal, spike, ramp, steady)
and injects them into the simulator so metrics reflect real-world load shapes.
"""

import math
import random
import time
import threading
from dataclasses import dataclass
from typing import Optional, Dict
from enum import Enum


class WorkloadPattern(Enum):
    STEADY       = "steady"
    DIURNAL      = "diurnal"       # Day/night sine curve
    RAMP_UP      = "ramp_up"
    RAMP_DOWN    = "ramp_down"
    SPIKE        = "spike"         # Short sharp burst
    FLASH_CROWD  = "flash_crowd"   # Sustained surge
    WEEKEND      = "weekend"       # Low baseline, random bursts


@dataclass
class WorkloadConfig:
    pattern: WorkloadPattern = WorkloadPattern.DIURNAL
    base_rps: float = 200.0          # Requests per second at baseline
    peak_multiplier: float = 3.5     # Peak vs. baseline for diurnal
    spike_rps: float = 1500.0        # RPS during spike
    spike_duration: float = 30.0     # Seconds
    ramp_duration: float = 300.0     # Seconds for full ramp
    noise_factor: float = 0.12       # Gaussian noise as fraction of current RPS


class WorkloadGenerator:
    """
    Drives the InfrastructureSimulator's web/API tier with configurable load shapes.
    Runs in a background thread, calling infra.apply_fault() to adjust request_rate_base.
    """

    def __init__(self, infrastructure, config: Optional[WorkloadConfig] = None):
        self.infra   = infrastructure
        self.config  = config or WorkloadConfig()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._start_time = time.time()
        self._current_rps = config.base_rps if config else 200.0
        self._tick = 0
        self._events = []        # log of load events

    # ── Pattern generators ─────────────────────────────────────────────────────

    def _diurnal_rps(self) -> float:
        """Smooth sine curve peaking at noon, troughing at midnight."""
        elapsed_hours = (time.time() - self._start_time) / 3600
        phase = (elapsed_hours % 24) / 24          # 0.0 – 1.0
        # Noon peak: phase=0.5 → sin(π)=0, but we shift: peak at phase 0.5
        diurnal = 0.5 + 0.5 * math.sin(2 * math.pi * phase - math.pi / 2)
        low  = self.config.base_rps * 0.3
        high = self.config.base_rps * self.config.peak_multiplier
        return low + (high - low) * diurnal

    def _ramp_rps(self, direction: str) -> float:
        elapsed = time.time() - self._start_time
        frac = min(1.0, elapsed / self.config.ramp_duration)
        if direction == "up":
            return self.config.base_rps + (self.config.spike_rps - self.config.base_rps) * frac
        else:
            return self.config.spike_rps - (self.config.spike_rps - self.config.base_rps) * frac

    def _steady_rps(self) -> float:
        return self.config.base_rps

    def _spike_rps(self) -> float:
        elapsed = (self._tick * 5) % 600          # every 10 min cycle
        if elapsed < self.config.spike_duration:
            return self.config.spike_rps
        return self.config.base_rps

    def _flash_crowd_rps(self) -> float:
        elapsed_min = (time.time() - self._start_time) / 60
        if 5 <= elapsed_min <= 20:
            return self.config.spike_rps
        return self.config.base_rps

    def _weekend_rps(self) -> float:
        elapsed_hours = (time.time() - self._start_time) / 3600
        # Simulate lower weekday traffic with random social-media driven bursts
        base = self.config.base_rps * 0.45
        if random.random() < 0.02:   # 2% chance of burst each tick
            return base * random.uniform(2, 4)
        return base

    def _compute_target_rps(self) -> float:
        p = self.config.pattern
        if p == WorkloadPattern.STEADY:      target = self._steady_rps()
        elif p == WorkloadPattern.DIURNAL:   target = self._diurnal_rps()
        elif p == WorkloadPattern.RAMP_UP:   target = self._ramp_rps("up")
        elif p == WorkloadPattern.RAMP_DOWN: target = self._ramp_rps("down")
        elif p == WorkloadPattern.SPIKE:     target = self._spike_rps()
        elif p == WorkloadPattern.FLASH_CROWD: target = self._flash_crowd_rps()
        elif p == WorkloadPattern.WEEKEND:   target = self._weekend_rps()
        else:                                target = self.config.base_rps

        # Add Gaussian noise
        noise = random.gauss(0, target * self.config.noise_factor)
        return max(1.0, target + noise)

    # ── Simulation step ────────────────────────────────────────────────────────

    def step(self):
        """Compute load for this tick and push to affected nodes."""
        self._tick += 1
        rps = self._compute_target_rps()
        self._current_rps = rps

        # Distribute load across web tier, then proportionally to API/DB
        web_rps  = rps
        api_rps  = rps * 0.85
        db_rps   = rps * 1.8    # DBs often see higher QPS than HTTP
        cache_rps = rps * 3.2

        for node_id, target_rps in [
            ("web-01",   web_rps   * 0.52),
            ("web-02",   web_rps   * 0.48),
            ("api-01",   api_rps   * 0.38),
            ("api-02",   api_rps   * 0.35),
            ("api-03",   api_rps   * 0.27),
            ("db-01",    db_rps    * 0.75),
            ("db-02",    db_rps    * 0.25),
            ("cache-01", cache_rps * 0.6),
            ("cache-02", cache_rps * 0.4),
            ("queue-01", rps * 0.3),
            ("worker-01",rps * 0.15),
            ("worker-02",rps * 0.12),
        ]:
            existing = self.infra._fault_overrides.get(node_id, {})
            # Don't override an active fault's request_rate if it's a crash
            if existing.get("status") != "down":
                merged = {**existing, "request_rate_base": target_rps}
                self.infra._fault_overrides[node_id] = merged

        return rps

    # ── Background loop ────────────────────────────────────────────────────────

    def start(self, tick_interval: float = 5.0):
        self._running = True
        self._start_time = time.time()
        self._thread = threading.Thread(
            target=self._loop, args=(tick_interval,), daemon=True
        )
        self._thread.start()

    def stop(self):
        self._running = False

    def _loop(self, interval: float):
        while self._running:
            self.step()
            self.infra.tick(interval)
            time.sleep(interval)

    # ── Config updates ─────────────────────────────────────────────────────────

    def set_pattern(self, pattern: WorkloadPattern):
        self.config.pattern = pattern
        self._start_time = time.time()
        self._events.append({"time": time.time(), "event": f"pattern_change:{pattern.value}"})

    def set_base_rps(self, rps: float):
        self.config.base_rps = rps

    def current_load(self) -> Dict:
        return {
            "pattern": self.config.pattern.value,
            "current_rps": round(self._current_rps, 1),
            "base_rps": self.config.base_rps,
            "tick": self._tick,
            "uptime_seconds": round(time.time() - self._start_time, 1),
        }