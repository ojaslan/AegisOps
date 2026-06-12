"""
Fault Injector — deliberately introduces realistic failure scenarios into the simulated
infrastructure to test anomaly detection, prediction, and self-healing pipelines.
"""

import random
import time
import threading
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
from enum import Enum

logger = logging.getLogger(__name__)


class FaultType(Enum):
    CPU_SPIKE          = "cpu_spike"
    MEMORY_LEAK        = "memory_leak"
    MEMORY_PRESSURE    = "memory_pressure"
    DISK_FILL          = "disk_fill"
    NETWORK_LATENCY    = "network_latency"
    HIGH_ERROR_RATE    = "high_error_rate"
    SERVICE_CRASH      = "service_crash"
    CASCADING_FAILURE  = "cascading_failure"
    DEPENDENCY_FAILURE = "dependency_failure"
    TRAFFIC_SURGE      = "traffic_surge"
    SLOW_QUERY         = "slow_query"


@dataclass
class FaultEvent:
    fault_id: str
    fault_type: FaultType
    target_node: str
    severity: float          # 0.0 – 1.0
    duration_seconds: float
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    resolved: bool = False
    description: str = ""

    @property
    def elapsed(self) -> float:
        return time.time() - self.start_time

    @property
    def is_expired(self) -> bool:
        return self.elapsed >= self.duration_seconds

    def to_dict(self) -> Dict:
        return {
            "fault_id": self.fault_id,
            "fault_type": self.fault_type.value,
            "target_node": self.target_node,
            "severity": self.severity,
            "duration_seconds": self.duration_seconds,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "resolved": self.resolved,
            "description": self.description,
            "elapsed_seconds": round(self.elapsed, 1),
        }


# ── Fault parameter recipes ────────────────────────────────────────────────────

FAULT_RECIPES: Dict[FaultType, Callable[[float], Dict]] = {
    FaultType.CPU_SPIKE: lambda sev: {
        "cpu_base": 60 + 39 * sev,
        "cpu_variance": 5,
    },
    FaultType.MEMORY_LEAK: lambda sev: {
        "memory_base": 50,
        "memory_leak_rate": 10 * sev,   # % per hour
    },
    FaultType.MEMORY_PRESSURE: lambda sev: {
        "memory_base": 70 + 29 * sev,
        "memory_variance": 3,
    },
    FaultType.DISK_FILL: lambda sev: {
        # handled via direct node mutation in inject()
    },
    FaultType.HIGH_ERROR_RATE: lambda sev: {
        "error_rate_base": 0.05 + 0.45 * sev,
        "error_spike": 0.1 * sev,
    },
    FaultType.NETWORK_LATENCY: lambda sev: {
        "latency_base": 100 + 2900 * sev,
    },
    FaultType.TRAFFIC_SURGE: lambda sev: {
        "request_rate_base": 300 + 700 * sev,
        "cpu_base": 50 + 45 * sev,
    },
    FaultType.SLOW_QUERY: lambda sev: {
        "latency_base": 500 + 4500 * sev,
        "cpu_base": 55 + 35 * sev,
    },
    FaultType.SERVICE_CRASH: lambda sev: {
        "status": "down",
    },
    FaultType.CASCADING_FAILURE: lambda sev: {
        "cpu_base": 90,
        "error_rate_base": 0.3,
        "latency_base": 1000,
    },
    FaultType.DEPENDENCY_FAILURE: lambda sev: {
        "error_rate_base": 0.15 + 0.35 * sev,
        "latency_base": 300 + 700 * sev,
    },
}

FAULT_DESCRIPTIONS: Dict[FaultType, str] = {
    FaultType.CPU_SPIKE:          "Sustained CPU spike, likely runaway process or hot loop",
    FaultType.MEMORY_LEAK:        "Gradual memory leak — heap growing without release",
    FaultType.MEMORY_PRESSURE:    "High memory utilisation approaching OOM threshold",
    FaultType.DISK_FILL:          "Disk filling rapidly, logs or tmp files accumulating",
    FaultType.HIGH_ERROR_RATE:    "Elevated 5xx error rate detected on service endpoint",
    FaultType.NETWORK_LATENCY:    "Network latency spike — possible packet loss or congestion",
    FaultType.TRAFFIC_SURGE:      "Unexpected traffic surge — possible DDoS or viral load",
    FaultType.SLOW_QUERY:         "Database query regression — full-table scan or missing index",
    FaultType.SERVICE_CRASH:      "Service process has exited unexpectedly",
    FaultType.CASCADING_FAILURE:  "Cascading failure propagating through service dependency chain",
    FaultType.DEPENDENCY_FAILURE: "Upstream dependency returning errors, causing downstream degradation",
}


class FaultInjector:
    def __init__(self, infrastructure):
        self.infra = infrastructure
        self._active_faults: Dict[str, FaultEvent] = {}
        self._history: List[FaultEvent] = []
        self._lock = threading.Lock()
        self._monitor_thread: Optional[threading.Thread] = None
        self._running = False

    # ── Public API ─────────────────────────────────────────────────────────────

    def inject(
        self,
        fault_type: FaultType,
        target_node: str,
        severity: float = 0.7,
        duration_seconds: float = 120.0,
    ) -> str:
        """Inject a named fault onto a node. Returns fault_id."""
        fault_id = f"fault-{int(time.time())}-{target_node[:6]}"
        recipe   = FAULT_RECIPES[fault_type](severity)

        event = FaultEvent(
            fault_id=fault_id,
            fault_type=fault_type,
            target_node=target_node,
            severity=severity,
            duration_seconds=duration_seconds,
            description=FAULT_DESCRIPTIONS[fault_type],
        )

        # Special handling for disk fill (direct mutation)
        if fault_type == FaultType.DISK_FILL:
            node = self.infra.get_node(target_node)
            if node:
                node.disk_usage = min(99.0, node.disk_usage + 30 * severity)

        # Cascading: also degrade dependent nodes
        if fault_type == FaultType.CASCADING_FAILURE:
            node = self.infra.get_node(target_node)
            if node:
                for dep_id in node.dependencies:
                    self.infra.apply_fault(dep_id, FAULT_RECIPES[FaultType.DEPENDENCY_FAILURE](severity * 0.6))

        self.infra.apply_fault(target_node, recipe)

        with self._lock:
            self._active_faults[fault_id] = event

        logger.warning("[FaultInjector] Injected %s → %s (sev=%.2f, dur=%ds)",
                       fault_type.value, target_node, severity, int(duration_seconds))
        return fault_id

    def resolve(self, fault_id: str):
        """Manually resolve a fault before its natural expiry."""
        with self._lock:
            event = self._active_faults.pop(fault_id, None)
        if event:
            event.resolved = True
            event.end_time = time.time()
            self.infra.clear_fault(event.target_node)
            self._history.append(event)
            logger.info("[FaultInjector] Resolved %s on %s", event.fault_type.value, event.target_node)

    def inject_random(self, node_id: Optional[str] = None) -> str:
        """Inject a random fault on a random (or specified) node."""
        if node_id is None:
            node_id = random.choice(self.infra.list_node_ids())
        fault_type = random.choice(list(FaultType))
        severity   = random.uniform(0.4, 0.9)
        duration   = random.uniform(60, 300)
        return self.inject(fault_type, node_id, severity, duration)

    def inject_scenario(self, scenario: str) -> List[str]:
        """
        Pre-built multi-step failure scenarios for realistic simulation.
        Returns list of injected fault_ids.
        """
        fault_ids = []

        if scenario == "db_cascade":
            # Slow DB → API latency spike → web errors
            fault_ids.append(self.inject(FaultType.SLOW_QUERY,    "db-01",  0.8, 180))
            time.sleep(2)
            fault_ids.append(self.inject(FaultType.HIGH_ERROR_RATE,"api-02", 0.6, 160))
            time.sleep(2)
            fault_ids.append(self.inject(FaultType.HIGH_ERROR_RATE,"web-01", 0.5, 140))

        elif scenario == "memory_oom":
            # Memory leak escalating to OOM crash
            fault_ids.append(self.inject(FaultType.MEMORY_LEAK, "worker-01", 0.9, 240))
            time.sleep(3)
            fault_ids.append(self.inject(FaultType.MEMORY_PRESSURE, "worker-01", 0.95, 60))

        elif scenario == "traffic_surge":
            # Traffic surge → CPU spike → elevated errors
            fault_ids.append(self.inject(FaultType.TRAFFIC_SURGE, "web-01", 0.85, 120))
            fault_ids.append(self.inject(FaultType.TRAFFIC_SURGE, "web-02", 0.85, 120))
            time.sleep(1)
            fault_ids.append(self.inject(FaultType.CPU_SPIKE, "api-01", 0.8, 110))

        elif scenario == "disk_pressure":
            fault_ids.append(self.inject(FaultType.DISK_FILL, "db-01", 0.9, 300))

        elif scenario == "cache_miss":
            # Cache failure forces all requests to hit DB
            fault_ids.append(self.inject(FaultType.SERVICE_CRASH, "cache-01", 1.0, 90))
            time.sleep(1)
            fault_ids.append(self.inject(FaultType.CPU_SPIKE, "db-01", 0.85, 80))

        return fault_ids

    def start_chaos(self, interval_seconds: float = 120.0):
        """Background thread that randomly injects faults at regular intervals."""
        self._running = True
        self._monitor_thread = threading.Thread(target=self._chaos_loop,
                                                args=(interval_seconds,), daemon=True)
        self._monitor_thread.start()
        logger.info("[FaultInjector] Chaos mode started (interval=%ds)", int(interval_seconds))

    def stop_chaos(self):
        self._running = False

    def _chaos_loop(self, interval: float):
        while self._running:
            # Expire old faults
            self._expire_faults()
            # Randomly inject a new one ~30% of the time
            if random.random() < 0.3:
                self.inject_random()
            time.sleep(interval)

    def _expire_faults(self):
        with self._lock:
            expired = [fid for fid, ev in self._active_faults.items() if ev.is_expired]
        for fid in expired:
            self.resolve(fid)

    # ── Accessors ──────────────────────────────────────────────────────────────

    def active_faults(self) -> List[Dict]:
        with self._lock:
            return [ev.to_dict() for ev in self._active_faults.values()]

    def fault_history(self, limit: int = 50) -> List[Dict]:
        return [ev.to_dict() for ev in self._history[-limit:]]

    def fault_summary(self) -> Dict:
        total = len(self._history)
        by_type: Dict[str, int] = {}
        for ev in self._history:
            key = ev.fault_type.value
            by_type[key] = by_type.get(key, 0) + 1
        return {
            "total_faults": total,
            "active_count": len(self._active_faults),
            "by_type": by_type,
            "most_common": max(by_type, key=by_type.get) if by_type else None,
        }