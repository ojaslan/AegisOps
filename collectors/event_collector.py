"""
Event Collector — watches the infrastructure for state transitions (node up/down,
status changes, threshold crossings) and emits structured events consumed by the
AI engine and dashboard.
"""

import time
import threading
import csv
import os
import uuid
import collections
from typing import Dict, List, Optional, Callable

INCIDENTS_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "incidents.csv")

INCIDENT_FIELDS = [
    "event_id", "timestamp", "event_type", "node_id", "severity",
    "old_value", "new_value", "description", "acknowledged"
]

SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3, "critical": 4}


class EventType:
    STATUS_CHANGE    = "status_change"
    CPU_THRESHOLD    = "cpu_threshold"
    MEMORY_THRESHOLD = "memory_threshold"
    DISK_THRESHOLD   = "disk_threshold"
    ERROR_SPIKE      = "error_spike"
    LATENCY_SPIKE    = "latency_spike"
    NODE_DOWN        = "node_down"
    NODE_RECOVERED   = "node_recovered"
    RESTART_DETECTED = "restart_detected"


# Threshold rules: (metric_key, operator, threshold, severity, label)
THRESHOLD_RULES = [
    ("cpu_usage",    ">", 85,  "high",     EventType.CPU_THRESHOLD),
    ("cpu_usage",    ">", 95,  "critical", EventType.CPU_THRESHOLD),
    ("memory_usage", ">", 88,  "high",     EventType.MEMORY_THRESHOLD),
    ("memory_usage", ">", 95,  "critical", EventType.MEMORY_THRESHOLD),
    ("disk_usage",   ">", 80,  "medium",   EventType.DISK_THRESHOLD),
    ("disk_usage",   ">", 90,  "high",     EventType.DISK_THRESHOLD),
    ("error_rate",   ">", 0.05,"high",     EventType.ERROR_SPIKE),
    ("error_rate",   ">", 0.20,"critical", EventType.ERROR_SPIKE),
    ("latency_ms",   ">", 500, "medium",   EventType.LATENCY_SPIKE),
    ("latency_ms",   ">", 2000,"high",     EventType.LATENCY_SPIKE),
]


class EventCollector:
    def __init__(
        self,
        infrastructure,
        metrics_collector,
        poll_interval: float = 5.0,
        buffer_size: int = 1000,
        cooldown_seconds: float = 30.0,  # prevent duplicate events
    ):
        self.infra       = infrastructure
        self.metrics     = metrics_collector
        self.poll_interval = poll_interval
        self.cooldown    = cooldown_seconds

        self._buffer: collections.deque  = collections.deque(maxlen=buffer_size)
        self._lock   = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # Track previous state to detect transitions
        self._prev_status: Dict[str, str]  = {}
        self._prev_restarts: Dict[str, int] = {}
        self._last_fired: Dict[str, float]  = {}   # key → last emit time

        # Callbacks registered by downstream components
        self._callbacks: List[Callable[[Dict], None]] = []

        self._ensure_csv()

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def register_callback(self, fn: Callable[[Dict], None]):
        self._callbacks.append(fn)

    # ── Core evaluation ────────────────────────────────────────────────────────

    def evaluate(self) -> List[Dict]:
        snapshot  = self.infra.get_snapshot()
        new_events = []

        for node_id, data in snapshot.items():
            # Status transitions
            prev_st = self._prev_status.get(node_id)
            curr_st = data["status"]
            if prev_st and prev_st != curr_st:
                if curr_st == "down":
                    ev = self._make_event(EventType.NODE_DOWN, node_id, "critical",
                                         prev_st, curr_st, f"{node_id} transitioned to DOWN")
                elif prev_st == "down":
                    ev = self._make_event(EventType.NODE_RECOVERED, node_id, "low",
                                         prev_st, curr_st, f"{node_id} recovered from DOWN")
                else:
                    sev = "high" if curr_st == "critical" else "medium"
                    ev = self._make_event(EventType.STATUS_CHANGE, node_id, sev,
                                         prev_st, curr_st,
                                         f"{node_id} status: {prev_st} → {curr_st}")
                new_events.append(ev)
            self._prev_status[node_id] = curr_st

            # Restart detection
            prev_rc = self._prev_restarts.get(node_id, data["restart_count"])
            if data["restart_count"] > prev_rc:
                ev = self._make_event(EventType.RESTART_DETECTED, node_id, "high",
                                      str(prev_rc), str(data["restart_count"]),
                                      f"{node_id} restarted (total: {data['restart_count']})")
                new_events.append(ev)
            self._prev_restarts[node_id] = data["restart_count"]

            # Threshold rules (with cooldown)
            for metric, op, threshold, severity, etype in THRESHOLD_RULES:
                val = data.get(metric, 0)
                fired = (op == ">" and val > threshold) or (op == "<" and val < threshold)
                if fired:
                    cd_key = f"{node_id}:{etype}:{threshold}"
                    if time.time() - self._last_fired.get(cd_key, 0) > self.cooldown:
                        ev = self._make_event(
                            etype, node_id, severity,
                            str(round(threshold, 4)),
                            str(round(val, 4)),
                            f"{node_id} {metric}={round(val,2)} exceeds {threshold}"
                        )
                        new_events.append(ev)
                        self._last_fired[cd_key] = time.time()

        if new_events:
            with self._lock:
                self._buffer.extend(new_events)
            self._append_csv(new_events)
            for ev in new_events:
                for cb in self._callbacks:
                    try:
                        cb(ev)
                    except Exception:
                        pass

        return new_events

    def _make_event(
        self, event_type: str, node_id: str, severity: str,
        old_val: str, new_val: str, description: str
    ) -> Dict:
        return {
            "event_id":    str(uuid.uuid4())[:12],
            "timestamp":   time.time(),
            "event_type":  event_type,
            "node_id":     node_id,
            "severity":    severity,
            "old_value":   old_val,
            "new_value":   new_val,
            "description": description,
            "acknowledged":False,
        }

    def _loop(self):
        while self._running:
            try:
                self.evaluate()
            except Exception as e:
                print(f"[EventCollector] {e}")
            time.sleep(self.poll_interval)

    # ── Query helpers ──────────────────────────────────────────────────────────

    def recent(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            return list(self._buffer)[-limit:]

    def unacknowledged(self) -> List[Dict]:
        with self._lock:
            return [e for e in self._buffer if not e["acknowledged"]]

    def for_node(self, node_id: str) -> List[Dict]:
        with self._lock:
            return [e for e in self._buffer if e["node_id"] == node_id]

    def by_severity(self, severity: str) -> List[Dict]:
        with self._lock:
            return [e for e in self._buffer if e["severity"] == severity]

    def acknowledge(self, event_id: str):
        with self._lock:
            for e in self._buffer:
                if e["event_id"] == event_id:
                    e["acknowledged"] = True
                    break

    def acknowledge_all(self):
        with self._lock:
            for e in self._buffer:
                e["acknowledged"] = True

    def open_incident_count(self) -> Dict[str, int]:
        with self._lock:
            unack = [e for e in self._buffer if not e["acknowledged"]]
        result: Dict[str, int] = {}
        for e in unack:
            result[e["severity"]] = result.get(e["severity"], 0) + 1
        return result

    # ── Persistence ────────────────────────────────────────────────────────────

    def _ensure_csv(self):
        os.makedirs(os.path.dirname(INCIDENTS_CSV), exist_ok=True)
        if not os.path.exists(INCIDENTS_CSV):
            with open(INCIDENTS_CSV, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=INCIDENT_FIELDS).writeheader()

    def _append_csv(self, rows: List[Dict]):
        try:
            with open(INCIDENTS_CSV, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=INCIDENT_FIELDS, extrasaction="ignore")
                writer.writerows(rows)
        except Exception as e:
            print(f"[EventCollector] CSV error: {e}")