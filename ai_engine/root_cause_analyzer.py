"""
Root Cause Analyzer — given an anomaly or incident event, traces back through
dependency chains and metric correlations to identify the most likely root cause.
"""

import time
import collections
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass, field

# Topology: node_id → list of nodes it depends on
DEPENDENCY_MAP: Dict[str, List[str]] = {
    "web-01":   ["api-01", "api-02"],
    "web-02":   ["api-01", "api-02"],
    "api-01":   ["db-01",  "cache-01"],
    "api-02":   ["db-01",  "cache-01", "queue-01"],
    "api-03":   ["db-01",  "cache-01", "queue-01"],
    "db-02":    ["db-01"],
    "cache-02": ["cache-01"],
    "worker-01":["queue-01", "db-01"],
    "worker-02":["queue-01"],
    "db-01":    [],
    "cache-01": [],
    "queue-01": [],
}

CAUSAL_PATTERNS = [
    # (symptom_metric, threshold_op, threshold_val, cause_metric, explanation)
    ("error_rate",    ">", 0.05,  "latency_ms",   "High latency likely causing downstream timeouts → elevated error rate"),
    ("latency_ms",    ">", 500,   "cpu_usage",    "CPU saturation slowing request processing → latency spike"),
    ("latency_ms",    ">", 500,   "memory_usage", "Memory pressure causing GC pauses or swapping → latency increase"),
    ("error_rate",    ">", 0.05,  "disk_usage",   "Disk full causing write failures → error rate surge"),
    ("cpu_usage",     ">", 85,    "request_rate", "Traffic surge overloading CPU"),
    ("memory_usage",  ">", 90,    "cpu_usage",    "High CPU causing memory allocation pressure"),
    ("request_rate",  ">", 400,   "latency_ms",   "Overload causing queuing → elevated latency"),
]


@dataclass
class RootCauseReport:
    incident_id: str
    affected_node: str
    timestamp: float
    primary_cause_node: str
    primary_cause_metric: str
    confidence: float          # 0.0 – 1.0
    evidence: List[str]
    dependency_chain: List[str]
    secondary_causes: List[Dict]
    recommended_action: str

    def to_dict(self) -> Dict:
        return {
            "incident_id": self.incident_id,
            "affected_node": self.affected_node,
            "timestamp": self.timestamp,
            "primary_cause_node": self.primary_cause_node,
            "primary_cause_metric": self.primary_cause_metric,
            "confidence": round(self.confidence, 2),
            "evidence": self.evidence,
            "dependency_chain": self.dependency_chain,
            "secondary_causes": self.secondary_causes,
            "recommended_action": self.recommended_action,
        }


class RootCauseAnalyzer:
    def __init__(self, metrics_collector, event_collector):
        self.metrics  = metrics_collector
        self.events   = event_collector
        self._reports: collections.deque = collections.deque(maxlen=100)

    # ── Public API ─────────────────────────────────────────────────────────────

    def analyze(self, node_id: str, incident_id: str = None) -> Optional[RootCauseReport]:
        if incident_id is None:
            incident_id = f"inc-{int(time.time())}"

        snapshot = self.metrics.latest_snapshot()
        if node_id not in snapshot:
            return None

        # 1. Identify dependency chain upstream of affected node
        chain = self._dependency_chain(node_id)

        # 2. Evaluate each upstream node for anomalous metrics
        candidate_causes: List[Tuple[str, str, float]] = []  # (node, metric, confidence)
        for upstream_node in chain:
            row = snapshot.get(upstream_node)
            if not row:
                continue
            for sym_metric, op, thresh, cause_metric, explanation in CAUSAL_PATTERNS:
                upstream_val = row.get(cause_metric, 0)
                affected_sym = snapshot[node_id].get(sym_metric, 0)
                sym_breached = (op == ">" and affected_sym > thresh)
                if not sym_breached:
                    continue
                # Check if upstream metric is elevated
                cause_breached, cause_conf = self._is_elevated(upstream_node, cause_metric, upstream_val, snapshot)
                if cause_breached:
                    candidate_causes.append((upstream_node, cause_metric, cause_conf, explanation))

        # 3. Self-cause: maybe the problem is on the node itself
        self_causes = self._self_diagnose(node_id, snapshot[node_id])
        for metric, conf, explanation in self_causes:
            candidate_causes.append((node_id, metric, conf, explanation))

        if not candidate_causes:
            # No clear cause found — return a low-confidence report
            return RootCauseReport(
                incident_id=incident_id,
                affected_node=node_id,
                timestamp=time.time(),
                primary_cause_node=node_id,
                primary_cause_metric="unknown",
                confidence=0.15,
                evidence=["No upstream anomalies found; issue may be application-level"],
                dependency_chain=chain,
                secondary_causes=[],
                recommended_action="Inspect application logs and APM traces for the affected service",
            )

        # 4. Pick highest-confidence cause as primary
        candidate_causes.sort(key=lambda x: x[2], reverse=True)
        primary_node, primary_metric, primary_conf, primary_explanation = candidate_causes[0]

        evidence = [primary_explanation]
        for upstream_node in chain:
            row = snapshot.get(upstream_node, {})
            if row.get("status") in ("critical", "down"):
                evidence.append(f"{upstream_node} is in {row['status']} state")
            if row.get("error_rate", 0) > 0.05:
                evidence.append(f"{upstream_node} error rate = {row['error_rate']:.1%}")

        secondary = [
            {"node": n, "metric": m, "confidence": round(c, 2), "explanation": e}
            for n, m, c, e in candidate_causes[1:4]
        ]

        action = self._recommend_action(primary_node, primary_metric, snapshot.get(primary_node, {}))

        report = RootCauseReport(
            incident_id=incident_id,
            affected_node=node_id,
            timestamp=time.time(),
            primary_cause_node=primary_node,
            primary_cause_metric=primary_metric,
            confidence=min(1.0, primary_conf),
            evidence=evidence,
            dependency_chain=chain,
            secondary_causes=secondary,
            recommended_action=action,
        )
        self._reports.append(report)
        return report

    # ── Helpers ────────────────────────────────────────────────────────────────

    def _dependency_chain(self, node_id: str, depth: int = 0, visited=None) -> List[str]:
        """BFS upstream traversal of dependency graph."""
        if visited is None:
            visited = set()
        chain = []
        queue = collections.deque(DEPENDENCY_MAP.get(node_id, []))
        while queue:
            nid = queue.popleft()
            if nid in visited:
                continue
            visited.add(nid)
            chain.append(nid)
            for dep in DEPENDENCY_MAP.get(nid, []):
                if dep not in visited:
                    queue.append(dep)
        return chain

    def _is_elevated(
        self, node_id: str, metric: str, current_val: float, snapshot: Dict
    ) -> Tuple[bool, float]:
        """Check if metric is anomalously high vs. its expected range."""
        history = self.metrics.history_for_node(node_id, window=30)
        if len(history) < 5:
            # Not enough history; use static thresholds
            static = {
                "cpu_usage": 80, "memory_usage": 85, "error_rate": 0.05,
                "latency_ms": 300, "disk_usage": 80,
            }
            threshold = static.get(metric, current_val * 1.5)
            breached  = current_val > threshold
            return breached, 0.4 if breached else 0.0

        vals = [r.get(metric, 0) for r in history]
        mean = sum(vals) / len(vals)
        std  = (sum((v - mean) ** 2 for v in vals) / len(vals)) ** 0.5 + 1e-9
        z    = (current_val - mean) / std
        breached = z > 2.0
        confidence = min(1.0, 0.3 + 0.2 * (z - 2.0)) if breached else 0.0
        return breached, confidence

    def _self_diagnose(
        self, node_id: str, row: Dict
    ) -> List[Tuple[str, float, str]]:
        causes = []
        if row.get("cpu_usage", 0) > 90:
            causes.append(("cpu_usage", 0.8, f"Node {node_id} CPU at {row['cpu_usage']:.1f}% — likely runaway process"))
        if row.get("memory_usage", 0) > 90:
            causes.append(("memory_usage", 0.75, f"Node {node_id} memory at {row['memory_usage']:.1f}% — OOM risk"))
        if row.get("disk_usage", 0) > 88:
            causes.append(("disk_usage", 0.7, f"Node {node_id} disk at {row['disk_usage']:.1f}% — potential write failures"))
        if row.get("error_rate", 0) > 0.15:
            causes.append(("error_rate", 0.65, f"Node {node_id} error rate {row['error_rate']:.1%} — application crash or misconfiguration"))
        return causes

    def _recommend_action(self, node_id: str, metric: str, row: Dict) -> str:
        actions = {
            "cpu_usage":    f"Scale out {node_id} horizontally or kill runaway process; investigate recent deployments",
            "memory_usage": f"Restart {node_id} to clear heap; enable memory profiling; check for leaks",
            "disk_usage":   f"Rotate and compress logs on {node_id}; delete stale tmp files; expand volume",
            "error_rate":   f"Roll back recent deployment on {node_id}; inspect application error logs",
            "latency_ms":   f"Profile slow queries or I/O on {node_id}; check downstream service health",
            "request_rate": f"Enable rate limiting upstream of {node_id}; scale horizontally",
        }
        return actions.get(metric, f"Investigate {node_id} — check metrics, logs, and recent changes")

    # ── Query ──────────────────────────────────────────────────────────────────

    def recent_reports(self, limit: int = 20) -> List[Dict]:
        return [r.to_dict() for r in list(self._reports)[-limit:]]

    def report_for_incident(self, incident_id: str) -> Optional[Dict]:
        for r in self._reports:
            if r.incident_id == incident_id:
                return r.to_dict()
        return None