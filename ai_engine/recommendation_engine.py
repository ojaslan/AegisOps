"""
Recommendation Engine — translates anomaly detections, failure predictions, and
root cause reports into prioritised, actionable remediation recommendations.
"""

import time
import uuid
import collections
from typing import Dict, List, Optional
from dataclasses import dataclass, field
from enum import Enum


class RecommendationType(Enum):
    SCALE_OUT          = "scale_out"
    RESTART_SERVICE    = "restart_service"
    KILL_PROCESS       = "kill_process"
    ROTATE_LOGS        = "rotate_logs"
    INCREASE_MEMORY    = "increase_memory"
    FAILOVER_TRAFFIC   = "failover_traffic"
    ROLLBACK_DEPLOY    = "rollback_deploy"
    OPTIMIZE_QUERY     = "optimize_query"
    CLEAR_CACHE        = "clear_cache"
    THROTTLE_TRAFFIC   = "throttle_traffic"
    DISK_CLEANUP       = "disk_cleanup"
    INVESTIGATE        = "investigate"


PRIORITY_LABELS = {1: "P1-Critical", 2: "P2-High", 3: "P3-Medium", 4: "P4-Low"}


@dataclass
class Recommendation:
    rec_id: str
    node_id: str
    rec_type: RecommendationType
    priority: int              # 1 (highest) – 4
    title: str
    description: str
    automated: bool            # can be executed by auto_remediation
    confidence: float
    created_at: float = field(default_factory=time.time)
    executed: bool = False
    executed_at: Optional[float] = None
    outcome: Optional[str] = None

    def to_dict(self) -> Dict:
        return {
            "rec_id":      self.rec_id,
            "node_id":     self.node_id,
            "rec_type":    self.rec_type.value,
            "priority":    PRIORITY_LABELS.get(self.priority, "P4-Low"),
            "priority_num":self.priority,
            "title":       self.title,
            "description": self.description,
            "automated":   self.automated,
            "confidence":  round(self.confidence, 2),
            "created_at":  self.created_at,
            "executed":    self.executed,
            "executed_at": self.executed_at,
            "outcome":     self.outcome,
        }


# ── Rule-based recommendation generators ──────────────────────────────────────

def _recs_from_metrics(node_id: str, row: Dict) -> List[Recommendation]:
    recs = []

    cpu = row.get("cpu_usage", 0)
    mem = row.get("memory_usage", 0)
    disk = row.get("disk_usage", 0)
    err = row.get("error_rate", 0)
    lat = row.get("latency_ms", 0)
    status = row.get("status", "healthy")

    if status == "down":
        recs.append(Recommendation(
            rec_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            rec_type=RecommendationType.RESTART_SERVICE,
            priority=1,
            title=f"Restart {node_id} (service down)",
            description=f"{node_id} is DOWN. Automated restart recommended immediately.",
            automated=True,
            confidence=0.95,
        ))

    if cpu > 88:
        if cpu > 95:
            recs.append(Recommendation(
                rec_id=str(uuid.uuid4())[:12],
                node_id=node_id,
                rec_type=RecommendationType.SCALE_OUT,
                priority=1,
                title=f"Scale out {node_id} (CPU {cpu:.0f}%)",
                description=f"CPU usage {cpu:.1f}% is critically high. Add capacity immediately.",
                automated=False,
                confidence=0.90,
            ))
        else:
            recs.append(Recommendation(
                rec_id=str(uuid.uuid4())[:12],
                node_id=node_id,
                rec_type=RecommendationType.KILL_PROCESS,
                priority=2,
                title=f"Investigate runaway process on {node_id}",
                description=f"CPU at {cpu:.1f}%. Identify and terminate runaway processes.",
                automated=False,
                confidence=0.75,
            ))

    if mem > 90:
        recs.append(Recommendation(
            rec_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            rec_type=RecommendationType.RESTART_SERVICE,
            priority=2 if mem < 95 else 1,
            title=f"Restart {node_id} to clear memory ({mem:.0f}%)",
            description=f"Memory at {mem:.1f}%. Restart service to reclaim heap and prevent OOM.",
            automated=True,
            confidence=0.80 + 0.1 * (mem > 95),
        ))

    if disk > 85:
        recs.append(Recommendation(
            rec_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            rec_type=RecommendationType.DISK_CLEANUP,
            priority=2,
            title=f"Disk cleanup on {node_id} ({disk:.0f}% used)",
            description="Rotate logs, compress archives, purge tmp files to free disk space.",
            automated=True,
            confidence=0.85,
        ))
        recs.append(Recommendation(
            rec_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            rec_type=RecommendationType.ROTATE_LOGS,
            priority=3,
            title=f"Rotate logs on {node_id}",
            description="Force log rotation and archive to reduce disk usage.",
            automated=True,
            confidence=0.90,
        ))

    if err > 0.1:
        recs.append(Recommendation(
            rec_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            rec_type=RecommendationType.ROLLBACK_DEPLOY,
            priority=1 if err > 0.2 else 2,
            title=f"Consider rollback on {node_id} (error rate {err:.1%})",
            description=f"Error rate {err:.1%} suggests a bad deployment. Rollback to previous version.",
            automated=False,
            confidence=0.70,
        ))

    if lat > 1000:
        recs.append(Recommendation(
            rec_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            rec_type=RecommendationType.OPTIMIZE_QUERY,
            priority=2,
            title=f"Investigate high latency on {node_id} ({lat:.0f}ms)",
            description="Latency exceeds 1s. Profile slow queries, check DB indexes, inspect I/O.",
            automated=False,
            confidence=0.65,
        ))

    return recs


class RecommendationEngine:
    def __init__(self, auto_remediation=None):
        self._remediation = auto_remediation
        self._queue: collections.deque = collections.deque(maxlen=200)
        self._history: List[Recommendation] = []
        self._seen: Dict[str, float] = {}        # (node_id, rec_type) → last created

    # ── Generation ─────────────────────────────────────────────────────────────

    def generate(
        self,
        metrics_snapshot: Dict[str, Dict],
        anomalies: List[Dict] = None,
        predictions: List[Dict] = None,
        rca_reports: List[Dict] = None,
    ) -> List[Recommendation]:
        new_recs: List[Recommendation] = []

        # Metric-driven recommendations
        for node_id, row in metrics_snapshot.items():
            for rec in _recs_from_metrics(node_id, row):
                if self._is_duplicate(rec):
                    continue
                new_recs.append(rec)
                self._mark_seen(rec)

        # Prediction-driven
        for pred in (predictions or []):
            if pred.get("risk_level") in ("high", "critical"):
                node_id = pred["node_id"]
                self._queue.append(Recommendation(
                    rec_id=str(uuid.uuid4())[:12],
                    node_id=node_id,
                    rec_type=RecommendationType.INVESTIGATE,
                    priority=2,
                    title=f"Pre-emptive investigation: {node_id} (failure prob {pred['probability']:.0%})",
                    description=f"ML model predicts {pred['risk_level']} failure in ~{pred['predicted_failure_in_seconds']:.0f}s. Top factor: {list(pred['contributing_features'].keys())[0]}",
                    automated=False,
                    confidence=pred["probability"],
                ))

        # RCA-driven
        for report in (rca_reports or []):
            cause = report.get("primary_cause_metric", "unknown")
            node  = report.get("primary_cause_node", "unknown")
            if cause and node:
                self._queue.append(Recommendation(
                    rec_id=str(uuid.uuid4())[:12],
                    node_id=node,
                    rec_type=RecommendationType.INVESTIGATE,
                    priority=2,
                    title=f"Root cause: {cause} on {node}",
                    description=report.get("recommended_action", "Investigate the identified root cause"),
                    automated=False,
                    confidence=report.get("confidence", 0.5),
                ))

        for rec in new_recs:
            self._queue.append(rec)

        # Auto-execute eligible recommendations
        if self._remediation:
            for rec in new_recs:
                if rec.automated and rec.priority <= 2:
                    self._remediation.execute_recommendation(rec)

        return new_recs

    def _is_duplicate(self, rec: Recommendation) -> bool:
        key = f"{rec.node_id}:{rec.rec_type.value}"
        last = self._seen.get(key, 0)
        return time.time() - last < 60.0   # 60-second cooldown

    def _mark_seen(self, rec: Recommendation):
        key = f"{rec.node_id}:{rec.rec_type.value}"
        self._seen[key] = time.time()

    # ── Query ──────────────────────────────────────────────────────────────────

    def pending(self, priority_max: int = 4) -> List[Dict]:
        return [
            r.to_dict() for r in self._queue
            if not r.executed and r.priority <= priority_max
        ]

    def recent_all(self, limit: int = 50) -> List[Dict]:
        return [r.to_dict() for r in list(self._queue)[-limit:]]

    def by_node(self, node_id: str) -> List[Dict]:
        return [r.to_dict() for r in self._queue if r.node_id == node_id]

    def automated_count(self) -> int:
        return sum(1 for r in self._queue if r.automated and r.executed)