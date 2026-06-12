"""
Recovery Validator — after a remediation action, performs health checks
to verify the node has recovered before closing the incident.
"""

import time
from typing import Dict, Optional


RECOVERY_THRESHOLDS = {
    "cpu_usage":    80.0,
    "memory_usage": 85.0,
    "error_rate":   0.05,
    "latency_ms":   500.0,
}


class RecoveryValidator:
    def __init__(self, infrastructure, metrics_collector):
        self.infra   = infrastructure
        self.metrics = metrics_collector

    def validate(self, node_id: str, action_type: str, wait_seconds: float = 5.0) -> Dict:
        """
        Wait briefly, then check node metrics against recovery thresholds.
        Returns a validation report.
        """
        time.sleep(wait_seconds)
        snapshot = self.metrics.latest_snapshot()
        row = snapshot.get(node_id)

        if not row:
            return {"node_id": node_id, "recovered": False, "reason": "Node not found in snapshot"}

        status = row.get("status", "unknown")
        if status == "down":
            return {"node_id": node_id, "recovered": False, "reason": "Node still DOWN"}

        violations = {}
        for metric, threshold in RECOVERY_THRESHOLDS.items():
            val = row.get(metric, 0)
            if val > threshold:
                violations[metric] = {"value": round(val, 3), "threshold": threshold}

        recovered = len(violations) == 0 and status != "critical"
        return {
            "node_id":      node_id,
            "recovered":    recovered,
            "status":       status,
            "violations":   violations,
            "checked_at":   time.time(),
            "action_type":  action_type,
            "reason":       "All metrics within recovery thresholds" if recovered
                            else f"Still breaching: {list(violations.keys())}",
        }

    def validate_async_and_callback(self, node_id: str, action_type: str, callback, wait: float = 8.0):
        import threading
        def _run():
            result = self.validate(node_id, action_type, wait)
            callback(result)
        threading.Thread(target=_run, daemon=True).start()