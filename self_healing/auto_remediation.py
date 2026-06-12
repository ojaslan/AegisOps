"""
Auto Remediation — executes approved remediation actions against the simulated
infrastructure. Each action is logged, validated, and marked as succeeded or failed.
"""

import sys
import os
import time
import uuid
import threading
import collections
import random
from typing import Dict, List, Optional
from dataclasses import dataclass, field

# Ensure parent directory is in path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass
class RemediationAction:
    action_id: str
    node_id: str
    action_type: str
    triggered_by: str       # "auto" | "manual" | "recommendation"
    started_at: float
    completed_at: Optional[float] = None
    success: bool = False
    output: str = ""
    duration_ms: float = 0.0

    def to_dict(self) -> Dict:
        return {
            "action_id":    self.action_id,
            "node_id":      self.node_id,
            "action_type":  self.action_type,
            "triggered_by": self.triggered_by,
            "started_at":   self.started_at,
            "completed_at": self.completed_at,
            "success":      self.success,
            "output":       self.output,
            "duration_ms":  round(self.duration_ms, 1),
        }


class AutoRemediation:
    def __init__(self, infrastructure, event_collector=None):
        self.infra   = infrastructure
        self.events  = event_collector
        self._log: collections.deque = collections.deque(maxlen=300)
        self._lock   = threading.Lock()
        self._in_progress: Dict[str, RemediationAction] = {}

        # Track cooldowns: node_id → last action time
        self._cooldowns: Dict[str, float] = {}
        self._cooldown_period = 45.0    # seconds between actions on same node

    # ── Dispatch ───────────────────────────────────────────────────────────────

    def execute_recommendation(self, rec) -> Optional[RemediationAction]:
        """Entry point called by RecommendationEngine for automated recs."""
        from ai_engine.recommendation_engine import RecommendationType
        type_map = {
            RecommendationType.RESTART_SERVICE: self.restart_service,
            RecommendationType.DISK_CLEANUP:    self.disk_cleanup,
            RecommendationType.ROTATE_LOGS:     self.rotate_logs,
            RecommendationType.CLEAR_CACHE:     self.clear_cache,
            RecommendationType.FAILOVER_TRAFFIC:self.failover_traffic,
            RecommendationType.THROTTLE_TRAFFIC:self.throttle_traffic,
        }
        handler = type_map.get(rec.rec_type)
        if handler:
            return handler(rec.node_id, triggered_by="recommendation")
        return None

    def _on_cooldown(self, node_id: str) -> bool:
        last = self._cooldowns.get(node_id, 0)
        return time.time() - last < self._cooldown_period

    def _start_action(self, node_id: str, action_type: str, triggered_by: str) -> Optional[RemediationAction]:
        if self._on_cooldown(node_id):
            return None
        action = RemediationAction(
            action_id=str(uuid.uuid4())[:12],
            node_id=node_id,
            action_type=action_type,
            triggered_by=triggered_by,
            started_at=time.time(),
        )
        with self._lock:
            self._in_progress[action.action_id] = action
        self._cooldowns[node_id] = time.time()
        return action

    def _finish_action(self, action: RemediationAction, success: bool, output: str):
        action.completed_at = time.time()
        action.success      = success
        action.output       = output
        action.duration_ms  = (action.completed_at - action.started_at) * 1000
        with self._lock:
            self._in_progress.pop(action.action_id, None)
        self._log.append(action)

    # ── Actions ────────────────────────────────────────────────────────────────

    def restart_service(self, node_id: str, triggered_by: str = "auto") -> Optional[RemediationAction]:
        action = self._start_action(node_id, "restart_service", triggered_by)
        if not action:
            return None

        def _run():
            time.sleep(random.uniform(1.5, 3.0))   # simulate restart delay
            node = self.infra.get_node(node_id)
            if node:
                self.infra.bring_node_up(node_id)
                # Clear memory leak overrides
                ovr = self.infra._fault_overrides.get(node_id, {})
                ovr.pop("memory_leak_rate", None)
                ovr.pop("memory_base", None)
                self.infra._fault_overrides[node_id] = ovr
                self._finish_action(action, True,
                    f"Service {node_id} restarted successfully. Restart count: {node.restart_count}")
            else:
                self._finish_action(action, False, f"Node {node_id} not found")

        threading.Thread(target=_run, daemon=True).start()
        return action

    def disk_cleanup(self, node_id: str, triggered_by: str = "auto") -> Optional[RemediationAction]:
        action = self._start_action(node_id, "disk_cleanup", triggered_by)
        if not action:
            return None

        def _run():
            time.sleep(random.uniform(2.0, 4.0))
            node = self.infra.get_node(node_id)
            freed = random.uniform(5, 20)
            if node:
                node.disk_usage = max(20, node.disk_usage - freed)
                self._finish_action(action, True,
                    f"Cleaned {freed:.1f}% disk space on {node_id}. Current: {node.disk_usage:.1f}%")
            else:
                self._finish_action(action, False, f"Node {node_id} not found")

        threading.Thread(target=_run, daemon=True).start()
        return action

    def rotate_logs(self, node_id: str, triggered_by: str = "auto") -> Optional[RemediationAction]:
        action = self._start_action(node_id, "rotate_logs", triggered_by)
        if not action:
            return None

        def _run():
            time.sleep(random.uniform(0.5, 1.5))
            node = self.infra.get_node(node_id)
            freed = random.uniform(1, 6)
            if node:
                node.disk_usage = max(20, node.disk_usage - freed)
                self._finish_action(action, True,
                    f"Logs rotated on {node_id}. Freed {freed:.1f}% disk space.")
            else:
                self._finish_action(action, False, "Node not found")

        threading.Thread(target=_run, daemon=True).start()
        return action

    def clear_cache(self, node_id: str, triggered_by: str = "auto") -> Optional[RemediationAction]:
        action = self._start_action(node_id, "clear_cache", triggered_by)
        if not action:
            return None

        def _run():
            time.sleep(random.uniform(0.3, 1.0))
            node = self.infra.get_node(node_id)
            if node:
                # Reset memory slightly
                node.memory_usage = max(20, node.memory_usage - random.uniform(5, 15))
                self._finish_action(action, True, f"Cache flushed on {node_id}")
            else:
                self._finish_action(action, False, "Node not found")

        threading.Thread(target=_run, daemon=True).start()
        return action

    def failover_traffic(self, node_id: str, triggered_by: str = "auto") -> Optional[RemediationAction]:
        action = self._start_action(node_id, "failover_traffic", triggered_by)
        if not action:
            return None

        def _run():
            time.sleep(random.uniform(0.5, 2.0))
            # Simulate routing traffic away from degraded node
            self._finish_action(action, True,
                f"Traffic rerouted away from {node_id}. Downstream nodes absorbing load.")

        threading.Thread(target=_run, daemon=True).start()
        return action

    def throttle_traffic(self, node_id: str, triggered_by: str = "auto") -> Optional[RemediationAction]:
        action = self._start_action(node_id, "throttle_traffic", triggered_by)
        if not action:
            return None

        def _run():
            time.sleep(0.5)
            ovr = self.infra._fault_overrides.get(node_id, {})
            current_rr = ovr.get("request_rate_base", 300)
            ovr["request_rate_base"] = current_rr * 0.6
            self.infra._fault_overrides[node_id] = ovr
            self._finish_action(action, True,
                f"Rate limiting applied to {node_id}. RPS reduced to {current_rr*0.6:.0f}")

        threading.Thread(target=_run, daemon=True).start()
        return action

    def manual_action(self, node_id: str, action_type: str) -> Optional[RemediationAction]:
        """Execute an action triggered manually from the dashboard."""
        handler_map = {
            "restart":  self.restart_service,
            "disk":     self.disk_cleanup,
            "logs":     self.rotate_logs,
            "cache":    self.clear_cache,
            "failover": self.failover_traffic,
            "throttle": self.throttle_traffic,
        }
        handler = handler_map.get(action_type)
        if handler:
            return handler(node_id, triggered_by="manual")
        return None

    # ── Query ──────────────────────────────────────────────────────────────────

    def recent_actions(self, limit: int = 50) -> List[Dict]:
        return [a.to_dict() for a in list(self._log)[-limit:]]

    def in_progress(self) -> List[Dict]:
        with self._lock:
            return [a.to_dict() for a in self._in_progress.values()]

    def success_rate(self) -> float:
        log = list(self._log)
        if not log:
            return 1.0
        return round(sum(1 for a in log if a.success) / len(log), 3)

    def stats(self) -> Dict:
        log = list(self._log)
        by_type: Dict[str, int] = {}
        for a in log:
            by_type[a.action_type] = by_type.get(a.action_type, 0) + 1
        return {
            "total_actions": len(log),
            "success_rate":  self.success_rate(),
            "by_type":       by_type,
            "in_progress":   len(self._in_progress),
        }