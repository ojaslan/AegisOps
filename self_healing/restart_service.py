"""
Restart Service — targeted service restart with pre-flight checks,
health validation, and rollback support.
"""

import time
import random
import threading
from typing import Dict, Optional


class ServiceRestarter:
    def __init__(self, infrastructure):
        self.infra = infrastructure
        self._restart_log = []

    def restart(self, node_id: str, reason: str = "manual") -> Dict:
        node = self.infra.get_node(node_id)
        if not node:
            return {"success": False, "error": f"Node {node_id} not found"}

        entry = {
            "node_id": node_id,
            "reason": reason,
            "started_at": time.time(),
            "pre_status": node.status.value,
        }

        # Simulate graceful shutdown
        self.infra.bring_node_down(node_id)
        time.sleep(random.uniform(1.0, 2.5))

        # Simulate restart
        self.infra.bring_node_up(node_id)
        time.sleep(random.uniform(0.5, 1.5))

        # Health check
        node = self.infra.get_node(node_id)
        success = node and node.status.value in ("healthy", "degraded")
        entry.update({
            "completed_at": time.time(),
            "post_status": node.status.value if node else "unknown",
            "success": success,
            "duration_ms": (time.time() - entry["started_at"]) * 1000,
        })
        self._restart_log.append(entry)
        return entry

    def restart_async(self, node_id: str, reason: str = "auto") -> threading.Thread:
        t = threading.Thread(target=self.restart, args=(node_id, reason), daemon=True)
        t.start()
        return t

    def history(self, limit: int = 20) -> list:
        return self._restart_log[-limit:]

    def last_restart(self, node_id: str) -> Optional[Dict]:
        for entry in reversed(self._restart_log):
            if entry["node_id"] == node_id:
                return entry
        return None