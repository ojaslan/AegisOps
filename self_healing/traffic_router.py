"""
Traffic Router — simulates weighted traffic distribution across healthy nodes,
with automatic failover when a node degrades or goes down.
"""

import time
import random
from typing import Dict, List, Optional


class TrafficRouter:
    def __init__(self, infrastructure):
        self.infra   = infrastructure
        self._routes: Dict[str, Dict[str, float]] = {}    # tier → {node_id: weight}
        self._events = []
        self._setup_default_routes()

    def _setup_default_routes(self):
        self._routes = {
            "web":    {"web-01": 0.52,  "web-02": 0.48},
            "api":    {"api-01": 0.38,  "api-02": 0.35, "api-03": 0.27},
            "cache":  {"cache-01": 0.60, "cache-02": 0.40},
        }

    def rebalance(self) -> Dict[str, Dict]:
        """Re-weight routes based on current node health scores."""
        snapshot = self.infra.get_snapshot()
        changes  = {}

        for tier, nodes in self._routes.items():
            healthy = {}
            for nid in nodes:
                status = snapshot.get(nid, {}).get("status", "unknown")
                if status not in ("down", "critical"):
                    # Score inversely proportional to CPU usage
                    cpu = snapshot.get(nid, {}).get("cpu_usage", 50)
                    healthy[nid] = max(0.05, 1.0 - (cpu / 100))

            if not healthy:
                continue    # all nodes down — keep existing routes

            total = sum(healthy.values())
            new_weights = {nid: round(w / total, 3) for nid, w in healthy.items()}
            if new_weights != {nid: self._routes[tier].get(nid, 0) for nid in new_weights}:
                changes[tier] = {"old": dict(self._routes[tier]), "new": new_weights}
                self._routes[tier] = new_weights
                self._events.append({
                    "time": time.time(),
                    "tier": tier,
                    "action": "rebalanced",
                    "weights": new_weights,
                })

        return changes

    def failover(self, failed_node: str) -> Dict:
        """Remove a failed node from routing immediately."""
        affected_tiers = []
        for tier, nodes in self._routes.items():
            if failed_node in nodes:
                del self._routes[tier][failed_node]
                # Re-normalise weights
                total = sum(self._routes[tier].values()) or 1
                self._routes[tier] = {
                    nid: round(w / total, 3)
                    for nid, w in self._routes[tier].items()
                }
                affected_tiers.append(tier)
                self._events.append({
                    "time": time.time(),
                    "tier": tier,
                    "action": "failover",
                    "removed": failed_node,
                    "new_weights": dict(self._routes[tier]),
                })

        return {"failed_node": failed_node, "affected_tiers": affected_tiers}

    def restore(self, node_id: str, tier: str, weight: float = 0.33):
        """Re-add a recovered node to the routing table."""
        if tier in self._routes:
            self._routes[tier][node_id] = weight
            total = sum(self._routes[tier].values())
            self._routes[tier] = {
                nid: round(w / total, 3)
                for nid, w in self._routes[tier].items()
            }
            self._events.append({"time": time.time(), "tier": tier, "action": "restore", "node": node_id})

    def get_routes(self) -> Dict:
        return {tier: dict(weights) for tier, weights in self._routes.items()}

    def event_log(self, limit: int = 20) -> List[Dict]:
        return self._events[-limit:]