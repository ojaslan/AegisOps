"""
Health Score Engine — computes a 0–100 composite health score per node
and an aggregate infrastructure health score, with trend tracking.
"""

import time
import collections
import math
from typing import Dict, List, Optional, Tuple

SCORE_WEIGHTS = {
    "cpu_usage":    0.20,
    "memory_usage": 0.20,
    "disk_usage":   0.10,
    "error_rate":   0.30,
    "latency_ms":   0.15,
    "status":       0.05,
}

# Scoring functions: metric → score contribution (0–1 where 1 = perfect)
def _cpu_score(v: float) -> float:
    if v < 50:  return 1.0
    if v < 70:  return 1.0 - (v - 50) / 40
    if v < 90:  return 0.5 - (v - 70) / 40
    return max(0.0, 0.05)

def _memory_score(v: float) -> float:
    if v < 60:  return 1.0
    if v < 80:  return 1.0 - (v - 60) / 40
    if v < 95:  return 0.5 - (v - 80) / 30
    return max(0.0, 0.02)

def _disk_score(v: float) -> float:
    if v < 60:  return 1.0
    if v < 80:  return 1.0 - (v - 60) / 40
    if v < 95:  return 0.5 - (v - 80) / 30
    return 0.01

def _error_score(v: float) -> float:
    if v < 0.005: return 1.0
    if v < 0.02:  return 1.0 - (v - 0.005) / 0.03
    if v < 0.10:  return 0.5 - (v - 0.02)  / 0.16
    return max(0.0, 0.0)

def _latency_score(v: float) -> float:
    if v < 100:  return 1.0
    if v < 300:  return 1.0 - (v - 100)  / 400
    if v < 1000: return 0.5 - (v - 300)  / 1400
    return max(0.0, 0.0)

def _status_score(s: str) -> float:
    return {"healthy": 1.0, "degraded": 0.5, "critical": 0.1, "down": 0.0}.get(s, 0.5)


SCORERS = {
    "cpu_usage":    _cpu_score,
    "memory_usage": _memory_score,
    "disk_usage":   _disk_score,
    "error_rate":   _error_score,
    "latency_ms":   _latency_score,
    "status":       _status_score,
}


class HealthScoreEngine:
    def __init__(self, history_len: int = 60):
        self._history: Dict[str, collections.deque] = {}  # node_id → deque of (ts, score)
        self._history_len = history_len
        self._infra_history: collections.deque = collections.deque(maxlen=history_len)

    # ── Computation ────────────────────────────────────────────────────────────

    def score_node(self, row: Dict) -> Dict:
        """Compute health score for a single node metric row."""
        component_scores = {}
        weighted_sum = 0.0
        for metric, weight in SCORE_WEIGHTS.items():
            val   = row.get(metric, 0)
            s     = SCORERS[metric](val)
            component_scores[metric] = round(s * 100, 1)
            weighted_sum += s * weight

        score = round(weighted_sum * 100, 1)
        grade = self._grade(score)

        return {
            "node_id":    row.get("node_id", "unknown"),
            "score":      score,
            "grade":      grade,
            "components": component_scores,
            "timestamp":  time.time(),
        }

    def _grade(self, score: float) -> str:
        if score >= 90: return "A"
        if score >= 75: return "B"
        if score >= 60: return "C"
        if score >= 40: return "D"
        return "F"

    def update(self, metrics_snapshot: Dict[str, Dict]) -> Dict[str, Dict]:
        """Score all nodes and update history. Returns {node_id: score_dict}."""
        scores = {}
        for node_id, row in metrics_snapshot.items():
            s = self.score_node(row)
            scores[node_id] = s
            if node_id not in self._history:
                self._history[node_id] = collections.deque(maxlen=self._history_len)
            self._history[node_id].append((s["timestamp"], s["score"]))

        # Aggregate infra score (weighted by criticality)
        infra_score = self._aggregate(scores)
        self._infra_history.append((time.time(), infra_score))
        return scores

    def _aggregate(self, scores: Dict[str, Dict]) -> float:
        # Weight databases and APIs more heavily
        CRITICALITY = {
            "db-01": 3.0, "db-02": 2.0,
            "api-01": 2.0, "api-02": 2.0, "api-03": 1.5,
            "web-01": 1.5, "web-02": 1.5,
            "cache-01": 1.5, "cache-02": 1.0,
            "queue-01": 1.5,
            "worker-01": 1.0, "worker-02": 1.0,
        }
        total_w = 0.0
        total_s = 0.0
        for node_id, s in scores.items():
            w = CRITICALITY.get(node_id, 1.0)
            total_s += s["score"] * w
            total_w += w
        return round(total_s / max(total_w, 1.0), 1) if total_w else 0.0

    # ── Trend analysis ─────────────────────────────────────────────────────────

    def trend(self, node_id: str) -> str:
        hist = list(self._history.get(node_id, []))
        if len(hist) < 5:
            return "stable"
        recent = [s for _, s in hist[-5:]]
        older  = [s for _, s in hist[-10:-5]] if len(hist) >= 10 else recent
        delta  = sum(recent) / len(recent) - sum(older) / len(older)
        if delta > 5:   return "improving"
        if delta < -5:  return "degrading"
        return "stable"

    def infra_health(self) -> Dict:
        if not self._infra_history:
            return {"score": 100.0, "grade": "A", "trend": "stable"}
        _, latest = self._infra_history[-1]
        hist_scores = [s for _, s in self._infra_history]
        delta = (hist_scores[-1] - hist_scores[0]) if len(hist_scores) >= 2 else 0
        trend = "improving" if delta > 3 else ("degrading" if delta < -3 else "stable")
        return {
            "score": latest,
            "grade": self._grade(latest),
            "trend": trend,
            "history": hist_scores[-30:],
        }

    def node_scores_summary(self) -> List[Dict]:
        result = []
        for node_id, hist in self._history.items():
            if not hist:
                continue
            _, latest_score = hist[-1]
            result.append({
                "node_id": node_id,
                "score":   latest_score,
                "grade":   self._grade(latest_score),
                "trend":   self.trend(node_id),
                "history": [s for _, s in list(hist)[-20:]],
            })
        result.sort(key=lambda x: x["score"])
        return result

    def worst_nodes(self, n: int = 5) -> List[Dict]:
        return self.node_scores_summary()[:n]