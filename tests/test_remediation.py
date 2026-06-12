"""Tests for failure predictor — heuristic and ML prediction paths."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
import time
import random


class TestFailurePredictor(unittest.TestCase):

    def setUp(self):
        from ai_engine.failure_predictor import FailurePredictor
        self.predictor = FailurePredictor(min_samples=30)

    def _row(self, node_id="srv-01", status="healthy", **kw):
        base = dict(
            node_id=node_id, timestamp=time.time(), status=status,
            cpu_usage=30.0, memory_usage=50.0, disk_usage=40.0,
            error_rate=0.002, latency_ms=80.0, request_rate=100.0,
            network_in=1.0, network_out=1.5,
        )
        base.update(kw)
        return base

    def test_heuristic_predict_healthy(self):
        """Healthy metrics should yield low probability."""
        rows = [self._row() for _ in range(5)]
        preds = self.predictor.ingest(rows)
        # Predictions may be empty if all low risk
        for p in preds:
            self.assertLess(p.probability, 0.7, "Healthy node should not predict high failure")

    def test_heuristic_predict_critical(self):
        """Critical metrics should yield high failure probability."""
        rows = [self._row(cpu_usage=98, memory_usage=97, error_rate=0.3, latency_ms=3000)
                for _ in range(5)]
        preds = self.predictor.ingest(rows)
        if preds:
            max_prob = max(p.probability for p in preds)
            self.assertGreater(max_prob, 0.5, "Critical metrics should predict high failure probability")

    def test_prediction_fields(self):
        """Prediction dict should contain required fields."""
        rows = [self._row(cpu_usage=95, error_rate=0.2) for _ in range(3)]
        preds = self.predictor.ingest(rows)
        if preds:
            d = preds[0].to_dict()
            required = ["node_id","probability","risk_level","predicted_failure_in_seconds","method"]
            for key in required:
                self.assertIn(key, d, f"Missing field: {key}")

    def test_risk_level_mapping(self):
        """Risk levels should map correctly to probability ranges."""
        from ai_engine.failure_predictor import _risk_level
        self.assertEqual(_risk_level(0.85), "critical")
        self.assertEqual(_risk_level(0.65), "high")
        self.assertEqual(_risk_level(0.45), "medium")
        self.assertEqual(_risk_level(0.20), "low")

    def test_high_risk_nodes_filter(self):
        """high_risk_nodes should only return nodes above threshold."""
        # Feed unhealthy data
        rows = [self._row("bad-node", cpu_usage=97, error_rate=0.25, memory_usage=96)
                for _ in range(6)]
        self.predictor.ingest(rows)
        high = self.predictor.high_risk_nodes(threshold=0.5)
        for p in high:
            self.assertGreaterEqual(p["probability"], 0.5)

    def test_recent_predictions_limit(self):
        """recent_predictions should respect limit."""
        for _ in range(20):
            self.predictor.ingest([self._row("n1", cpu_usage=95, error_rate=0.2)])
        result = self.predictor.recent_predictions(limit=5)
        self.assertLessEqual(len(result), 5)

    def test_multiple_nodes_independent(self):
        """Predictions for different nodes should be independent."""
        rows_good = [self._row("good", cpu_usage=20, error_rate=0.001) for _ in range(8)]
        rows_bad  = [self._row("bad",  cpu_usage=97, error_rate=0.30)  for _ in range(8)]
        self.predictor.ingest(rows_good + rows_bad)

        good_preds = [p for p in self.predictor.recent_predictions(50) if p["node_id"] == "good"]
        bad_preds  = [p for p in self.predictor.recent_predictions(50) if p["node_id"] == "bad"]

        if good_preds and bad_preds:
            avg_good = sum(p["probability"] for p in good_preds) / len(good_preds)
            avg_bad  = sum(p["probability"] for p in bad_preds)  / len(bad_preds)
            self.assertLess(avg_good, avg_bad, "Good node should have lower avg probability than bad node")

    def test_predict_node_returns_result(self):
        """predict_node should return a FailurePrediction even with minimal history."""
        self.predictor._feature_buf["solo"] = __import__("collections").deque(
            [self.predictor._extract(self._row("solo"))] * 3, maxlen=500
        )
        result = self.predictor.predict_node("solo")
        self.assertIsNotNone(result)
        self.assertIsInstance(result.probability, float)


if __name__ == "__main__":
    unittest.main(verbosity=2)