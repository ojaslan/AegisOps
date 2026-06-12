"""Tests for anomaly detector — Z-score and isolation forest paths."""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import unittest
import time
import random


class TestAnomalyDetector(unittest.TestCase):

    def setUp(self):
        from ai_engine.anomaly_detector import AnomalyDetector
        self.detector = AnomalyDetector(zscore_threshold=2.5)

    def _make_row(self, node_id="test-01", **overrides):
        base = {
            "node_id":     node_id,
            "timestamp":   time.time(),
            "cpu_usage":   30.0,
            "memory_usage":50.0,
            "disk_usage":  40.0,
            "network_in":  1.0,
            "network_out": 1.5,
            "request_rate":100.0,
            "error_rate":  0.002,
            "latency_ms":  80.0,
        }
        base.update(overrides)
        return base

    def test_no_anomaly_on_normal_data(self):
        """Normal data should not trigger anomaly after warmup."""
        rows = [self._make_row(cpu_usage=random.gauss(30, 3)) for _ in range(20)]
        results = self.detector.ingest(rows)
        # May have some, but anomaly rate should be low
        anomaly_rate = sum(1 for r in results if r.is_anomaly) / max(len(rows), 1)
        self.assertLess(anomaly_rate, 0.5, "Too many false positives on normal data")

    def test_cpu_spike_detected(self):
        """Extreme CPU spike should be flagged after warmup."""
        # Warm up detector
        normal_rows = [self._make_row(cpu_usage=random.gauss(30, 3)) for _ in range(15)]
        self.detector.ingest(normal_rows)

        # Inject spike
        spike_rows = [self._make_row(cpu_usage=99.0) for _ in range(3)]
        results = self.detector.ingest(spike_rows)
        anomalies = [r for r in results if r.is_anomaly]
        self.assertGreater(len(anomalies), 0, "CPU spike should be detected")

    def test_anomaly_has_required_fields(self):
        """Anomaly records should contain all required fields."""
        normal_rows = [self._make_row(cpu_usage=random.gauss(30, 3)) for _ in range(15)]
        self.detector.ingest(normal_rows)
        spike = [self._make_row(cpu_usage=99.0, error_rate=0.5)]
        results = self.detector.ingest(spike)
        for r in results:
            d = r.to_dict()
            self.assertIn("node_id", d)
            self.assertIn("anomaly_score", d)
            self.assertIn("severity", d)
            self.assertIn("method", d)
            self.assertIn("is_anomaly", d)

    def test_multi_node_isolation(self):
        """Anomaly on one node should not affect another node's baseline."""
        normal_a = [self._make_row("node-a", cpu_usage=random.gauss(30, 3)) for _ in range(15)]
        normal_b = [self._make_row("node-b", cpu_usage=random.gauss(60, 5)) for _ in range(15)]
        self.detector.ingest(normal_a + normal_b)

        # Spike on node-a only
        spike_a = [self._make_row("node-a", cpu_usage=99.0)]
        results = self.detector.ingest(spike_a)
        node_a_anomalies = [r for r in results if r.node_id == "node-a" and r.is_anomaly]
        self.assertGreater(len(node_a_anomalies), 0, "node-a spike should be detected")

    def test_anomaly_rate_by_node(self):
        """anomaly_rate_by_node should return dict keyed by node_id."""
        rows = [self._make_row("n1"), self._make_row("n2")]
        self.detector.ingest(rows)
        rates = self.detector.anomaly_rate_by_node()
        self.assertIsInstance(rates, dict)

    def test_recent_anomalies_limit(self):
        """recent_anomalies should respect the limit parameter."""
        for _ in range(20):
            self.detector.ingest([self._make_row(cpu_usage=99.0)])
        result = self.detector.recent_anomalies(limit=5)
        self.assertLessEqual(len(result), 5)

    def test_severity_levels(self):
        """High z-score should produce high/medium severity, not just low."""
        # Tight baseline so that a spike produces a very high z-score
        normal = [self._make_row(error_rate=0.001, cpu_usage=10.0) for _ in range(20)]
        self.detector.ingest(normal)
        # Extreme spike: error_rate and cpu both at max → z-score >> 5
        spikes = [self._make_row(error_rate=0.99, cpu_usage=99.9, latency_ms=5000)
                  for _ in range(5)]
        results = self.detector.ingest(spikes)
        severities = {r.severity for r in results if r.is_anomaly}
        self.assertTrue(severities & {"medium", "high"},
                        f"Expected higher severity, got {severities}")


if __name__ == "__main__":
    unittest.main(verbosity=2)