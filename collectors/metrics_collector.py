"""
Metrics Collector — polls infrastructure nodes for performance metrics (CPU, memory, disk,
latency, error rate), computes aggregates, stores to data/metrics.csv, and exposes
a queryable time-series buffer consumed by AI engines and dashboards.
"""

import csv
import os
import time
import random
import threading
import collections
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


METRICS_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "metrics.csv")

METRIC_FIELDS = [
    "timestamp", "node_id", "cpu_usage", "memory_usage", "disk_usage",
    "request_rate", "error_rate", "latency_p50", "latency_p95", "latency_p99",
    "throughput_rps", "error_count", "success_count"
]


class MetricType(Enum):
    CPU         = "cpu_usage"
    MEMORY      = "memory_usage"
    DISK        = "disk_usage"
    LATENCY     = "latency_ms"
    ERROR_RATE  = "error_rate"
    THROUGHPUT  = "throughput_rps"


@dataclass
class NodeMetrics:
    """Point-in-time metrics snapshot for a single node."""
    timestamp: float
    node_id: str
    cpu_usage: float          # percentage 0-100
    memory_usage: float       # percentage 0-100
    disk_usage: float         # percentage 0-100
    request_rate: float       # requests per second
    error_rate: float         # fraction 0-1
    latency_p50: float        # milliseconds
    latency_p95: float        # milliseconds
    latency_p99: float        # milliseconds
    throughput_rps: float     # responses per second
    error_count: int = 0
    success_count: int = 0


class MetricsCollector:
    """
    Polls the InfrastructureSimulator's node states at regular intervals,
    computes performance aggregates, stores to CSV, and exposes a sliding
    time-series buffer for AI engines to analyze.
    """

    def __init__(self, infrastructure, poll_interval: float = 5.0, buffer_size: int = 2000):
        self.infra = infrastructure
        self.poll_interval = poll_interval

        self._buffer: collections.deque = collections.deque(maxlen=buffer_size)
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # Per-node metric history for percentile calculations
        self._latency_history: Dict[str, collections.deque] = {}

        self._ensure_csv()

    def _ensure_csv(self):
        """Create data/metrics.csv with headers if not present."""
        os.makedirs(os.path.dirname(METRICS_CSV), exist_ok=True)
        if not os.path.exists(METRICS_CSV):
            with open(METRICS_CSV, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
                writer.writeheader()

    # ── Lifecycle ──────────────────────────────────────────────────────────────

    def start(self):
        """Start the background metrics polling thread."""
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        """Stop the metrics collector thread."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self):
        """Background thread: poll metrics at regular interval."""
        while self._running:
            try:
                self.poll()
            except Exception as e:
                print(f"⚠  MetricsCollector error: {e}")
            time.sleep(self.poll_interval)

    # ── Core collection ────────────────────────────────────────────────────────

    def poll(self):
        """Collect current metrics from all nodes."""
        snapshot = self.infra.get_snapshot()
        metrics_batch = []

        for node_id, state in snapshot.items():
            m = self._compute_node_metrics(node_id, state)
            metrics_batch.append(m)

        # Store to in-memory buffer
        with self._lock:
            for m in metrics_batch:
                self._buffer.append(m)

        # Persist to CSV
        self._append_to_csv(metrics_batch)

    def _compute_node_metrics(self, node_id: str, state: Dict) -> NodeMetrics:
        """Synthesize metrics from node state."""
        timestamp = time.time()

        # Base metrics from state
        cpu_usage = state.get("cpu_usage", 0.0)
        memory_usage = state.get("memory_usage", 0.0)
        disk_usage = state.get("disk_usage", 0.0)
        request_rate = state.get("request_rate_base", 0.0)
        error_rate = state.get("error_rate", 0.0)
        node_status = state.get("status", "up")

        # If node is down, spike metrics
        if node_status == "down":
            cpu_usage = 0.0
            memory_usage = 0.0
            request_rate = 0.0
            error_rate = 1.0

        # Latency: P50, P95, P99 (mock calculation)
        base_latency = 50 + random.gauss(0, 20)
        base_latency = max(10, base_latency)

        if node_id not in self._latency_history:
            self._latency_history[node_id] = collections.deque(maxlen=100)

        latency_sample = base_latency * (1 + error_rate * 2)
        self._latency_history[node_id].append(latency_sample)

        latencies = sorted(self._latency_history[node_id])
        n = len(latencies)
        latency_p50 = latencies[max(0, int(n * 0.50))] if n > 0 else base_latency
        latency_p95 = latencies[max(0, int(n * 0.95))] if n > 0 else base_latency * 1.5
        latency_p99 = latencies[max(0, int(n * 0.99))] if n > 0 else base_latency * 2

        # Throughput: roughly request_rate * (1 - error_rate)
        throughput = request_rate * (1 - error_rate)

        # Counts
        error_count = int(request_rate * error_rate * self.poll_interval)
        success_count = int(request_rate * (1 - error_rate) * self.poll_interval)

        return NodeMetrics(
            timestamp=timestamp,
            node_id=node_id,
            cpu_usage=cpu_usage,
            memory_usage=memory_usage,
            disk_usage=disk_usage,
            request_rate=request_rate,
            error_rate=error_rate,
            latency_p50=latency_p50,
            latency_p95=latency_p95,
            latency_p99=latency_p99,
            throughput_rps=throughput,
            error_count=error_count,
            success_count=success_count,
        )

    def _append_to_csv(self, metrics_batch: List[NodeMetrics]):
        """Append metrics batch to CSV."""
        try:
            with open(METRICS_CSV, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=METRIC_FIELDS)
                for m in metrics_batch:
                    writer.writerow({
                        "timestamp": m.timestamp,
                        "node_id": m.node_id,
                        "cpu_usage": round(m.cpu_usage, 2),
                        "memory_usage": round(m.memory_usage, 2),
                        "disk_usage": round(m.disk_usage, 2),
                        "request_rate": round(m.request_rate, 1),
                        "error_rate": round(m.error_rate, 4),
                        "latency_p50": round(m.latency_p50, 2),
                        "latency_p95": round(m.latency_p95, 2),
                        "latency_p99": round(m.latency_p99, 2),
                        "throughput_rps": round(m.throughput_rps, 1),
                        "error_count": m.error_count,
                        "success_count": m.success_count,
                    })
        except IOError as e:
            print(f"⚠  Failed to write metrics CSV: {e}")

    # ── Query interface ────────────────────────────────────────────────────────

    def get_buffer(self, node_id: Optional[str] = None) -> List[NodeMetrics]:
        """Get all buffered metrics, optionally filtered by node_id."""
        with self._lock:
            if node_id:
                return [m for m in self._buffer if m.node_id == node_id]
            return list(self._buffer)

    def get_latest(self, node_id: Optional[str] = None) -> Optional[NodeMetrics]:
        """Get most recent metric snapshot."""
        with self._lock:
            if not self._buffer:
                return None
            if node_id:
                for m in reversed(self._buffer):
                    if m.node_id == node_id:
                        return m
                return None
            return self._buffer[-1]

    def get_timeseries(
        self,
        metric_name: str,
        node_id: Optional[str] = None,
        minutes: float = 5.0,
    ) -> List[tuple]:
        """
        Fetch a time-series of (timestamp, value) for a specific metric.
        metric_name: one of 'cpu_usage', 'memory_usage', 'latency_p95', etc.
        minutes: lookback window in minutes
        """
        cutoff = time.time() - (minutes * 60)
        result = []

        with self._lock:
            for m in self._buffer:
                if m.timestamp < cutoff:
                    continue
                if node_id and m.node_id != node_id:
                    continue
                value = getattr(m, metric_name, None)
                if value is not None:
                    result.append((m.timestamp, value))

        return result

    def get_stats(self, node_id: Optional[str] = None) -> Dict:
        """Compute aggregated statistics over the buffer."""
        metrics = self.get_buffer(node_id)
        if not metrics:
            return {}

        cpu_values = [m.cpu_usage for m in metrics]
        mem_values = [m.memory_usage for m in metrics]
        err_values = [m.error_rate for m in metrics]
        lat_values = [m.latency_p95 for m in metrics]

        def percentile(vals, p):
            if not vals:
                return 0.0
            sorted_vals = sorted(vals)
            idx = int(len(sorted_vals) * p / 100)
            return sorted_vals[min(idx, len(sorted_vals) - 1)]

        return {
            "cpu_avg": round(sum(cpu_values) / len(cpu_values), 2) if cpu_values else 0,
            "cpu_max": round(max(cpu_values), 2) if cpu_values else 0,
            "cpu_p95": round(percentile(cpu_values, 95), 2) if cpu_values else 0,
            "memory_avg": round(sum(mem_values) / len(mem_values), 2) if mem_values else 0,
            "memory_max": round(max(mem_values), 2) if mem_values else 0,
            "error_rate_avg": round(sum(err_values) / len(err_values), 4) if err_values else 0,
            "error_rate_max": round(max(err_values), 4) if err_values else 0,
            "latency_p95_avg": round(sum(lat_values) / len(lat_values), 2) if lat_values else 0,
            "latency_p95_max": round(max(lat_values), 2) if lat_values else 0,
            "sample_count": len(metrics),
        }

    def latest_snapshot(self) -> Dict:
        """
        Return the latest metrics organized by node_id as a dict.
        Enriches infrastructure snapshot with latest metrics data.
        Format: {node_id: {infrastructure_data + metrics, status: "healthy"/"degraded"/"down"}}
        Compatible with dashboard and AI engine expectations.
        """
        # Start with infrastructure snapshot (has name, service_type, etc.)
        snapshot = self.infra.get_snapshot()
        latest_metrics = {}

        # Get latest metric for each node
        with self._lock:
            for m in self._buffer:
                if m.node_id not in latest_metrics or m.timestamp > latest_metrics[m.node_id].timestamp:
                    latest_metrics[m.node_id] = m

        # Enrich with metrics data
        for node_id, node_data in snapshot.items():
            metric = latest_metrics.get(node_id)
            if metric:
                # Determine health status based on metrics
                if metric.error_rate > 0.1 or metric.latency_p95 > 1000:
                    status = "down" if metric.error_rate > 0.5 else "degraded"
                else:
                    status = "healthy"

                # Merge metrics into node data
                node_data.update({
                    "status": status,
                    "cpu_usage": round(metric.cpu_usage, 2),
                    "memory_usage": round(metric.memory_usage, 2),
                    "disk_usage": round(metric.disk_usage, 2),
                    "request_rate": round(metric.request_rate, 1),
                    "error_rate": round(metric.error_rate, 4),
                    "latency_ms": round(metric.latency_p95, 2),  # Use p95 as default latency_ms
                    "latency_p50": round(metric.latency_p50, 2),
                    "latency_p95": round(metric.latency_p95, 2),
                    "latency_p99": round(metric.latency_p99, 2),
                    "throughput_rps": round(metric.throughput_rps, 1),
                    "error_count": metric.error_count,
                    "success_count": metric.success_count,
                    "metric_timestamp": metric.timestamp,
                })

        return snapshot

    def history_for_node(self, node_id: str, window: float = 60) -> List[Dict]:
        """
        Retrieve metrics history for a specific node over the given time window (in seconds).
        Returns a list of dicts with timestamp and key metrics.
        """
        cutoff = time.time() - window
        history = []

        with self._lock:
            for m in self._buffer:
                if m.node_id == node_id and m.timestamp >= cutoff:
                    history.append({
                        "timestamp": m.timestamp,
                        "cpu_usage": round(m.cpu_usage, 2),
                        "memory_usage": round(m.memory_usage, 2),
                        "disk_usage": round(m.disk_usage, 2),
                        "error_rate": round(m.error_rate, 4),
                        "latency_p95": round(m.latency_p95, 2),
                        "request_rate": round(m.request_rate, 1),
                        "throughput_rps": round(m.throughput_rps, 1),
                    })

        return history

    def all_recent(self, seconds: float = 10) -> List[Dict]:
        """
        Retrieve all recent metrics across all nodes for the given time window (in seconds).
        Returns a flat list of dicts with node_id and key metrics.
        """
        cutoff = time.time() - seconds
        rows = []

        with self._lock:
            for m in self._buffer:
                if m.timestamp >= cutoff:
                    rows.append({
                        "timestamp": m.timestamp,
                        "node_id": m.node_id,
                        "cpu_usage": round(m.cpu_usage, 2),
                        "memory_usage": round(m.memory_usage, 2),
                        "disk_usage": round(m.disk_usage, 2),
                        "error_rate": round(m.error_rate, 4),
                        "latency_p95": round(m.latency_p95, 2),
                        "request_rate": round(m.request_rate, 1),
                        "throughput_rps": round(m.throughput_rps, 1),
                        "error_count": m.error_count,
                        "success_count": m.success_count,
                    })

        return rows