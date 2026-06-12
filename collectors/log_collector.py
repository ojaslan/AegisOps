"""
Log Collector — generates and collects structured log lines from simulated nodes,
persists to data/logs.csv, and exposes a searchable in-memory buffer.
"""

import csv
import os
import time
import random
import threading
import collections
from dataclasses import dataclass
from typing import Dict, List, Optional
from enum import Enum

LOGS_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "logs.csv")

LOG_FIELDS = ["timestamp", "node_id", "service", "level", "message", "trace_id", "duration_ms"]


class LogLevel(Enum):
    DEBUG   = "DEBUG"
    INFO    = "INFO"
    WARNING = "WARNING"
    ERROR   = "ERROR"
    CRITICAL= "CRITICAL"


# ── Realistic log message templates per service type ──────────────────────────

LOG_TEMPLATES = {
    "web": {
        LogLevel.INFO: [
            "GET /health 200 {dur}ms",
            "POST /api/v2/users 201 {dur}ms",
            "GET /static/bundle.js 304 {dur}ms",
            "Request routed to upstream {upstream}",
        ],
        LogLevel.WARNING: [
            "Upstream response time elevated: {dur}ms",
            "Rate limit approaching for IP {ip}",
            "Keep-alive connection pool at 80% capacity",
        ],
        LogLevel.ERROR: [
            "502 Bad Gateway from upstream {upstream}",
            "Connection refused to backend on :{port}",
            "SSL handshake timeout after {dur}ms",
        ],
    },
    "api": {
        LogLevel.INFO: [
            "Processed request {tid} in {dur}ms",
            "Cache HIT for key user:{uid}",
            "DB query returned {rows} rows in {dur}ms",
        ],
        LogLevel.WARNING: [
            "Cache MISS for key order:{oid} — falling back to DB",
            "Slow DB query detected: {dur}ms (threshold 200ms)",
            "Retry attempt {attempt}/3 for downstream call",
        ],
        LogLevel.ERROR: [
            "Unhandled exception in handler: {exc}",
            "DB connection pool exhausted ({pool} active connections)",
            "Downstream payment-service returned 503",
        ],
        LogLevel.CRITICAL: [
            "OOM killer invoked — process restarting",
            "Panic: nil pointer dereference in order handler",
        ],
    },
    "database": {
        LogLevel.INFO: [
            "Checkpoint completed: {dur}ms",
            "Replication lag: {lag}ms",
            "Autovacuum on table orders completed",
        ],
        LogLevel.WARNING: [
            "Slow query ({dur}ms): SELECT * FROM orders WHERE created_at > ...",
            "Replication lag exceeding threshold: {lag}ms",
            "Transaction lock wait time: {dur}ms",
        ],
        LogLevel.ERROR: [
            "Deadlock detected between transactions {t1} and {t2}",
            "WAL segment fill rate critical: {pct}%",
            "Connection limit reached: {conn}/{max_conn}",
        ],
    },
    "cache": {
        LogLevel.INFO: [
            "Hit ratio: {pct}% over last 60s",
            "Evicted {n} keys under maxmemory policy",
        ],
        LogLevel.WARNING: [
            "Memory usage at {pct}% of maxmemory",
            "Replication buffer approaching limit",
        ],
        LogLevel.ERROR: [
            "MISCONF: Redis configured to save RDB snapshots but AOF failed",
            "Connection reset by peer from {ip}",
        ],
    },
    "worker": {
        LogLevel.INFO: [
            "Job {jid} completed in {dur}ms",
            "Queue depth: {depth} jobs",
        ],
        LogLevel.WARNING: [
            "Job {jid} exceeded soft deadline by {over}ms",
            "Queue depth elevated: {depth} jobs",
        ],
        LogLevel.ERROR: [
            "Job {jid} failed after {attempt} attempts: {exc}",
            "Dead-letter queue threshold reached: {n} messages",
        ],
    },
}

_EXCEPTIONS = [
    "NullPointerException",
    "ConnectionTimeoutError",
    "IndexOutOfBoundsException",
    "RuntimeError: maximum recursion depth exceeded",
    "IOError: [Errno 28] No space left on device",
    "psycopg2.OperationalError: too many connections",
]


def _render(template: str) -> str:
    return template.format(
        dur=random.randint(5, 3000),
        upstream=random.choice(["api-01", "api-02", "api-03"]),
        ip=f"192.168.{random.randint(1,254)}.{random.randint(1,254)}",
        port=random.choice([8001, 8002, 8003]),
        tid=f"req-{random.randint(10000,99999)}",
        uid=random.randint(1000, 9999),
        oid=random.randint(1000, 9999),
        rows=random.randint(0, 500),
        attempt=random.randint(1, 3),
        exc=random.choice(_EXCEPTIONS),
        pool=random.randint(90, 100),
        lag=random.randint(5, 2000),
        pct=random.randint(60, 98),
        t1=random.randint(1000, 9999),
        t2=random.randint(1000, 9999),
        n=random.randint(5, 200),
        conn=random.randint(90, 120),
        max_conn=100,
        jid=f"job-{random.randint(10000,99999)}",
        over=random.randint(10, 500),
        depth=random.randint(0, 5000),
    )


class LogCollector:
    def __init__(
        self,
        infrastructure,
        poll_interval: float = 3.0,
        buffer_size: int = 5000,
        error_rate_amplifier: float = 10.0,
    ):
        self.infra = infrastructure
        self.poll_interval = poll_interval
        self.error_rate_amplifier = error_rate_amplifier
        self._buffer: collections.deque = collections.deque(maxlen=buffer_size)
        self._lock   = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._ensure_csv()

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def generate_logs_for_node(self, node_id: str, node_data: Dict) -> List[Dict]:
        stype   = node_data["service_type"]
        err_rate = node_data["error_rate"]
        status  = node_data["status"]
        templates_map = LOG_TEMPLATES.get(stype, LOG_TEMPLATES["api"])

        logs = []
        # How many log lines to generate this tick
        n_info = random.randint(1, 4)
        n_warn = 1 if (random.random() < 0.2 + err_rate * 2) else 0
        n_err  = 1 if (random.random() < err_rate * self.error_rate_amplifier) else 0
        n_crit = 1 if status == "down" or (random.random() < err_rate * 0.5) else 0

        levels_counts = [
            (LogLevel.INFO,     n_info),
            (LogLevel.WARNING,  n_warn),
            (LogLevel.ERROR,    n_err),
            (LogLevel.CRITICAL, n_crit),
        ]

        for level, count in levels_counts:
            tpls = templates_map.get(level, [])
            if not tpls:
                continue
            for _ in range(count):
                logs.append({
                    "timestamp":   time.time(),
                    "node_id":     node_id,
                    "service":     node_data["name"],
                    "level":       level.value,
                    "message":     _render(random.choice(tpls)),
                    "trace_id":    f"tr-{random.randint(100000,999999)}",
                    "duration_ms": node_data["latency_ms"],
                })
        return logs

    def collect_once(self) -> List[Dict]:
        snapshot = self.infra.get_snapshot()
        all_logs = []
        for node_id, data in snapshot.items():
            all_logs.extend(self.generate_logs_for_node(node_id, data))

        with self._lock:
            self._buffer.extend(all_logs)
        self._append_csv(all_logs)
        return all_logs

    def _loop(self):
        while self._running:
            try:
                self.collect_once()
            except Exception as e:
                print(f"[LogCollector] {e}")
            time.sleep(self.poll_interval)

    # ── Query helpers ──────────────────────────────────────────────────────────

    def recent(self, limit: int = 100) -> List[Dict]:
        with self._lock:
            return list(self._buffer)[-limit:]

    def errors(self, limit: int = 50) -> List[Dict]:
        with self._lock:
            result = [r for r in self._buffer if r["level"] in ("ERROR","CRITICAL")]
        return result[-limit:]

    def for_node(self, node_id: str, limit: int = 50) -> List[Dict]:
        with self._lock:
            result = [r for r in self._buffer if r["node_id"] == node_id]
        return result[-limit:]

    def search(self, keyword: str, limit: int = 50) -> List[Dict]:
        kw = keyword.lower()
        with self._lock:
            result = [r for r in self._buffer if kw in r["message"].lower()]
        return result[-limit:]

    def error_rate_by_node(self) -> Dict[str, float]:
        with self._lock:
            data = list(self._buffer)
        counts: Dict[str, Dict] = {}
        for row in data:
            nid = row["node_id"]
            if nid not in counts:
                counts[nid] = {"total": 0, "errors": 0}
            counts[nid]["total"] += 1
            if row["level"] in ("ERROR", "CRITICAL"):
                counts[nid]["errors"] += 1
        return {
            nid: round(v["errors"] / max(v["total"], 1), 4)
            for nid, v in counts.items()
        }

    # ── Persistence ────────────────────────────────────────────────────────────

    def _ensure_csv(self):
        os.makedirs(os.path.dirname(LOGS_CSV), exist_ok=True)
        if not os.path.exists(LOGS_CSV):
            with open(LOGS_CSV, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=LOG_FIELDS).writeheader()

    def _append_csv(self, rows: List[Dict]):
        try:
            with open(LOGS_CSV, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=LOG_FIELDS, extrasaction="ignore")
                writer.writerows(rows)
        except Exception as e:
            print(f"[LogCollector] CSV error: {e}")