"""
Simulates a multi-node infrastructure with services, databases, and network components.
Each node exposes real-time metrics that downstream collectors consume.
"""

import random
import time
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Optional
from enum import Enum


class NodeStatus(Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"
    DOWN = "down"


class ServiceType(Enum):
    WEB = "web"
    API = "api"
    DATABASE = "database"
    CACHE = "cache"
    QUEUE = "queue"
    WORKER = "worker"


@dataclass
class ServiceNode:
    node_id: str
    name: str
    service_type: ServiceType
    host: str
    port: int
    status: NodeStatus = NodeStatus.HEALTHY
    cpu_usage: float = 0.0          # 0-100
    memory_usage: float = 0.0       # 0-100
    disk_usage: float = 0.0         # 0-100
    network_in: float = 0.0         # MB/s
    network_out: float = 0.0        # MB/s
    request_rate: float = 0.0       # req/s
    error_rate: float = 0.0         # 0-100
    latency_ms: float = 0.0
    uptime_seconds: float = 0.0
    restart_count: int = 0
    dependencies: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "name": self.name,
            "service_type": self.service_type.value,
            "host": self.host,
            "port": self.port,
            "status": self.status.value,
            "cpu_usage": round(self.cpu_usage, 2),
            "memory_usage": round(self.memory_usage, 2),
            "disk_usage": round(self.disk_usage, 2),
            "network_in": round(self.network_in, 3),
            "network_out": round(self.network_out, 3),
            "request_rate": round(self.request_rate, 2),
            "error_rate": round(self.error_rate, 4),
            "latency_ms": round(self.latency_ms, 2),
            "uptime_seconds": round(self.uptime_seconds, 1),
            "restart_count": self.restart_count,
            "dependencies": self.dependencies,
            "timestamp": time.time(),
        }


class InfrastructureSimulator:
    """
    Simulates a realistic microservices infrastructure with:
    - Web tier (2 nodes)
    - API tier (3 nodes)
    - Database tier (2 nodes, primary + replica)
    - Cache tier (Redis cluster, 2 nodes)
    - Message queue (1 node)
    - Background workers (2 nodes)
    """

    BASE_PROFILES = {
        ServiceType.WEB: {
            "cpu_base": 25, "cpu_variance": 15,
            "memory_base": 40, "memory_variance": 10,
            "request_rate_base": 150, "latency_base": 45,
            "error_rate_base": 0.002,
        },
        ServiceType.API: {
            "cpu_base": 35, "cpu_variance": 20,
            "memory_base": 55, "memory_variance": 15,
            "request_rate_base": 90, "latency_base": 85,
            "error_rate_base": 0.005,
        },
        ServiceType.DATABASE: {
            "cpu_base": 45, "cpu_variance": 25,
            "memory_base": 70, "memory_variance": 10,
            "request_rate_base": 200, "latency_base": 12,
            "error_rate_base": 0.001,
        },
        ServiceType.CACHE: {
            "cpu_base": 15, "cpu_variance": 10,
            "memory_base": 80, "memory_variance": 5,
            "request_rate_base": 500, "latency_base": 2,
            "error_rate_base": 0.0005,
        },
        ServiceType.QUEUE: {
            "cpu_base": 20, "cpu_variance": 10,
            "memory_base": 45, "memory_variance": 10,
            "request_rate_base": 60, "latency_base": 8,
            "error_rate_base": 0.001,
        },
        ServiceType.WORKER: {
            "cpu_base": 60, "cpu_variance": 30,
            "memory_base": 50, "memory_variance": 20,
            "request_rate_base": 30, "latency_base": 200,
            "error_rate_base": 0.008,
        },
    }

    def __init__(self):
        self.nodes: Dict[str, ServiceNode] = {}
        self._fault_overrides: Dict[str, Dict] = {}
        self._time_offset: float = 0.0
        self._tick: int = 0
        self._setup_topology()

    def _setup_topology(self):
        topology = [
            ("web-01",   "nginx-frontend-1",   ServiceType.WEB,      "10.0.1.11", 80,   []),
            ("web-02",   "nginx-frontend-2",   ServiceType.WEB,      "10.0.1.12", 80,   []),
            ("api-01",   "user-service",       ServiceType.API,      "10.0.2.11", 8001, ["web-01","web-02"]),
            ("api-02",   "order-service",      ServiceType.API,      "10.0.2.12", 8002, ["web-01","web-02"]),
            ("api-03",   "payment-service",    ServiceType.API,      "10.0.2.13", 8003, ["api-02"]),
            ("db-01",    "postgres-primary",   ServiceType.DATABASE, "10.0.3.11", 5432, ["api-01","api-02","api-03"]),
            ("db-02",    "postgres-replica",   ServiceType.DATABASE, "10.0.3.12", 5433, ["db-01"]),
            ("cache-01", "redis-master",       ServiceType.CACHE,    "10.0.4.11", 6379, ["api-01","api-02","api-03"]),
            ("cache-02", "redis-replica",      ServiceType.CACHE,    "10.0.4.12", 6380, ["cache-01"]),
            ("queue-01", "rabbitmq",           ServiceType.QUEUE,    "10.0.5.11", 5672, ["api-02","api-03"]),
            ("worker-01","billing-worker",     ServiceType.WORKER,   "10.0.6.11", 9001, ["queue-01","db-01"]),
            ("worker-02","notification-worker",ServiceType.WORKER,   "10.0.6.12", 9002, ["queue-01"]),
        ]
        for node_id, name, stype, host, port, deps in topology:
            self.nodes[node_id] = ServiceNode(
                node_id=node_id,
                name=name,
                service_type=stype,
                host=host,
                port=port,
                dependencies=deps,
                disk_usage=random.uniform(30, 55),
            )

    def _noisy(self, base: float, variance: float, scale: float = 1.0) -> float:
        noise = random.gauss(0, variance * 0.3)
        diurnal = scale * 0.2 * abs(base) * (0.5 + 0.5 * abs(((self._tick % 1440) / 720) - 1))
        return max(0.0, min(100.0 if base <= 100 else base * 5, base + noise + diurnal))

    def tick(self, delta_seconds: float = 5.0):
        """Advance simulation by delta_seconds and update all node metrics."""
        self._tick += 1
        self._time_offset += delta_seconds

        for node_id, node in self.nodes.items():
            profile = self.BASE_PROFILES[node.service_type]
            override = self._fault_overrides.get(node_id, {})

            if node.status == NodeStatus.DOWN:
                node.cpu_usage = 0.0
                node.memory_usage = max(0, node.memory_usage - 0.5)
                node.request_rate = 0.0
                node.error_rate = 1.0
                node.latency_ms = 0.0
                continue

            node.uptime_seconds += delta_seconds

            # CPU
            cpu_base = override.get("cpu_base", profile["cpu_base"])
            node.cpu_usage = self._noisy(cpu_base, profile["cpu_variance"])

            # Memory — slow drift upward to simulate leak potential
            mem_base = override.get("memory_base", profile["memory_base"])
            leak_factor = override.get("memory_leak_rate", 0.0)
            node.memory_usage = min(99.9, self._noisy(mem_base, profile["memory_variance"]) + leak_factor * self._time_offset / 3600)

            # Disk — slow monotonic increase
            node.disk_usage = min(99.0, node.disk_usage + random.uniform(0, 0.005))

            # Network
            node.network_in  = abs(random.gauss(profile["request_rate_base"] * 0.008, 0.5))
            node.network_out = abs(random.gauss(profile["request_rate_base"] * 0.012, 0.8))

            # Request rate
            rr_base = override.get("request_rate_base", profile["request_rate_base"])
            node.request_rate = max(0, random.gauss(rr_base, rr_base * 0.1))

            # Latency
            lat_base = override.get("latency_base", profile["latency_base"])
            lat_factor = 1.0
            if node.cpu_usage > 80:
                lat_factor += (node.cpu_usage - 80) * 0.05
            if node.memory_usage > 85:
                lat_factor += (node.memory_usage - 85) * 0.08
            node.latency_ms = max(1, random.gauss(lat_base * lat_factor, lat_base * 0.15))

            # Error rate
            er_base = override.get("error_rate_base", profile["error_rate_base"])
            er_spike = override.get("error_spike", 0.0)
            node.error_rate = min(1.0, abs(random.gauss(er_base + er_spike, er_base * 0.2)))

            # Derive status
            if node.cpu_usage > 90 or node.memory_usage > 95 or node.error_rate > 0.1:
                node.status = NodeStatus.CRITICAL
            elif node.cpu_usage > 75 or node.memory_usage > 85 or node.error_rate > 0.02:
                node.status = NodeStatus.DEGRADED
            else:
                node.status = NodeStatus.HEALTHY

            # Status override from fault injection
            if "status" in override:
                node.status = NodeStatus(override["status"])

    def get_snapshot(self) -> Dict:
        return {nid: n.to_dict() for nid, n in self.nodes.items()}

    def apply_fault(self, node_id: str, fault_params: Dict):
        """Allow fault injector to override metric generation parameters."""
        if node_id in self.nodes:
            self._fault_overrides[node_id] = fault_params

    def clear_fault(self, node_id: str):
        self._fault_overrides.pop(node_id, None)
        if node_id in self.nodes:
            self.nodes[node_id].status = NodeStatus.HEALTHY

    def bring_node_down(self, node_id: str):
        if node_id in self.nodes:
            self.nodes[node_id].status = NodeStatus.DOWN
            self._fault_overrides[node_id] = {"status": "down"}

    def bring_node_up(self, node_id: str):
        if node_id in self.nodes:
            self.nodes[node_id].status = NodeStatus.HEALTHY
            self.nodes[node_id].restart_count += 1
            self._fault_overrides.pop(node_id, None)

    def get_node(self, node_id: str) -> Optional[ServiceNode]:
        return self.nodes.get(node_id)

    def list_node_ids(self) -> List[str]:
        return list(self.nodes.keys())