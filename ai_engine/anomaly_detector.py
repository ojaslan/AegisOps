"""
Anomaly Detector — uses Isolation Forest (unsupervised) and rolling Z-score
to flag anomalous metric windows. No labelled data required at startup;
model improves as it sees more history.
"""

import os
import time
import pickle
import numpy as np
import collections
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "anomaly_model.pkl")

FEATURE_COLS = [
    "cpu_usage", "memory_usage", "disk_usage",
    "network_in", "network_out",
    "request_rate", "error_rate", "latency_ms",
]

# ── Try importing sklearn; fall back to pure-numpy Z-score only ───────────────
try:
    from sklearn.ensemble import IsolationForest
    from sklearn.preprocessing import StandardScaler
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("[AnomalyDetector] sklearn not found — using Z-score fallback only")


@dataclass
class AnomalyRecord:
    node_id: str
    timestamp: float
    anomaly_score: float     # -1 (anomalous) to +1 (normal) for IF; Z-score otherwise
    method: str              # "isolation_forest" | "zscore"
    features: Dict[str, float]
    is_anomaly: bool
    severity: str            # "low" | "medium" | "high"

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "timestamp": self.timestamp,
            "anomaly_score": round(self.anomaly_score, 4),
            "method": self.method,
            "features": {k: round(v, 3) for k, v in self.features.items()},
            "is_anomaly": self.is_anomaly,
            "severity": self.severity,
        }


class AnomalyDetector:
    def __init__(
        self,
        contamination: float = 0.08,
        zscore_threshold: float = 3.0,
        min_history: int = 30,         # rows needed before IF triggers
        buffer_per_node: int = 200,
    ):
        self.contamination   = contamination
        self.zscore_threshold = zscore_threshold
        self.min_history     = min_history

        # Per-node rolling buffers of feature vectors
        self._buffers: Dict[str, collections.deque] = {}
        self._buf_size = buffer_per_node

        # Global IF model trained on all nodes combined
        self._model: Optional[object]  = None
        self._scaler: Optional[object] = None
        self._trained_at: Optional[float] = None
        self._retrain_interval = 120.0   # retrain every 2 min

        self._anomaly_log: collections.deque = collections.deque(maxlen=500)

        self._load_model()

    # ── Feature extraction ─────────────────────────────────────────────────────

    def _extract(self, row: Dict) -> np.ndarray:
        return np.array([float(row.get(c, 0.0)) for c in FEATURE_COLS])

    # ── Ingest new metrics ─────────────────────────────────────────────────────

    def ingest(self, metrics_rows: List[Dict]) -> List[AnomalyRecord]:
        """Feed a batch of metric rows; return anomaly records for flagged ones."""
        results = []

        # Group rows by node_id
        by_node: Dict[str, List[Dict]] = {}
        for row in metrics_rows:
            nid = row["node_id"]
            by_node.setdefault(nid, []).append(row)

        for nid, rows in by_node.items():
            if nid not in self._buffers:
                self._buffers[nid] = collections.deque(maxlen=self._buf_size)

            for row in rows:
                vec = self._extract(row)
                self._buffers[nid].append(vec)

                # Z-score (always available)
                zscore_result = self._zscore_check(nid, vec, row)
                if zscore_result:
                    results.append(zscore_result)
                    self._anomaly_log.append(zscore_result)

        # Maybe retrain IF
        self._maybe_retrain()

        # IF scoring over latest snapshot
        if self._model is not None:
            for nid, rows in by_node.items():
                for row in rows[-1:]:   # score most recent row per node
                    rec = self._if_check(nid, self._extract(row), row)
                    if rec and rec.is_anomaly:
                        results.append(rec)
                        self._anomaly_log.append(rec)

        return results

    # ── Z-score detector ───────────────────────────────────────────────────────

    def _zscore_check(
        self, node_id: str, vec: np.ndarray, row: Dict
    ) -> Optional[AnomalyRecord]:
        buf = list(self._buffers[node_id])
        if len(buf) < 10:
            return None

        arr = np.array(buf)
        means = arr.mean(axis=0)
        stds  = arr.std(axis=0) + 1e-9
        zscores = np.abs((vec - means) / stds)
        max_z   = float(zscores.max())
        max_feat= FEATURE_COLS[int(zscores.argmax())]

        is_anomaly = max_z > self.zscore_threshold
        if not is_anomaly:
            return None

        severity = "low"
        if max_z > 5:   severity = "high"
        elif max_z > 4: severity = "medium"

        return AnomalyRecord(
            node_id=node_id,
            timestamp=row.get("timestamp", time.time()),
            anomaly_score=max_z,
            method="zscore",
            features={k: float(v) for k, v in zip(FEATURE_COLS, vec)},
            is_anomaly=True,
            severity=severity,
        )

    # ── Isolation Forest detector ──────────────────────────────────────────────

    def _if_check(
        self, node_id: str, vec: np.ndarray, row: Dict
    ) -> Optional[AnomalyRecord]:
        if not SKLEARN_AVAILABLE or self._model is None or self._scaler is None:
            return None
        try:
            x = self._scaler.transform(vec.reshape(1, -1))
            score  = float(self._model.decision_function(x)[0])  # higher = more normal
            pred   = self._model.predict(x)[0]                    # -1 = anomaly
            is_anom = (pred == -1)
            severity = "low"
            if score < -0.1: severity = "medium"
            if score < -0.2: severity = "high"
            return AnomalyRecord(
                node_id=node_id,
                timestamp=row.get("timestamp", time.time()),
                anomaly_score=score,
                method="isolation_forest",
                features={k: float(v) for k, v in zip(FEATURE_COLS, vec)},
                is_anomaly=is_anom,
                severity=severity,
            )
        except Exception:
            return None

    # ── Model training ─────────────────────────────────────────────────────────

    def _maybe_retrain(self):
        if not SKLEARN_AVAILABLE:
            return
        now = time.time()
        if (self._trained_at and now - self._trained_at < self._retrain_interval):
            return

        all_vecs = []
        for buf in self._buffers.values():
            if len(buf) >= self.min_history:
                all_vecs.extend(list(buf))

        if len(all_vecs) < self.min_history * 2:
            return

        X = np.array(all_vecs)
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        model = IsolationForest(
            contamination=self.contamination,
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )
        model.fit(X_scaled)
        self._model  = model
        self._scaler = scaler
        self._trained_at = now
        self._save_model()

    def _save_model(self):
        try:
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            with open(MODEL_PATH, "wb") as f:
                pickle.dump({"model": self._model, "scaler": self._scaler,
                             "trained_at": self._trained_at}, f)
        except Exception as e:
            print(f"[AnomalyDetector] Save failed: {e}")

    def _load_model(self):
        if not SKLEARN_AVAILABLE or not os.path.exists(MODEL_PATH):
            return
        try:
            with open(MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            self._model      = data.get("model")
            self._scaler     = data.get("scaler")
            self._trained_at = data.get("trained_at")
            print(f"[AnomalyDetector] Loaded model from {MODEL_PATH}")
        except Exception as e:
            print(f"[AnomalyDetector] Load failed: {e}")

    # ── Query ──────────────────────────────────────────────────────────────────

    def recent_anomalies(self, limit: int = 50) -> List[Dict]:
        return [a.to_dict() for a in list(self._anomaly_log)[-limit:]]

    def anomalies_for_node(self, node_id: str, limit: int = 20) -> List[Dict]:
        return [
            a.to_dict() for a in self._anomaly_log
            if a.node_id == node_id
        ][-limit:]

    def anomaly_rate_by_node(self) -> Dict[str, float]:
        counts: Dict[str, Dict] = {}
        for a in self._anomaly_log:
            counts.setdefault(a.node_id, {"total": 0, "anomaly": 0})
            counts[a.node_id]["total"] += 1
            if a.is_anomaly:
                counts[a.node_id]["anomaly"] += 1
        return {
            nid: round(v["anomaly"] / max(v["total"], 1), 3)
            for nid, v in counts.items()
        }