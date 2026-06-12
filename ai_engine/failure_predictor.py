"""
Failure Predictor — builds a rolling time-series feature window per node
and trains a GradientBoosting classifier to predict impending failures
(status→ critical/down) 5–30 minutes ahead.
"""

import os
import time
import pickle
import numpy as np
import collections
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "failure_model.pkl")

WINDOW = 12          # number of ticks (each 5s → 60s of history)
HORIZON = 6          # predict failure within next 6 ticks (~30s in sim, ~5min in prod)

FEATURE_COLS = [
    "cpu_usage", "memory_usage", "disk_usage",
    "error_rate", "latency_ms", "request_rate",
    "network_in", "network_out",
]

try:
    from sklearn.ensemble import GradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import classification_report
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    print("[FailurePredictor] sklearn not found — heuristic mode only")


@dataclass
class FailurePrediction:
    node_id: str
    timestamp: float
    probability: float       # 0.0 – 1.0
    risk_level: str          # "low" | "medium" | "high" | "critical"
    predicted_failure_in: float   # estimated seconds
    contributing_features: Dict[str, float]
    method: str

    def to_dict(self) -> Dict:
        return {
            "node_id": self.node_id,
            "timestamp": self.timestamp,
            "probability": round(self.probability, 3),
            "risk_level": self.risk_level,
            "predicted_failure_in_seconds": round(self.predicted_failure_in, 0),
            "contributing_features": {k: round(v, 3) for k, v in self.contributing_features.items()},
            "method": self.method,
        }


def _risk_level(prob: float) -> str:
    if prob >= 0.80: return "critical"
    if prob >= 0.60: return "high"
    if prob >= 0.35: return "medium"
    return "low"


class FailurePredictor:
    def __init__(
        self,
        retrain_interval: float = 180.0,
        min_samples: int = 100,
    ):
        self.retrain_interval = retrain_interval
        self.min_samples      = min_samples

        # Per-node ring buffers: (feature_vec, label)
        self._feature_buf: Dict[str, collections.deque] = {}
        self._label_buf:   Dict[str, collections.deque] = {}
        self._status_buf:  Dict[str, collections.deque] = {}  # raw status history

        self._model:  Optional[object] = None
        self._scaler: Optional[object] = None
        self._trained_at: Optional[float] = None

        self._predictions: collections.deque = collections.deque(maxlen=300)

        self._load_model()

    # ── Ingest ─────────────────────────────────────────────────────────────────

    def ingest(self, metrics_rows: List[Dict]) -> List[FailurePrediction]:
        by_node: Dict[str, List[Dict]] = {}
        for row in metrics_rows:
            by_node.setdefault(row["node_id"], []).append(row)

        for nid, rows in by_node.items():
            for row in rows:
                vec = self._extract(row)
                status = row.get("status", "healthy")
                self._feature_buf.setdefault(nid, collections.deque(maxlen=500)).append(vec)
                self._status_buf.setdefault(nid, collections.deque(maxlen=500)).append(status)

        self._build_labels()
        self._maybe_retrain()

        results = []
        for nid in by_node:
            pred = self.predict_node(nid)
            if pred and pred.risk_level != "low":
                results.append(pred)
                self._predictions.append(pred)

        return results

    def _extract(self, row: Dict) -> np.ndarray:
        return np.array([float(row.get(c, 0.0)) for c in FEATURE_COLS])

    def _build_labels(self):
        """Label: 1 if any of the next HORIZON ticks are critical/down."""
        for nid in self._status_buf:
            statuses = list(self._status_buf[nid])
            if nid not in self._label_buf:
                self._label_buf[nid] = collections.deque(maxlen=500)
            labels = []
            for i in range(len(statuses)):
                future = statuses[i: i + HORIZON]
                label  = 1 if any(s in ("critical", "down") for s in future) else 0
                labels.append(label)
            self._label_buf[nid] = collections.deque(labels, maxlen=500)

    # ── Prediction ─────────────────────────────────────────────────────────────

    def predict_node(self, node_id: str) -> Optional[FailurePrediction]:
        buf = list(self._feature_buf.get(node_id, []))
        if len(buf) < WINDOW:
            return self._heuristic_predict(node_id, buf)

        window = np.array(buf[-WINDOW:])   # (WINDOW, n_features)
        features_flat = window.flatten()

        # Statistical trend features
        trend   = window[-1] - window[0]
        mean_v  = window.mean(axis=0)
        std_v   = window.std(axis=0)
        features_flat = np.concatenate([features_flat, trend, mean_v, std_v])

        if SKLEARN_AVAILABLE and self._model and self._scaler:
            return self._ml_predict(node_id, features_flat, window[-1])
        return self._heuristic_predict(node_id, buf)

    def _ml_predict(
        self, node_id: str, features: np.ndarray, latest: np.ndarray
    ) -> Optional[FailurePrediction]:
        try:
            X = self._scaler.transform(features.reshape(1, -1))
            prob = float(self._model.predict_proba(X)[0][1])
            risk = _risk_level(prob)

            # Feature importance as contributing factors
            importance = self._model.feature_importances_
            flat_len   = WINDOW * len(FEATURE_COLS)
            base_imp   = importance[:flat_len].reshape(WINDOW, len(FEATURE_COLS)).mean(axis=0)
            contrib    = {FEATURE_COLS[i]: float(base_imp[i]) for i in range(len(FEATURE_COLS))}

            eta = max(5.0, (1.0 - prob) * 300)   # rough ETA in seconds
            return FailurePrediction(
                node_id=node_id,
                timestamp=time.time(),
                probability=prob,
                risk_level=risk,
                predicted_failure_in=eta,
                contributing_features=contrib,
                method="gradient_boosting",
            )
        except Exception:
            return None

    def _heuristic_predict(
        self, node_id: str, buf: List[np.ndarray]
    ) -> Optional[FailurePrediction]:
        """Rule-based fallback when model isn't trained yet."""
        if not buf:
            return None
        latest = np.array(buf[-1])
        # Simple weighted score
        weights = [0.25, 0.20, 0.10, 0.25, 0.10, 0.05, 0.025, 0.025]
        thresholds = [85, 90, 85, 0.1, 500, 1000, 5, 8]
        score = 0.0
        for i, (val, thresh, w) in enumerate(zip(latest, thresholds, weights)):
            score += w * min(1.0, val / thresh)

        prob  = min(1.0, score)
        risk  = _risk_level(prob)
        contrib = {FEATURE_COLS[i]: float(latest[i]) for i in range(len(FEATURE_COLS))}
        return FailurePrediction(
            node_id=node_id,
            timestamp=time.time(),
            probability=prob,
            risk_level=risk,
            predicted_failure_in=max(10.0, (1 - prob) * 200),
            contributing_features=contrib,
            method="heuristic",
        )

    # ── Training ───────────────────────────────────────────────────────────────

    def _maybe_retrain(self):
        if not SKLEARN_AVAILABLE:
            return
        now = time.time()
        if self._trained_at and now - self._trained_at < self.retrain_interval:
            return

        X_all, y_all = [], []
        for nid in self._feature_buf:
            feats   = list(self._feature_buf[nid])
            labels  = list(self._label_buf.get(nid, []))
            min_len = min(len(feats), len(labels))
            feats   = feats[:min_len]
            labels  = labels[:min_len]

            for i in range(WINDOW, len(feats)):
                window = np.array(feats[i - WINDOW: i])
                trend  = window[-1] - window[0]
                mean_v = window.mean(axis=0)
                std_v  = window.std(axis=0)
                row    = np.concatenate([window.flatten(), trend, mean_v, std_v])
                X_all.append(row)
                y_all.append(labels[i])

        if len(X_all) < self.min_samples:
            return

        X = np.array(X_all)
        y = np.array(y_all)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = GradientBoostingClassifier(
            n_estimators=80,
            max_depth=4,
            learning_rate=0.1,
            subsample=0.8,
            random_state=42,
        )
        model.fit(X_scaled, y)
        self._model      = model
        self._scaler     = scaler
        self._trained_at = now
        self._save_model()

    def _save_model(self):
        try:
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            with open(MODEL_PATH, "wb") as f:
                pickle.dump({"model": self._model, "scaler": self._scaler,
                             "trained_at": self._trained_at}, f)
        except Exception as e:
            print(f"[FailurePredictor] Save failed: {e}")

    def _load_model(self):
        if not SKLEARN_AVAILABLE or not os.path.exists(MODEL_PATH):
            return
        try:
            with open(MODEL_PATH, "rb") as f:
                data = pickle.load(f)
            self._model      = data.get("model")
            self._scaler     = data.get("scaler")
            self._trained_at = data.get("trained_at")
        except Exception as e:
            print(f"[FailurePredictor] Load failed: {e}")

    # ── Query ──────────────────────────────────────────────────────────────────

    def recent_predictions(self, limit: int = 50) -> List[Dict]:
        return [p.to_dict() for p in list(self._predictions)[-limit:]]

    def high_risk_nodes(self, threshold: float = 0.5) -> List[Dict]:
        seen: Dict[str, Dict] = {}
        for p in reversed(list(self._predictions)):
            if p.node_id not in seen and p.probability >= threshold:
                seen[p.node_id] = p.to_dict()
        return list(seen.values())