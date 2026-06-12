# 🛡 AegisOps — Autonomous Infrastructure Guardian

An AIOps platform that **predicts failures before they happen** and **automatically takes corrective actions** — without human intervention.

---

## What makes this different

| Typical intern project | AegisOps |
|---|---|
| Monitoring dashboard | ✅ Monitoring dashboard |
| Log viewer | ✅ Structured log collection |
| — | ✅ **Unsupervised anomaly detection** (Isolation Forest + Z-score) |
| — | ✅ **ML failure prediction** (Gradient Boosting, trained in-sim) |
| — | ✅ **Root cause analysis** with dependency graph traversal |
| — | ✅ **Autonomous self-healing** (restart, disk cleanup, traffic rerouting) |
| — | ✅ **Postmortem generation** |

---

## Architecture

```
simulator/
  infrastructure.py      12-node microservices topology with realistic metrics
  fault_injector.py      11 fault types + 5 pre-built failure scenarios
  workload_generator.py  Diurnal/spike/ramp/flash-crowd traffic patterns

collectors/
  metrics_collector.py   Polls infra every 5s → ring buffer + CSV
  log_collector.py       Generates structured logs per service type
  event_collector.py     Watches for threshold crossings & state transitions

ai_engine/
  anomaly_detector.py    Z-score (always-on) + Isolation Forest (trains in-sim)
  failure_predictor.py   Gradient Boosting on rolling 12-tick feature windows
  root_cause_analyzer.py BFS dependency traversal + causal pattern matching
  health_score.py        Weighted composite health score (0–100) per node
  recommendation_engine.py Priority-ranked actionable recommendations

self_healing/
  auto_remediation.py    Executes restart/cleanup/throttle/failover autonomously
  traffic_router.py      Weighted routing with automatic failover
  recovery_validator.py  Post-action health check to confirm recovery

dashboard/
  app.py                 Streamlit multi-page app with live refresh
  pages/infrastructure.py  Node grid, metric heatmap, deep-dive time series
  pages/anomalies.py       Live anomaly feed, Z-score charts, error logs
  pages/predictions.py     Risk gauges, heatmap, feature importance
  pages/incidents.py       Event timeline, RCA, postmortem generator
  pages/self_healing.py    Recommendation queue, manual actions, routing table
```

---

## Quick start

```bash
# Install dependencies
pip install -r requirements.txt

# Launch dashboard
python run.py

# Or run headless simulation (prints metrics to terminal)
python run.py --headless

# With chaos mode (random faults every 60s)
python run.py --headless --inject chaos

# Run tests
python run.py --test
# or
pytest tests/ -v
```

Open **http://localhost:8501** in your browser.

---

## Docker

```bash
cd docker
docker-compose up --build
```

---

## Fault injection

From the dashboard sidebar, inject pre-built scenarios:

| Scenario | What it simulates |
|---|---|
| `db_cascade` | Slow DB query → API latency → web errors |
| `memory_oom` | Memory leak escalating to near-OOM crash |
| `traffic_surge` | Flash crowd → CPU spike → elevated errors |
| `disk_pressure` | Disk filling up on primary DB |
| `cache_miss` | Cache crash → all requests hit DB |

Or inject individual fault types (CPU spike, memory leak, network latency, high error rate, service crash, etc.) on any node.

---

## AI/ML components

| Component | Algorithm | Training |
|---|---|---|
| Anomaly detection | Z-score (rolling baseline) | Always on |
| Anomaly detection | Isolation Forest | Trains in-sim, retrains every 2 min |
| Failure prediction | Gradient Boosting Classifier | Trains in-sim, retrains every 3 min |
| Root cause analysis | Rule-based + dependency BFS | No training needed |
| Health score | Weighted composite formula | No training needed |

Models are persisted to `models/` and reloaded on restart.

---

## Running tests

```bash
pytest tests/ -v
```

- `test_anomaly.py` — 7 tests covering Z-score detection, false positive rate, severity levels
- `test_prediction.py` — 8 tests covering heuristic/ML prediction, risk level mapping, node isolation
- `test_remediation.py` — 10 tests covering cooldowns, action dispatch, recovery validation

---

## Project structure

```
AegisOps/
├── simulator/          Infrastructure + fault + workload simulation
├── collectors/         Metrics, logs, events collection
├── ai_engine/          Anomaly detection, prediction, RCA, health, recommendations
├── self_healing/       Auto-remediation, traffic routing, recovery validation
├── dashboard/          Streamlit multi-page UI
├── models/             Persisted ML models (auto-generated)
├── data/               metrics.csv, logs.csv, incidents.csv (auto-generated)
├── reports/            Postmortems and health reports (auto-generated)
├── tests/              Unit tests
├── docker/             Dockerfile + docker-compose
├── .github/workflows/  CI pipeline
├── requirements.txt
└── run.py              Unified entrypoint
```