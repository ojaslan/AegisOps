import sys, os, time, traceback, importlib.util

# Absolute path to project root
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAGES_DIR = os.path.join(ROOT, "dashboard", "pages")

def _imp(rel_path, name):
    """Import any project file by its path relative to ROOT."""
    path = os.path.join(ROOT, rel_path)
    spec = importlib.util.spec_from_file_location(name, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod

import streamlit as st
st.set_page_config(page_title="AegisOps", page_icon="🛡", layout="wide")

@st.cache_resource
def init_system():
    IS  = _imp("simulator/infrastructure.py",        "infrastructure_sim")
    FI  = _imp("simulator/fault_injector.py",         "fault_injector")
    WG  = _imp("simulator/workload_generator.py",     "workload_gen")
    MC  = _imp("collectors/metrics_collector.py",     "metrics_col")
    LC  = _imp("collectors/log_collector.py",         "log_col")
    EC  = _imp("collectors/event_collector.py",       "event_col")
    AD  = _imp("ai_engine/anomaly_detector.py",       "anomaly_det")
    FP  = _imp("ai_engine/failure_predictor.py",      "fail_pred")
    RCA = _imp("ai_engine/root_cause_analyzer.py",    "rca_mod")
    HS  = _imp("ai_engine/health_score.py",           "health_mod")
    RE  = _imp("ai_engine/recommendation_engine.py",  "rec_eng")
    AR  = _imp("self_healing/auto_remediation.py",    "auto_rem")
    TR  = _imp("self_healing/traffic_router.py",      "traffic_r")
    RV  = _imp("self_healing/recovery_validator.py",  "rec_val")

    infra       = IS.InfrastructureSimulator()
    faults      = FI.FaultInjector(infra)
    cfg         = WG.WorkloadConfig(pattern=WG.WorkloadPattern.DIURNAL)
    workload    = WG.WorkloadGenerator(infra, cfg)
    metrics     = MC.MetricsCollector(infra, poll_interval=5.0)
    logs        = LC.LogCollector(infra, poll_interval=3.0)
    events      = EC.EventCollector(infra, metrics, poll_interval=5.0)
    anomalies   = AD.AnomalyDetector()
    predictor   = FP.FailurePredictor()
    rca         = RCA.RootCauseAnalyzer(metrics, events)
    health      = HS.HealthScoreEngine()
    remediation = AR.AutoRemediation(infra, events)
    recommender = RE.RecommendationEngine(remediation)
    router      = TR.TrafficRouter(infra)
    validator   = RV.RecoveryValidator(infra, metrics)

    events.register_callback(
        lambda ev: rca.analyze(ev["node_id"]) if ev.get("severity") in ("high","critical") else None
    )
    workload.start(tick_interval=5.0)
    metrics.start(); logs.start(); events.start()

    return dict(infra=infra, faults=faults, workload=workload,
                metrics=metrics, logs=logs, events=events,
                anomalies=anomalies, predictor=predictor, rca=rca,
                health=health, remediation=remediation,
                recommender=recommender, router=router, validator=validator)

try:
    sys_obj = init_system()
except Exception:
    st.error("Boot failed"); st.code(traceback.format_exc()); st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────────
st.sidebar.title("🛡 AegisOps")
st.sidebar.caption("Autonomous Infrastructure Guardian")
st.sidebar.markdown("---")

PAGES = [("🏗 Infrastructure","infrastructure"),("🔍 Anomalies","anomalies"),
         ("🔮 Predictions","predictions"),("🚨 Incidents","incidents"),("🔧 Self-Healing","self_healing")]
labels, keys = [p[0] for p in PAGES], [p[1] for p in PAGES]
choice   = st.sidebar.radio("", labels, label_visibility="collapsed")
page_key = keys[labels.index(choice)]

st.sidebar.markdown("---")
st.sidebar.subheader("⚡ Fault Injection")
scenario = st.sidebar.selectbox("Scenario", ["db_cascade","memory_oom","traffic_surge","disk_pressure","cache_miss"])
if st.sidebar.button("🔥 Inject Scenario"):
    st.sidebar.success(f"Injected {len(sys_obj['faults'].inject_scenario(scenario))} fault(s)")

fault_node = st.sidebar.selectbox("Target Node", sys_obj["infra"].list_node_ids())
if st.sidebar.button("💥 Random Fault"):
    st.sidebar.info(f"ID: {sys_obj['faults'].inject_random(fault_node)}")

active = sys_obj["faults"].active_faults()
if active:
    st.sidebar.warning(f"🔴 {len(active)} active fault(s)")
    for f in active[:3]: st.sidebar.caption(f"• {f['target_node']}: {f['fault_type']}")

st.sidebar.markdown("---")
st.sidebar.caption(f"Tick {sys_obj['workload']._tick} | {sys_obj['workload']._current_rps:.0f} RPS")

# ── Load page via absolute file path ──────────────────────────────────────────
if "pg_mods" not in st.session_state:
    st.session_state["pg_mods"] = {}

if page_key not in st.session_state["pg_mods"]:
    path = os.path.join(PAGES_DIR, f"{page_key}.py")
    spec = importlib.util.spec_from_file_location(f"pg_{page_key}", path)
    mod  = importlib.util.module_from_spec(spec)
    # Give the page module access to project modules already loaded
    mod.__dict__.update({k: sys.modules[k] for k in sys.modules if k.startswith(
        ("infrastructure_sim","fault_injector","workload_gen","metrics_col","log_col",
         "event_col","anomaly_det","fail_pred","rca_mod","health_mod","rec_eng",
         "auto_rem","traffic_r","rec_val"))})
    try:
        spec.loader.exec_module(mod)
        st.session_state["pg_mods"][page_key] = mod
    except Exception:
        st.error(f"Failed to load page {page_key}"); st.code(traceback.format_exc()); st.stop()

try:
    st.session_state["pg_mods"][page_key].render(sys_obj)
except Exception:
    st.error(f"Error on {page_key}"); st.code(traceback.format_exc())

if st.sidebar.checkbox("▶ Live Refresh", value=True):
    time.sleep(5); st.rerun()