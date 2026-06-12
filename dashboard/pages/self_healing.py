"""Self-Healing page — remediation actions, recommendations, traffic routing, recovery validation."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time


def render(sys_obj):
    st.title("🔧 Self-Healing & Autonomous Remediation")

    metrics_col  = sys_obj["metrics"]
    remediation  = sys_obj["remediation"]
    recommender  = sys_obj["recommender"]
    router       = sys_obj["router"]
    validator    = sys_obj["validator"]
    predictor    = sys_obj["predictor"]
    anomaly_det  = sys_obj["anomalies"]
    rca_engine   = sys_obj["rca"]

    snapshot = metrics_col.latest_snapshot()

    # ── Generate fresh recommendations ────────────────────────────────────────
    preds    = predictor.recent_predictions(limit=20)
    rca_list = rca_engine.recent_reports(limit=5)
    new_recs = recommender.generate(
        snapshot,
        anomalies  = anomaly_det.recent_anomalies(limit=20),
        predictions= preds,
        rca_reports= [r for r in rca_list],
    )

    # ── KPIs ──────────────────────────────────────────────────────────────────
    stats  = remediation.stats()
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Total Actions Taken", stats["total_actions"])
    with c2:
        st.metric("Success Rate", f"{stats['success_rate']:.0%}")
    with c3:
        st.metric("In Progress", stats["in_progress"])
    with c4:
        pending = recommender.pending(priority_max=2)
        st.metric("Pending (P1/P2)", len(pending))
    with c5:
        st.metric("Auto-Executed", recommender.automated_count())

    st.divider()

    # ── Pending Recommendations ────────────────────────────────────────────────
    st.subheader("📋 Pending Recommendations")
    all_pending = recommender.recent_all(limit=40)
    if all_pending:
        df_rec = pd.DataFrame(all_pending)
        df_rec["time"] = pd.to_datetime(df_rec["created_at"], unit="s").dt.strftime("%H:%M:%S")
        df_rec["auto_icon"] = df_rec["automated"].map({True: "🤖", False: "👤"})

        PRIORITY_COLOR = {"P1-Critical":"#dc2626","P2-High":"#ea580c",
                          "P3-Medium":"#d97706","P4-Low":"#16a34a"}

        for _, row in df_rec.iterrows():
            pcolor = PRIORITY_COLOR.get(row.get("priority","P4-Low"), "#888")
            exec_label = "✅ Executed" if row["executed"] else "⏳ Pending"
            with st.expander(f"{row['auto_icon']} [{row.get('priority','?')}] {row['title']} — {exec_label}"):
                st.write(row["description"])
                st.caption(f"Node: `{row['node_id']}` | Type: `{row['rec_type']}` | "
                           f"Confidence: {row['confidence']:.0%} | Created: {row['time']}")
                if not row["executed"] and not row["automated"]:
                    if st.button(f"▶ Execute Manually", key=f"exec_{row['rec_id']}"):
                        action = remediation.manual_action(row["node_id"], row["rec_type"].replace("_service","").replace("_",""))
                        if action:
                            st.success(f"Action started: {action.action_id}")
                        else:
                            st.warning("Node on cooldown or action type not mapped")
    else:
        st.info("No recommendations generated yet.")

    st.divider()

    # ── Manual Remediation Panel ───────────────────────────────────────────────
    st.subheader("🎮 Manual Remediation")
    mcol1, mcol2, mcol3 = st.columns(3)
    node_ids = list(snapshot.keys())

    with mcol1:
        m_node = st.selectbox("Target Node", node_ids, key="manual_node")
    with mcol2:
        m_action = st.selectbox("Action", [
            "restart", "disk", "logs", "cache", "failover", "throttle"
        ], key="manual_action")
    with mcol3:
        st.write("")
        st.write("")
        if st.button("⚡ Execute Action"):
            action = remediation.manual_action(m_node, m_action)
            if action:
                st.success(f"Action `{action.action_id}` started on `{m_node}`")
                st.session_state["pending_validation"] = (m_node, m_action)
            else:
                st.warning(f"{m_node} is on cooldown — wait 45 seconds between actions")

    # ── Recovery validation ───────────────────────────────────────────────────
    if "pending_validation" in st.session_state:
        v_node, v_action = st.session_state["pending_validation"]
        with st.spinner(f"Validating recovery for {v_node}…"):
            result = validator.validate(v_node, v_action, wait_seconds=3.0)
        if result["recovered"]:
            st.success(f"✅ {v_node} recovered: {result['reason']}")
        else:
            st.error(f"❌ {v_node} not fully recovered: {result['reason']}")
            if result.get("violations"):
                for metric, info in result["violations"].items():
                    st.caption(f"  • {metric}: {info['value']} (threshold {info['threshold']})")
        del st.session_state["pending_validation"]

    st.divider()

    # ── Action History ─────────────────────────────────────────────────────────
    st.subheader("📜 Remediation Action Log")
    recent_actions = remediation.recent_actions(limit=50)
    if recent_actions:
        df_act = pd.DataFrame(recent_actions)
        df_act["time"]   = pd.to_datetime(df_act["started_at"], unit="s").dt.strftime("%H:%M:%S")
        df_act["status"] = df_act["success"].map({True: "✅ Success", False: "❌ Failed"})
        df_act["dur"]    = df_act["duration_ms"].apply(lambda x: f"{x:.0f}ms" if x else "…")
        st.dataframe(
            df_act[["time","node_id","action_type","triggered_by","status","dur","output"]].tail(20),
            use_container_width=True,
            hide_index=True,
        )

        # Action type distribution
        type_dist = df_act["action_type"].value_counts().reset_index()
        type_dist.columns = ["action_type", "count"]
        fig = px.bar(type_dist, x="action_type", y="count",
                     title="Actions by Type", color="action_type",
                     color_discrete_sequence=px.colors.qualitative.Pastel)
        fig.update_layout(height=240, margin=dict(l=10,r=10,t=40,b=10), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No remediation actions yet. Trigger a fault or use manual remediation above.")

    st.divider()

    # ── Traffic Routing ────────────────────────────────────────────────────────
    st.subheader("🌐 Traffic Routing Table")
    rcol1, rcol2 = st.columns([3,1])
    with rcol2:
        if st.button("♻ Rebalance Routes"):
            changes = router.rebalance()
            if changes:
                for tier, ch in changes.items():
                    st.success(f"Rebalanced {tier}: {ch['new']}")
            else:
                st.info("Routes already optimal")

    routes = router.get_routes()
    for tier, weights in routes.items():
        with rcol1:
            st.markdown(f"**{tier.upper()} Tier**")
            df_w = pd.DataFrame([
                {"Node": nid, "Weight": f"{w:.1%}",
                 "Status": snapshot.get(nid, {}).get("status", "unknown")}
                for nid, w in weights.items()
            ])
            st.dataframe(df_w, use_container_width=True, hide_index=True)

    # Route events log
    rev_log = router.event_log(limit=10)
    if rev_log:
        st.caption("Recent routing events:")
        for ev in reversed(rev_log[-5:]):
            ts = time.strftime("%H:%M:%S", time.localtime(ev["time"]))
            st.caption(f"  [{ts}] {ev['tier']} — {ev['action']}")