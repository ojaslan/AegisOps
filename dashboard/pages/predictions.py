"""Predictions page — failure probability forecasts, risk heatmap, contributing features."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time


RISK_COLORS = {
    "critical": "#dc2626",
    "high":     "#ea580c",
    "medium":   "#d97706",
    "low":      "#16a34a",
}


def _gauge(value: float, title: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        title={"text": title, "font": {"size": 13}},
        number={"suffix": "%", "font": {"size": 20}},
        gauge={
            "axis": {"range": [0, 100]},
            "bar":  {"color": "#ef4444" if value > 0.7 else "#f59e0b" if value > 0.4 else "#22c55e"},
            "steps": [
                {"range": [0, 35],  "color": "#dcfce7"},
                {"range": [35, 60], "color": "#fef9c3"},
                {"range": [60, 80], "color": "#fed7aa"},
                {"range": [80, 100],"color": "#fee2e2"},
            ],
        },
    ))
    fig.update_layout(height=200, margin=dict(l=10, r=10, t=30, b=10))
    return fig


def render(sys_obj):
    st.title("🔮 Failure Predictions")

    metrics_col  = sys_obj["metrics"]
    predictor    = sys_obj["predictor"]
    health_eng   = sys_obj["health"]

    snapshot = metrics_col.latest_snapshot()
    recent_rows = metrics_col.all_recent(seconds=15)
    new_preds = predictor.ingest(recent_rows)

    all_preds  = predictor.recent_predictions(limit=200)
    high_risk  = predictor.high_risk_nodes(threshold=0.35)

    # ── KPIs ──────────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Predictions", len(all_preds))
    with c2:
        critical_count = sum(1 for p in high_risk if p["risk_level"] == "critical")
        st.metric("Critical Risk Nodes", critical_count)
    with c3:
        high_count = sum(1 for p in high_risk if p["risk_level"] == "high")
        st.metric("High Risk Nodes", high_count)
    with c4:
        model_type = all_preds[-1]["method"] if all_preds else "waiting"
        st.metric("Model", model_type)

    st.divider()

    # ── Risk gauges for top 4 worst nodes ─────────────────────────────────────
    st.subheader("Top Risk Nodes")
    worst = sorted(high_risk, key=lambda x: x["probability"], reverse=True)[:4]
    if worst:
        gcols = st.columns(len(worst))
        for i, pred in enumerate(worst):
            with gcols[i]:
                st.plotly_chart(_gauge(pred["probability"], pred["node_id"]),
                                use_container_width=True)
                risk = pred["risk_level"]
                color = RISK_COLORS.get(risk, "#888")
                st.markdown(
                    f"<div style='text-align:center;color:{color};font-weight:bold'>"
                    f"{risk.upper()} — {pred['predicted_failure_in_seconds']:.0f}s</div>",
                    unsafe_allow_html=True,
                )
    else:
        st.success("✅ No high-risk nodes currently detected")

    st.divider()

    # ── Risk heatmap ──────────────────────────────────────────────────────────
    st.subheader("Risk Probability Heatmap")
    # Get latest prediction per node
    node_risk: dict = {}
    for p in reversed(all_preds):
        nid = p["node_id"]
        if nid not in node_risk:
            node_risk[nid] = p["probability"]

    if node_risk:
        df_hm = pd.DataFrame([
            {"node": k, "probability": v, "risk": "critical" if v>0.8 else "high" if v>0.6 else "medium" if v>0.35 else "low"}
            for k, v in node_risk.items()
        ]).sort_values("probability", ascending=True)

        fig_hm = go.Figure(go.Bar(
            y=df_hm["node"],
            x=df_hm["probability"],
            orientation="h",
            marker_color=[RISK_COLORS.get(r, "#888") for r in df_hm["risk"]],
            text=[f"{v:.1%}" for v in df_hm["probability"]],
            textposition="outside",
        ))
        fig_hm.add_vline(x=0.35, line_dash="dot", line_color="#d97706", annotation_text="Medium threshold")
        fig_hm.add_vline(x=0.60, line_dash="dot", line_color="#ea580c", annotation_text="High threshold")
        fig_hm.update_layout(height=320, margin=dict(l=10, r=60, t=20, b=10),
                             xaxis_title="Failure Probability", xaxis_range=[0, 1.1])
        st.plotly_chart(fig_hm, use_container_width=True)

    st.divider()

    # ── Feature importance breakdown ──────────────────────────────────────────
    st.subheader("Contributing Factors")
    node_ids = list(snapshot.keys())
    sel = st.selectbox("Inspect node", node_ids)
    node_preds = [p for p in all_preds if p["node_id"] == sel]
    if node_preds:
        latest = node_preds[-1]
        feats  = latest.get("contributing_features", {})
        st.markdown(f"**Probability:** `{latest['probability']:.1%}` | "
                    f"**Risk:** `{latest['risk_level']}` | "
                    f"**ETA:** `{latest['predicted_failure_in_seconds']:.0f}s` | "
                    f"**Method:** `{latest['method']}`")
        if feats:
            df_f = pd.DataFrame([{"feature": k, "importance": v} for k, v in feats.items()])
            df_f = df_f.sort_values("importance", ascending=True)
            fig_f = px.bar(df_f, x="importance", y="feature", orientation="h",
                           title="Feature Importance / Current Values",
                           color="importance", color_continuous_scale="RdYlGn_r")
            fig_f.update_layout(height=260, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_f, use_container_width=True)
    else:
        st.info(f"No predictions yet for {sel}. Give it a few seconds…")

    st.divider()

    # ── Prediction history table ───────────────────────────────────────────────
    st.subheader("Prediction History")
    if all_preds:
        df_p = pd.DataFrame(all_preds[-60:])
        df_p["time"] = pd.to_datetime(df_p["timestamp"], unit="s").dt.strftime("%H:%M:%S")
        df_p["prob%"] = (df_p["probability"] * 100).round(1)
        st.dataframe(
            df_p[["time", "node_id", "prob%", "risk_level", "method"]].tail(30),
            use_container_width=True,
            hide_index=True,
        )