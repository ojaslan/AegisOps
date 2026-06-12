"""Anomalies page — live anomaly feed, Z-score & Isolation Forest results."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time


def render(sys_obj):
    st.title("🔍 Anomaly Detection")

    metrics_col  = sys_obj["metrics"]
    anomaly_det  = sys_obj["anomalies"]
    logs_col     = sys_obj["logs"]

    snapshot = metrics_col.latest_snapshot()

    # Feed latest rows to detector
    recent_rows = metrics_col.all_recent(seconds=15)
    new_anomalies = anomaly_det.ingest(recent_rows)

    # ── KPIs ──────────────────────────────────────────────────────────────────
    all_anomalies = anomaly_det.recent_anomalies(limit=200)
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.metric("Total Anomalies Detected", len(all_anomalies))
    with c2:
        high = sum(1 for a in all_anomalies if a["severity"] in ("high","critical"))
        st.metric("High/Critical", high)
    with c3:
        st.metric("New This Tick", len(new_anomalies))
    with c4:
        rates = anomaly_det.anomaly_rate_by_node()
        worst = max(rates, key=rates.get) if rates else "—"
        st.metric("Most Anomalous Node", worst)

    st.divider()

    # ── Anomaly rate per node bar chart ───────────────────────────────────────
    st.subheader("Anomaly Rate by Node")
    rates = anomaly_det.anomaly_rate_by_node()
    if rates:
        df_r = pd.DataFrame(
            [{"node": k, "anomaly_rate": v} for k, v in rates.items()]
        ).sort_values("anomaly_rate", ascending=False)
        colors = ["#ef4444" if v > 0.3 else "#f59e0b" if v > 0.1 else "#22c55e"
                  for v in df_r["anomaly_rate"]]
        fig = go.Figure(go.Bar(
            x=df_r["node"], y=df_r["anomaly_rate"],
            marker_color=colors,
            text=[f"{v:.1%}" for v in df_r["anomaly_rate"]],
            textposition="outside",
        ))
        fig.update_layout(height=280, margin=dict(l=10,r=10,t=30,b=10),
                          yaxis_title="Anomaly Rate", xaxis_title="Node")
        st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # ── Live anomaly table ────────────────────────────────────────────────────
    st.subheader("Recent Anomaly Events")
    sev_filter = st.multiselect(
        "Severity filter",
        ["low","medium","high"],
        default=["medium","high"],
    )

    df_a = pd.DataFrame(all_anomalies[-100:])
    if not df_a.empty:
        if sev_filter:
            df_a = df_a[df_a["severity"].isin(sev_filter)]
        df_a["time"] = pd.to_datetime(df_a["timestamp"], unit="s").dt.strftime("%H:%M:%S")
        df_a["score_fmt"] = df_a["anomaly_score"].apply(lambda x: f"{x:.3f}")
        show_cols = ["time","node_id","method","severity","score_fmt"]
        st.dataframe(
            df_a[show_cols].rename(columns={"score_fmt":"score"}).tail(50),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No anomalies matching filter yet.")

    st.divider()

    # ── Feature breakdown for selected node ───────────────────────────────────
    st.subheader("Feature Breakdown")
    node_ids = list(snapshot.keys())
    sel = st.selectbox("Node", node_ids)
    node_anomalies = anomaly_det.anomalies_for_node(sel, limit=5)
    if node_anomalies:
        latest = node_anomalies[-1]
        feats = latest.get("features", {})
        if feats:
            df_f = pd.DataFrame([{"feature": k, "value": v} for k, v in feats.items()])
            fig2 = px.bar(df_f, x="feature", y="value",
                          title=f"Latest anomaly features — {sel}",
                          color="value", color_continuous_scale="RdYlGn_r")
            fig2.update_layout(height=260, margin=dict(l=10,r=10,t=40,b=10))
            st.plotly_chart(fig2, use_container_width=True)
        st.caption(f"Method: {latest['method']} | Score: {latest['anomaly_score']:.4f} | Severity: {latest['severity']}")
    else:
        st.info(f"No anomalies recorded for {sel} yet.")

    # ── Error log tail ────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Recent Error Logs")
    errors = logs_col.errors(limit=30)
    if errors:
        df_e = pd.DataFrame(errors)
        df_e["time"] = pd.to_datetime(df_e["timestamp"], unit="s").dt.strftime("%H:%M:%S")
        st.dataframe(
            df_e[["time","node_id","level","message"]].tail(20),
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No error logs yet.")