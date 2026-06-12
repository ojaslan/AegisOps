"""Infrastructure overview page — node grid, service map, live metrics."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time


STATUS_COLORS = {
    "healthy":  "#22c55e",
    "degraded": "#f59e0b",
    "critical": "#ef4444",
    "down":     "#6b7280",
}

STATUS_ICONS = {
    "healthy":  "✅",
    "degraded": "⚠️",
    "critical": "🔴",
    "down":     "⛔",
}


def render(sys_obj):
    st.title("🏗 Infrastructure Overview")

    metrics    = sys_obj["metrics"]
    health_eng = sys_obj["health"]
    workload   = sys_obj["workload"]

    snapshot   = metrics.latest_snapshot()
    scores     = health_eng.update(snapshot)
    infra_h    = health_eng.infra_health()

    # ── Top KPIs ──────────────────────────────────────────────────────────────
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Infrastructure Health", f"{infra_h['score']:.0f}/100",
                  delta=infra_h["trend"])
    with col2:
        total   = len(snapshot)
        healthy = sum(1 for r in snapshot.values() if r["status"] == "healthy")
        st.metric("Nodes Healthy", f"{healthy}/{total}")
    with col3:
        down = sum(1 for r in snapshot.values() if r["status"] == "down")
        st.metric("Nodes Down", down, delta=f"-{down}" if down else None,
                  delta_color="inverse")
    with col4:
        rps = workload._current_rps
        st.metric("Total RPS", f"{rps:.0f}")
    with col5:
        avg_err = sum(r["error_rate"] for r in snapshot.values()) / max(len(snapshot),1)
        st.metric("Avg Error Rate", f"{avg_err:.2%}")

    st.divider()

    # ── Node grid ─────────────────────────────────────────────────────────────
    st.subheader("Node Status Grid")
    cols_per_row = 4
    node_ids = list(snapshot.keys())
    for i in range(0, len(node_ids), cols_per_row):
        cols = st.columns(cols_per_row)
        for j, nid in enumerate(node_ids[i: i + cols_per_row]):
            row   = snapshot[nid]
            score = scores.get(nid, {}).get("score", 0)
            with cols[j]:
                status = row["status"]
                icon   = STATUS_ICONS.get(status, "❓")
                color  = STATUS_COLORS.get(status, "#888")
                st.markdown(
                    f"""<div style="border:1px solid {color};border-radius:8px;
                    padding:10px;background:rgba(0,0,0,0.02)">
                    <b>{icon} {row['name']}</b><br>
                    <small>{nid} | {row['service_type']}</small><br>
                    <span style="color:{color};font-weight:bold">{status.upper()}</span><br>
                    Health: <b>{score:.0f}</b><br>
                    CPU: {row['cpu_usage']:.0f}% | MEM: {row['memory_usage']:.0f}%<br>
                    ERR: {row['error_rate']:.2%} | LAT: {row['latency_ms']:.0f}ms
                    </div>""",
                    unsafe_allow_html=True,
                )

    st.divider()

    # ── Metric heatmap ────────────────────────────────────────────────────────
    st.subheader("Metric Heatmap")
    heatmap_metric = st.selectbox(
        "Metric", ["cpu_usage","memory_usage","disk_usage","error_rate","latency_ms"]
    )
    hm_data = {
        "Node": [snapshot[n]["name"] for n in node_ids],
        "Value": [snapshot[n].get(heatmap_metric, 0) for n in node_ids],
        "Type":  [snapshot[n]["service_type"] for n in node_ids],
    }
    df = pd.DataFrame(hm_data).sort_values("Value", ascending=False)
    fig = px.bar(df, x="Node", y="Value", color="Type",
                 title=f"{heatmap_metric} across all nodes",
                 color_discrete_sequence=px.colors.qualitative.Set2)
    fig.update_layout(height=300, margin=dict(l=20,r=20,t=40,b=20))
    st.plotly_chart(fig, use_container_width=True)

    # ── Time-series for selected node ─────────────────────────────────────────
    st.subheader("Node Deep Dive")
    selected_node = st.selectbox("Select node", node_ids)
    hist = metrics.history_for_node(selected_node, window=60)
    if len(hist) >= 2:
        df_hist = pd.DataFrame(hist)
        df_hist["time"] = pd.to_datetime(df_hist["timestamp"], unit="s")
        fig2 = go.Figure()
        for col, color in [("cpu_usage","#3b82f6"),("memory_usage","#8b5cf6"),("disk_usage","#f59e0b")]:
            fig2.add_trace(go.Scatter(x=df_hist["time"], y=df_hist[col],
                                      name=col, line=dict(color=color)))
        fig2.update_layout(title=f"{selected_node} — Resource Usage",
                           height=280, margin=dict(l=10,r=10,t=40,b=10),
                           legend=dict(orientation="h"))
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Collecting history… check back in a few seconds.")