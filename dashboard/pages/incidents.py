"""Incidents page — event feed, root cause analysis, acknowledgement, postmortems."""

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import time
import json
import os


SEVERITY_COLORS = {
    "critical": "#dc2626",
    "high":     "#ea580c",
    "medium":   "#d97706",
    "low":      "#16a34a",
}

SEVERITY_ICONS = {
    "critical": "🔴",
    "high":     "🟠",
    "medium":   "🟡",
    "low":      "🟢",
}


def render(sys_obj):
    st.title("🚨 Incidents & Root Cause Analysis")

    events_col  = sys_obj["events"]
    rca_engine  = sys_obj["rca"]
    metrics_col = sys_obj["metrics"]

    all_events  = events_col.recent(limit=200)
    unack       = events_col.unacknowledged()
    open_counts = events_col.open_incident_count()

    # ── KPIs ──────────────────────────────────────────────────────────────────
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        st.metric("Open Incidents", len(unack))
    with c2:
        st.metric("Critical", open_counts.get("critical", 0))
    with c3:
        st.metric("High", open_counts.get("high", 0))
    with c4:
        st.metric("Medium", open_counts.get("medium", 0))
    with c5:
        st.metric("Total Events (session)", len(all_events))

    st.divider()

    # ── Acknowledge controls ───────────────────────────────────────────────────
    acol1, acol2 = st.columns([1, 4])
    with acol1:
        if st.button("✅ Acknowledge All"):
            events_col.acknowledge_all()
            st.success("All incidents acknowledged")

    st.divider()

    # ── Event timeline ────────────────────────────────────────────────────────
    st.subheader("Incident Timeline")
    sev_filter = st.multiselect(
        "Filter by severity",
        ["critical", "high", "medium", "low"],
        default=["critical", "high", "medium"],
    )

    df_ev = pd.DataFrame(all_events) if all_events else pd.DataFrame()
    if not df_ev.empty:
        if sev_filter:
            df_ev = df_ev[df_ev["severity"].isin(sev_filter)]
        df_ev["time"] = pd.to_datetime(df_ev["timestamp"], unit="s").dt.strftime("%H:%M:%S")
        df_ev["icon"] = df_ev["severity"].map(SEVERITY_ICONS)
        df_ev["ack"]  = df_ev["acknowledged"].map({True: "✓", False: "●"})

        # Color rows by severity
        def row_style(row):
            color = SEVERITY_COLORS.get(row["severity"], "#888")
            return [f"color: {color}" if col == "severity" else "" for col in row.index]

        display_cols = ["icon", "time", "node_id", "event_type", "severity", "description", "ack"]
        existing = [c for c in display_cols if c in df_ev.columns]
        st.dataframe(
            df_ev[existing].tail(50),
            use_container_width=True,
            hide_index=True,
        )

        # Event counts by type chart
        if not df_ev.empty:
            type_counts = df_ev["event_type"].value_counts().reset_index()
            type_counts.columns = ["event_type", "count"]
            fig = px.pie(type_counts, names="event_type", values="count",
                         title="Events by Type", hole=0.4,
                         color_discrete_sequence=px.colors.qualitative.Set3)
            fig.update_layout(height=280, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("No incidents yet. Inject a fault from the sidebar to generate events.")

    st.divider()

    # ── Root Cause Analysis ───────────────────────────────────────────────────
    st.subheader("🔬 Root Cause Analysis")

    rcol1, rcol2 = st.columns([2, 1])
    with rcol2:
        node_ids = list(metrics_col.latest_snapshot().keys())
        rca_node = st.selectbox("Analyse node", node_ids)
        if st.button("🔍 Run RCA"):
            with st.spinner(f"Analysing {rca_node}…"):
                report = rca_engine.analyze(rca_node)
                if report:
                    st.session_state["rca_report"] = report.to_dict()

    with rcol1:
        report_dict = st.session_state.get("rca_report")
        if report_dict:
            conf  = report_dict["confidence"]
            color = "#dc2626" if conf > 0.7 else "#d97706" if conf > 0.4 else "#16a34a"
            st.markdown(
                f"""### RCA Report — `{report_dict['affected_node']}`
**Root Cause:** `{report_dict['primary_cause_node']}` → **{report_dict['primary_cause_metric']}**

**Confidence:** <span style='color:{color};font-weight:bold'>{conf:.0%}</span>
""",
                unsafe_allow_html=True,
            )
            st.markdown("**Evidence:**")
            for e in report_dict["evidence"]:
                st.markdown(f"- {e}")

            st.markdown(f"**Dependency chain:** `{' → '.join(report_dict['dependency_chain']) or 'none'}`")
            st.markdown(f"**Recommended action:** {report_dict['recommended_action']}")

            if report_dict["secondary_causes"]:
                st.markdown("**Secondary causes:**")
                for sc in report_dict["secondary_causes"]:
                    st.markdown(f"- `{sc['node']}` / {sc['metric']} ({sc['confidence']:.0%} confidence): {sc['explanation']}")
        else:
            st.info("Select a node and click 'Run RCA' to analyse the root cause of current issues.")

    st.divider()

    # ── Recent RCA reports ────────────────────────────────────────────────────
    st.subheader("RCA History")
    rca_reports = rca_engine.recent_reports(limit=10)
    if rca_reports:
        df_rca = pd.DataFrame([
            {
                "time":        time.strftime("%H:%M:%S", time.localtime(r["timestamp"])),
                "affected":    r["affected_node"],
                "cause_node":  r["primary_cause_node"],
                "cause_metric":r["primary_cause_metric"],
                "confidence":  f"{r['confidence']:.0%}",
            }
            for r in rca_reports
        ])
        st.dataframe(df_rca, use_container_width=True, hide_index=True)
    else:
        st.info("No RCA reports yet.")

    # ── Postmortem generator ──────────────────────────────────────────────────
    st.divider()
    st.subheader("📄 Postmortem Generator")
    if rca_reports and st.button("Generate Postmortem for Latest Incident"):
        r = rca_reports[-1]
        postmortem = f"""# Postmortem — {r['affected_node']} Incident

**Date:** {time.strftime('%Y-%m-%d %H:%M UTC', time.localtime(r['timestamp']))}
**Incident ID:** {r['incident_id']}
**Affected Node:** {r['affected_node']}
**Severity:** Determined by event collector

## Summary
Service {r['affected_node']} experienced degradation. Root cause analysis identified
**{r['primary_cause_metric']}** on **{r['primary_cause_node']}** as the primary contributor
with {r['confidence']:.0%} confidence.

## Timeline
- Issue detected by automated monitoring
- RCA triggered automatically
- Remediation recommended: {r['recommended_action']}

## Evidence
{chr(10).join('- ' + e for e in r['evidence'])}

## Root Cause
{r['primary_cause_node']}: {r['primary_cause_metric']}

## Action Items
- [ ] {r['recommended_action']}
- [ ] Review monitoring thresholds for {r['affected_node']}
- [ ] Add runbook for {r['primary_cause_metric']} escalation

## Lessons Learned
- Automated RCA reduced mean-time-to-diagnose
- Dependency chain: {' → '.join(r['dependency_chain']) or 'direct failure'}
"""
        pm_path = os.path.join(
            os.path.dirname(__file__), "..", "..", "reports", "postmortems",
            f"postmortem_{r['incident_id']}.md"
        )
        os.makedirs(os.path.dirname(pm_path), exist_ok=True)
        with open(pm_path, "w") as f:
            f.write(postmortem)
        st.code(postmortem, language="markdown")
        st.success(f"Saved to {pm_path}")