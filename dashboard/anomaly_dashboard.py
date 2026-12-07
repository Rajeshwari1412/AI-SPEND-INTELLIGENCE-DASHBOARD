"""Page 6: Anomaly Detection Dashboard (Isolation Forest + Explainability + Evaluation)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from database.db_queries import DashboardFilters, query_filtered_requests
from ml.anomaly_detection import detect_anomalies, evaluate_anomaly_detector
from utils.helpers import format_currency, style_plotly_figure


def render_anomaly_dashboard(engine: Engine, filters: DashboardFilters, dark_mode: bool = False) -> None:
    """Render Page 6: Isolation Forest anomaly detection, explainability, and evaluation."""
    st.subheader("Anomaly Detection (Isolation Forest)")
    st.markdown(
        '<p class="aicostiq-section-note">Detects abnormal token surges, unexpected spending spikes, latency spikes, and bursty calls—with Z-score feature attributions and algorithm evaluation.</p>',
        unsafe_allow_html=True,
    )

    req_df = query_filtered_requests(engine, filters)
    if req_df.empty:
        st.info("No records match the current filters for anomaly detection.")
        return

    contamination = st.slider(
        "Anomaly Sensitivity (Expected Contamination Rate)",
        min_value=0.01,
        max_value=0.10,
        value=0.02,
        step=0.005,
        help="Higher values flag a broader tail of unusual requests.",
    )

    annotated_df, summary = detect_anomalies(req_df, contamination=contamination)
    anoms = annotated_df[annotated_df["anomaly_flag"] == "Anomaly"].sort_values(
        "anomaly_score", ascending=False
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Records Analyzed", f"{summary['total_records']:,}", "DB filtered slice")
    c2.metric("Anomalies Flagged", f"{summary['anomaly_count']:,}", f"{summary['anomaly_pct']:.2f}% of calls")
    c3.metric(
        "Anomalous Spend",
        format_currency(summary["anomalous_spend_usd"]),
        f"Cost separation: {summary['cost_separation_ratio']}x normal",
    )
    c4.metric(
        "Token Separation",
        f"{summary['token_separation_ratio']}x",
        f"Normal avg: {format_currency(summary['normal_avg_cost'], 4)}",
    )

    st.caption(
        f"**Features evaluated by Isolation Forest:** `{', '.join(summary['features_used'])}` "
        "(standardized via `StandardScaler`; each flagged record shows its top 2 Z-score feature drivers)."
    )

    normals = annotated_df[annotated_df["anomaly_flag"] == "Normal"]
    if len(normals) > 2500:
        normals = normals.sample(n=2500, random_state=42)
    plot_df = pd.concat([normals, anoms], ignore_index=True)

    col1, col2 = st.columns(2)
    with col1:
        fig_sc = px.scatter(
            plot_df,
            x="total_tokens",
            y="total_cost",
            color="anomaly_flag",
            color_discrete_map={"Normal": "#94A3B8", "Anomaly": "#EF4444"},
            hover_data=["request_id", "department", "model_name", "anomaly_score", "feature_drivers"],
            labels={"total_tokens": "Total Tokens", "total_cost": "Total Cost (USD)", "anomaly_flag": "Status"},
        )
        style_plotly_figure(fig_sc, dark_mode, title="Token Consumption vs. Request Cost")
        st.plotly_chart(fig_sc, use_container_width=True)

    with col2:
        fig_lat = px.scatter(
            plot_df,
            x="response_time_ms",
            y="anomaly_score",
            color="anomaly_flag",
            color_discrete_map={"Normal": "#3B82F6", "Anomaly": "#EF4444"},
            hover_data=["request_id", "model_name", "status", "feature_drivers"],
            labels={"response_time_ms": "Response Time (ms)", "anomaly_score": "Anomaly Score", "anomaly_flag": "Status"},
        )
        style_plotly_figure(fig_lat, dark_mode, title="Latency vs. Isolation Forest Anomaly Score")
        st.plotly_chart(fig_lat, use_container_width=True)

    if not anoms.empty:
        col_r1, col_r2 = st.columns([2, 3])
        with col_r1:
            reason_counts = anoms["anomaly_reason"].value_counts().reset_index()
            reason_counts.columns = ["anomaly_reason", "count"]
            fig_rs = px.bar(
                reason_counts.head(8),
                x="count",
                y="anomaly_reason",
                orientation="h",
                color_discrete_sequence=["#EF4444"],
                labels={"count": "Flagged Requests", "anomaly_reason": "Primary Signal"},
            )
            style_plotly_figure(fig_rs, dark_mode, height=320, title="Top Anomaly Signals")
            st.plotly_chart(fig_rs, use_container_width=True)

        with col_r2:
            st.markdown("#### Flagged Anomalous Requests (Explainable Drivers)")
            cols = [
                "request_id",
                "timestamp",
                "department",
                "model_name",
                "total_tokens",
                "total_cost",
                "response_time_ms",
                "anomaly_score",
                "anomaly_reason",
                "feature_drivers",
            ]
            st.dataframe(anoms[cols].head(100), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Anomalous Requests (CSV)",
                data=anoms[cols].to_csv(index=False).encode("utf-8"),
                file_name="aicostiq_anomalies.csv",
                mime="text/csv",
            )

    with st.expander("Algorithm Evaluation & Documented Limitations (Isolation Forest)"):
        eval_res = evaluate_anomaly_detector(req_df)
        if "error" in eval_res:
            st.info(eval_res["error"])
        else:
            bm = eval_res["benchmark_metrics"]
            st.markdown("**Controlled Labeled-Injection Benchmark (on clean baseline sample):**")
            b1, b2, b3, b4 = st.columns(4)
            b1.metric("Precision", f"{bm['precision']:.3f}")
            b2.metric("Recall", f"{bm['recall']:.3f}")
            b3.metric("F1-Score", f"{bm['f1_score']:.3f}")
            b4.metric("ROC-AUC", f"{bm['roc_auc']:.3f}")

            st.markdown("**Contamination Sensitivity Sweep (on current DB slice):**")
            st.dataframe(eval_res["sensitivity_df"], use_container_width=True, hide_index=True)

            st.markdown("**Documented Limitations:**")
            for lim in eval_res["limitations"]:
                st.markdown(f"- {lim}")
