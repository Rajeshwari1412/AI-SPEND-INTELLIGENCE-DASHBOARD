"""Page 2: AI Model Analytics & Workload-Normalized Comparison Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from analysis.insights import compare_models_by_workload, enrich_model_metrics
from database.db_queries import (
    DashboardFilters,
    query_model_analytics,
    query_workload_model_comparison,
)
from utils.helpers import format_currency, format_number, format_pct, style_plotly_figure


def render_model_analytics(engine: Engine, filters: DashboardFilters, dark_mode: bool = False) -> None:
    """Render Page 2: AI Model usage, cost, latency, balanced efficiency, and workload comparison."""
    st.subheader("AI Model Analytics & Workload Comparison")
    st.markdown(
        '<p class="aicostiq-section-note">Compare LLM cost, latency, reliability, and quality—both globally and within identical task workloads—rather than assuming the cheapest model is best.</p>',
        unsafe_allow_html=True,
    )

    raw_model_df = query_model_analytics(engine, filters)
    if raw_model_df.empty:
        st.info("No model data available for the current filters.")
        return

    model_df = enrich_model_metrics(raw_model_df)
    top_eff = model_df.iloc[0]
    top_spend = model_df.sort_values("total_cost", ascending=False).iloc[0]
    fastest = model_df.sort_values("avg_response_time_ms", ascending=True).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        "Most Cost-Efficient (Balanced)",
        str(top_eff["model_name"]),
        f"Score {top_eff['efficiency_index']}/100 ({top_eff['provider_name']})",
    )
    c2.metric(
        "Highest Spend Model",
        str(top_spend["model_name"]),
        f"{format_currency(top_spend['total_cost'])} total",
    )
    c3.metric(
        "Fastest Model",
        str(fastest["model_name"]),
        f"{fastest['avg_response_time_ms']:,.0f} ms avg",
    )
    c4.metric(
        "Active Models Compared",
        f"{len(model_df)}",
        f"{format_number(model_df['total_tokens'].sum())} tokens",
    )

    st.info(
        f"**Explainable Leader (`{top_eff['model_name']}`):** Efficiency Index **{top_eff['efficiency_index']}/100** = "
        f"Quality `{top_eff['quality_pts']}` (max 35) + Cost `{top_eff['cost_pts']}` (max 30) + "
        f"Speed `{top_eff['speed_pts']}` (max 20) + Reliability `{top_eff['reliability_pts']}` (max 15)."
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_cost = px.bar(
            model_df.sort_values("total_cost", ascending=False),
            x="model_name",
            y="total_cost",
            color="provider_name",
            text_auto=".2f",
            labels={"model_name": "Model", "total_cost": "Total Cost (USD)", "provider_name": "Provider"},
        )
        style_plotly_figure(fig_cost, dark_mode, title="Model-Wise Total Expenditure (USD)")
        st.plotly_chart(fig_cost, use_container_width=True)

    with col2:
        fig_eff_stack = px.bar(
            model_df,
            x="model_name",
            y=["quality_pts", "cost_pts", "speed_pts", "reliability_pts"],
            labels={"model_name": "Model", "value": "Points (out of 100)", "variable": "Component"},
            color_discrete_sequence=["#2563EB", "#10B981", "#0EA5E9", "#8B5CF6"],
        )
        style_plotly_figure(fig_eff_stack, dark_mode, title="Explainable Efficiency Index Breakdown (0–100)")
        st.plotly_chart(fig_eff_stack, use_container_width=True)

    col3, col4 = st.columns(2)
    with col3:
        fig_eff = px.scatter(
            model_df,
            x="cost_per_1k_tokens",
            y="quality_score",
            size="total_requests",
            color="provider_name",
            hover_name="model_name",
            hover_data=["efficiency_index", "avg_response_time_ms", "success_rate_pct"],
            labels={
                "cost_per_1k_tokens": "Cost per 1K Tokens (USD)",
                "quality_score": "Model Quality Score (1-10)",
                "provider_name": "Provider",
            },
        )
        style_plotly_figure(fig_eff, dark_mode, title="Quality vs. Cost per 1K Tokens (Bubble = Requests)")
        st.plotly_chart(fig_eff, use_container_width=True)

    with col4:
        fig_lat = px.bar(
            model_df.sort_values("avg_response_time_ms", ascending=True),
            x="avg_response_time_ms",
            y="model_name",
            orientation="h",
            color="efficiency_index",
            color_continuous_scale="Teal",
            labels={
                "avg_response_time_ms": "Avg Response Time (ms)",
                "model_name": "Model",
                "efficiency_index": "Efficiency Index",
            },
        )
        style_plotly_figure(fig_lat, dark_mode, title="Average Latency & Efficiency Index by Model")
        st.plotly_chart(fig_lat, use_container_width=True)

    st.markdown("#### Workload-Normalized Model Comparison (Apples-to-Apples by Task Type)")
    workload_raw = query_workload_model_comparison(engine, filters)
    workload_df = compare_models_by_workload(workload_raw)
    if not workload_df.empty:
        req_types = sorted(workload_df["request_type"].unique().tolist())
        chosen_type = st.selectbox("Select Workload (`request_type`) to Compare Models", req_types)
        sub_wl = workload_df[workload_df["request_type"] == chosen_type].copy()
        sub_wl["roi_pct"] = sub_wl["roi_pct"].apply(format_pct)
        st.dataframe(
            sub_wl[
                [
                    "model_name",
                    "provider_name",
                    "quality_score",
                    "total_requests",
                    "avg_tokens",
                    "cost_per_1k_tokens",
                    "cost_vs_cheapest_peer_x",
                    "avg_response_time_ms",
                    "success_rate_pct",
                    "roi_pct",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.markdown("#### Global Model Performance & Cost Scorecard")
    display_df = model_df[
        [
            "model_name",
            "provider_name",
            "quality_tier",
            "quality_score",
            "total_requests",
            "success_rate_pct",
            "total_tokens",
            "total_cost",
            "cost_per_1k_tokens",
            "avg_response_time_ms",
            "total_revenue",
            "roi_pct",
            "efficiency_index",
        ]
    ].copy()
    display_df["roi_pct"] = display_df["roi_pct"].apply(lambda v: format_pct(v))
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    with st.expander("Model Comparison Methodology & Limitations"):
        st.markdown(
            """
            - **Balanced Weights:** `0.35 × Quality + 0.30 × Cost Efficiency + 0.20 × Speed + 0.15 × Reliability` prevents blindly picking ultra-cheap models that fail or lack reasoning quality.
            - **Limitations:** Quality scores (`7.5–9.4`) are static catalog priors rather than live task-specific human evaluations; workload comparison requires `>=10` calls per `(request_type, model)` pair to reduce small-sample noise.
            """
        )
