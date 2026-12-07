"""Page 8: Business ROI Analytics Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from analysis.insights import enrich_department_metrics, enrich_model_metrics
from database.db_queries import (
    DashboardFilters,
    query_department_analytics,
    query_executive_kpis,
    query_model_analytics,
)
from utils.helpers import calculate_roi_pct, format_currency, format_pct, style_plotly_figure


def render_roi_dashboard(
    engine: Engine,
    filters: DashboardFilters,
    dark_mode: bool = False,
    budget_multiplier: float = 1.0,
) -> None:
    """Render Page 8: Business ROI, net benefit, department & model ROI, and assumptions."""
    st.subheader("Business ROI Analytics")
    st.markdown(
        '<p class="aicostiq-section-note">Evaluate financial return on AI investment: <code>ROI = ((Estimated Revenue - AI Cost) / AI Cost) × 100</code>.</p>',
        unsafe_allow_html=True,
    )

    kpis = query_executive_kpis(engine, filters)
    if kpis["total_requests"] == 0:
        st.info("No records match the active filters.")
        return

    total_rev = kpis["total_revenue"]
    total_cost = kpis["total_cost"]
    net_benefit = total_rev - total_cost
    overall_roi = calculate_roi_pct(total_rev, total_cost)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Estimated Revenue", format_currency(total_rev), "Attributed business value")
    c2.metric("Total AI Expenditure", format_currency(total_cost), f"{kpis['total_requests']:,} API calls")
    c3.metric("Net Estimated Benefit", format_currency(net_benefit), "Revenue minus cost")
    c4.metric("Overall ROI", format_pct(overall_roi), "Zero-cost safe calculation")

    dept_raw = query_department_analytics(engine, filters)
    model_raw = query_model_analytics(engine, filters)

    dept_df = enrich_department_metrics(dept_raw, budget_multiplier=budget_multiplier)
    model_df = enrich_model_metrics(model_raw)

    col1, col2 = st.columns(2)
    with col1:
        if not dept_df.empty:
            plot_d = dept_df.dropna(subset=["roi_pct"]).sort_values("roi_pct", ascending=True)
            if not plot_d.empty:
                fig_d = px.bar(
                    plot_d,
                    x="roi_pct",
                    y="department_name",
                    orientation="h",
                    text_auto=".1f",
                    color="net_benefit",
                    color_continuous_scale="Greens",
                    labels={
                        "roi_pct": "ROI (%)",
                        "department_name": "Department",
                        "net_benefit": "Net Benefit (USD)",
                    },
                )
                style_plotly_figure(fig_d, dark_mode, title="Department-Wise ROI (%)")
                st.plotly_chart(fig_d, use_container_width=True)

    with col2:
        if not model_df.empty:
            plot_m = model_df.dropna(subset=["roi_pct"]).sort_values("roi_pct", ascending=True)
            if not plot_m.empty:
                fig_m = px.bar(
                    plot_m,
                    x="roi_pct",
                    y="model_name",
                    orientation="h",
                    text_auto=".1f",
                    color="provider_name",
                    labels={
                        "roi_pct": "ROI (%)",
                        "model_name": "Model",
                        "provider_name": "Provider",
                    },
                )
                style_plotly_figure(fig_m, dark_mode, title="Model-Wise ROI (%)")
                st.plotly_chart(fig_m, use_container_width=True)

    if not dept_df.empty:
        fig_sc = px.scatter(
            dept_df,
            x="total_cost",
            y="total_revenue",
            size="total_requests",
            color="department_name",
            hover_data=["net_benefit", "roi_pct"],
            labels={
                "total_cost": "AI Cost (USD)",
                "total_revenue": "Estimated Revenue (USD)",
                "department_name": "Department",
            },
        )
        style_plotly_figure(fig_sc, dark_mode, height=340, title="Department AI Spend vs. Estimated Revenue")
        st.plotly_chart(fig_sc, use_container_width=True)

    with st.expander("Methodology & Assumptions Behind Estimated Revenue & Business Value"):
        st.markdown(
            """
            - **Attributed Revenue (`estimated_revenue`):** Represents estimated productivity savings, ticket deflection,
              or deal acceleration value attributable to a single successful AI API call (varies by department and application).
            - **Failed / Timed-Out Calls:** Non-successful requests (`failed`, `rate_limited`, `timeout`) accrue `0.00 USD`
              estimated revenue while still incurring input token costs, lowering net ROI.
            - **Zero-Cost Safety:** If a filtered slice has `total_cost <= 0`, ROI is reported as `N/A` rather than dividing by zero.
            - **Business Value Tiers (`High`, `Medium`, `Low`):** Categorize per-request impact relative to enterprise value thresholds.
            """
        )
