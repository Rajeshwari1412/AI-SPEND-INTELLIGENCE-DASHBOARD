"""Page 1: Executive Overview Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from database.db_queries import (
    DashboardFilters,
    query_daily_usage,
    query_department_analytics,
    query_executive_kpis,
    query_monthly_trends,
    query_provider_summary,
)
from utils.helpers import (
    calculate_roi_pct,
    format_currency,
    format_number,
    format_pct,
    style_plotly_figure,
)


def render_overview(engine: Engine, filters: DashboardFilters, dark_mode: bool = False) -> None:
    """Render Page 1: Executive Overview with DB-backed KPIs and trend charts."""
    st.subheader("Executive Overview")
    st.markdown(
        '<p class="aicostiq-section-note">Enterprise-wide AI API expenditure, usage velocity, latency, and estimated business ROI queried directly from the database.</p>',
        unsafe_allow_html=True,
    )

    kpis = query_executive_kpis(engine, filters)
    if kpis["total_requests"] == 0:
        st.info("No API request records match the current sidebar filters.")
        return

    overall_roi = calculate_roi_pct(kpis["total_revenue"], kpis["total_cost"])
    success_rate = (kpis["success_requests"] / kpis["total_requests"]) * 100.0

    # 7 Core Executive KPIs across two clean rows
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total AI Spending", format_currency(kpis["total_cost"]), f"{kpis['total_requests']:,} calls")
    c2.metric("Total API Requests", f"{kpis['total_requests']:,}", f"{success_rate:.1f}% success rate")
    c3.metric("Total Tokens Consumed", format_number(kpis["total_tokens"]), "Input + Output tokens")
    c4.metric("Avg Cost / Request", format_currency(kpis["avg_cost_per_request"], 4), "Per API call")

    c5, c6, c7, c8 = st.columns(4)
    c5.metric("Avg Response Time", f"{kpis['avg_response_time_ms']:,.0f} ms", f"{kpis['failed_requests']:,} non-success")
    c6.metric("Total Est. Revenue", format_currency(kpis["total_revenue"]), "Attributed value")
    c7.metric(
        "Net Estimated Benefit",
        format_currency(kpis["total_revenue"] - kpis["total_cost"]),
        "Revenue minus AI spend",
    )
    c8.metric("Overall ROI", format_pct(overall_roi), "((Rev - Cost) / Cost) × 100")

    st.divider()

    monthly_df = query_monthly_trends(engine, filters)
    daily_df = query_daily_usage(engine, filters)
    provider_df = query_provider_summary(engine, filters)
    dept_df = query_department_analytics(engine, filters)

    col_left, col_right = st.columns(2)
    with col_left:
        if not monthly_df.empty:
            fig_m = px.bar(
                monthly_df,
                x="fiscal_month",
                y="total_cost",
                text_auto=".2f",
                color_discrete_sequence=["#2563EB"],
                labels={"fiscal_month": "Month", "total_cost": "Spend (USD)"},
            )
            style_plotly_figure(fig_m, dark_mode, title="Monthly AI Spending (USD)")
            st.plotly_chart(fig_m, use_container_width=True)

    with col_right:
        if not daily_df.empty:
            fig_d = px.line(
                daily_df,
                x="request_date",
                y="total_requests",
                markers=False,
                color_discrete_sequence=["#0EA5E9"],
                labels={"request_date": "Date", "total_requests": "API Requests"},
            )
            style_plotly_figure(fig_d, dark_mode, title="Daily API Usage Volume")
            st.plotly_chart(fig_d, use_container_width=True)

    col_a, col_b = st.columns(2)
    with col_a:
        if not monthly_df.empty:
            fig_tok = px.area(
                monthly_df,
                x="fiscal_month",
                y=["input_tokens", "output_tokens"],
                color_discrete_sequence=["#6366F1", "#10B981"],
                labels={"fiscal_month": "Month", "value": "Tokens", "variable": "Token Type"},
            )
            style_plotly_figure(fig_tok, dark_mode, title="Monthly Token Consumption Trends")
            st.plotly_chart(fig_tok, use_container_width=True)

    with col_b:
        if not provider_df.empty:
            fig_prov = px.pie(
                provider_df,
                names="provider_name",
                values="total_cost",
                hole=0.48,
                color_discrete_sequence=["#2563EB", "#7C3AED", "#10B981", "#F59E0B"],
            )
            style_plotly_figure(fig_prov, dark_mode, title="AI Spending Share by Provider")
            st.plotly_chart(fig_prov, use_container_width=True)

    if not dept_df.empty:
        fig_dept = px.bar(
            dept_df.sort_values("total_cost", ascending=True),
            x="total_cost",
            y="department_name",
            orientation="h",
            text_auto=".2f",
            color="total_revenue",
            color_continuous_scale="Blues",
            labels={
                "total_cost": "Total Spend (USD)",
                "department_name": "Department",
                "total_revenue": "Est. Revenue (USD)",
            },
        )
        style_plotly_figure(fig_dept, dark_mode, height=360, title="Department Spending Distribution")
        st.plotly_chart(fig_dept, use_container_width=True)
