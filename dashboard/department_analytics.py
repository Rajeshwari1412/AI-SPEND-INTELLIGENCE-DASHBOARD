"""Page 3: Department Analytics Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from analysis.insights import enrich_department_metrics
from database.db_queries import (
    DashboardFilters,
    query_department_analytics,
    query_department_monthly_budgets,
)
from utils.helpers import format_currency, format_number, format_pct, style_plotly_figure


def render_department_analytics(
    engine: Engine,
    filters: DashboardFilters,
    dark_mode: bool = False,
    budget_multiplier: float = 1.0,
) -> None:
    """Render Page 3: Department spend, token usage, revenue, and budget utilization."""
    st.subheader("Department Analytics & Budget Governance")
    st.markdown(
        '<p class="aicostiq-section-note">Track departmental AI spend, token consumption, estimated revenue, and budget utilization against allocated limits.</p>',
        unsafe_allow_html=True,
    )

    raw_dept_df = query_department_analytics(engine, filters)
    if raw_dept_df.empty:
        st.info("No department records match the active filters.")
        return

    dept_df = enrich_department_metrics(raw_dept_df, budget_multiplier=budget_multiplier)
    monthly_budget_df = query_department_monthly_budgets(engine, filters)

    # Optional page-level department drill-down filter
    dept_options = ["All Filtered Departments"] + dept_df["department_name"].tolist()
    selected_focus = st.selectbox("Focus Department (for drill-down below)", dept_options)

    over_budget_count = int((dept_df["budget_utilization_pct"] > 100.0).sum())
    total_allocated = float(dept_df["effective_budget_usd"].sum())
    total_spend = float(dept_df["total_cost"].sum())

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Departments Active", f"{len(dept_df)}", f"{over_budget_count} over period budget")
    c2.metric("Total Dept Spend", format_currency(total_spend), f"Budget: {format_currency(total_allocated)}")
    c3.metric("Total Dept Revenue", format_currency(float(dept_df['total_revenue'].sum())), "Attributed value")
    c4.metric(
        "Avg Budget Utilization",
        f"{dept_df['budget_utilization_pct'].mean():.1f}%",
        f"Multiplier: {budget_multiplier:.2f}x",
    )

    col1, col2 = st.columns(2)
    with col1:
        fig_spend = px.bar(
            dept_df,
            x="department_name",
            y=["total_cost", "effective_budget_usd"],
            barmode="group",
            color_discrete_sequence=["#2563EB", "#94A3B8"],
            labels={"department_name": "Department", "value": "USD", "variable": "Metric"},
        )
        style_plotly_figure(fig_spend, dark_mode, title="Actual Spend vs. Allocated Period Budget")
        st.plotly_chart(fig_spend, use_container_width=True)

    with col2:
        fig_rev = px.bar(
            dept_df,
            x="department_name",
            y=["total_cost", "total_revenue"],
            barmode="group",
            color_discrete_sequence=["#EF4444", "#10B981"],
            labels={"department_name": "Department", "value": "USD", "variable": "Metric"},
        )
        style_plotly_figure(fig_rev, dark_mode, title="Department AI Spend vs. Estimated Revenue")
        st.plotly_chart(fig_rev, use_container_width=True)

    if not monthly_budget_df.empty:
        mb = monthly_budget_df.copy()
        mb["effective_monthly_budget"] = (mb["monthly_budget_usd"] * float(budget_multiplier)).round(2)
        mb["utilization_pct"] = (
            (mb["actual_spend_usd"] / mb["effective_monthly_budget"].replace(0, float("nan"))) * 100.0
        ).fillna(0).round(1)
        if selected_focus != "All Filtered Departments":
            mb = mb[mb["department_name"] == selected_focus]

        fig_m = px.line(
            mb,
            x="fiscal_month",
            y="utilization_pct",
            color="department_name",
            markers=True,
            labels={
                "fiscal_month": "Fiscal Month",
                "utilization_pct": "Budget Utilization (%)",
                "department_name": "Department",
            },
        )
        fig_m.add_hline(y=100, line_dash="dash", line_color="#EF4444", annotation_text="100% Budget Limit")
        style_plotly_figure(fig_m, dark_mode, title="Monthly Budget Utilization Trend (%)")
        st.plotly_chart(fig_m, use_container_width=True)

    st.markdown("#### Department Performance Comparison")
    table_df = dept_df[
        [
            "department_name",
            "cost_center_code",
            "total_requests",
            "total_tokens",
            "total_cost",
            "effective_budget_usd",
            "budget_utilization_pct",
            "budget_status",
            "total_revenue",
            "roi_pct",
            "failure_rate_pct",
        ]
    ].copy()
    if selected_focus != "All Filtered Departments":
        table_df = table_df[table_df["department_name"] == selected_focus]
    table_df["roi_pct"] = table_df["roi_pct"].apply(lambda v: format_pct(v))
    table_df["total_tokens"] = table_df["total_tokens"].apply(format_number)
    st.dataframe(table_df, use_container_width=True, hide_index=True)
