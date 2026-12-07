"""Page 4: Cost Intelligence Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from database.db_queries import (
    DashboardFilters,
    query_daily_usage,
    query_department_monthly_budgets,
    query_monthly_trends,
    query_top_cost_requests,
    query_weekly_spending,
)
from utils.helpers import format_currency, safe_divide, style_plotly_figure


def render_cost_intelligence(
    engine: Engine,
    filters: DashboardFilters,
    dark_mode: bool = False,
    budget_multiplier: float = 1.0,
) -> None:
    """Render Page 4: Daily/Weekly/Monthly/Cumulative spend, cost per 1K tokens, and overruns."""
    st.subheader("Cost Intelligence & Budget Overruns")
    st.markdown(
        '<p class="aicostiq-section-note">Granular time-series expenditure breakdown, token unit economics, budget overrun alerts, and highest-cost API calls.</p>',
        unsafe_allow_html=True,
    )

    daily_df = query_daily_usage(engine, filters)
    weekly_df = query_weekly_spending(engine, filters)
    monthly_df = query_monthly_trends(engine, filters)
    top_reqs_df = query_top_cost_requests(engine, filters, limit=50)
    monthly_budgets = query_department_monthly_budgets(engine, filters)

    if daily_df.empty:
        st.info("No cost records match the selected date and filter criteria.")
        return

    daily_df = daily_df.copy()
    daily_df["cumulative_cost"] = daily_df["total_cost"].cumsum().round(4)
    daily_df["cost_per_1k_tokens"] = (
        (daily_df["total_cost"] / daily_df["total_tokens"].replace(0, float("nan"))) * 1000.0
    ).fillna(0.0).round(5)

    total_cost = float(daily_df["total_cost"].sum())
    total_tokens = int(daily_df["total_tokens"].sum())
    avg_daily = float(daily_df["total_cost"].mean())
    blended_per_1k = safe_divide(total_cost, total_tokens) * 1000.0
    max_day = daily_df.sort_values("total_cost", ascending=False).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Cumulative Spend", format_currency(total_cost), f"{len(daily_df)} active days")
    c2.metric("Average Daily Spend", format_currency(avg_daily), "Mean per active day")
    c3.metric("Blended Cost / 1K Tokens", format_currency(blended_per_1k, 4), "Effective token rate")
    c4.metric("Peak Single-Day Spend", format_currency(max_day["total_cost"]), str(max_day["request_date"]))

    tab_daily, tab_weekly, tab_monthly = st.tabs(["Daily & Cumulative", "Weekly Spend", "Monthly Spend"])
    with tab_daily:
        col1, col2 = st.columns(2)
        with col1:
            fig_d = px.bar(
                daily_df,
                x="request_date",
                y="total_cost",
                color_discrete_sequence=["#2563EB"],
                labels={"request_date": "Date", "total_cost": "Daily Spend (USD)"},
            )
            style_plotly_figure(fig_d, dark_mode, title="Daily AI Expenditure (USD)")
            st.plotly_chart(fig_d, use_container_width=True)
        with col2:
            fig_cum = px.area(
                daily_df,
                x="request_date",
                y="cumulative_cost",
                color_discrete_sequence=["#0EA5E9"],
                labels={"request_date": "Date", "cumulative_cost": "Cumulative Spend (USD)"},
            )
            style_plotly_figure(fig_cum, dark_mode, title="Cumulative AI Expenditure (USD)")
            st.plotly_chart(fig_cum, use_container_width=True)

    with tab_weekly:
        if not weekly_df.empty:
            fig_w = px.bar(
                weekly_df,
                x="week_start",
                y="total_cost",
                text_auto=".2f",
                color_discrete_sequence=["#6366F1"],
                labels={"week_start": "Week Starting", "total_cost": "Weekly Spend (USD)"},
            )
            style_plotly_figure(fig_w, dark_mode, title="Weekly AI Expenditure (USD)")
            st.plotly_chart(fig_w, use_container_width=True)

    with tab_monthly:
        if not monthly_df.empty:
            fig_m = px.bar(
                monthly_df,
                x="fiscal_month",
                y="total_cost",
                text_auto=".2f",
                color_discrete_sequence=["#10B981"],
                labels={"fiscal_month": "Month", "total_cost": "Monthly Spend (USD)"},
            )
            style_plotly_figure(fig_m, dark_mode, title="Monthly AI Expenditure (USD)")
            st.plotly_chart(fig_m, use_container_width=True)

    fig_rate = px.line(
        daily_df,
        x="request_date",
        y="cost_per_1k_tokens",
        color_discrete_sequence=["#F59E0B"],
        labels={"request_date": "Date", "cost_per_1k_tokens": "Cost per 1K Tokens (USD)"},
    )
    style_plotly_figure(fig_rate, dark_mode, height=320, title="Daily Blended Cost per 1,000 Tokens (USD)")
    st.plotly_chart(fig_rate, use_container_width=True)

    # Budget Overruns Section
    st.markdown("#### Monthly Budget Overrun Monitor")
    if not monthly_budgets.empty:
        mb = monthly_budgets.copy()
        mb["effective_budget_usd"] = (mb["monthly_budget_usd"] * float(budget_multiplier)).round(2)
        mb["overrun_usd"] = (mb["actual_spend_usd"] - mb["effective_budget_usd"]).round(4)
        mb["utilization_pct"] = (
            (mb["actual_spend_usd"] / mb["effective_budget_usd"].replace(0, float("nan"))) * 100.0
        ).fillna(0).round(1)
        overruns = mb[(mb["effective_budget_usd"] > 0) & (mb["overrun_usd"] > 0)].sort_values(
            "overrun_usd", ascending=False
        )
        if overruns.empty:
            st.success("No department-month budget overruns under the active filters and budget limit.")
        else:
            st.warning(f"Detected **{len(overruns)}** department-month budget overrun events.")
            st.dataframe(
                overruns[
                    [
                        "fiscal_month",
                        "department_name",
                        "actual_spend_usd",
                        "effective_budget_usd",
                        "overrun_usd",
                        "utilization_pct",
                        "total_requests",
                    ]
                ],
                use_container_width=True,
                hide_index=True,
            )

    # Top Highest-Cost Requests
    st.markdown("#### Highest-Cost API Requests (Top 50)")
    if not top_reqs_df.empty:
        st.dataframe(top_reqs_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Top Cost Requests (CSV)",
            data=top_reqs_df.to_csv(index=False).encode("utf-8"),
            file_name="aicostiq_top_cost_requests.csv",
            mime="text/csv",
        )
