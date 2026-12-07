"""Page 5: User Analytics & K-Means Behavioral Segmentation."""

from __future__ import annotations

import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from database.db_queries import DashboardFilters, query_filtered_requests, query_user_analytics
from ml.clustering import evaluate_clustering, segment_users
from utils.helpers import format_currency, format_number, style_plotly_figure


def render_user_analytics(engine: Engine, filters: DashboardFilters, dark_mode: bool = False) -> None:
    """Render Page 5: Top users by spend/tokens, user drill-down, and K-Means clustering."""
    st.subheader("User Analytics & Usage Segmentation")
    st.markdown(
        '<p class="aicostiq-section-note">Identify top token consumers, high-spend users, departmental user distributions, and K-Means behavioral segments.</p>',
        unsafe_allow_html=True,
    )

    user_df = query_user_analytics(engine, filters)
    if user_df.empty:
        st.info("No user records match the current filters.")
        return

    top_spender = user_df.sort_values("total_cost", ascending=False).iloc[0]
    top_tok_user = user_df.sort_values("total_tokens", ascending=False).iloc[0]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Users", f"{len(user_df):,}", f"{user_df['department'].nunique()} departments")
    c2.metric("Top Spender", str(top_spender["user_id"]), format_currency(top_spender["total_cost"]))
    c3.metric("Top Token User", str(top_tok_user["user_id"]), f"{format_number(top_tok_user['total_tokens'])} tokens")
    c4.metric("Median Spend / User", format_currency(float(user_df["total_cost"].median())), "Across active users")

    top10_spend = user_df.sort_values("total_cost", ascending=False).head(10)
    top10_tokens = user_df.sort_values("total_tokens", ascending=False).head(10)

    col1, col2 = st.columns(2)
    with col1:
        fig_s = px.bar(
            top10_spend.sort_values("total_cost", ascending=True),
            x="total_cost",
            y="user_id",
            orientation="h",
            color="department",
            text_auto=".2f",
            labels={"total_cost": "Total Spend (USD)", "user_id": "User ID", "department": "Department"},
        )
        style_plotly_figure(fig_s, dark_mode, title="Top 10 Users by AI Spending")
        st.plotly_chart(fig_s, use_container_width=True)

    with col2:
        fig_t = px.bar(
            top10_tokens.sort_values("total_tokens", ascending=True),
            x="total_tokens",
            y="user_id",
            orientation="h",
            color="department",
            labels={"total_tokens": "Total Tokens", "user_id": "User ID", "department": "Department"},
        )
        style_plotly_figure(fig_t, dark_mode, title="Top 10 Users by Token Consumption")
        st.plotly_chart(fig_t, use_container_width=True)

    # K-Means Usage Segmentation
    st.markdown("#### ML Usage Segmentation (K-Means Clustering)")
    n_clusters = st.slider("Number of behavioral clusters (K)", min_value=2, max_value=5, value=4)
    clustered_df, cluster_summary = segment_users(user_df, n_clusters=n_clusters)

    col_c1, col_c2 = st.columns([3, 2])
    with col_c1:
        fig_cl = px.scatter(
            clustered_df,
            x="total_requests",
            y="total_cost",
            size="total_tokens",
            color="segment_name",
            hover_name="user_id",
            hover_data=["department", "team", "total_revenue"],
            labels={
                "total_requests": "Request Frequency",
                "total_cost": "Total Spend (USD)",
                "segment_name": "Usage Segment",
            },
        )
        style_plotly_figure(fig_cl, dark_mode, title="User Segments: Request Frequency vs. Total Spend")
        st.plotly_chart(fig_cl, use_container_width=True)

    with col_c2:
        st.markdown("**Cluster Centroid Summary**")
        st.dataframe(
            cluster_summary[
                ["segment_name", "user_count", "avg_requests", "avg_spend", "total_spend"]
            ].round(2),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            "K-Means groups users by request count, token volume, total cost, average cost/request, and estimated revenue "
            "to pinpoint power users who drive value vs. high-spend users needing prompt/model tuning."
        )

    with st.expander("Clustering Evaluation (Silhouette Score) & Limitations"):
        cl_eval = evaluate_clustering(user_df)
        if "error" in cl_eval:
            st.info(cl_eval["error"])
        else:
            st.caption(f"Highest Silhouette Score achieved at **K = {cl_eval['recommended_k']}**.")
            st.dataframe(cl_eval["evaluation_df"], use_container_width=True, hide_index=True)
            for lim in cl_eval["limitations"]:
                st.markdown(f"- {lim}")

    # Individual User Drill-Down
    st.markdown("#### Individual User Pattern Explorer")
    selected_user = st.selectbox("Select a User ID", user_df["user_id"].tolist())
    req_df = query_filtered_requests(engine, filters)
    user_reqs = req_df[req_df["user_id"] == selected_user]
    if not user_reqs.empty:
        u_daily = (
            user_reqs.assign(date=user_reqs["timestamp"].dt.strftime("%Y-%m-%d"))
            .groupby("date", as_index=False)
            .agg(requests=("request_id", "count"), spend=("total_cost", "sum"))
        )
        fig_u = px.bar(
            u_daily,
            x="date",
            y="spend",
            color_discrete_sequence=["#7C3AED"],
            labels={"date": "Date", "spend": "Daily Spend (USD)"},
        )
        style_plotly_figure(fig_u, dark_mode, height=300, title=f"Daily Spending Pattern for {selected_user}")
        st.plotly_chart(fig_u, use_container_width=True)
