"""Page 9: Explainable AI Cost Optimization & Natural-Language Analytics Assistant."""

from __future__ import annotations

import streamlit as st
from sqlalchemy.engine import Engine

from analysis.insights import (
    answer_analytics_question,
    enrich_department_metrics,
    enrich_model_metrics,
    generate_recommendations,
)
from database.db_queries import (
    DashboardFilters,
    query_department_analytics,
    query_department_monthly_budgets,
    query_filtered_requests,
    query_model_analytics,
    query_user_analytics,
)
from ml.anomaly_detection import detect_anomalies
from utils.helpers import format_currency


def render_recommendations(
    engine: Engine,
    filters: DashboardFilters,
    dark_mode: bool = False,
    budget_multiplier: float = 1.0,
) -> None:
    """Render Page 9: Explainable optimization recommendations and DB-grounded NL Q&A assistant."""
    st.subheader("Explainable AI Cost Optimization & Analytics Assistant")
    st.markdown(
        '<p class="aicostiq-section-note">Counterfactual cost-saving recommendations computed from live database metrics—each showing exact evidence, savings math, trade-offs, and limitations.</p>',
        unsafe_allow_html=True,
    )

    requests_df = query_filtered_requests(engine, filters)
    if requests_df.empty:
        st.info("No records match the current filters.")
        return

    model_df = enrich_model_metrics(query_model_analytics(engine, filters))
    dept_df = enrich_department_metrics(
        query_department_analytics(engine, filters), budget_multiplier=budget_multiplier
    )
    dept_monthly_df = query_department_monthly_budgets(engine, filters)
    user_df = query_user_analytics(engine, filters)
    anomaly_df, _ = detect_anomalies(requests_df, contamination=0.02)

    recs = generate_recommendations(
        requests_df=requests_df,
        model_df=model_df,
        dept_monthly_df=dept_monthly_df,
        anomaly_df=anomaly_df,
        budget_multiplier=budget_multiplier,
    )

    total_est_savings = sum(float(r.get("estimated_savings_usd", 0.0)) for r in recs)
    total_spend = float(requests_df["total_cost"].sum())
    c1, c2, c3 = st.columns(3)
    c1.metric("Actionable Recommendations", f"{len(recs)}", "Computed from live DB")
    c2.metric("Current Filtered Spend", format_currency(total_spend), f"{len(requests_df):,} requests")
    c3.metric(
        "Potential Savings / Recoverable Waste",
        format_currency(total_est_savings),
        "Sum of counterfactual estimates",
    )

    if not recs:
        st.success("No critical cost or governance inefficiencies detected in this filtered slice.")
    else:
        for rec in recs:
            prio = rec["priority"]
            box = st.error if prio == "High" else (st.warning if prio == "Medium" else st.info)
            box(
                f"**[{rec['category']} • {prio} Priority] {rec['title']}**\n\n"
                f"**Impact:** {rec['impact']}\n\n"
                f"{rec['detail']}"
            )
            with st.expander(f"Explainability Audit: {rec['category']} — Evidence, Math, Trade-offs & Limitations"):
                st.markdown(f"- **Observed Evidence:** {rec['evidence']}")
                st.markdown(f"- **Counterfactual Savings Math:** `{rec['counterfactual_math']}`")
                st.markdown(f"- **Quality / Operational Trade-off:** {rec['tradeoff']}")
                st.markdown(f"- **Limitation / Caveat:** {rec['limitation']}")

    st.divider()
    st.markdown("#### Natural-Language Analytics Assistant")
    st.caption(
        "Ask questions about the active dataset. Works 100% offline using deterministic database aggregations "
        "(and optionally enhances responses if `OPENAI_API_KEY` is configured)."
    )

    sample_questions = [
        "Which department spent the most?",
        "Which model is the most expensive?",
        "How much can we save by switching models?",
        "Which users consume the most tokens?",
        "What is the overall ROI?",
    ]
    selected_prompt = st.selectbox("Quick Sample Questions", ["(Type your own below)"] + sample_questions)
    default_q = "" if selected_prompt == "(Type your own below)" else selected_prompt
    user_q = st.text_input("Ask AICostIQ about your AI spend & ROI:", value=default_q)

    if st.button("Analyze Question", type="primary") or default_q:
        if user_q.strip():
            result = answer_analytics_question(
                question=user_q,
                requests_df=requests_df,
                model_df=model_df,
                dept_df=dept_df,
                user_df=user_df,
            )
            st.success(f"**{result['mode']}**\n\n{result['answer']}")
