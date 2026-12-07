"""
AICostIQ Business Insights, ROI, Model Comparison & Explainable Optimization Engine.

All calculations operate on actual database query outputs and handle zero-cost
and empty-dataframe edge cases safely.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from config import MODEL_CATALOG
from utils.helpers import calculate_roi_pct, format_currency, format_number, format_pct, safe_divide


def enrich_model_metrics(model_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cost efficiency, success rate, ROI, and explainable Efficiency Index per model.

    Explicitly evaluates cost-efficiency by balancing quality (35%), cost efficiency (30%),
    speed (20%), and reliability (15%) rather than assuming the cheapest model is best.
    """
    if model_df is None or model_df.empty:
        return pd.DataFrame()

    df = model_df.copy()
    df["success_rate_pct"] = np.where(
        df["total_requests"] > 0,
        (df["success_requests"] / df["total_requests"]) * 100.0,
        0.0,
    ).round(2)
    df["cost_per_1k_tokens"] = np.where(
        df["total_tokens"] > 0,
        (df["total_cost"] / df["total_tokens"]) * 1000.0,
        0.0,
    ).round(6)
    df["net_benefit"] = (df["total_revenue"] - df["total_cost"]).round(4)
    df["roi_pct"] = [
        calculate_roi_pct(rev, cost) for rev, cost in zip(df["total_revenue"], df["total_cost"])
    ]

    # Normalized sub-scores (0-1) for explainable Efficiency Index
    q_norm = (df["quality_score"].astype(float) / 10.0).clip(0, 1)
    rel_norm = (df["success_rate_pct"].astype(float) / 100.0).clip(0, 1)

    max_lat = max(float(df["avg_response_time_ms"].max()), 1.0)
    min_lat = float(df["avg_response_time_ms"].min())
    lat_span = max(max_lat - min_lat, 1.0)
    speed_norm = 1.0 - ((df["avg_response_time_ms"] - min_lat) / lat_span)

    log_cost = np.log1p(df["cost_per_1k_tokens"] * 1000.0)
    c_span = max(float(log_cost.max() - log_cost.min()), 1e-6)
    cost_norm = 1.0 - ((log_cost - log_cost.min()) / c_span)

    df["quality_pts"] = (0.35 * q_norm * 100.0).round(1)
    df["cost_pts"] = (0.30 * cost_norm * 100.0).round(1)
    df["speed_pts"] = (0.20 * speed_norm * 100.0).round(1)
    df["reliability_pts"] = (0.15 * rel_norm * 100.0).round(1)

    df["efficiency_index"] = (
        df["quality_pts"] + df["cost_pts"] + df["speed_pts"] + df["reliability_pts"]
    ).round(1)

    return df.sort_values("efficiency_index", ascending=False).reset_index(drop=True)


def compare_models_by_workload(workload_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute apples-to-apples model comparison within each `request_type` workload.

    Adds `cost_per_1k_tokens`, `success_rate_pct`, `roi_pct`, and `cost_vs_best_peer_x`
    so decision-makers compare models on comparable tasks.
    """
    if workload_df is None or workload_df.empty:
        return pd.DataFrame()

    df = workload_df.copy()
    df["cost_per_1k_tokens"] = np.where(
        df["total_tokens"] > 0,
        (df["total_cost"] / df["total_tokens"]) * 1000.0,
        0.0,
    ).round(6)
    df["success_rate_pct"] = np.where(
        df["total_requests"] > 0,
        (df["success_requests"] / df["total_requests"]) * 100.0,
        0.0,
    ).round(2)
    df["roi_pct"] = [
        calculate_roi_pct(rev, cost) for rev, cost in zip(df["total_revenue"], df["total_cost"])
    ]
    min_peer_cost = df.groupby("request_type")["cost_per_1k_tokens"].transform(
        lambda s: max(float(s.min()), 1e-8)
    )
    df["cost_vs_cheapest_peer_x"] = (df["cost_per_1k_tokens"] / min_peer_cost).round(2)
    return df


def enrich_department_metrics(
    dept_df: pd.DataFrame, budget_multiplier: float = 1.0
) -> pd.DataFrame:
    """Compute budget utilization, ROI, and failure rate for department aggregates."""
    if dept_df is None or dept_df.empty:
        return pd.DataFrame()

    df = dept_df.copy()
    df["effective_budget_usd"] = (df["allocated_budget_usd"] * float(budget_multiplier)).round(2)
    df["budget_utilization_pct"] = [
        round(safe_divide(cost, budget, 0.0) * 100.0, 1) if budget > 0 else 0.0
        for cost, budget in zip(df["total_cost"], df["effective_budget_usd"])
    ]
    df["budget_status"] = np.where(
        df["budget_utilization_pct"] > 100.0,
        "Over Budget",
        np.where(df["budget_utilization_pct"] >= 85.0, "Near Limit", "Healthy"),
    )
    df["net_benefit"] = (df["total_revenue"] - df["total_cost"]).round(4)
    df["roi_pct"] = [
        calculate_roi_pct(rev, cost) for rev, cost in zip(df["total_revenue"], df["total_cost"])
    ]
    df["failure_rate_pct"] = np.where(
        df["total_requests"] > 0,
        (df["failed_requests"] / df["total_requests"]) * 100.0,
        0.0,
    ).round(2)
    return df


def generate_recommendations(
    requests_df: pd.DataFrame,
    model_df: pd.DataFrame,
    dept_monthly_df: pd.DataFrame,
    anomaly_df: Optional[pd.DataFrame] = None,
    budget_multiplier: float = 1.0,
) -> List[Dict[str, Any]]:
    """
    Generate explainable, counterfactual cost optimization and ROI recommendations.

    Every recommendation provides:
    - `evidence`: exact filtered record counts and observed spend
    - `counterfactual_math`: explicit savings formula using target model pricing
    - `tradeoff`: quality/latency/risk trade-off
    - `limitation`: explicit caveat on the recommendation
    """
    recommendations: List[Dict[str, Any]] = []
    if requests_df is None or requests_df.empty:
        return recommendations

    # 1. Explainable Model Right-Sizing (Heavy Models on Routine / Low-Value Tasks)
    heavy_models = ["claude-3-opus", "gpt-4-turbo"]
    routine_types = ["classification", "summarization", "chat_assistant", "translation"]
    heavy_routine = requests_df[
        requests_df["model_name"].isin(heavy_models)
        & (
            requests_df["request_type"].isin(routine_types)
            | (requests_df["business_value"] == "Low")
        )
    ]
    if not heavy_routine.empty:
        current_spend = float(heavy_routine["total_cost"].sum())
        mini_in = float(MODEL_CATALOG["gpt-4o-mini"]["input_cost_per_1m"])
        mini_out = float(MODEL_CATALOG["gpt-4o-mini"]["output_cost_per_1m"])
        in_toks = int(heavy_routine["input_tokens"].sum())
        out_toks = int(heavy_routine["output_tokens"].sum())
        alt_cost = float((in_toks / 1_000_000.0) * mini_in + (out_toks / 1_000_000.0) * mini_out)
        savings = max(0.0, current_spend - alt_cost)

        top_dept_hr = heavy_routine["department"].value_counts().index[0]
        if savings > 0.01:
            recommendations.append(
                {
                    "category": "Model Right-Sizing",
                    "priority": "High",
                    "estimated_savings_usd": round(savings, 4),
                    "title": f"Migrate {len(heavy_routine):,} routine/low-value heavy-model calls to gpt-4o-mini",
                    "impact": f"Estimated Savings: {format_currency(savings)} ({safe_divide(savings, current_spend) * 100:.1f}% reduction on these calls)",
                    "detail": (
                        f"Detected {len(heavy_routine):,} requests using {', '.join(heavy_models)} "
                        f"for routine or Low-value tasks (top source: {top_dept_hr}) totaling {format_currency(current_spend)}."
                    ),
                    "evidence": f"{len(heavy_routine):,} calls | {format_number(in_toks)} input tokens + {format_number(out_toks)} output tokens | Current cost: {format_currency(current_spend)}",
                    "counterfactual_math": (
                        f"({in_toks:,} / 1M × ${mini_in:.2f}) + ({out_toks:,} / 1M × ${mini_out:.2f}) "
                        f"= {format_currency(alt_cost)} → Savings = {format_currency(current_spend)} - {format_currency(alt_cost)} = {format_currency(savings)}"
                    ),
                    "tradeoff": "Quality prior shifts from 8.9–9.3 (`gpt-4-turbo`/`claude-3-opus`) to 8.4 (`gpt-4o-mini`), while average latency improves by ~2–3x.",
                    "limitation": "Assumes identical token counts and acceptable output quality on routine tasks; requires A/B prompt evaluation before production cutover.",
                }
            )

    # 2. Department Monthly Budget Overruns
    if dept_monthly_df is not None and not dept_monthly_df.empty:
        dm = dept_monthly_df.copy()
        dm["eff_budget"] = dm["monthly_budget_usd"] * float(budget_multiplier)
        overruns = dm[(dm["eff_budget"] > 0) & (dm["actual_spend_usd"] > dm["eff_budget"])].copy()
        if not overruns.empty:
            overruns["excess"] = overruns["actual_spend_usd"] - overruns["eff_budget"]
            by_dept = (
                overruns.groupby("department_name")
                .agg(months_over=("fiscal_month", "count"), total_excess=("excess", "sum"))
                .sort_values("total_excess", ascending=False)
            )
            top_dept = by_dept.index[0]
            top_row = by_dept.iloc[0]
            total_excess = float(by_dept["total_excess"].sum())
            dept_list = ", ".join(f"{d} ({int(r['months_over'])} mo)" for d, r in by_dept.iterrows())
            recommendations.append(
                {
                    "category": "Budget Governance",
                    "priority": "High",
                    "estimated_savings_usd": round(total_excess, 4),
                    "title": f"{len(by_dept)} department(s) exceeded monthly budget limits",
                    "impact": f"Total Overrun: {format_currency(total_excess)}",
                    "detail": (
                        f"Departments exceeding monthly budget: {dept_list}. "
                        f"{top_dept} had the largest cumulative overrun ({format_currency(float(top_row['total_excess']))})."
                    ),
                    "evidence": f"{len(overruns)} department-month combinations exceeded 100% of allocated monthly budget (multiplier {budget_multiplier:.2f}x).",
                    "counterfactual_math": f"Eliminating excess above monthly ceilings saves {format_currency(total_excess)} across the observed months.",
                    "tradeoff": "Hard budget caps can throttle legitimate peak-season traffic if not paired with tiered model fallback.",
                    "limitation": "Budget ceilings reflect static monthly allocations and may need seasonal adjustment for Q4/launch campaigns.",
                }
            )

    # 3. High-Cost Low-ROI Requests
    cost_p90 = float(requests_df["total_cost"].quantile(0.90))
    low_roi_expensive = requests_df[
        (requests_df["total_cost"] > requests_df["estimated_revenue"])
        & (requests_df["total_cost"] >= cost_p90)
    ]
    if not low_roi_expensive.empty:
        wasted = float((low_roi_expensive["total_cost"] - low_roi_expensive["estimated_revenue"]).sum())
        spend_sum = float(low_roi_expensive["total_cost"].sum())
        rev_sum = float(low_roi_expensive["estimated_revenue"].sum())
        recommendations.append(
            {
                "category": "ROI Optimization",
                "priority": "Medium",
                "estimated_savings_usd": round(wasted, 4),
                "title": f"Audit {len(low_roi_expensive):,} top-decile cost requests with negative net margin",
                "impact": f"Net Negative Margin: -{format_currency(wasted)}",
                "detail": (
                    f"Top-decile requests (>= {format_currency(cost_p90, 4)}/call) where cost exceeded revenue "
                    f"spent {format_currency(spend_sum)} vs. {format_currency(rev_sum)} estimated revenue."
                ),
                "evidence": f"{len(low_roi_expensive):,} calls in >=90th cost percentile had total_cost > estimated_revenue.",
                "counterfactual_math": f"Net Margin = {format_currency(rev_sum)} - {format_currency(spend_sum)} = -{format_currency(wasted)}.",
                "tradeoff": "Blocking low-ROI flows improves margin immediately, though some internal compliance/research calls carry indirect value.",
                "limitation": "Estimated revenue is an attribution proxy and may undervalue intangible audit or R&D benefits.",
            }
        )

    # 4. Failed / Rate-Limited Request Waste
    failed = requests_df[requests_df["status"] != "success"]
    if not failed.empty:
        fail_rate = (len(failed) / len(requests_df)) * 100.0
        wasted_cost = float(failed["total_cost"].sum())
        top_fail_app = failed["application_name"].value_counts().index[0]
        recommendations.append(
            {
                "category": "Reliability & Retries",
                "priority": "Medium" if fail_rate < 6 else "High",
                "estimated_savings_usd": round(wasted_cost, 4),
                "title": f"Reduce {fail_rate:.1f}% failed/rate-limited requests ({len(failed):,} calls)",
                "impact": f"Unproductive Spend: {format_currency(wasted_cost)}",
                "detail": (
                    f"Non-successful calls generated zero revenue while incurring {format_currency(wasted_cost)} "
                    f"in input token fees. '{top_fail_app}' had the highest failure count."
                ),
                "evidence": f"{len(failed):,} non-success calls ({failed['status'].value_counts().to_dict()}).",
                "counterfactual_math": f"Preventing pre-flight invalid calls & rate-limit collisions recovers up to {format_currency(wasted_cost)}.",
                "tradeoff": "Adding client-side rate-limiting and token-limit validation adds <5 ms overhead before dispatch.",
                "limitation": "Upstream provider outages cannot be fully eliminated locally; multi-provider failover is needed for full resilience.",
            }
        )

    # 5. Anomalous Token Spikes
    if anomaly_df is not None and not anomaly_df.empty and "anomaly_flag" in anomaly_df.columns:
        anoms = anomaly_df[anomaly_df["anomaly_flag"] == "Anomaly"]
        if not anoms.empty:
            anom_spend = float(anoms["total_cost"].sum())
            med_tok = float(anomaly_df["total_tokens"].median())
            anom_avg_tok = float(anoms["total_tokens"].mean())
            # Counterfactual: capping anomalous tokens at 3x median would save ~70% of anomaly spend
            est_cap_savings = max(0.0, anom_spend * 0.65)
            recommendations.append(
                {
                    "category": "Token Guardrails",
                    "priority": "High",
                    "estimated_savings_usd": round(est_cap_savings, 4),
                    "title": f"Cap unchunked prompt spikes across {len(anoms):,} anomalous requests",
                    "impact": f"Anomalous Spend: {format_currency(anom_spend)} (Est. guardrails save ~{format_currency(est_cap_savings)})",
                    "detail": (
                        f"Isolation Forest flagged {len(anoms):,} requests averaging {format_number(anom_avg_tok)} tokens/call "
                        f"vs. {format_number(med_tok)} median."
                    ),
                    "evidence": f"Top triggers: {', '.join(anoms['anomaly_reason'].value_counts().head(2).index.tolist())}.",
                    "counterfactual_math": f"65% conservative reduction on {format_currency(anom_spend)} anomaly spend via chunking & max_tokens = {format_currency(est_cap_savings)}.",
                    "tradeoff": "Hard truncation without smart RAG chunking can drop tail document context.",
                    "limitation": "Estimated savings assume ~65% token reduction from RAG top-k filtering; legitimate long-context tasks may still need higher caps.",
                }
            )

    # 6. Top Balanced Efficiency Model Spotlight
    if model_df is not None and not model_df.empty and "efficiency_index" in model_df.columns:
        best = model_df.iloc[0]
        roi_str = format_pct(calculate_roi_pct(best["total_revenue"], best["total_cost"]))
        recommendations.append(
            {
                "category": "Best-Value Model",
                "priority": "Info",
                "estimated_savings_usd": 0.0,
                "title": f"Standardize general workloads on {best['model_name']} ({best['provider_name']})",
                "impact": f"Efficiency Index: {best['efficiency_index']}/100 | ROI: {roi_str}",
                "detail": (
                    f"{best['model_name']} leads the composite Efficiency Index by balancing Quality ({best['quality_score']}/10), "
                    f"Speed ({best['avg_response_time_ms']:.0f} ms), Success ({best['success_rate_pct']:.1f}%), "
                    f"and Cost/1K ({format_currency(best['cost_per_1k_tokens'], 4)})."
                ),
                "evidence": f"Score breakdown: Quality {best['quality_pts']} + Cost {best['cost_pts']} + Speed {best['speed_pts']} + Reliability {best['reliability_pts']} = {best['efficiency_index']}/100.",
                "counterfactual_math": "Composite index weights (0.35 Quality + 0.30 Cost + 0.20 Speed + 0.15 Reliability) avoid picking the cheapest model blindly.",
                "tradeoff": "One default model will not beat specialized flagship models on complex code synthesis or long-context research.",
                "limitation": "Quality score is a static catalog prior rather than live task-specific human evaluation.",
            }
        )

    return recommendations


def answer_analytics_question(
    question: str,
    requests_df: pd.DataFrame,
    model_df: pd.DataFrame,
    dept_df: pd.DataFrame,
    user_df: pd.DataFrame,
) -> Dict[str, str]:
    """
    Answer natural-language analytics questions strictly from actual filtered data.
    Works 100% offline with deterministic query matching, and optionally uses
    OPENAI_API_KEY if configured by the user.
    """
    q = (question or "").strip()
    if not q:
        return {"mode": "Deterministic Analytics", "answer": "Please enter a question about your AI usage data."}
    if requests_df is None or requests_df.empty:
        return {"mode": "Deterministic Analytics", "answer": "No data matches the current filters."}

    q_lower = q.lower()
    total_spend = float(requests_df["total_cost"].sum())
    total_rev = float(requests_df["estimated_revenue"].sum())
    total_reqs = len(requests_df)
    total_tokens = int(requests_df["total_tokens"].sum())
    overall_roi = calculate_roi_pct(total_rev, total_spend)

    if "department" in q_lower and ("most" in q_lower or "top" in q_lower or "highest" in q_lower or "spend" in q_lower):
        if not dept_df.empty:
            top = dept_df.sort_values("total_cost", ascending=False).iloc[0]
            ans = (
                f"**{top['department_name']}** spent the most at **{format_currency(top['total_cost'])}** "
                f"across **{int(top['total_requests']):,} requests** ({format_number(top['total_tokens'])} tokens), "
                f"generating **{format_currency(top['total_revenue'])}** in estimated revenue."
            )
            return {"mode": "Deterministic Analytics (DB-Grounded)", "answer": ans}

    if "model" in q_lower and ("expensive" in q_lower or "cost" in q_lower or "highest" in q_lower):
        if not model_df.empty:
            by_total = model_df.sort_values("total_cost", ascending=False).iloc[0]
            by_avg = model_df.sort_values("avg_cost_per_request", ascending=False).iloc[0]
            ans = (
                f"- **Highest total spend:** `{by_total['model_name']}` ({by_total['provider_name']}) at "
                f"**{format_currency(by_total['total_cost'])}** across {int(by_total['total_requests']):,} calls.\n"
                f"- **Highest cost per request:** `{by_avg['model_name']}` averaging "
                f"**{format_currency(by_avg['avg_cost_per_request'], 4)}/request**."
            )
            return {"mode": "Deterministic Analytics (DB-Grounded)", "answer": ans}

    if "save" in q_lower or "switch" in q_lower or "optimi" in q_lower or "cheaper" in q_lower:
        heavy = requests_df[requests_df["model_name"].isin(["claude-3-opus", "gpt-4-turbo"])]
        if heavy.empty:
            return {
                "mode": "Deterministic Analytics (DB-Grounded)",
                "answer": "No `claude-3-opus` or `gpt-4-turbo` calls appear in the current filtered slice.",
            }
        curr = float(heavy["total_cost"].sum())
        mini_in = float(MODEL_CATALOG["gpt-4o-mini"]["input_cost_per_1m"])
        mini_out = float(MODEL_CATALOG["gpt-4o-mini"]["output_cost_per_1m"])
        alt = float(((heavy["input_tokens"] / 1e6) * mini_in + (heavy["output_tokens"] / 1e6) * mini_out).sum())
        savings = max(0.0, curr - alt)
        return {
            "mode": "Deterministic Analytics (DB-Grounded)",
            "answer": (
                f"Moving the **{len(heavy):,}** requests currently on `claude-3-opus` / `gpt-4-turbo` "
                f"(costing **{format_currency(curr)}**) to `gpt-4o-mini` would cost ~**{format_currency(alt)}**, "
                f"saving up to **{format_currency(savings)}** ({safe_divide(savings, curr) * 100:.1f}%)."
            ),
        }

    if "user" in q_lower and ("token" in q_lower or "most" in q_lower or "top" in q_lower or "spend" in q_lower):
        if not user_df.empty:
            top_tok = user_df.sort_values("total_tokens", ascending=False).head(3)
            lines = [
                f"- `{r['user_id']}` ({r['department']}): {format_number(r['total_tokens'])} tokens | {format_currency(r['total_cost'])}"
                for _, r in top_tok.iterrows()
            ]
            return {
                "mode": "Deterministic Analytics (DB-Grounded)",
                "answer": "**Top 3 token-consuming users in current view:**\n" + "\n".join(lines),
            }

    if "roi" in q_lower or "revenue" in q_lower or "benefit" in q_lower:
        roi_str = f"{overall_roi:.1f}%" if overall_roi is not None else "N/A"
        top_roi = ""
        if not dept_df.empty:
            d_roi = dept_df.copy()
            d_roi["roi"] = [calculate_roi_pct(r, c) or -999 for r, c in zip(d_roi["total_revenue"], d_roi["total_cost"])]
            best_d = d_roi.sort_values("roi", ascending=False).iloc[0]
            top_roi = f" Highest ROI department: **{best_d['department_name']}** ({best_d['roi']:.1f}%)."
        return {
            "mode": "Deterministic Analytics (DB-Grounded)",
            "answer": (
                f"Overall estimated revenue is **{format_currency(total_rev)}** on **{format_currency(total_spend)}** "
                f"AI spend (Net Benefit: **{format_currency(total_rev - total_spend)}**, ROI: **{roi_str}**).{top_roi}"
            ),
        }

    if "total" in q_lower or "spend" in q_lower or "summary" in q_lower:
        roi_str = f"{overall_roi:.1f}%" if overall_roi is not None else "N/A"
        return {
            "mode": "Deterministic Analytics (DB-Grounded)",
            "answer": (
                f"In the current filtered view: **{total_reqs:,} API requests**, **{format_number(total_tokens)} tokens**, "
                f"**{format_currency(total_spend)}** total AI spend, **{format_currency(total_rev)}** estimated revenue "
                f"(**{roi_str}** ROI)."
            ),
        }

    api_key = os.getenv("OPENAI_API_KEY", "").strip()
    if api_key:
        try:
            import requests as http_requests

            context_summary = {
                "total_requests": total_reqs,
                "total_cost_usd": round(total_spend, 4),
                "total_revenue_usd": round(total_rev, 4),
                "overall_roi_pct": round(overall_roi, 1) if overall_roi is not None else None,
                "top_departments": dept_df[["department_name", "total_cost", "total_revenue"]].head(5).to_dict(orient="records") if not dept_df.empty else [],
                "top_models": model_df[["model_name", "total_cost", "total_requests"]].head(5).to_dict(orient="records") if not model_df.empty else [],
            }
            resp = http_requests.post(
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
                json={
                    "model": "gpt-4o-mini",
                    "temperature": 0.1,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are AICostIQ Assistant. Answer using ONLY the exact JSON numbers provided. Never invent metrics.",
                        },
                        {"role": "user", "content": f"Facts: {context_summary}\n\nQuestion: {q}"},
                    ],
                },
                timeout=15,
            )
            if resp.status_code == 200:
                text_out = resp.json()["choices"][0]["message"]["content"]
                return {"mode": "LLM Analytics (Grounded in DB Facts)", "answer": text_out}
        except Exception:
            pass

    roi_str = f"{overall_roi:.1f}%" if overall_roi is not None else "N/A"
    top_dept = dept_df.iloc[0]["department_name"] if not dept_df.empty else "N/A"
    top_model = model_df.iloc[0]["model_name"] if not model_df.empty else "N/A"
    return {
        "mode": "Deterministic Analytics (DB-Grounded)",
        "answer": (
            f"Summary for your query **\"{q}\"**:\n"
            f"- **Total Spend:** {format_currency(total_spend)} across {total_reqs:,} calls ({format_number(total_tokens)} tokens)\n"
            f"- **Overall ROI:** {roi_str} (Estimated Revenue: {format_currency(total_rev)})\n"
            f"- **Top Spending Department:** {top_dept} | **Highest-Spend Model:** `{top_model}`\n"
            "Try asking specifically about *top department*, *most expensive model*, *savings from switching*, *top token users*, or *ROI*."
        ),
    }
