"""
AICostIQ Algorithm Evaluation Runner.

Executes quantitative benchmarks against the live database for:
1. Isolation Forest Anomaly Detection (sensitivity sweep & labeled injection metrics)
2. Cost Forecasting (7-Day MA vs. Ridge vs. Holt-Winters chronological holdout)
3. K-Means Usage Segmentation (Silhouette Score & Inertia across K=2..6)
4. Model Comparison & Explainable Cost Optimization counterfactuals
"""

from __future__ import annotations

import json
from typing import Any, Dict

from analysis.insights import (
    compare_models_by_workload,
    enrich_model_metrics,
    generate_recommendations,
)
from database.db_connection import get_engine
from database.db_queries import (
    DashboardFilters,
    get_filter_options,
    query_daily_usage,
    query_department_monthly_budgets,
    query_filtered_requests,
    query_model_analytics,
    query_user_analytics,
    query_workload_model_comparison,
)
from ml.anomaly_detection import detect_anomalies, evaluate_anomaly_detector
from ml.clustering import evaluate_clustering
from ml.forecasting import forecast_daily_spend


def run_full_evaluation() -> Dict[str, Any]:
    """Run all algorithm evaluations on the active AICostIQ database."""
    engine, db_info = get_engine()
    opts = get_filter_options(engine)
    filters = DashboardFilters(
        start_date=opts["min_date"].strftime("%Y-%m-%d"),
        end_date=opts["max_date"].strftime("%Y-%m-%d"),
        departments=opts["departments"],
        providers=opts["providers"],
        models=opts["models"],
        statuses=opts["statuses"],
    )

    req_df = query_filtered_requests(engine, filters)
    daily_df = query_daily_usage(engine, filters)
    model_df = enrich_model_metrics(query_model_analytics(engine, filters))
    workload_df = compare_models_by_workload(query_workload_model_comparison(engine, filters))
    dept_monthly_df = query_department_monthly_budgets(engine, filters)
    user_df = query_user_analytics(engine, filters)

    # 1. Anomaly Detection
    anom_df, anom_summary = detect_anomalies(req_df, contamination=0.02)
    anom_eval = evaluate_anomaly_detector(req_df)

    # 2. Cost Forecasting (30-day horizon, chronological 80/20 split)
    fc_res = forecast_daily_spend(daily_df, horizon_days=30)

    # 3. User Clustering
    cl_eval = evaluate_clustering(user_df)

    # 4. Explainable Cost Optimization
    recs = generate_recommendations(req_df, model_df, dept_monthly_df, anom_df)

    engine.dispose()

    return {
        "db_backend": db_info["backend"],
        "records_evaluated": len(req_df),
        "anomaly_detection": {
            "live_summary": anom_summary,
            "benchmark_metrics": anom_eval["benchmark_metrics"],
            "sensitivity_table": anom_eval["sensitivity_df"].to_dict(orient="records"),
        },
        "forecasting": {
            "metrics": fc_res["metrics"],
            "model_comparison": fc_res["comparison_df"].to_dict(orient="records"),
            "predicted_30d_total_usd": fc_res["predicted_total_usd"],
        },
        "clustering": {
            "recommended_k": cl_eval["recommended_k"],
            "evaluation_table": cl_eval["evaluation_df"].to_dict(orient="records"),
        },
        "model_efficiency_top3": model_df[
            ["model_name", "provider_name", "efficiency_index", "cost_per_1k_tokens", "quality_score", "roi_pct"]
        ]
        .head(3)
        .to_dict(orient="records"),
        "workload_pairs_evaluated": len(workload_df),
        "recommendations_summary": [
            {
                "category": r["category"],
                "priority": r["priority"],
                "title": r["title"],
                "estimated_savings_usd": r["estimated_savings_usd"],
                "counterfactual_math": r["counterfactual_math"],
            }
            for r in recs
        ],
    }


if __name__ == "__main__":
    results = run_full_evaluation()
    print(json.dumps(results, indent=2, default=str))
