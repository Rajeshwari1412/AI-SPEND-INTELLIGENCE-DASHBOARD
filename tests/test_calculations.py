"""Tests for DB queries, ROI calculations, ML evaluations, explainable optimization, and UI modules."""

from __future__ import annotations

import pandas as pd
import pytest

from analysis.insights import (
    answer_analytics_question,
    compare_models_by_workload,
    enrich_department_metrics,
    enrich_model_metrics,
    generate_recommendations,
)
from database.db_connection import get_engine
from database.db_queries import (
    DashboardFilters,
    get_filter_options,
    query_daily_usage,
    query_department_analytics,
    query_department_monthly_budgets,
    query_executive_kpis,
    query_filtered_requests,
    query_model_analytics,
    query_user_analytics,
    query_workload_model_comparison,
)
from etl.load import load_to_database
from etl.transform import transform_dataset
from ml.anomaly_detection import detect_anomalies, evaluate_anomaly_detector
from ml.clustering import evaluate_clustering, segment_users
from ml.forecasting import forecast_daily_spend
from utils.data_generator import generate_synthetic_dataset
from utils.helpers import calculate_roi_pct, safe_divide


def test_zero_cost_roi_and_safe_divide():
    assert safe_divide(10, 0, default=-1.0) == -1.0
    assert calculate_roi_pct(100.0, 0.0) is None
    assert calculate_roi_pct(200.0, 100.0) == pytest.approx(100.0)


def test_transform_cleans_dirty_records(tmp_path):
    df = generate_synthetic_dataset(n_records=40, seed=11, output_path=None)
    dirty = pd.concat([df, df.iloc[[0, 1]]], ignore_index=True)
    dirty.loc[0, "input_tokens"] = -50
    dirty.loc[2, "status"] = "UNKNOWN_STATE"

    clean_path = tmp_path / "clean.csv"
    clean_df, summary = transform_dataset(dirty, save_clean_path=clean_path)

    assert clean_path.exists()
    assert summary["duplicates_removed"] == 2
    assert len(clean_df) == 40
    assert (clean_df["input_tokens"] >= 0).all()
    assert set(clean_df["status"].unique()).issubset({"success", "failed", "rate_limited", "timeout"})
    assert "cost_per_1k_tokens" in clean_df.columns


def test_db_queries_ml_evaluations_and_explainable_optimization(tmp_path):
    db_file = tmp_path / "analytics_test.db"
    engine, _ = get_engine(sqlite_path=db_file)
    df = generate_synthetic_dataset(n_records=600, seed=42, output_path=None)
    load_to_database(df, engine=engine)

    opts = get_filter_options(engine)
    filters = DashboardFilters(
        start_date=opts["min_date"].strftime("%Y-%m-%d"),
        end_date=opts["max_date"].strftime("%Y-%m-%d"),
        departments=opts["departments"],
        providers=opts["providers"],
        models=opts["models"],
        statuses=opts["statuses"],
    )

    kpis = query_executive_kpis(engine, filters)
    assert kpis["total_requests"] == 600
    assert kpis["total_cost"] > 0

    model_df = enrich_model_metrics(query_model_analytics(engine, filters))
    assert not model_df.empty
    for col in ("efficiency_index", "quality_pts", "cost_pts", "speed_pts", "reliability_pts"):
        assert col in model_df.columns

    workload_df = compare_models_by_workload(query_workload_model_comparison(engine, filters))
    assert not workload_df.empty
    assert "cost_vs_cheapest_peer_x" in workload_df.columns

    dept_df = enrich_department_metrics(query_department_analytics(engine, filters))
    assert not dept_df.empty
    assert "budget_utilization_pct" in dept_df.columns

    # 3-Model Chronological Forecasting Comparison
    daily_df = query_daily_usage(engine, filters)
    fc = forecast_daily_spend(daily_df, horizon_days=14)
    assert "error" not in fc
    assert len(fc["forecast_df"]) == 14
    assert len(fc["comparison_df"]) == 3
    assert "limitations" in fc and len(fc["limitations"]) >= 3
    assert fc["metrics"]["hw_mae"] >= 0
    assert fc["metrics"]["ridge_mae"] >= 0

    # Isolation Forest + Z-Score Explainability + Benchmark Evaluation
    req_df = query_filtered_requests(engine, filters)
    anom_df, anom_summary = detect_anomalies(req_df, contamination=0.03)
    assert anom_summary["anomaly_count"] > 0
    assert "anomaly_score" in anom_df.columns
    assert "feature_drivers" in anom_df.columns

    anom_eval = evaluate_anomaly_detector(req_df)
    assert "benchmark_metrics" in anom_eval
    assert 0.0 <= anom_eval["benchmark_metrics"]["roc_auc"] <= 1.0
    assert len(anom_eval["limitations"]) >= 3

    # K-Means Clustering + Silhouette Evaluation
    user_df = query_user_analytics(engine, filters)
    clustered_df, cluster_summary = segment_users(user_df, n_clusters=4)
    assert "segment_name" in clustered_df.columns
    assert not cluster_summary.empty

    cl_eval = evaluate_clustering(user_df)
    assert "evaluation_df" in cl_eval
    assert cl_eval["recommended_k"] >= 2

    # Explainable Cost Optimization Recommendations
    dept_monthly = query_department_monthly_budgets(engine, filters)
    recs = generate_recommendations(req_df, model_df, dept_monthly, anom_df)
    assert len(recs) >= 1
    for rec in recs:
        assert "evidence" in rec
        assert "counterfactual_math" in rec
        assert "tradeoff" in rec
        assert "limitation" in rec

    qa = answer_analytics_question(
        "Which department spent the most?", req_df, model_df, dept_df, user_df
    )
    assert "spent the most" in qa["answer"]
    engine.dispose()


def test_dashboard_modules_import_and_syntax_clean():
    """Verify all 10 dashboard page modules import cleanly without syntax warnings or errors."""
    import dashboard.anomaly_dashboard
    import dashboard.cost_intelligence
    import dashboard.department_analytics
    import dashboard.forecasting_dashboard
    import dashboard.model_analytics
    import dashboard.overview
    import dashboard.recommendations
    import dashboard.roi_dashboard
    import dashboard.upload_center
    import dashboard.user_analytics

    assert callable(dashboard.overview.render_overview)
    assert callable(dashboard.model_analytics.render_model_analytics)
    assert callable(dashboard.department_analytics.render_department_analytics)
    assert callable(dashboard.cost_intelligence.render_cost_intelligence)
    assert callable(dashboard.user_analytics.render_user_analytics)
    assert callable(dashboard.anomaly_dashboard.render_anomaly_dashboard)
    assert callable(dashboard.forecasting_dashboard.render_forecasting_dashboard)
    assert callable(dashboard.roi_dashboard.render_roi_dashboard)
    assert callable(dashboard.recommendations.render_recommendations)
    assert callable(dashboard.upload_center.render_upload_center)
