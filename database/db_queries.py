"""
AICostIQ Parameterized SQL Query Layer.

Executes dynamic, SQL-injection-safe analytical queries against PostgreSQL
or SQLite for all dashboard KPIs, charts, tables, ML inputs, and exports.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from sqlalchemy import bindparam, text
from sqlalchemy.engine import Engine


@dataclass
class DashboardFilters:
    """Global sidebar filters applied across dashboard SQL queries."""

    start_date: str
    end_date: str
    departments: List[str]
    providers: List[str]
    models: List[str]
    statuses: List[str]


def _month_expr(dialect_name: str, col: str = "r.timestamp") -> str:
    if dialect_name == "postgresql":
        return f"TO_CHAR({col}, 'YYYY-MM')"
    return f"strftime('%Y-%m', {col})"


def _date_expr(dialect_name: str, col: str = "r.timestamp") -> str:
    if dialect_name == "postgresql":
        return f"TO_CHAR({col}, 'YYYY-MM-DD')"
    return f"strftime('%Y-%m-%d', {col})"


def _week_expr(dialect_name: str, col: str = "r.timestamp") -> str:
    if dialect_name == "postgresql":
        return f"TO_CHAR(DATE_TRUNC('week', {col}), 'YYYY-MM-DD')"
    # Monday-anchored ISO-like week start in SQLite
    return f"date({col}, 'weekday 0', '-6 days')"


def _build_where_clause(filters: Optional[DashboardFilters]) -> Tuple[str, Dict[str, Any], List[Any]]:
    """Build a parameterized WHERE clause and expanding bindparams for SQLAlchemy."""
    if filters is None:
        return "WHERE 1=1", {}, []

    clauses = ["r.timestamp >= :start_ts", "r.timestamp <= :end_ts"]
    params: Dict[str, Any] = {
        "start_ts": f"{filters.start_date} 00:00:00",
        "end_ts": f"{filters.end_date} 23:59:59",
    }
    expanding: List[Any] = []

    if filters.departments:
        clauses.append("d.department_name IN :departments")
        params["departments"] = list(filters.departments)
        expanding.append(bindparam("departments", expanding=True))
    else:
        clauses.append("1=0")

    if filters.providers:
        clauses.append("p.provider_name IN :providers")
        params["providers"] = list(filters.providers)
        expanding.append(bindparam("providers", expanding=True))
    else:
        clauses.append("1=0")

    if filters.models:
        clauses.append("m.model_name IN :models")
        params["models"] = list(filters.models)
        expanding.append(bindparam("models", expanding=True))
    else:
        clauses.append("1=0")

    if filters.statuses:
        clauses.append("r.status IN :statuses")
        params["statuses"] = list(filters.statuses)
        expanding.append(bindparam("statuses", expanding=True))
    else:
        clauses.append("1=0")

    return "WHERE " + " AND ".join(clauses), params, expanding


def _run_query(
    engine: Engine,
    sql: str,
    params: Optional[Dict[str, Any]] = None,
    expanding: Optional[List[Any]] = None,
) -> pd.DataFrame:
    """Execute a SQL text query with optional expanding bind parameters."""
    stmt = text(sql)
    if expanding:
        stmt = stmt.bindparams(*expanding)
    with engine.connect() as conn:
        return pd.read_sql_query(stmt, conn, params=params or {})


def get_filter_options(engine: Engine) -> Dict[str, Any]:
    """Fetch available date bounds and categorical filter values from the database."""
    bounds = _run_query(
        engine,
        "SELECT MIN(timestamp) AS min_ts, MAX(timestamp) AS max_ts FROM api_requests",
    )
    depts = _run_query(
        engine, "SELECT department_name FROM departments ORDER BY department_name"
    )["department_name"].tolist()
    providers = _run_query(
        engine, "SELECT provider_name FROM ai_providers ORDER BY provider_name"
    )["provider_name"].tolist()
    models = _run_query(
        engine, "SELECT model_name FROM ai_models ORDER BY model_name"
    )["model_name"].tolist()
    statuses = _run_query(
        engine, "SELECT DISTINCT status FROM api_requests ORDER BY status"
    )["status"].tolist()

    min_ts = pd.to_datetime(bounds.loc[0, "min_ts"]) if not bounds.empty and bounds.loc[0, "min_ts"] else pd.Timestamp("2026-06-01")
    max_ts = pd.to_datetime(bounds.loc[0, "max_ts"]) if not bounds.empty and bounds.loc[0, "max_ts"] else pd.Timestamp("2026-11-30")

    return {
        "min_date": min_ts.date(),
        "max_date": max_ts.date(),
        "departments": depts,
        "providers": providers,
        "models": models,
        "statuses": statuses,
    }


def query_executive_kpis(engine: Engine, filters: Optional[DashboardFilters]) -> Dict[str, float]:
    """Query aggregate executive KPIs directly from the database."""
    where_sql, params, expanding = _build_where_clause(filters)
    sql = f"""
        SELECT
            COALESCE(SUM(r.total_cost), 0) AS total_cost,
            COUNT(*) AS total_requests,
            COALESCE(SUM(r.total_tokens), 0) AS total_tokens,
            COALESCE(AVG(r.total_cost), 0) AS avg_cost_per_request,
            COALESCE(AVG(r.response_time_ms), 0) AS avg_response_time_ms,
            COALESCE(SUM(r.estimated_revenue), 0) AS total_revenue,
            SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END) AS success_requests,
            SUM(CASE WHEN r.status <> 'success' THEN 1 ELSE 0 END) AS failed_requests
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
    """
    df = _run_query(engine, sql, params, expanding)
    if df.empty:
        return {
            "total_cost": 0.0,
            "total_requests": 0,
            "total_tokens": 0,
            "avg_cost_per_request": 0.0,
            "avg_response_time_ms": 0.0,
            "total_revenue": 0.0,
            "success_requests": 0,
            "failed_requests": 0,
        }
    row = df.iloc[0]
    return {
        "total_cost": float(row["total_cost"] or 0.0),
        "total_requests": int(row["total_requests"] or 0),
        "total_tokens": int(row["total_tokens"] or 0),
        "avg_cost_per_request": float(row["avg_cost_per_request"] or 0.0),
        "avg_response_time_ms": float(row["avg_response_time_ms"] or 0.0),
        "total_revenue": float(row["total_revenue"] or 0.0),
        "success_requests": int(row["success_requests"] or 0),
        "failed_requests": int(row["failed_requests"] or 0),
    }


def query_monthly_trends(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query monthly spending, request counts, tokens, and revenue."""
    where_sql, params, expanding = _build_where_clause(filters)
    m_expr = _month_expr(engine.dialect.name)
    sql = f"""
        SELECT
            {m_expr} AS fiscal_month,
            COUNT(*) AS total_requests,
            SUM(r.input_tokens) AS input_tokens,
            SUM(r.output_tokens) AS output_tokens,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(SUM(r.total_cost), 4) AS total_cost,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue,
            ROUND(AVG(r.response_time_ms), 1) AS avg_response_time_ms
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY {m_expr}
        ORDER BY fiscal_month
    """
    return _run_query(engine, sql, params, expanding)


def query_daily_usage(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query daily API usage, spend, tokens, revenue, and failures."""
    where_sql, params, expanding = _build_where_clause(filters)
    d_expr = _date_expr(engine.dialect.name)
    sql = f"""
        SELECT
            {d_expr} AS request_date,
            COUNT(*) AS total_requests,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(SUM(r.total_cost), 6) AS total_cost,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue,
            SUM(CASE WHEN r.status <> 'success' THEN 1 ELSE 0 END) AS failed_requests
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY {d_expr}
        ORDER BY request_date
    """
    return _run_query(engine, sql, params, expanding)


def query_weekly_spending(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query weekly expenditure and token volume."""
    where_sql, params, expanding = _build_where_clause(filters)
    w_expr = _week_expr(engine.dialect.name)
    sql = f"""
        SELECT
            {w_expr} AS week_start,
            COUNT(*) AS total_requests,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(SUM(r.total_cost), 4) AS total_cost,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY {w_expr}
        ORDER BY week_start
    """
    return _run_query(engine, sql, params, expanding)


def query_provider_summary(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query provider-wise expenditure, volume, and latency."""
    where_sql, params, expanding = _build_where_clause(filters)
    sql = f"""
        SELECT
            p.provider_name,
            COUNT(*) AS total_requests,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(SUM(r.total_cost), 4) AS total_cost,
            ROUND(AVG(r.response_time_ms), 1) AS avg_response_time_ms,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY p.provider_name
        ORDER BY total_cost DESC
    """
    return _run_query(engine, sql, params, expanding)


def query_model_analytics(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query model-wise performance, pricing, token usage, latency, and revenue."""
    where_sql, params, expanding = _build_where_clause(filters)
    sql = f"""
        SELECT
            m.model_name,
            p.provider_name,
            m.quality_tier,
            m.quality_score,
            m.input_cost_per_1m,
            m.output_cost_per_1m,
            COUNT(*) AS total_requests,
            SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END) AS success_requests,
            SUM(r.input_tokens) AS input_tokens,
            SUM(r.output_tokens) AS output_tokens,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(AVG(r.total_tokens), 1) AS avg_tokens_per_request,
            ROUND(SUM(r.total_cost), 4) AS total_cost,
            ROUND(AVG(r.total_cost), 6) AS avg_cost_per_request,
            ROUND(AVG(r.response_time_ms), 1) AS avg_response_time_ms,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY
            m.model_name, p.provider_name, m.quality_tier, m.quality_score,
            m.input_cost_per_1m, m.output_cost_per_1m
        ORDER BY total_cost DESC
    """
    return _run_query(engine, sql, params, expanding)


def query_department_analytics(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query department-wise spend, volume, revenue, and allocated budgets for filtered months."""
    where_sql, params, expanding = _build_where_clause(filters)
    m_expr = _month_expr(engine.dialect.name)
    sql = f"""
        WITH filtered_requests AS (
            SELECT
                r.department_id,
                d.department_name,
                d.cost_center_code,
                {m_expr} AS fiscal_month,
                r.total_tokens,
                r.total_cost,
                r.estimated_revenue,
                r.response_time_ms,
                r.status
            FROM api_requests r
            JOIN departments d ON r.department_id = d.department_id
            JOIN ai_providers p ON r.provider_id = p.provider_id
            JOIN ai_models m ON r.model_id = m.model_id
            {where_sql}
        ),
        active_months AS (
            SELECT DISTINCT fiscal_month FROM filtered_requests
        ),
        dept_budgets AS (
            SELECT
                b.department_id,
                COALESCE(SUM(b.monthly_budget_usd), 0) AS total_budget_usd
            FROM budgets b
            JOIN active_months am ON b.fiscal_month = am.fiscal_month
            GROUP BY b.department_id
        )
        SELECT
            fr.department_name,
            fr.cost_center_code,
            COUNT(*) AS total_requests,
            SUM(fr.total_tokens) AS total_tokens,
            ROUND(SUM(fr.total_cost), 4) AS total_cost,
            ROUND(AVG(fr.total_cost), 6) AS avg_request_cost,
            ROUND(SUM(fr.estimated_revenue), 4) AS total_revenue,
            ROUND(AVG(fr.response_time_ms), 1) AS avg_response_time_ms,
            SUM(CASE WHEN fr.status <> 'success' THEN 1 ELSE 0 END) AS failed_requests,
            COALESCE(db.total_budget_usd, 0) AS allocated_budget_usd
        FROM filtered_requests fr
        LEFT JOIN dept_budgets db ON fr.department_id = db.department_id
        GROUP BY fr.department_id, fr.department_name, fr.cost_center_code, db.total_budget_usd
        ORDER BY total_cost DESC
    """
    return _run_query(engine, sql, params, expanding)


def query_department_monthly_budgets(
    engine: Engine, filters: Optional[DashboardFilters]
) -> pd.DataFrame:
    """Query month-by-month department spend compared against `budgets` table."""
    where_sql, params, expanding = _build_where_clause(filters)
    m_expr = _month_expr(engine.dialect.name)
    sql = f"""
        WITH monthly_spend AS (
            SELECT
                r.department_id,
                d.department_name,
                {m_expr} AS fiscal_month,
                COUNT(*) AS total_requests,
                ROUND(SUM(r.total_cost), 4) AS actual_spend_usd,
                ROUND(SUM(r.estimated_revenue), 4) AS estimated_revenue_usd
            FROM api_requests r
            JOIN departments d ON r.department_id = d.department_id
            JOIN ai_providers p ON r.provider_id = p.provider_id
            JOIN ai_models m ON r.model_id = m.model_id
            {where_sql}
            GROUP BY r.department_id, d.department_name, {m_expr}
        )
        SELECT
            ms.fiscal_month,
            ms.department_name,
            ms.total_requests,
            ms.actual_spend_usd,
            COALESCE(b.monthly_budget_usd, 0) AS monthly_budget_usd,
            COALESCE(b.alert_threshold_pct, 85.0) AS alert_threshold_pct,
            ms.estimated_revenue_usd
        FROM monthly_spend ms
        LEFT JOIN budgets b
            ON ms.department_id = b.department_id AND ms.fiscal_month = b.fiscal_month
        ORDER BY ms.fiscal_month, ms.actual_spend_usd DESC
    """
    return _run_query(engine, sql, params, expanding)


def query_top_cost_requests(
    engine: Engine, filters: Optional[DashboardFilters], limit: int = 50
) -> pd.DataFrame:
    """Query highest-cost individual API requests from the database."""
    where_sql, params, expanding = _build_where_clause(filters)
    params["row_limit"] = int(limit)
    sql = f"""
        SELECT
            r.request_id,
            r.timestamp,
            r.user_id,
            d.department_name AS department,
            r.team,
            r.application_name,
            p.provider_name AS provider,
            m.model_name,
            r.request_type,
            r.input_tokens,
            r.output_tokens,
            r.total_tokens,
            r.total_cost,
            r.response_time_ms,
            r.status,
            r.business_value,
            r.estimated_revenue
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        ORDER BY r.total_cost DESC
        LIMIT :row_limit
    """
    return _run_query(engine, sql, params, expanding)


def query_user_analytics(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query user-level consumption, cost, latency, and estimated revenue."""
    where_sql, params, expanding = _build_where_clause(filters)
    sql = f"""
        SELECT
            r.user_id,
            d.department_name AS department,
            u.team,
            u.country,
            COUNT(*) AS total_requests,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(AVG(r.total_tokens), 1) AS avg_tokens_per_request,
            ROUND(SUM(r.total_cost), 4) AS total_cost,
            ROUND(AVG(r.total_cost), 6) AS avg_cost_per_request,
            ROUND(AVG(r.response_time_ms), 1) AS avg_response_time_ms,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue,
            SUM(CASE WHEN r.status <> 'success' THEN 1 ELSE 0 END) AS failed_requests
        FROM api_requests r
        JOIN users u ON r.user_id = u.user_id
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY r.user_id, d.department_name, u.team, u.country
        ORDER BY total_cost DESC
    """
    return _run_query(engine, sql, params, expanding)


def query_filtered_requests(engine: Engine, filters: Optional[DashboardFilters]) -> pd.DataFrame:
    """Query full denormalized request records for ML models, anomaly tables, and exports."""
    where_sql, params, expanding = _build_where_clause(filters)
    sql = f"""
        SELECT
            r.request_id,
            r.timestamp,
            r.user_id,
            d.department_name AS department,
            r.team,
            r.application_name,
            p.provider_name AS provider,
            m.model_name,
            m.quality_tier,
            m.quality_score,
            r.request_type,
            r.input_tokens,
            r.output_tokens,
            r.total_tokens,
            r.input_cost,
            r.output_cost,
            r.total_cost,
            r.response_time_ms,
            r.status,
            r.country,
            r.business_value,
            r.estimated_revenue
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        ORDER BY r.timestamp
    """
    df = _run_query(engine, sql, params, expanding)
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def query_workload_model_comparison(
    engine: Engine, filters: Optional[DashboardFilters]
) -> pd.DataFrame:
    """Query model performance segmented by request_type for apples-to-apples workload comparison."""
    where_sql, params, expanding = _build_where_clause(filters)
    sql = f"""
        SELECT
            r.request_type,
            m.model_name,
            p.provider_name,
            m.quality_score,
            COUNT(*) AS total_requests,
            SUM(r.total_tokens) AS total_tokens,
            ROUND(AVG(r.total_tokens), 1) AS avg_tokens,
            ROUND(SUM(r.total_cost), 4) AS total_cost,
            ROUND(AVG(r.total_cost), 6) AS avg_cost_per_request,
            ROUND(AVG(r.response_time_ms), 1) AS avg_response_time_ms,
            SUM(CASE WHEN r.status = 'success' THEN 1 ELSE 0 END) AS success_requests,
            ROUND(SUM(r.estimated_revenue), 4) AS total_revenue
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        JOIN ai_providers p ON r.provider_id = p.provider_id
        JOIN ai_models m ON r.model_id = m.model_id
        {where_sql}
        GROUP BY r.request_type, m.model_name, p.provider_name, m.quality_score
        HAVING COUNT(*) >= 10
        ORDER BY r.request_type, avg_cost_per_request ASC
    """
    return _run_query(engine, sql, params, expanding)

