"""
AICostIQ Database Loader Module (Load Stage of ETL).

Populates normalized dimension tables (ai_providers, ai_models, departments,
users, budgets) and loads API request records into `api_requests` idempotently
without inserting duplicate request_id rows.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import pandas as pd
from sqlalchemy import text
from sqlalchemy.engine import Engine

from config import DEPARTMENT_CONFIG, MODEL_CATALOG, PROVIDERS_CATALOG
from database.db_connection import execute_schema, get_engine, get_table_counts


def _upsert_providers(conn, providers_needed: List[str]) -> Dict[str, int]:
    """Ensure all providers exist in `ai_providers` and return {provider_name: provider_id}."""
    existing = dict(
        conn.execute(text("SELECT provider_name, provider_id FROM ai_providers")).fetchall()
    )
    next_id = max(existing.values(), default=0) + 1

    for p_name in sorted(set(providers_needed)):
        if p_name not in existing:
            meta = PROVIDERS_CATALOG.get(
                p_name, {"website": "https://unknown.local", "support_tier": "Standard"}
            )
            conn.execute(
                text(
                    "INSERT INTO ai_providers (provider_id, provider_name, website, support_tier) "
                    "VALUES (:pid, :pname, :website, :tier)"
                ),
                {
                    "pid": next_id,
                    "pname": p_name,
                    "website": meta["website"],
                    "tier": meta["support_tier"],
                },
            )
            existing[p_name] = next_id
            next_id += 1
    return existing


def _upsert_models(conn, df: pd.DataFrame, provider_map: Dict[str, int]) -> Dict[str, int]:
    """Ensure all models exist in `ai_models` and return {model_name: model_id}."""
    existing = dict(conn.execute(text("SELECT model_name, model_id FROM ai_models")).fetchall())
    next_id = max(existing.values(), default=0) + 1

    model_pairs = df[["model_name", "provider"]].drop_duplicates().sort_values("model_name")
    for _, row in model_pairs.iterrows():
        m_name = str(row["model_name"])
        p_name = str(row["provider"])
        if m_name not in existing:
            meta = MODEL_CATALOG.get(
                m_name,
                {
                    "input_cost_per_1m": 1.0,
                    "output_cost_per_1m": 3.0,
                    "context_window": 32000,
                    "quality_tier": "Custom",
                    "quality_score": 8.0,
                },
            )
            conn.execute(
                text(
                    "INSERT INTO ai_models "
                    "(model_id, provider_id, model_name, input_cost_per_1m, output_cost_per_1m, "
                    "context_window, quality_tier, quality_score) "
                    "VALUES (:mid, :pid, :mname, :in_cost, :out_cost, :ctx, :qtier, :qscore)"
                ),
                {
                    "mid": next_id,
                    "pid": provider_map[p_name],
                    "mname": m_name,
                    "in_cost": float(meta["input_cost_per_1m"]),
                    "out_cost": float(meta["output_cost_per_1m"]),
                    "ctx": int(meta["context_window"]),
                    "qtier": str(meta["quality_tier"]),
                    "qscore": float(meta.get("quality_score", 8.0)),
                },
            )
            existing[m_name] = next_id
            next_id += 1
    return existing


def _upsert_departments(conn, departments_needed: List[str]) -> Dict[str, int]:
    """Ensure all departments exist in `departments` and return {department_name: department_id}."""
    existing = dict(
        conn.execute(text("SELECT department_name, department_id FROM departments")).fetchall()
    )
    next_id = max(existing.values(), default=0) + 1

    for d_name in sorted(set(departments_needed)):
        if d_name not in existing:
            meta = DEPARTMENT_CONFIG.get(
                d_name,
                {
                    "cost_center_code": f"CC-{d_name[:3].upper()}-999",
                    "head_name": "Department Lead",
                },
            )
            conn.execute(
                text(
                    "INSERT INTO departments (department_id, department_name, cost_center_code, head_name) "
                    "VALUES (:did, :dname, :cc, :head)"
                ),
                {
                    "did": next_id,
                    "dname": d_name,
                    "cc": meta["cost_center_code"],
                    "head": meta["head_name"],
                },
            )
            existing[d_name] = next_id
            next_id += 1
    return existing


def _upsert_users(conn, df: pd.DataFrame, dept_map: Dict[str, int]) -> None:
    """Insert any unseen users into `users` table."""
    existing_users = {
        row[0] for row in conn.execute(text("SELECT user_id FROM users")).fetchall()
    }
    user_rows = (
        df[["user_id", "department", "team", "country"]]
        .drop_duplicates(subset=["user_id"])
        .to_dict(orient="records")
    )
    to_insert = []
    for u in user_rows:
        uid = str(u["user_id"])
        if uid not in existing_users:
            to_insert.append(
                {
                    "user_id": uid,
                    "department_id": dept_map[str(u["department"])],
                    "team": str(u["team"]),
                    "role": "AI Platform User",
                    "country": str(u["country"]),
                    "is_active": True,
                }
            )
    if to_insert:
        conn.execute(
            text(
                "INSERT INTO users (user_id, department_id, team, role, country, is_active) "
                "VALUES (:user_id, :department_id, :team, :role, :country, :is_active)"
            ),
            to_insert,
        )


def _upsert_budgets(conn, df: pd.DataFrame, dept_map: Dict[str, int]) -> None:
    """Populate monthly department budgets for every (department, fiscal_month) present."""
    existing_pairs = {
        (row[0], row[1])
        for row in conn.execute(text("SELECT department_id, fiscal_month FROM budgets")).fetchall()
    }
    max_id = conn.execute(text("SELECT COALESCE(MAX(budget_id), 0) FROM budgets")).scalar_one()
    next_id = int(max_id) + 1

    months = sorted(pd.to_datetime(df["timestamp"]).dt.strftime("%Y-%m").unique())
    to_insert = []
    for d_name, d_id in dept_map.items():
        monthly_budget = float(
            DEPARTMENT_CONFIG.get(d_name, {}).get("monthly_budget_usd", 150.0)
        )
        for month in months:
            if (d_id, month) not in existing_pairs:
                to_insert.append(
                    {
                        "budget_id": next_id,
                        "department_id": d_id,
                        "fiscal_month": month,
                        "monthly_budget_usd": monthly_budget,
                        "alert_threshold_pct": 85.0,
                    }
                )
                next_id += 1
    if to_insert:
        conn.execute(
            text(
                "INSERT INTO budgets "
                "(budget_id, department_id, fiscal_month, monthly_budget_usd, alert_threshold_pct) "
                "VALUES (:budget_id, :department_id, :fiscal_month, :monthly_budget_usd, :alert_threshold_pct)"
            ),
            to_insert,
        )


def load_to_database(
    df: pd.DataFrame,
    engine: Optional[Engine] = None,
    chunk_size: int = 1000,
) -> Dict[str, Any]:
    """
    Create schema if needed and load DataFrame records into the database idempotently.

    Args:
        df: Validated AI API usage DataFrame.
        engine: Optional pre-created SQLAlchemy Engine. Creates default engine if None.
        chunk_size: Number of rows per batch insert into `api_requests`.

    Returns:
        Summary dictionary with backend info, inserted/skipped counts, and table counts.
    """
    if df is None or df.empty:
        raise ValueError("Cannot load an empty DataFrame into the database.")

    db_info: Dict[str, Any] = {"backend": "custom_engine", "location": "provided"}
    if engine is None:
        engine, db_info = get_engine()

    execute_schema(engine)

    work_df = df.copy()
    work_df["timestamp"] = pd.to_datetime(work_df["timestamp"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    # Deduplicate incoming batch by request_id just in case
    work_df = work_df.drop_duplicates(subset=["request_id"], keep="first")

    with engine.begin() as conn:
        provider_map = _upsert_providers(conn, work_df["provider"].astype(str).tolist())
        model_map = _upsert_models(conn, work_df, provider_map)
        dept_map = _upsert_departments(conn, work_df["department"].astype(str).tolist())
        _upsert_users(conn, work_df, dept_map)
        _upsert_budgets(conn, work_df, dept_map)

        existing_ids = {
            row[0] for row in conn.execute(text("SELECT request_id FROM api_requests")).fetchall()
        }

        new_df = work_df[~work_df["request_id"].astype(str).isin(existing_ids)].copy()
        skipped_count = int(len(work_df) - len(new_df))

        if not new_df.empty:
            new_df["department_id"] = new_df["department"].astype(str).map(dept_map)
            new_df["provider_id"] = new_df["provider"].astype(str).map(provider_map)
            new_df["model_id"] = new_df["model_name"].astype(str).map(model_map)

            insert_cols = [
                "request_id",
                "timestamp",
                "user_id",
                "department_id",
                "provider_id",
                "model_id",
                "team",
                "application_name",
                "request_type",
                "input_tokens",
                "output_tokens",
                "total_tokens",
                "input_cost",
                "output_cost",
                "total_cost",
                "response_time_ms",
                "status",
                "country",
                "business_value",
                "estimated_revenue",
            ]
            records = new_df[insert_cols].to_dict(orient="records")
            insert_sql = text(
                "INSERT INTO api_requests ("
                + ", ".join(insert_cols)
                + ") VALUES ("
                + ", ".join(f":{c}" for c in insert_cols)
                + ")"
            )
            for start in range(0, len(records), chunk_size):
                conn.execute(insert_sql, records[start : start + chunk_size])

    table_counts = get_table_counts(engine)
    return {
        "db_info": db_info,
        "input_rows": int(len(df)),
        "inserted_requests": int(len(new_df)),
        "skipped_duplicates": skipped_count,
        "table_counts": table_counts,
    }
