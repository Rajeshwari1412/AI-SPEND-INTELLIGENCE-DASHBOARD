"""
AICostIQ ETL Transform Module.

Cleans raw AI API usage records, handles missing/invalid values, deduplicates
request_id rows, validates and recomputes token/cost math, detects outliers,
and enriches the dataset with time & cost-efficiency derived columns.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd

from config import CLEAN_DATASET_PATH, MODEL_CATALOG, REQUIRED_COLUMNS, VALID_BUSINESS_VALUES, VALID_STATUSES
from utils.validators import ValidationError, validate_required_columns


def transform_dataset(
    raw_df: pd.DataFrame,
    save_clean_path: Path | str | None = None,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Clean and enrich an AI API usage DataFrame.

    Transformations applied:
    1. Validate required columns exist.
    2. Trim string columns and standardize categorical labels.
    3. Remove duplicate `request_id` rows (keeping first occurrence).
    4. Parse timestamps and drop rows with unparseable timestamps.
    5. Coerce numeric columns (`input_tokens`, `output_tokens`, `response_time_ms`,
       costs, `estimated_revenue`) and clamp negative/missing values safely.
    6. Recompute `total_tokens` (`input_tokens + output_tokens`) and recalculate
       `input_cost` / `output_cost` / `total_cost` from `MODEL_CATALOG` when missing.
    7. Add derived columns: `request_date`, `fiscal_month`, `day_of_week`,
       `is_weekend`, `hour`, `cost_per_1k_tokens`, `net_benefit`, `is_success`,
       `token_outlier_flag`.

    Returns:
        Tuple `(clean_df, summary_dict)`.
    """
    if raw_df is None or raw_df.empty:
        raise ValidationError("Cannot transform an empty dataset.")

    col_check = validate_required_columns(raw_df)
    if not col_check["is_valid"]:
        raise ValidationError(
            f"Missing required columns: {', '.join(col_check['missing_columns'])}"
        )

    df = raw_df.copy()
    initial_rows = len(df)

    # 1. Clean string fields
    str_cols = [
        "request_id",
        "user_id",
        "department",
        "team",
        "application_name",
        "provider",
        "model_name",
        "request_type",
        "status",
        "country",
        "business_value",
    ]
    for col in str_cols:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    # Standardize status & business_value casing
    df["status"] = df["status"].str.lower()
    df.loc[~df["status"].isin(VALID_STATUSES), "status"] = "failed"

    df["business_value"] = df["business_value"].str.title()
    df.loc[~df["business_value"].isin(VALID_BUSINESS_VALUES), "business_value"] = "Low"

    # 2. Remove duplicate rows and duplicate request_ids
    df = df.drop_duplicates()
    before_dedup_id = len(df)
    df = df.drop_duplicates(subset=["request_id"], keep="first")
    duplicates_removed = initial_rows - len(df)

    # 3. Parse timestamps
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_ts_dropped = int(df["timestamp"].isna().sum())
    df = df.dropna(subset=["timestamp"]).copy()

    # 4. Clean numeric token fields (fill missing with 0, reject negative -> 0)
    for tok_col in ("input_tokens", "output_tokens"):
        vals = pd.to_numeric(df[tok_col], errors="coerce").fillna(0)
        vals = vals.clip(lower=0)
        df[tok_col] = vals.round().astype(int)

    df["total_tokens"] = df["input_tokens"] + df["output_tokens"]

    # 5. Clean costs and recompute total_cost
    for cost_col in ("input_cost", "output_cost", "total_cost", "estimated_revenue"):
        df[cost_col] = pd.to_numeric(df[cost_col], errors="coerce").astype(float)

    # Fill missing input/output cost from catalog pricing if available
    missing_in_cost = df["input_cost"].isna() | (df["input_cost"] < 0)
    if missing_in_cost.any():
        in_rates = df.loc[missing_in_cost, "model_name"].map(
            lambda m: float(MODEL_CATALOG.get(m, {}).get("input_cost_per_1m", 1.0))
        )
        df.loc[missing_in_cost, "input_cost"] = (
            df.loc[missing_in_cost, "input_tokens"] / 1_000_000.0
        ) * in_rates

    missing_out_cost = df["output_cost"].isna() | (df["output_cost"] < 0)
    if missing_out_cost.any():
        out_rates = df.loc[missing_out_cost, "model_name"].map(
            lambda m: float(MODEL_CATALOG.get(m, {}).get("output_cost_per_1m", 3.0))
        )
        df.loc[missing_out_cost, "output_cost"] = (
            df.loc[missing_out_cost, "output_tokens"] / 1_000_000.0
        ) * out_rates

    df["input_cost"] = df["input_cost"].clip(lower=0).round(6)
    df["output_cost"] = df["output_cost"].clip(lower=0).round(6)
    df["total_cost"] = (df["input_cost"] + df["output_cost"]).round(6)
    df["estimated_revenue"] = df["estimated_revenue"].fillna(0.0).clip(lower=0).round(4)

    # Response time imputation with median if invalid/missing
    rt = pd.to_numeric(df["response_time_ms"], errors="coerce")
    median_rt = float(rt[rt > 0].median()) if (rt > 0).any() else 800.0
    df["response_time_ms"] = rt.fillna(median_rt).clip(lower=1).round().astype(int)

    # 6. Derived analytics features
    df["request_date"] = df["timestamp"].dt.strftime("%Y-%m-%d")
    df["fiscal_month"] = df["timestamp"].dt.strftime("%Y-%m")
    df["day_of_week"] = df["timestamp"].dt.day_name()
    df["is_weekend"] = df["timestamp"].dt.dayofweek >= 5
    df["hour"] = df["timestamp"].dt.hour
    df["cost_per_1k_tokens"] = np.where(
        df["total_tokens"] > 0,
        (df["total_cost"] / df["total_tokens"]) * 1000.0,
        0.0,
    ).round(6)
    df["net_benefit"] = (df["estimated_revenue"] - df["total_cost"]).round(6)
    df["is_success"] = df["status"] == "success"

    # IQR-based token outlier flag (kept in dataset for anomaly analytics, never silently dropped)
    q1 = df["total_tokens"].quantile(0.25)
    q3 = df["total_tokens"].quantile(0.75)
    iqr = max(q3 - q1, 1.0)
    upper_fence = q3 + 3.0 * iqr
    df["token_outlier_flag"] = df["total_tokens"] > upper_fence

    df = df.sort_values("timestamp").reset_index(drop=True)

    if save_clean_path is not None:
        out_path = Path(save_clean_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    summary = {
        "initial_rows": int(initial_rows),
        "final_rows": int(len(df)),
        "duplicates_removed": int(duplicates_removed),
        "dedup_by_request_id": int(before_dedup_id - len(df)),
        "invalid_timestamps_dropped": invalid_ts_dropped,
        "token_outliers_flagged": int(df["token_outlier_flag"].sum()),
        "clean_columns": list(df.columns),
        "canonical_columns_present": all(c in df.columns for c in REQUIRED_COLUMNS),
    }
    return df, summary


def run_etl_to_clean_csv(
    raw_df: pd.DataFrame,
    clean_path: Path | str = CLEAN_DATASET_PATH,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Convenience wrapper to transform and persist the cleaned dataset."""
    return transform_dataset(raw_df, save_clean_path=clean_path)


if __name__ == "__main__":
    from config import RAW_DATASET_PATH
    from etl.extract import extract_dataset

    extracted = extract_dataset(RAW_DATASET_PATH)
    cleaned, etl_summary = run_etl_to_clean_csv(extracted)
    print(f"ETL complete: {etl_summary['final_rows']:,} rows saved -> {CLEAN_DATASET_PATH}")
    print(etl_summary)
