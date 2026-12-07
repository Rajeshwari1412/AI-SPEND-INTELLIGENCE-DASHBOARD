"""
AICostIQ Data Validation & Quality Diagnostics Module.

Provides reusable validation functions for raw datasets, user uploads,
and post-load data quality checks. Never hides errors silently.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from config import REQUIRED_COLUMNS, VALID_BUSINESS_VALUES, VALID_STATUSES


class ValidationError(ValueError):
    """Raised when a dataset fails critical structural or schema validation."""


def validate_required_columns(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Check whether a DataFrame contains all required canonical columns.

    Returns a summary dict with `is_valid`, `missing_columns`, and `extra_columns`.
    """
    if df is None or not isinstance(df, pd.DataFrame):
        raise ValidationError("Input is not a valid pandas DataFrame.")

    present = list(df.columns)
    missing = [col for col in REQUIRED_COLUMNS if col not in present]
    extra = [col for col in present if col not in REQUIRED_COLUMNS]

    return {
        "is_valid": len(missing) == 0,
        "missing_columns": missing,
        "extra_columns": extra,
    }


def run_data_quality_checks(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Run comprehensive data-quality checks on an AI API usage DataFrame.

    Checks:
    - Non-empty dataset & row count
    - Required columns present
    - Null / missing value counts per column
    - Duplicate `request_id` and exact full-row duplicates
    - Valid parseable timestamps and date coverage
    - Non-negative numeric metrics (tokens, costs, latency, revenue)
    - Token arithmetic consistency (`input_tokens + output_tokens == total_tokens`)
    - Cost arithmetic consistency (`input_cost + output_cost == total_cost`)
    - Categorical domain checks (`status`, `business_value`)

    Returns:
        Structured dictionary containing metrics, issue flags, and `passed` bool.
    """
    if df is None or df.empty:
        return {
            "passed": False,
            "row_count": 0,
            "column_count": 0 if df is None else len(df.columns),
            "errors": ["Dataset is empty."],
        }

    col_check = validate_required_columns(df)
    errors: List[str] = []
    warnings: List[str] = []

    if not col_check["is_valid"]:
        errors.append(f"Missing required columns: {col_check['missing_columns']}")
        return {
            "passed": False,
            "row_count": len(df),
            "column_count": len(df.columns),
            "missing_columns": col_check["missing_columns"],
            "errors": errors,
            "warnings": warnings,
        }

    # Null values
    null_counts = {col: int(df[col].isna().sum()) for col in REQUIRED_COLUMNS}
    total_nulls = sum(null_counts.values())
    if total_nulls > 0:
        cols_with_nulls = {k: v for k, v in null_counts.items() if v > 0}
        errors.append(f"Found {total_nulls} missing values across columns: {cols_with_nulls}")

    # Duplicate checks
    dup_request_ids = int(df["request_id"].duplicated().sum())
    exact_dup_rows = int(df.duplicated().sum())
    if dup_request_ids > 0:
        errors.append(f"Found {dup_request_ids} duplicate request_id values.")
    if exact_dup_rows > 0:
        errors.append(f"Found {exact_dup_rows} exact duplicate rows.")

    # Timestamp checks
    parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
    invalid_timestamps = int(parsed_ts.isna().sum())
    if invalid_timestamps > 0:
        errors.append(f"Found {invalid_timestamps} invalid/unparseable timestamps.")
        min_date, max_date, span_days = None, None, 0
    else:
        min_ts = parsed_ts.min()
        max_ts = parsed_ts.max()
        min_date = min_ts.strftime("%Y-%m-%d %H:%M:%S")
        max_date = max_ts.strftime("%Y-%m-%d %H:%M:%S")
        span_days = int((max_ts - min_ts).days) + 1

    # Numeric non-negativity checks
    numeric_cols = [
        "input_tokens",
        "output_tokens",
        "total_tokens",
        "input_cost",
        "output_cost",
        "total_cost",
        "response_time_ms",
        "estimated_revenue",
    ]
    negative_counts: Dict[str, int] = {}
    for col in numeric_cols:
        vals = pd.to_numeric(df[col], errors="coerce")
        invalid_num = int(vals.isna().sum())
        neg_count = int((vals < 0).sum())
        if invalid_num > 0:
            errors.append(f"Column '{col}' has {invalid_num} non-numeric values.")
        if neg_count > 0:
            negative_counts[col] = neg_count
            errors.append(f"Column '{col}' has {neg_count} negative values.")

    # Token & cost arithmetic consistency
    token_mismatch = int(
        (
            pd.to_numeric(df["input_tokens"], errors="coerce")
            + pd.to_numeric(df["output_tokens"], errors="coerce")
            != pd.to_numeric(df["total_tokens"], errors="coerce")
        ).sum()
    )
    if token_mismatch > 0:
        errors.append(f"Found {token_mismatch} rows where input_tokens + output_tokens != total_tokens.")

    cost_diff = np.abs(
        (
            pd.to_numeric(df["input_cost"], errors="coerce")
            + pd.to_numeric(df["output_cost"], errors="coerce")
        )
        - pd.to_numeric(df["total_cost"], errors="coerce")
    )
    cost_mismatch = int((cost_diff > 1e-4).sum())
    if cost_mismatch > 0:
        errors.append(f"Found {cost_mismatch} rows where input_cost + output_cost != total_cost.")

    # Domain checks
    invalid_statuses = sorted(set(df["status"].dropna().unique()) - set(VALID_STATUSES))
    if invalid_statuses:
        warnings.append(f"Unexpected status values found: {invalid_statuses}")

    invalid_bv = sorted(set(df["business_value"].dropna().unique()) - set(VALID_BUSINESS_VALUES))
    if invalid_bv:
        warnings.append(f"Unexpected business_value values found: {invalid_bv}")

    return {
        "passed": len(errors) == 0,
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "total_nulls": total_nulls,
        "duplicate_request_ids": dup_request_ids,
        "exact_duplicate_rows": exact_dup_rows,
        "invalid_timestamps": invalid_timestamps,
        "date_range": {"min": min_date, "max": max_date, "span_days": span_days},
        "negative_value_counts": negative_counts,
        "token_arithmetic_mismatches": token_mismatch,
        "cost_arithmetic_mismatches": cost_mismatch,
        "unique_users": int(df["user_id"].nunique()),
        "unique_departments": int(df["department"].nunique()),
        "unique_providers": int(df["provider"].nunique()),
        "unique_models": int(df["model_name"].nunique()),
        "status_breakdown": df["status"].value_counts().to_dict(),
        "total_cost_usd": round(float(pd.to_numeric(df["total_cost"], errors="coerce").sum()), 4),
        "total_estimated_revenue_usd": round(
            float(pd.to_numeric(df["estimated_revenue"], errors="coerce").sum()), 4
        ),
        "total_tokens_sum": int(pd.to_numeric(df["total_tokens"], errors="coerce").sum()),
        "errors": errors,
        "warnings": warnings,
    }
