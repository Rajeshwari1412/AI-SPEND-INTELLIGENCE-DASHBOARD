"""Tests for synthetic dataset generation and data-quality validation."""

from __future__ import annotations

import pandas as pd
import pytest

from config import DEPARTMENT_CONFIG, PROVIDERS_CATALOG, REQUIRED_COLUMNS
from etl.extract import ExtractError, extract_dataset
from utils.data_generator import generate_synthetic_dataset
from utils.validators import run_data_quality_checks, validate_required_columns


def test_dataset_generation_reproducible_and_valid():
    df1 = generate_synthetic_dataset(n_records=500, seed=42, output_path=None)
    df2 = generate_synthetic_dataset(n_records=500, seed=42, output_path=None)

    assert len(df1) == 500
    assert list(df1.columns) == REQUIRED_COLUMNS
    pd.testing.assert_frame_equal(df1, df2)

    report = run_data_quality_checks(df1)
    assert report["passed"] is True, f"Data quality errors: {report['errors']}"
    assert report["total_nulls"] == 0
    assert report["duplicate_request_ids"] == 0
    assert report["token_arithmetic_mismatches"] == 0
    assert report["cost_arithmetic_mismatches"] == 0
    assert set(df1["department"].unique()).issubset(set(DEPARTMENT_CONFIG.keys()))
    assert set(df1["provider"].unique()).issubset(set(PROVIDERS_CATALOG.keys()))


def test_validator_catches_missing_columns_and_bad_rows():
    df = generate_synthetic_dataset(n_records=50, seed=99, output_path=None)

    # Missing column check
    col_res = validate_required_columns(df.drop(columns=["total_cost"]))
    assert col_res["is_valid"] is False
    assert col_res["missing_columns"] == ["total_cost"]

    # Corrupt token math & duplicate ID
    bad_df = df.copy()
    bad_df.loc[0, "total_tokens"] = int(bad_df.loc[0, "total_tokens"]) + 100
    bad_df.loc[1, "request_id"] = bad_df.loc[0, "request_id"]
    report = run_data_quality_checks(bad_df)
    assert report["passed"] is False
    assert report["duplicate_request_ids"] == 1
    assert report["token_arithmetic_mismatches"] == 1


def test_extract_csv_excel_and_error_handling(tmp_path):
    df = generate_synthetic_dataset(n_records=25, seed=7, output_path=None)
    csv_path = tmp_path / "sample.csv"
    xlsx_path = tmp_path / "sample.xlsx"
    bad_ext = tmp_path / "sample.json"
    empty_csv = tmp_path / "empty.csv"

    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)
    bad_ext.write_text("{}", encoding="utf-8")
    empty_csv.write_text("", encoding="utf-8")

    csv_loaded = extract_dataset(csv_path)
    xlsx_loaded = extract_dataset(xlsx_path)
    assert len(csv_loaded) == 25
    assert len(xlsx_loaded) == 25

    with pytest.raises(ExtractError):
        extract_dataset(bad_ext)
    with pytest.raises(ExtractError):
        extract_dataset(empty_csv)
    with pytest.raises(ExtractError):
        extract_dataset(tmp_path / "missing.csv")
