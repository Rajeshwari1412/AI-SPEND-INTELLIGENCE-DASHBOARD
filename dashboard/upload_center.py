"""Page 10: CSV & Excel Upload, Validation, Cleaning & Analytics Center."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st
from sqlalchemy.engine import Engine

from config import REQUIRED_COLUMNS
from etl.extract import ExtractError, extract_dataset
from etl.load import load_to_database
from etl.transform import transform_dataset
from utils.helpers import calculate_roi_pct, format_currency, format_number, format_pct, style_plotly_figure
from utils.validators import ValidationError, run_data_quality_checks, validate_required_columns


def _build_sample_template_csv() -> bytes:
    """Create a 3-row downloadable CSV template showing the exact required schema."""
    sample = pd.DataFrame(
        [
            {
                "request_id": "REQ-SAMPLE-0001",
                "timestamp": "2026-11-15 10:15:00",
                "user_id": "USR-ENG-001",
                "department": "Engineering",
                "team": "Platform",
                "application_name": "CodeAssist IDE",
                "provider": "OpenAI",
                "model_name": "gpt-4o-mini",
                "request_type": "code_generation",
                "input_tokens": 850,
                "output_tokens": 420,
                "total_tokens": 1270,
                "input_cost": 0.000128,
                "output_cost": 0.000252,
                "total_cost": 0.000380,
                "response_time_ms": 510,
                "status": "success",
                "country": "USA",
                "business_value": "High",
                "estimated_revenue": 0.0320,
            },
            {
                "request_id": "REQ-SAMPLE-0002",
                "timestamp": "2026-11-15 11:05:30",
                "user_id": "USR-MKT-002",
                "department": "Marketing",
                "team": "Growth",
                "application_name": "CampaignGen",
                "provider": "Anthropic",
                "model_name": "claude-3-5-sonnet",
                "request_type": "content_creation",
                "input_tokens": 600,
                "output_tokens": 900,
                "total_tokens": 1500,
                "input_cost": 0.001800,
                "output_cost": 0.013500,
                "total_cost": 0.015300,
                "response_time_ms": 1240,
                "status": "success",
                "country": "UK",
                "business_value": "Medium",
                "estimated_revenue": 0.0280,
            },
        ],
        columns=REQUIRED_COLUMNS,
    )
    return sample.to_csv(index=False).encode("utf-8")


def render_upload_center(engine: Engine, dark_mode: bool = False) -> None:
    """Render safe CSV/Excel upload, schema validation, cleaning, and analytics preview."""
    st.subheader("CSV & Excel Upload Center")
    st.markdown(
        '<p class="aicostiq-section-note">Upload your own AI API usage CSV or Excel file to validate, clean, analyze, download cleaned output, or load into the database.</p>',
        unsafe_allow_html=True,
    )

    col_t1, col_t2 = st.columns([3, 1])
    with col_t1:
        st.caption(f"**Required columns ({len(REQUIRED_COLUMNS)}):** `{', '.join(REQUIRED_COLUMNS)}`")
    with col_t2:
        st.download_button(
            "Download Sample CSV Template",
            data=_build_sample_template_csv(),
            file_name="aicostiq_upload_template.csv",
            mime="text/csv",
        )

    uploaded_file = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx", "xls"],
        help="Invalid or incomplete files are safely checked without crashing.",
    )

    if uploaded_file is None:
        st.info("Upload a `.csv` or `.xlsx` file above to begin validation and cleaning.")
        return

    try:
        raw_df = extract_dataset(uploaded_file, filename=uploaded_file.name)
    except ExtractError as exc:
        st.error(f"Could not read uploaded file: {exc}")
        return

    col_check = validate_required_columns(raw_df)
    if not col_check["is_valid"]:
        st.error(
            f"Uploaded file is missing required columns: `{', '.join(col_check['missing_columns'])}`. "
            "Please download the sample template above and align your headers."
        )
        st.markdown("**Detected Columns in Your File:**")
        st.write(list(raw_df.columns))
        return

    if col_check["extra_columns"]:
        st.warning(f"Extra columns detected (preserved or ignored on DB load): {col_check['extra_columns']}")

    st.markdown("#### Raw Data Preview (First 10 Rows)")
    st.dataframe(raw_df.head(10), use_container_width=True, hide_index=True)

    try:
        clean_df, clean_summary = transform_dataset(raw_df)
    except ValidationError as exc:
        st.error(f"Data cleaning failed: {exc}")
        return

    dq_report = run_data_quality_checks(clean_df)

    st.markdown("#### Cleaning & Validation Summary")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Raw Rows", f"{clean_summary['initial_rows']:,}")
    m2.metric("Cleaned Rows", f"{clean_summary['final_rows']:,}")
    m3.metric("Duplicates Removed", f"{clean_summary['duplicates_removed']:,}")
    m4.metric("Token Outliers Flagged", f"{clean_summary['token_outliers_flagged']:,}")

    if dq_report["passed"]:
        st.success("All post-cleaning data quality checks passed!")
    else:
        st.warning(f"Post-cleaning warnings/issues: {dq_report['errors']}")

    # Quick Analytics on Uploaded Dataset
    st.markdown("#### Analytics Preview on Uploaded Dataset")
    tot_cost = float(clean_df["total_cost"].sum())
    tot_rev = float(clean_df["estimated_revenue"].sum())
    tot_tok = int(clean_df["total_tokens"].sum())
    roi = calculate_roi_pct(tot_rev, tot_cost)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Uploaded Total Cost", format_currency(tot_cost))
    k2.metric("Uploaded Total Tokens", format_number(tot_tok))
    k3.metric("Uploaded Est. Revenue", format_currency(tot_rev))
    k4.metric("Uploaded ROI", format_pct(roi))

    col_a, col_b = st.columns(2)
    with col_a:
        by_dept = clean_df.groupby("department", as_index=False)["total_cost"].sum()
        fig_d = px.bar(
            by_dept.sort_values("total_cost", ascending=False),
            x="department",
            y="total_cost",
            color_discrete_sequence=["#2563EB"],
            labels={"department": "Department", "total_cost": "Spend (USD)"},
        )
        style_plotly_figure(fig_d, dark_mode, height=320, title="Uploaded Spend by Department")
        st.plotly_chart(fig_d, use_container_width=True)

    with col_b:
        by_model = clean_df.groupby("model_name", as_index=False)["total_cost"].sum()
        fig_m = px.bar(
            by_model.sort_values("total_cost", ascending=False),
            x="model_name",
            y="total_cost",
            color_discrete_sequence=["#10B981"],
            labels={"model_name": "Model", "total_cost": "Spend (USD)"},
        )
        style_plotly_figure(fig_m, dark_mode, height=320, title="Uploaded Spend by Model")
        st.plotly_chart(fig_m, use_container_width=True)

    col_act1, col_act2 = st.columns(2)
    with col_act1:
        st.download_button(
            "Download Cleaned Dataset (CSV)",
            data=clean_df.to_csv(index=False).encode("utf-8"),
            file_name="aicostiq_uploaded_cleaned.csv",
            mime="text/csv",
        )
    with col_act2:
        if st.button("Load Cleaned Records into Database", type="primary"):
            try:
                load_res = load_to_database(clean_df, engine=engine)
                st.success(
                    f"Loaded **{load_res['inserted_requests']:,}** new records into the database "
                    f"({load_res['skipped_duplicates']:,} duplicate request_ids skipped)."
                )
                st.cache_data.clear()
            except Exception as exc:
                st.error(f"Database load failed: {exc}")
