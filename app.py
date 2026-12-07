"""
AICostIQ Main Streamlit Application Entry Point.

Provides an enterprise SaaS analytics dashboard connected directly to
PostgreSQL (primary) or SQLite (fallback), with global sidebar filters,
dark/light theme toggle, budget governance alerts, and 10 interactive modules.
"""

from __future__ import annotations

import os
import streamlit as st

# Bridge Streamlit Community Cloud Secrets to environment variables before importing config
try:
    for _secret_key in (
        "DB_BACKEND",
        "POSTGRES_HOST",
        "POSTGRES_PORT",
        "POSTGRES_DB",
        "POSTGRES_USER",
        "POSTGRES_PASSWORD",
        "DATABASE_URL",
        "SQLITE_DB_PATH",
        "OPENAI_API_KEY",
    ):
        if _secret_key in st.secrets and not os.getenv(_secret_key):
            os.environ[_secret_key] = str(st.secrets[_secret_key])
except Exception:
    pass

from analysis.insights import enrich_department_metrics
from dashboard.anomaly_dashboard import render_anomaly_dashboard
from dashboard.cost_intelligence import render_cost_intelligence
from dashboard.department_analytics import render_department_analytics
from dashboard.forecasting_dashboard import render_forecasting_dashboard
from dashboard.model_analytics import render_model_analytics
from dashboard.overview import render_overview
from dashboard.recommendations import render_recommendations
from dashboard.roi_dashboard import render_roi_dashboard
from dashboard.upload_center import render_upload_center
from dashboard.user_analytics import render_user_analytics
from database.db_connection import execute_schema, get_engine, get_table_counts
from database.db_queries import (
    DashboardFilters,
    get_filter_options,
    query_department_analytics,
    query_filtered_requests,
)
from etl.load import load_to_database
from utils.data_generator import generate_synthetic_dataset
from utils.helpers import get_theme_css

st.set_page_config(
    page_title="AICostIQ | Enterprise AI Cost & ROI Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def init_database():
    """Initialize database connection and auto-seed if tables are empty."""
    engine, info = get_engine()
    execute_schema(engine)
    counts = get_table_counts(engine)
    if counts.get("api_requests", 0) == 0:
        df = generate_synthetic_dataset()
        load_to_database(df, engine=engine)
    return engine, info


def main() -> None:
    try:
        engine, db_info = init_database()
    except Exception as exc:
        st.error(f"Failed to connect or initialize the AICostIQ database: {exc}")
        st.stop()

    # Sidebar Theme & Navigation
    with st.sidebar:
        st.title("AICostIQ")
        st.caption("AI Usage, Cost Optimization & Business ROI")

        dark_mode = st.toggle("Dark Mode", value=False)
        st.markdown(get_theme_css(dark_mode=dark_mode), unsafe_allow_html=True)

        pages = [
            "1. Executive Overview",
            "2. AI Model Analytics",
            "3. Department Analytics",
            "4. Cost Intelligence",
            "5. User Analytics",
            "6. Anomaly Detection",
            "7. Cost Forecasting",
            "8. Business ROI Analytics",
            "9. AI Recommendations",
            "10. CSV / Excel Upload",
        ]
        selected_page = st.radio("Navigation", pages, index=0)

        st.divider()
        st.markdown("### Global Filters")

        opts = get_filter_options(engine)
        date_range = st.date_input(
            "Date Range",
            value=(opts["min_date"], opts["max_date"]),
            min_value=opts["min_date"],
            max_value=opts["max_date"],
        )
        if isinstance(date_range, tuple) and len(date_range) == 2:
            start_d, end_d = date_range[0], date_range[1]
        else:
            start_d, end_d = opts["min_date"], opts["max_date"]

        sel_depts = st.multiselect(
            "Departments", opts["departments"], default=opts["departments"]
        )
        sel_providers = st.multiselect(
            "AI Providers", opts["providers"], default=opts["providers"]
        )
        sel_models = st.multiselect(
            "AI Models", opts["models"], default=opts["models"]
        )
        sel_statuses = st.multiselect(
            "Request Status", opts["statuses"], default=opts["statuses"]
        )

        budget_multiplier = st.slider(
            "Custom Budget Limit Multiplier",
            min_value=0.50,
            max_value=2.00,
            value=1.00,
            step=0.05,
            help="Adjust departmental monthly budget ceilings dynamically to test overrun alerts.",
        )

        filters = DashboardFilters(
            start_date=start_d.strftime("%Y-%m-%d"),
            end_date=end_d.strftime("%Y-%m-%d"),
            departments=sel_depts,
            providers=sel_providers,
            models=sel_models,
            statuses=sel_statuses,
        )

        st.divider()
        st.caption(f"**DB Backend:** `{db_info['backend'].upper()}`")
        if db_info.get("fallback_used"):
            st.warning(db_info["message"])

        # Filtered Dataset Export (single-click download without nested-button reset bug)
        export_df = query_filtered_requests(engine, filters)
        if export_df.empty:
            st.caption("No rows match current filters for CSV export.")
        else:
            st.download_button(
                f"Export Filtered Data ({len(export_df):,} rows)",
                data=export_df.to_csv(index=False).encode("utf-8"),
                file_name="aicostiq_filtered_export.csv",
                mime="text/csv",
                use_container_width=True,
            )

    # Top Banner + Live Budget Alert Check
    st.markdown(
        '<div class="aicostiq-header">'
        '<h2 style="margin:0;">AICostIQ — Enterprise AI FinOps & ROI Platform</h2>'
        f'<span style="font-size:0.86rem;opacity:0.8;">Active Filter Window: {filters.start_date} to {filters.end_date} • '
        f'{len(filters.departments)} Dept(s) • {len(filters.providers)} Provider(s) • {len(filters.models)} Model(s)</span>'
        "</div>",
        unsafe_allow_html=True,
    )

    dept_alert_df = enrich_department_metrics(
        query_department_analytics(engine, filters), budget_multiplier=budget_multiplier
    )
    if not dept_alert_df.empty:
        overruns = dept_alert_df[dept_alert_df["budget_utilization_pct"] > 100.0]
        if not overruns.empty:
            names = ", ".join(
                f"{r['department_name']} ({r['budget_utilization_pct']:.0f}%)"
                for _, r in overruns.iterrows()
            )
            st.warning(f"**Budget Alert:** Period spend exceeds allocated budget for: {names}")

    # Page Routing
    if selected_page == "1. Executive Overview":
        render_overview(engine, filters, dark_mode=dark_mode)
    elif selected_page == "2. AI Model Analytics":
        render_model_analytics(engine, filters, dark_mode=dark_mode)
    elif selected_page == "3. Department Analytics":
        render_department_analytics(
            engine, filters, dark_mode=dark_mode, budget_multiplier=budget_multiplier
        )
    elif selected_page == "4. Cost Intelligence":
        render_cost_intelligence(
            engine, filters, dark_mode=dark_mode, budget_multiplier=budget_multiplier
        )
    elif selected_page == "5. User Analytics":
        render_user_analytics(engine, filters, dark_mode=dark_mode)
    elif selected_page == "6. Anomaly Detection":
        render_anomaly_dashboard(engine, filters, dark_mode=dark_mode)
    elif selected_page == "7. Cost Forecasting":
        render_forecasting_dashboard(engine, filters, dark_mode=dark_mode)
    elif selected_page == "8. Business ROI Analytics":
        render_roi_dashboard(
            engine, filters, dark_mode=dark_mode, budget_multiplier=budget_multiplier
        )
    elif selected_page == "9. AI Recommendations":
        render_recommendations(
            engine, filters, dark_mode=dark_mode, budget_multiplier=budget_multiplier
        )
    elif selected_page == "10. CSV / Excel Upload":
        render_upload_center(engine, dark_mode=dark_mode)


if __name__ == "__main__":
    main()
