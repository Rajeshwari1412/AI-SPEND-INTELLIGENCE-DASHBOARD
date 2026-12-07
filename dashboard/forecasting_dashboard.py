"""Page 7: Cost Forecasting & Model Comparison Dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st
from sqlalchemy.engine import Engine

from database.db_queries import DashboardFilters, query_daily_usage
from ml.forecasting import forecast_daily_spend
from utils.helpers import format_currency, style_plotly_figure


def render_forecasting_dashboard(engine: Engine, filters: DashboardFilters, dark_mode: bool = False) -> None:
    """Render Page 7: 3-model chronological forecasting comparison and future projections."""
    st.subheader("AI Cost Forecasting & Algorithm Comparison")
    st.markdown(
        '<p class="aicostiq-section-note">Chronological time-series forecasting comparing a 7-Day Moving-Average Baseline, Ridge Regression (Trend + Seasonality), and Holt-Winters Exponential Smoothing.</p>',
        unsafe_allow_html=True,
    )

    daily_df = query_daily_usage(engine, filters)
    if daily_df.empty:
        st.info("No historical data matches the active filters for forecasting.")
        return

    horizon_map = {"Next 7 Days": 7, "Next 30 Days": 30, "Next 3 Months (90 Days)": 90}
    horizon_label = st.radio("Forecast Horizon", list(horizon_map.keys()), horizontal=True, index=1)
    horizon_days = horizon_map[horizon_label]

    result = forecast_daily_spend(daily_df, horizon_days=horizon_days)
    if "error" in result:
        st.warning(result["error"])
        return

    metrics = result["metrics"]
    hist_df = result["historical_df"]
    test_df = result["test_comparison_df"]
    comp_df = result["comparison_df"]
    fc_df = result["forecast_df"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(
        f"Predicted Spend ({horizon_label})",
        format_currency(result["predicted_total_usd"]),
        f"~{format_currency(result['predicted_daily_avg_usd'])} / day",
    )
    c2.metric(
        "Selected Best Model (Lowest RMSE)",
        metrics["best_model"].split(" (")[0],
        f"{metrics['train_days']} train / {metrics['test_days']} test days",
    )
    c3.metric(
        "Best Holdout RMSE / MAE",
        f"{format_currency(comp_df.iloc[0]['rmse'], 3)} / {format_currency(comp_df.iloc[0]['mae'], 3)}",
        f"Baseline RMSE: {format_currency(metrics['baseline_rmse'], 3)}",
    )
    best_mape = comp_df.iloc[0]["mape_pct"]
    c4.metric(
        "Best Holdout MAPE",
        f"{best_mape:.1f}%" if best_mape is not None else "N/A",
        f"Historical avg: {format_currency(result['historical_daily_avg_usd'])}/day",
    )

    st.info(
        "**Forecast Disclaimer:** Forecasts are statistical estimates derived from historical spend patterns and "
        "weekly seasonality—not guaranteed future expenditure."
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["request_date"],
            y=hist_df["total_cost"],
            mode="lines",
            name="Historical Daily Spend",
            line={"color": "#2563EB", "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["request_date"],
            y=fc_df["upper_bound"],
            mode="lines",
            line={"width": 0},
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["request_date"],
            y=fc_df["lower_bound"],
            mode="lines",
            fill="tonexty",
            fillcolor="rgba(16, 185, 129, 0.16)",
            line={"width": 0},
            name="95% Confidence Band",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fc_df["request_date"],
            y=fc_df["predicted_cost"],
            mode="lines",
            name=f"Predicted ({metrics['best_model'].split(' (')[0]})",
            line={"color": "#10B981", "width": 2.5, "dash": "dash"},
        )
    )
    style_plotly_figure(fig, dark_mode, height=390, title=f"Historical Spend & {horizon_label} Forecast (USD)")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### Forecasting Model Comparison (Chronological Holdout Validation)")
    st.dataframe(comp_df, use_container_width=True, hide_index=True)

    col1, col2 = st.columns([3, 2])
    with col1:
        fig_val = go.Figure()
        fig_val.add_trace(
            go.Scatter(
                x=test_df["request_date"],
                y=test_df["total_cost"],
                mode="lines+markers",
                name="Actual (Holdout)",
                line={"color": "#0F172A" if not dark_mode else "#F8FAFC", "width": 2},
            )
        )
        fig_val.add_trace(
            go.Scatter(
                x=test_df["request_date"],
                y=test_df["ridge_predicted"],
                mode="lines",
                name="Ridge Regression",
                line={"color": "#10B981", "width": 2},
            )
        )
        fig_val.add_trace(
            go.Scatter(
                x=test_df["request_date"],
                y=test_df["hw_predicted"],
                mode="lines",
                name="Holt-Winters",
                line={"color": "#6366F1", "width": 2},
            )
        )
        fig_val.add_trace(
            go.Scatter(
                x=test_df["request_date"],
                y=test_df["baseline_predicted"],
                mode="lines",
                name="7-Day MA Baseline",
                line={"color": "#F59E0B", "dash": "dot"},
            )
        )
        style_plotly_figure(
            fig_val, dark_mode, height=340, title="Holdout Validation: Actual vs. All 3 Forecasting Models"
        )
        st.plotly_chart(fig_val, use_container_width=True)

    with col2:
        st.markdown("#### Forecast Schedule Preview")
        st.dataframe(fc_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Forecast (CSV)",
            data=fc_df.to_csv(index=False).encode("utf-8"),
            file_name=f"aicostiq_forecast_{horizon_days}d.csv",
            mime="text/csv",
        )

    with st.expander("Forecasting Methodology & Documented Limitations"):
        for lim in result["limitations"]:
            st.markdown(f"- {lim}")
