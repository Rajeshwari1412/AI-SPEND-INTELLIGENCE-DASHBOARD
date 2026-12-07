"""
AICostIQ Cost Forecasting & Model Comparison Module.

Builds chronological daily spend forecasts (7, 30, and 90 days) without
data leakage. Compares three models on a strict chronological holdout window:
1. Baseline: 7-Day Moving Average
2. Ridge Regression (linear trend + weekly/monthly Fourier seasonality)
3. Holt-Winters Exponential Smoothing (additive trend + 7-day seasonality)

Evaluates all models using MAE, RMSE, MAPE (safe), and R², selects the
lowest-RMSE model automatically, and documents forecasting limitations.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing


def _build_time_features(dates: pd.DatetimeIndex, start_ord: int) -> np.ndarray:
    """Create non-leaky calendar & linear trend features for forecasting."""
    day_idx = dates.map(pd.Timestamp.toordinal).to_numpy(dtype=float) - start_ord
    dow = dates.dayofweek.to_numpy(dtype=float)
    is_weekend = (dow >= 5).astype(float)
    dow_sin = np.sin(2.0 * np.pi * dow / 7.0)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0)
    dom_sin = np.sin(2.0 * np.pi * dates.day.to_numpy(dtype=float) / 31.0)
    return np.column_stack([day_idx, is_weekend, dow_sin, dow_cos, dom_sin])


def _safe_mape(y_true: np.ndarray, y_pred: np.ndarray) -> float | None:
    """Compute MAPE only on non-zero actual values to avoid division by zero."""
    mask = np.abs(y_true) > 1e-8
    if not mask.any():
        return None
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def _fit_holt_winters_predict(y_train: np.ndarray, steps: int) -> np.ndarray:
    """Fit Holt-Winters Exponential Smoothing with graceful fallback if series is short."""
    if len(y_train) >= 21:
        model = ExponentialSmoothing(
            y_train,
            trend="add",
            seasonal="add",
            seasonal_periods=7,
            initialization_method="estimated",
        ).fit(optimized=True)
        return np.clip(np.asarray(model.forecast(steps), dtype=float), 0.0, None)
    model = ExponentialSmoothing(
        y_train,
        trend="add",
        seasonal=None,
        initialization_method="estimated",
    ).fit(optimized=True)
    return np.clip(np.asarray(model.forecast(steps), dtype=float), 0.0, None)


def forecast_daily_spend(
    daily_df: pd.DataFrame,
    horizon_days: int = 30,
) -> Dict[str, Any]:
    """
    Forecast future daily AI API spend using chronological holdout validation.

    Returns historical series, holdout actual vs. predicted comparison across all
    3 models, evaluation leaderboard, best-model forward forecast, and limitations.
    """
    if daily_df is None or daily_df.empty:
        return {"error": "No daily spend records available for forecasting."}

    ts = daily_df[["request_date", "total_cost"]].copy()
    ts["request_date"] = pd.to_datetime(ts["request_date"])
    ts = ts.groupby("request_date", as_index=False)["total_cost"].sum()

    full_range = pd.date_range(ts["request_date"].min(), ts["request_date"].max(), freq="D")
    series_df = (
        pd.DataFrame({"request_date": full_range})
        .merge(ts, on="request_date", how="left")
        .fillna({"total_cost": 0.0})
        .sort_values("request_date")
        .reset_index(drop=True)
    )

    if len(series_df) < 14:
        return {"error": "At least 14 days of historical data are required to train and validate forecasts."}

    # Strict chronological train/test split (last 20%, min 7 days)
    test_size = max(7, int(round(len(series_df) * 0.20)))
    if len(series_df) - test_size < 7:
        test_size = len(series_df) - 7
    train_df = series_df.iloc[:-test_size].copy()
    test_df = series_df.iloc[-test_size:].copy()

    start_ord = int(series_df["request_date"].min().toordinal())
    y_train = train_df["total_cost"].to_numpy(dtype=float)
    y_test = test_df["total_cost"].to_numpy(dtype=float)

    # 1. Baseline: 7-Day Moving Average
    baseline_val = float(train_df["total_cost"].tail(min(7, len(train_df))).mean())
    baseline_test_pred = np.full(len(test_df), baseline_val, dtype=float)

    # 2. Ridge Regression (Trend + Fourier Weekly/Monthly Seasonality)
    X_train = _build_time_features(pd.DatetimeIndex(train_df["request_date"]), start_ord)
    X_test = _build_time_features(pd.DatetimeIndex(test_df["request_date"]), start_ord)
    ridge = Ridge(alpha=5.0)
    ridge.fit(X_train, y_train)
    ridge_test_pred = np.clip(ridge.predict(X_test), 0.0, None)

    # 3. Holt-Winters Exponential Smoothing
    try:
        hw_test_pred = _fit_holt_winters_predict(y_train, len(test_df))
    except Exception:
        hw_test_pred = baseline_test_pred.copy()

    def _eval_row(name: str, preds: np.ndarray) -> Dict[str, Any]:
        mape = _safe_mape(y_test, preds)
        r2 = float(r2_score(y_test, preds)) if np.var(y_test) > 1e-12 else 0.0
        return {
            "model": name,
            "mae": round(float(mean_absolute_error(y_test, preds)), 4),
            "rmse": round(float(root_mean_squared_error(y_test, preds)), 4),
            "mape_pct": round(mape, 2) if mape is not None else None,
            "r2_score": round(r2, 4),
        }

    comparison_rows: List[Dict[str, Any]] = [
        _eval_row("7-Day Moving Average (Baseline)", baseline_test_pred),
        _eval_row("Ridge Regression (Trend + Seasonality)", ridge_test_pred),
        _eval_row("Holt-Winters (Exponential Smoothing)", hw_test_pred),
    ]
    comparison_df = pd.DataFrame(comparison_rows).sort_values("rmse", ascending=True).reset_index(drop=True)
    best_model_name = str(comparison_df.loc[0, "model"])

    test_comparison = test_df.copy()
    test_comparison["baseline_predicted"] = np.round(baseline_test_pred, 4)
    test_comparison["ridge_predicted"] = np.round(ridge_test_pred, 4)
    test_comparison["hw_predicted"] = np.round(hw_test_pred, 4)

    # Fit winning model on full historical window for future horizon forecast
    y_full = series_df["total_cost"].to_numpy(dtype=float)
    last_date = series_df["request_date"].max()
    future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=int(horizon_days), freq="D")

    if "Holt-Winters" in best_model_name:
        try:
            future_pred = _fit_holt_winters_predict(y_full, int(horizon_days))
            resid_std = float(np.std(y_test - hw_test_pred))
        except Exception:
            best_model_name = "Ridge Regression (Trend + Seasonality)"
            X_full = _build_time_features(pd.DatetimeIndex(series_df["request_date"]), start_ord)
            final_ridge = Ridge(alpha=5.0).fit(X_full, y_full)
            future_pred = np.clip(final_ridge.predict(_build_time_features(future_dates, start_ord)), 0.0, None)
            resid_std = float(np.std(y_test - ridge_test_pred))
    elif "Ridge" in best_model_name:
        X_full = _build_time_features(pd.DatetimeIndex(series_df["request_date"]), start_ord)
        final_ridge = Ridge(alpha=5.0).fit(X_full, y_full)
        future_pred = np.clip(final_ridge.predict(_build_time_features(future_dates, start_ord)), 0.0, None)
        resid_std = float(np.std(y_test - ridge_test_pred))
    else:
        ma_val = float(series_df["total_cost"].tail(min(7, len(series_df))).mean())
        future_pred = np.full(len(future_dates), ma_val, dtype=float)
        resid_std = float(np.std(y_test - baseline_test_pred))

    horizon_scale = np.sqrt(1.0 + np.arange(1, len(future_dates) + 1) / 30.0)
    margin = 1.96 * resid_std * horizon_scale

    forecast_df = pd.DataFrame(
        {
            "request_date": future_dates,
            "predicted_cost": np.round(future_pred, 4),
            "lower_bound": np.round(np.clip(future_pred - margin, 0.0, None), 4),
            "upper_bound": np.round(future_pred + margin, 4),
        }
    )

    ridge_row = comparison_df[comparison_df["model"].str.contains("Ridge")].iloc[0]
    base_row = comparison_df[comparison_df["model"].str.contains("Baseline")].iloc[0]
    hw_row = comparison_df[comparison_df["model"].str.contains("Holt-Winters")].iloc[0]

    metrics = {
        "best_model": best_model_name,
        "baseline_mae": float(base_row["mae"]),
        "baseline_rmse": float(base_row["rmse"]),
        "baseline_mape": base_row["mape_pct"],
        "ridge_mae": float(ridge_row["mae"]),
        "ridge_rmse": float(ridge_row["rmse"]),
        "ridge_mape": ridge_row["mape_pct"],
        "hw_mae": float(hw_row["mae"]),
        "hw_rmse": float(hw_row["rmse"]),
        "hw_mape": hw_row["mape_pct"],
        "train_days": int(len(train_df)),
        "test_days": int(len(test_df)),
    }

    limitations = [
        "Forecasts assume historical growth and 7-day seasonality persist; sudden model migrations, pricing changes, or viral product launches are not predictable from past spend alone.",
        "95% confidence bands widen with horizon assuming roughly stationary error variance and may understate extreme single-day token-spike outliers.",
        "90-day (3-month) projections extrapolate beyond the 6-month training span and carry substantially higher uncertainty than 7-day or 30-day forecasts.",
        "When filtering down to sparse sub-slices (e.g., a single rare model), zero-spend days can inflate MAPE or destabilize seasonal decomposition.",
    ]

    return {
        "historical_df": series_df,
        "test_comparison_df": test_comparison,
        "comparison_df": comparison_df,
        "forecast_df": forecast_df,
        "metrics": metrics,
        "limitations": limitations,
        "predicted_total_usd": round(float(forecast_df["predicted_cost"].sum()), 2),
        "predicted_daily_avg_usd": round(float(forecast_df["predicted_cost"].mean()), 4),
        "historical_daily_avg_usd": round(float(series_df["total_cost"].mean()), 4),
    }
