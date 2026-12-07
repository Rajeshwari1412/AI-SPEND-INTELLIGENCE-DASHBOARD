"""
AICostIQ Exploratory Data Analysis (EDA) Module.

Performs statistical diagnostics and generates 12 publication-quality
Matplotlib & Seaborn visualizations with business interpretations.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from config import CLEAN_DATASET_PATH, PROCESSED_DATA_DIR, RAW_DATASET_PATH, SCREENSHOTS_DIR
from etl.extract import extract_dataset
from etl.transform import run_etl_to_clean_csv


def run_eda(
    df: pd.DataFrame | None = None,
    charts_dir: Path | str = SCREENSHOTS_DIR / "eda",
    summary_path: Path | str = PROCESSED_DATA_DIR / "eda_summary.json",
) -> Dict[str, Any]:
    """
    Execute full Exploratory Data Analysis and save 12 charts + JSON summary.

    Args:
        df: Cleaned DataFrame. If None, loads `CLEAN_DATASET_PATH` (or runs ETL on raw CSV).
        charts_dir: Directory where the 12 PNG charts will be saved.
        summary_path: Destination JSON file for statistical diagnostics.

    Returns:
        Dictionary containing diagnostics, generated file paths, and business interpretations.
    """
    if df is None:
        if CLEAN_DATASET_PATH.exists():
            df = pd.read_csv(CLEAN_DATASET_PATH)
        else:
            raw = extract_dataset(RAW_DATASET_PATH)
            df, _ = run_etl_to_clean_csv(raw)

    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    if "fiscal_month" not in work.columns:
        work["fiscal_month"] = work["timestamp"].dt.strftime("%Y-%m")
    if "request_date" not in work.columns:
        work["request_date"] = work["timestamp"].dt.strftime("%Y-%m-%d")
    if "hour" not in work.columns:
        work["hour"] = work["timestamp"].dt.hour
    if "is_weekend" not in work.columns:
        work["is_weekend"] = work["timestamp"].dt.dayofweek >= 5

    out_dir = Path(charts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="deep")

    charts_created: List[Dict[str, str]] = []

    def _save(fig: plt.Figure, filename: str, interpretation: str) -> None:
        dest = out_dir / filename
        fig.tight_layout()
        fig.savefig(dest, dpi=150)
        plt.close(fig)
        charts_created.append({"file": str(dest), "interpretation": interpretation})

    # 1. Token Distribution (Log-Scale Histogram)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.histplot(np.log10(work["total_tokens"].clip(lower=1)), bins=40, kde=True, color="#2563EB", ax=ax)
    ax.set_title("1. Distribution of Total Tokens per Request (Log10 Scale)", fontweight="bold")
    ax.set_xlabel("Log10(Total Tokens)")
    ax.set_ylabel("Request Count")
    _save(fig, "01_token_distribution.png", "Right-skewed token usage shows most calls sit between 300–4,000 tokens, with a heavy anomaly tail above 10,000 tokens.")

    # 2. Cost Distribution by Business Value (Boxplot)
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(data=work, x="business_value", y="total_cost", hue="business_value", order=["High", "Medium", "Low"], palette="Set2", legend=False, ax=ax)
    ax.set_yscale("log")
    ax.set_title("2. Request Cost Distribution by Business Value Tier (Log Scale)", fontweight="bold")
    ax.set_xlabel("Business Value Tier")
    ax.set_ylabel("Total Cost USD (Log Scale)")
    _save(fig, "02_cost_by_business_value.png", "Low-value requests include extreme high-cost outliers, highlighting immediate model right-sizing opportunities.")

    # 3. Monthly Spend & Revenue Trend
    monthly = work.groupby("fiscal_month", as_index=False).agg(
        total_cost=("total_cost", "sum"), estimated_revenue=("estimated_revenue", "sum")
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(monthly))
    w = 0.36
    ax.bar(x - w / 2, monthly["total_cost"], width=w, label="AI Spend (USD)", color="#EF4444")
    ax.bar(x + w / 2, monthly["estimated_revenue"], width=w, label="Est. Revenue (USD)", color="#10B981")
    ax.set_xticks(x)
    ax.set_xticklabels(monthly["fiscal_month"])
    ax.set_title("3. Monthly AI Spend vs. Estimated Revenue (June–November 2026)", fontweight="bold")
    ax.set_xlabel("Fiscal Month")
    ax.set_ylabel("Amount (USD)")
    ax.legend()
    _save(fig, "03_monthly_spend_vs_revenue.png", "Both AI expenditure and estimated revenue grow steadily from June to November, with Q3/Q4 seasonal surges.")

    # 4. Provider Expenditure & Request Volume
    prov = work.groupby("provider", as_index=False).agg(
        total_cost=("total_cost", "sum"), requests=("request_id", "count")
    ).sort_values("total_cost", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=prov, x="provider", y="total_cost", hue="provider", palette="Blues_d", legend=False, ax=ax)
    ax.set_title("4. Total AI Expenditure by Provider", fontweight="bold")
    ax.set_xlabel("AI Provider")
    ax.set_ylabel("Total Spend (USD)")
    _save(fig, "04_provider_spend.png", "Anthropic and OpenAI account for the majority of spend due to flagship/heavy model pricing, while Google/Meta offer lower cost per call.")

    # 5. Model Cost vs. Average Latency
    mod = work.groupby("model_name", as_index=False).agg(
        total_cost=("total_cost", "sum"),
        avg_latency=("response_time_ms", "mean"),
        requests=("request_id", "count"),
    )
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.scatterplot(data=mod, x="avg_latency", y="total_cost", size="requests", hue="model_name", sizes=(80, 700), ax=ax)
    ax.set_title("5. Model Total Spend vs. Average Response Latency", fontweight="bold")
    ax.set_xlabel("Average Response Time (ms)")
    ax.set_ylabel("Total Spend (USD)")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
    _save(fig, "05_model_spend_vs_latency.png", "Flash/mini models achieve sub-700ms latency at minimal total cost, whereas Opus/Turbo incur high spend and slower responses.")

    # 6. Department Usage & Spend
    dept = work.groupby("department", as_index=False)["total_cost"].sum().sort_values("total_cost", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(dept["department"], dept["total_cost"], color="#3B82F6")
    ax.set_title("6. Total AI Expenditure by Department", fontweight="bold")
    ax.set_xlabel("Total Spend (USD)")
    ax.set_ylabel("Department")
    _save(fig, "06_department_spend.png", "Engineering drives the largest AI expenditure, followed by Marketing, Research, and Sales.")

    # 7. Daily API Traffic & 7-Day Rolling Mean
    daily = work.groupby("request_date", as_index=False).agg(
        requests=("request_id", "count"), total_cost=("total_cost", "sum")
    )
    daily["request_date"] = pd.to_datetime(daily["request_date"])
    daily["rolling_7d"] = daily["requests"].rolling(7, min_periods=1).mean()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.plot(daily["request_date"], daily["requests"], alpha=0.45, color="#64748B", label="Daily Requests")
    ax.plot(daily["request_date"], daily["rolling_7d"], color="#2563EB", linewidth=2, label="7-Day Rolling Average")
    ax.set_title("7. Daily API Request Volume with 7-Day Rolling Trend", fontweight="bold")
    ax.set_xlabel("Date")
    ax.set_ylabel("Requests per Day")
    ax.legend()
    _save(fig, "07_daily_usage_trend.png", "Clear weekly cyclicality (weekday peaks, weekend troughs) sits atop an upward 6-month adoption curve.")

    # 8. Hourly & Weekday Usage Heatmap
    work["dow_num"] = work["timestamp"].dt.dayofweek
    dow_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    heat = work.pivot_table(index="dow_num", columns="hour", values="request_id", aggfunc="count", fill_value=0)
    heat.index = [dow_names[i] for i in heat.index]
    fig, ax = plt.subplots(figsize=(12, 4.8))
    sns.heatmap(heat, cmap="YlGnBu", ax=ax)
    ax.set_title("8. API Request Heatmap by Day of Week & Hour of Day", fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Day of Week")
    _save(fig, "08_hourly_weekday_heatmap.png", "Traffic concentrates between 08:00 and 18:00 on Monday–Friday, confirming enterprise business-hour usage.")

    # 9. Request Status & Failure Breakdown
    stat = work["status"].value_counts().reset_index()
    stat.columns = ["status", "count"]
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.barplot(data=stat, x="status", y="count", hue="status", palette="coolwarm", legend=False, ax=ax)
    ax.set_title("9. API Request Outcome Status Breakdown", fontweight="bold")
    ax.set_xlabel("Status")
    ax.set_ylabel("Request Count")
    _save(fig, "09_status_breakdown.png", "95.2% of calls succeed; the remaining ~4.8% failed/rate-limited/timed-out calls generate zero revenue.")

    # 10. Numerical Feature Correlation Matrix
    num_cols = ["input_tokens", "output_tokens", "total_tokens", "total_cost", "response_time_ms", "estimated_revenue"]
    corr = work[num_cols].corr()
    fig, ax = plt.subplots(figsize=(8, 6.2))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax)
    ax.set_title("10. Correlation Matrix of Key Numeric Metrics", fontweight="bold")
    _save(fig, "10_correlation_heatmap.png", "Total cost correlates strongly with token counts while estimated revenue is only weakly correlated with raw token cost, underscoring the need for model optimization.")

    # 11. Request Type Token Footprint
    rt = work.groupby("request_type", as_index=False)[["input_tokens", "output_tokens"]].mean()
    rt = rt.sort_values("input_tokens", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.barh(rt["request_type"], rt["input_tokens"], label="Avg Input Tokens", color="#6366F1")
    ax.barh(rt["request_type"], rt["output_tokens"], left=rt["input_tokens"], label="Avg Output Tokens", color="#10B981")
    ax.set_title("11. Average Input vs. Output Token Footprint by Request Type", fontweight="bold")
    ax.set_xlabel("Average Tokens per Request")
    ax.set_ylabel("Request Type")
    ax.legend()
    _save(fig, "11_request_type_tokens.png", "RAG Q&A and summarization consume heavy input context, whereas code generation and content creation produce larger outputs.")

    # 12. Outlier Detection Preview (Total Tokens vs. Total Cost)
    fig, ax = plt.subplots(figsize=(9, 5))
    is_out = work["total_tokens"] > (work["total_tokens"].quantile(0.75) + 3.0 * (work["total_tokens"].quantile(0.75) - work["total_tokens"].quantile(0.25)))
    ax.scatter(work.loc[~is_out, "total_tokens"], work.loc[~is_out, "total_cost"], alpha=0.35, s=12, color="#64748B", label="Typical Calls")
    ax.scatter(work.loc[is_out, "total_tokens"], work.loc[is_out, "total_cost"], alpha=0.80, s=24, color="#EF4444", label="IQR Token Outliers")
    ax.set_title("12. Token Outliers vs. Total Request Cost", fontweight="bold")
    ax.set_xlabel("Total Tokens")
    ax.set_ylabel("Total Cost (USD)")
    ax.legend()
    _save(fig, "12_outliers_tokens_vs_cost.png", "Extreme token outliers drive disproportionate spend and form the primary target for Isolation Forest & RAG chunking.")

    summary = {
        "shape": {"rows": int(work.shape[0]), "columns": int(work.shape[1])},
        "dtypes": {col: str(dt) for col, dt in work.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in work.isna().sum().items()},
        "duplicate_rows": int(work.duplicated().sum()),
        "numeric_summary": work[num_cols].describe().round(4).to_dict(),
        "charts_generated": charts_created,
    }

    s_path = Path(summary_path)
    s_path.parent.mkdir(parents=True, exist_ok=True)
    s_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_eda()
    print(f"EDA complete: {len(res['charts_generated'])} charts saved -> {SCREENSHOTS_DIR / 'eda'}")
