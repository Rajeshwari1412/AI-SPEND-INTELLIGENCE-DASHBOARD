"""
AICostIQ Anomaly Detection & Explainability Module (Isolation Forest).

Detects unusual AI API spending, token surges, latency spikes, and
high-frequency bursts using Scikit-learn's Isolation Forest, with
per-feature Z-score attributions and benchmark evaluation metrics.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score
from sklearn.preprocessing import StandardScaler


ANOMALY_FEATURES = [
    "input_tokens",
    "output_tokens",
    "total_cost",
    "response_time_ms",
    "cost_per_1k_tokens",
    "user_hourly_calls",
]


def _prepare_anomaly_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer standardized behavioral & cost features for Isolation Forest."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"])
    work["cost_per_1k_tokens"] = np.where(
        work["total_tokens"] > 0,
        (work["total_cost"] / work["total_tokens"]) * 1000.0,
        0.0,
    )
    work["_user_hour"] = (
        work["user_id"].astype(str) + "_" + work["timestamp"].dt.strftime("%Y-%m-%d %H")
    )
    freq_map = work["_user_hour"].value_counts().to_dict()
    work["user_hourly_calls"] = work["_user_hour"].map(freq_map).astype(float)
    work.drop(columns=["_user_hour"], inplace=True)
    return work


def detect_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.02,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Run Isolation Forest anomaly detection with per-feature Z-score explainability.

    Args:
        df: Request-level DataFrame queried from database or cleaned ETL output.
        contamination: Expected proportion of anomalies (e.g., 0.02 = 2%).
        random_state: Random seed for reproducible results.

    Returns:
        Tuple `(annotated_df, summary_dict)`.
    """
    if df is None or df.empty:
        return pd.DataFrame(), {"total_records": 0, "anomaly_count": 0, "anomaly_pct": 0.0}

    work = _prepare_anomaly_features(df)

    if len(work) < 15:
        work["anomaly_flag"] = "Normal"
        work["anomaly_score"] = 0.0
        work["anomaly_reason"] = "Insufficient sample size (<15 rows)"
        work["feature_drivers"] = "N/A"
        return work, {
            "total_records": len(work),
            "anomaly_count": 0,
            "anomaly_pct": 0.0,
            "anomalous_spend_usd": 0.0,
            "cost_separation_ratio": 0.0,
            "token_separation_ratio": 0.0,
            "features_used": ANOMALY_FEATURES,
        }

    X = work[ANOMALY_FEATURES].fillna(0.0).astype(float).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    safe_contam = float(np.clip(contamination, 0.005, 0.25))
    iso = IsolationForest(
        n_estimators=150,
        contamination=safe_contam,
        random_state=random_state,
        n_jobs=1,
    )
    preds = iso.fit_predict(X_scaled)
    # Invert decision_function so HIGHER anomaly_score means MORE anomalous
    raw_scores = -iso.decision_function(X_scaled)

    work["anomaly_flag"] = np.where(preds == -1, "Anomaly", "Normal")
    work["anomaly_score"] = np.round(raw_scores, 4)

    # Explainable Z-score attribution per request
    p95_tokens = float(work["total_tokens"].quantile(0.95))
    p95_cost = float(work["total_cost"].quantile(0.95))
    p95_lat = float(work["response_time_ms"].quantile(0.95))
    p95_burst = float(work["user_hourly_calls"].quantile(0.95))

    reasons: List[str] = []
    drivers: List[str] = []
    for idx, (_, row) in enumerate(work.iterrows()):
        z_vec = X_scaled[idx]
        top_pos = sorted(
            [(ANOMALY_FEATURES[j], float(z_vec[j])) for j in range(len(ANOMALY_FEATURES))],
            key=lambda pair: abs(pair[1]),
            reverse=True,
        )[:2]
        driver_str = ", ".join(f"{name} ({z:+.1f}σ)" for name, z in top_pos)
        drivers.append(driver_str)

        if row["anomaly_flag"] == "Normal":
            reasons.append("Within normal bounds")
            continue
        tags = []
        if row["total_tokens"] >= p95_tokens:
            tags.append("Token Surge")
        if row["total_cost"] >= p95_cost:
            tags.append("High Cost")
        if row["response_time_ms"] >= p95_lat:
            tags.append("Latency Spike")
        if row["user_hourly_calls"] >= max(p95_burst, 3.0):
            tags.append("Request Burst")
        reasons.append(", ".join(tags) if tags else "Multi-feature Outlier")

    work["anomaly_reason"] = reasons
    work["feature_drivers"] = drivers

    anoms = work[work["anomaly_flag"] == "Anomaly"]
    normals = work[work["anomaly_flag"] == "Normal"]

    anom_avg_cost = float(anoms["total_cost"].mean()) if not anoms.empty else 0.0
    norm_avg_cost = float(normals["total_cost"].mean()) if not normals.empty else 0.0
    anom_avg_tok = float(anoms["total_tokens"].mean()) if not anoms.empty else 0.0
    norm_avg_tok = float(normals["total_tokens"].mean()) if not normals.empty else 0.0

    summary = {
        "total_records": int(len(work)),
        "anomaly_count": int(len(anoms)),
        "anomaly_pct": round((len(anoms) / len(work)) * 100.0, 2),
        "anomalous_spend_usd": round(float(anoms["total_cost"].sum()), 4),
        "normal_avg_cost": round(norm_avg_cost, 6),
        "anomaly_avg_cost": round(anom_avg_cost, 6),
        "cost_separation_ratio": round(anom_avg_cost / max(norm_avg_cost, 1e-8), 2),
        "token_separation_ratio": round(anom_avg_tok / max(norm_avg_tok, 1e-8), 2),
        "features_used": ANOMALY_FEATURES,
    }
    return work, summary


def evaluate_anomaly_detector(
    df: pd.DataFrame,
    contamination_grid: List[float] | None = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Evaluate Isolation Forest behavior in two ways:
    1. Contamination sensitivity sweep on the real dataset (separation ratios & spend share).
    2. Controlled labeled injection benchmark (Precision, Recall, F1, ROC-AUC).
    """
    if df is None or len(df) < 100:
        return {"error": "Need at least 100 rows to evaluate anomaly detection."}

    grid = contamination_grid or [0.01, 0.015, 0.02, 0.03, 0.05]
    sweep_rows = []
    total_spend = max(float(df["total_cost"].sum()), 1e-8)

    for c in grid:
        _, summ = detect_anomalies(df, contamination=c, random_state=random_state)
        sweep_rows.append(
            {
                "contamination": c,
                "flagged_count": summ["anomaly_count"],
                "flagged_pct": summ["anomaly_pct"],
                "anomalous_spend_share_pct": round((summ["anomalous_spend_usd"] / total_spend) * 100.0, 2),
                "cost_separation_ratio": summ["cost_separation_ratio"],
                "token_separation_ratio": summ["token_separation_ratio"],
            }
        )

    # Labeled injection benchmark on a normal baseline subset
    rng = np.random.default_rng(random_state)
    clean_mask = df["total_tokens"] <= df["total_tokens"].quantile(0.90)
    base = df[clean_mask].sample(
        n=min(1000, int(clean_mask.sum())),
        random_state=random_state,
    ).copy()
    base["ground_truth_anomaly"] = 0

    n_inject = max(15, int(len(base) * 0.03))
    inject_idx = rng.choice(base.index, size=n_inject, replace=False)
    base.loc[inject_idx, "ground_truth_anomaly"] = 1
    base.loc[inject_idx, "input_tokens"] = base.loc[inject_idx, "input_tokens"] * rng.integers(12, 25, size=n_inject)
    base.loc[inject_idx, "output_tokens"] = base.loc[inject_idx, "output_tokens"] * rng.integers(5, 12, size=n_inject)
    base.loc[inject_idx, "total_tokens"] = base.loc[inject_idx, "input_tokens"] + base.loc[inject_idx, "output_tokens"]
    base.loc[inject_idx, "total_cost"] = base.loc[inject_idx, "total_cost"] * rng.uniform(10.0, 25.0, size=n_inject)
    base.loc[inject_idx, "response_time_ms"] = np.round(
        base.loc[inject_idx, "response_time_ms"] * rng.uniform(4.0, 9.0, size=n_inject)
    ).astype(int)

    scored, _ = detect_anomalies(base, contamination=n_inject / len(base), random_state=random_state)
    y_true = base["ground_truth_anomaly"].to_numpy()
    y_pred = (scored["anomaly_flag"] == "Anomaly").astype(int).to_numpy()
    y_score = scored["anomaly_score"].to_numpy()

    prec, rec, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    auc = float(roc_auc_score(y_true, y_score))

    return {
        "sensitivity_df": pd.DataFrame(sweep_rows),
        "benchmark_metrics": {
            "sample_size": int(len(base)),
            "injected_anomalies": int(n_inject),
            "precision": round(float(prec), 4),
            "recall": round(float(rec), 4),
            "f1_score": round(float(f1), 4),
            "roc_auc": round(auc, 4),
        },
        "limitations": [
            "Unsupervised training has no ground-truth labels in live production logs; precision/recall must be verified via domain review or synthetic injection.",
            "Results depend heavily on the `contamination` hyperparameter (too high causes false positives; too low misses subtle anomalies).",
            "Global `StandardScaler` compares all departments together, so naturally verbose Engineering RAG calls can appear more anomalous than compact HR classifications.",
            "Evaluates each request independently (except hourly user count) and does not model multi-day sequential drift.",
        ],
    }
