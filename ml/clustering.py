"""
AICostIQ Usage Segmentation Module (K-Means Clustering & Evaluation).

Segments enterprise users based on request frequency, token consumption,
total spend, and average cost per request, and evaluates cluster quality
using Silhouette Score and Inertia across K=2..6.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


CLUSTER_FEATURES = [
    "total_requests",
    "total_tokens",
    "total_cost",
    "avg_cost_per_request",
    "total_revenue",
]


def segment_users(
    user_df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cluster users into behavioral segments using K-Means.

    Returns:
        Tuple `(clustered_users_df, cluster_summary_df)`.
    """
    if user_df is None or user_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    work = user_df.copy()
    k = min(int(n_clusters), len(work))
    if k < 2:
        work["cluster_id"] = 0
        work["segment_name"] = "Single Segment"
        summary = work.groupby("segment_name", as_index=False).agg(
            user_count=("user_id", "count"),
            avg_requests=("total_requests", "mean"),
            avg_tokens=("total_tokens", "mean"),
            avg_spend=("total_cost", "mean"),
            total_spend=("total_cost", "sum"),
        )
        return work, summary

    X = work[CLUSTER_FEATURES].fillna(0.0).astype(float).values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    work["cluster_id"] = km.fit_predict(X_scaled)

    centroids = (
        work.groupby("cluster_id", as_index=False)
        .agg(
            user_count=("user_id", "count"),
            avg_requests=("total_requests", "mean"),
            avg_tokens=("total_tokens", "mean"),
            avg_spend=("total_cost", "mean"),
            avg_cost_req=("avg_cost_per_request", "mean"),
            avg_revenue=("total_revenue", "mean"),
            total_spend=("total_cost", "sum"),
        )
        .sort_values("avg_spend", ascending=False)
        .reset_index(drop=True)
    )

    label_palette = [
        "Heavy High-Spend Power Users",
        "High-ROI Active Builders",
        "Moderate Steady Adopters",
        "Light Occasional Users",
    ]
    id_to_name: Dict[int, str] = {}
    for rank, row in centroids.iterrows():
        cid = int(row["cluster_id"])
        if rank < len(label_palette):
            id_to_name[cid] = label_palette[rank]
        else:
            id_to_name[cid] = f"Segment {rank + 1}"

    work["segment_name"] = work["cluster_id"].map(id_to_name)
    centroids["segment_name"] = centroids["cluster_id"].map(id_to_name)
    return work, centroids


def evaluate_clustering(
    user_df: pd.DataFrame,
    k_range: List[int] | None = None,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Evaluate K-Means clustering across K values using Silhouette Score and Inertia."""
    if user_df is None or len(user_df) < 6:
        return {"error": "Need at least 6 users to evaluate clustering."}

    X = user_df[CLUSTER_FEATURES].fillna(0.0).astype(float).values
    X_scaled = StandardScaler().fit_transform(X)
    ks = [k for k in (k_range or [2, 3, 4, 5, 6]) if 2 <= k < len(user_df)]

    rows = []
    for k in ks:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels))
        rows.append(
            {
                "k": k,
                "silhouette_score": round(sil, 4),
                "inertia": round(float(km.inertia_), 2),
            }
        )

    eval_df = pd.DataFrame(rows)
    best_k = int(eval_df.sort_values("silhouette_score", ascending=False).iloc[0]["k"])
    return {
        "evaluation_df": eval_df,
        "recommended_k": best_k,
        "limitations": [
            "K-Means assumes roughly spherical, equal-variance clusters in standardized feature space.",
            "Extreme power-user outliers can pull centroids outward unless monitored separately.",
            "Cluster counts (`K`) are heuristic and should be validated against business personas.",
        ],
    }
