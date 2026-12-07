"""
AICostIQ Synthetic Dataset Generator.

Generates a reproducible, realistic dataset of enterprise AI API usage
records (default: 12,000 rows spanning 6 full calendar months) with
meaningful relationships between departments, applications, models,
tokens, costs, latency, failures, anomalies, and estimated revenue.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from config import (
    COUNTRIES,
    COUNTRY_WEIGHTS,
    DATASET_END_DATE,
    DATASET_START_DATE,
    DEFAULT_RECORD_COUNT,
    DEPARTMENT_CONFIG,
    MODEL_CATALOG,
    RANDOM_SEED,
    RAW_DATASET_PATH,
    REQUIRED_COLUMNS,
)

# Token profiles per request type: (in_mean_log, in_sigma, out_mean_log, out_sigma)
REQUEST_TOKEN_PROFILES: Dict[str, Tuple[float, float, float, float]] = {
    "code_generation": (6.7, 0.55, 6.4, 0.55),
    "rag_qa": (7.6, 0.50, 5.7, 0.45),
    "summarization": (7.5, 0.55, 5.6, 0.45),
    "data_extraction": (7.3, 0.50, 5.3, 0.45),
    "content_creation": (6.5, 0.50, 6.6, 0.50),
    "chat_assistant": (6.1, 0.50, 5.2, 0.45),
    "classification": (5.6, 0.45, 3.8, 0.40),
    "translation": (6.3, 0.50, 6.2, 0.50),
}

# Department revenue multipliers (realistic USD value attributable per successful API call)
DEPARTMENT_REVENUE_BASELINE: Dict[str, Tuple[float, float]] = {
    "Sales": (0.018, 0.068),
    "Customer Support": (0.010, 0.036),
    "Engineering": (0.014, 0.048),
    "Marketing": (0.011, 0.038),
    "Finance": (0.006, 0.022),
    "Research": (0.009, 0.032),
    "HR": (0.002, 0.009),
}

DEPT_PREFIX = {
    "Engineering": "ENG",
    "Marketing": "MKT",
    "Finance": "FIN",
    "HR": "HR",
    "Customer Support": "SUP",
    "Sales": "SLS",
    "Research": "RND",
}


def _build_user_directory(rng: np.random.Generator) -> List[Dict[str, str]]:
    """Create a deterministic pool of enterprise users mapped to departments, teams, and countries."""
    users: List[Dict[str, str]] = []
    for dept_name, dept_info in DEPARTMENT_CONFIG.items():
        prefix = DEPT_PREFIX[dept_name]
        teams = dept_info["teams"]
        user_count = int(dept_info["user_count"])

        # Skewed activity weights so some users are power users
        raw_weights = rng.pareto(a=2.0, size=user_count) + 0.5
        raw_weights = raw_weights / raw_weights.sum()

        for idx in range(user_count):
            user_id = f"USR-{prefix}-{idx + 1:03d}"
            team = teams[idx % len(teams)]
            country = str(rng.choice(COUNTRIES, p=COUNTRY_WEIGHTS))
            role = "Senior Specialist" if idx < max(2, user_count // 4) else "Analyst / Developer"
            users.append(
                {
                    "user_id": user_id,
                    "department": dept_name,
                    "team": team,
                    "country": country,
                    "role": role,
                    "activity_weight": float(raw_weights[idx]),
                }
            )
    return users


def _generate_timestamps(
    rng: np.random.Generator,
    n_records: int,
    start_date: str,
    end_date: str,
) -> pd.DatetimeIndex:
    """
    Generate realistic timestamps with:
    - Upward 6-month adoption + Q3/Q4 seasonal peaks
    - Higher weekday vs. weekend volume
    - Business-hour intraday peaks
    """
    days = pd.date_range(start=start_date, end=end_date, freq="D")

    # Monthly seasonal multiplier (June -> November growth + Sep launch + Nov peak)
    month_multipliers = {6: 0.82, 7: 0.90, 8: 0.98, 9: 1.15, 10: 1.10, 11: 1.32}

    day_weights = np.zeros(len(days), dtype=float)
    for i, day in enumerate(days):
        m_mult = month_multipliers.get(day.month, 1.0)
        # Weekdays (Mon=0..Fri=4) have ~2.5x traffic compared to weekends
        dow_mult = 1.0 if day.dayofweek < 5 else 0.38
        # Slight mid-week boost (Tue-Thu)
        if day.dayofweek in (1, 2, 3):
            dow_mult *= 1.15
        # Small daily random noise
        noise = rng.uniform(0.88, 1.12)
        day_weights[i] = m_mult * dow_mult * noise

    day_probs = day_weights / day_weights.sum()
    chosen_day_indices = rng.choice(len(days), size=n_records, p=day_probs)

    # Intraday hour weights (peak 09:00-18:00, low overnight with occasional batch jobs)
    hour_weights = np.array(
        [
            0.012, 0.010, 0.010, 0.010, 0.012, 0.018,
            0.030, 0.045, 0.065, 0.088, 0.095, 0.092,
            0.075, 0.085, 0.090, 0.085, 0.075, 0.058,
            0.040, 0.030, 0.025, 0.018, 0.014, 0.013,
        ],
        dtype=float,
    )
    hour_probs = hour_weights / hour_weights.sum()
    chosen_hours = rng.choice(24, size=n_records, p=hour_probs)
    chosen_minutes = rng.integers(0, 60, size=n_records)
    chosen_seconds = rng.integers(0, 60, size=n_records)

    base_dates = days[chosen_day_indices]
    timestamps = (
        base_dates
        + pd.to_timedelta(chosen_hours, unit="h")
        + pd.to_timedelta(chosen_minutes, unit="m")
        + pd.to_timedelta(chosen_seconds, unit="s")
    )
    return pd.DatetimeIndex(timestamps).sort_values()


def generate_synthetic_dataset(
    n_records: int = DEFAULT_RECORD_COUNT,
    seed: int = RANDOM_SEED,
    start_date: str = DATASET_START_DATE,
    end_date: str = DATASET_END_DATE,
    output_path: Path | str | None = RAW_DATASET_PATH,
) -> pd.DataFrame:
    """
    Generate a realistic, reproducible synthetic AI API usage dataset.

    Args:
        n_records: Number of API usage records to generate (recommended >= 10,000).
        seed: Random seed for reproducibility.
        start_date: Inclusive start date (YYYY-MM-DD).
        end_date: Inclusive end date (YYYY-MM-DD).
        output_path: Optional CSV destination path. Pass None to skip saving to disk.

    Returns:
        DataFrame with all 20 canonical AICostIQ columns sorted chronologically.
    """
    if n_records < 1:
        raise ValueError("n_records must be a positive integer.")

    rng = np.random.default_rng(seed)
    users = _build_user_directory(rng)
    users_by_dept: Dict[str, List[Dict[str, str]]] = {}
    user_probs_by_dept: Dict[str, np.ndarray] = {}

    for dept_name in DEPARTMENT_CONFIG:
        dept_users = [u for u in users if u["department"] == dept_name]
        users_by_dept[dept_name] = dept_users
        probs = np.array([u["activity_weight"] for u in dept_users], dtype=float)
        user_probs_by_dept[dept_name] = probs / probs.sum()

    timestamps = _generate_timestamps(rng, n_records, start_date, end_date)

    dept_names = list(DEPARTMENT_CONFIG.keys())
    dept_weights = np.array(
        [DEPARTMENT_CONFIG[d]["traffic_weight"] for d in dept_names], dtype=float
    )
    dept_weights = dept_weights / dept_weights.sum()
    sampled_depts = rng.choice(dept_names, size=n_records, p=dept_weights)

    # Pre-decide anomaly indices (~1.5% anomalous requests)
    anomaly_flags = rng.random(n_records) < 0.015

    records: List[Dict[str, object]] = []

    for i in range(n_records):
        dept = str(sampled_depts[i])
        dept_cfg = DEPARTMENT_CONFIG[dept]
        is_anomaly = bool(anomaly_flags[i])

        # Select user within department (weighted by user activity)
        dept_users = users_by_dept[dept]
        u_idx = int(rng.choice(len(dept_users), p=user_probs_by_dept[dept]))
        user_info = dept_users[u_idx]
        user_id = user_info["user_id"]
        team = user_info["team"]
        country = user_info["country"]

        application_name = str(rng.choice(dept_cfg["applications"]))
        request_type = str(rng.choice(dept_cfg["request_types"]))

        # Select model according to department preferences
        model_choices = list(dept_cfg["model_weights"].keys())
        model_probs = np.array(list(dept_cfg["model_weights"].values()), dtype=float)
        model_probs = model_probs / model_probs.sum()
        model_name = str(rng.choice(model_choices, p=model_probs))

        # Anomalies are more likely to accidentally hit expensive models
        if is_anomaly and rng.random() < 0.55:
            model_name = str(rng.choice(["claude-3-opus", "gpt-4-turbo", "gpt-4o"]))

        model_info = MODEL_CATALOG[model_name]
        provider = str(model_info["provider"])

        # Status generation (~95.2% success, ~2.4% failed, ~1.4% rate_limited, ~1.0% timeout)
        status_roll = rng.random()
        if status_roll < 0.952:
            status = "success"
        elif status_roll < 0.976:
            status = "failed"
        elif status_roll < 0.990:
            status = "rate_limited"
        else:
            status = "timeout"

        # Token generation tied to request_type
        in_mu, in_sigma, out_mu, out_sigma = REQUEST_TOKEN_PROFILES[request_type]
        input_tokens = int(np.clip(rng.lognormal(mean=in_mu, sigma=in_sigma), 40, 24000))
        output_tokens = int(np.clip(rng.lognormal(mean=out_mu, sigma=out_sigma), 20, 6000))

        # Inject realistic anomalous token surges (e.g., unchunked document dumps / runaway prompts)
        if is_anomaly and status == "success":
            input_tokens = int(rng.integers(18000, 68000))
            output_tokens = int(rng.integers(1400, 5800))

        # Respect model context window safely
        max_ctx = int(model_info["context_window"])
        if input_tokens + output_tokens > max_ctx:
            input_tokens = min(input_tokens, int(max_ctx * 0.75))
            output_tokens = min(output_tokens, max_ctx - input_tokens)

        # Failed / rate-limited calls produce zero output tokens; timeouts may produce partial output
        if status in ("failed", "rate_limited"):
            output_tokens = 0
        elif status == "timeout":
            output_tokens = int(output_tokens * rng.uniform(0.0, 0.25))

        total_tokens = input_tokens + output_tokens

        # Exact cost calculation (USD)
        input_cost = round((input_tokens / 1_000_000.0) * float(model_info["input_cost_per_1m"]), 6)
        output_cost = round((output_tokens / 1_000_000.0) * float(model_info["output_cost_per_1m"]), 6)
        total_cost = round(input_cost + output_cost, 6)

        # Realistic response time (ms)
        base_lat = float(model_info["base_latency_ms"])
        token_lat = output_tokens * 0.85 + input_tokens * 0.04
        jitter = rng.lognormal(mean=0.0, sigma=0.22)
        response_time_ms = int(max(85, (base_lat + token_lat) * jitter))

        if status == "rate_limited":
            response_time_ms = int(rng.integers(90, 320))
        elif status == "failed":
            response_time_ms = int(rng.integers(180, 1200))
        elif status == "timeout":
            response_time_ms = int(rng.integers(9500, 18500))
        elif is_anomaly:
            response_time_ms = int(max(response_time_ms, rng.integers(5500, 14500)))

        # Business Value & Estimated Revenue with meaningful business drivers
        if status != "success":
            business_value = "Low"
            estimated_revenue = 0.0
        else:
            rev_low, rev_high = DEPARTMENT_REVENUE_BASELINE[dept]
            # Base value scaled by model quality & request usefulness
            quality_factor = float(model_info["quality_score"]) / 8.5
            raw_rev = rng.uniform(rev_low, rev_high) * quality_factor

            # Occasional unoptimized / low-value expensive calls (real enterprise waste!)
            is_wasteful = (is_anomaly and rng.random() < 0.70) or (
                model_name in ("claude-3-opus", "gpt-4-turbo") and rng.random() < 0.28
            )
            if is_wasteful:
                raw_rev *= rng.uniform(0.02, 0.15)
                business_value = "Low"
            else:
                # High-impact applications boost business value
                if application_name in ("CodeAssist IDE", "ProposalBuilder", "TicketTriage", "CampaignGen"):
                    raw_rev *= rng.uniform(1.05, 1.45)

                if raw_rev >= 0.032:
                    business_value = "High"
                elif raw_rev >= 0.014:
                    business_value = "Medium"
                else:
                    business_value = "Low"

            estimated_revenue = round(float(raw_rev), 4)

        records.append(
            {
                "request_id": f"REQ-2026-{i + 1:06d}",
                "timestamp": timestamps[i].strftime("%Y-%m-%d %H:%M:%S"),
                "user_id": user_id,
                "department": dept,
                "team": team,
                "application_name": application_name,
                "provider": provider,
                "model_name": model_name,
                "request_type": request_type,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "total_tokens": total_tokens,
                "input_cost": input_cost,
                "output_cost": output_cost,
                "total_cost": total_cost,
                "response_time_ms": response_time_ms,
                "status": status,
                "country": country,
                "business_value": business_value,
                "estimated_revenue": estimated_revenue,
            }
        )

    df = pd.DataFrame(records, columns=REQUIRED_COLUMNS)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)

    return df


if __name__ == "__main__":
    generated = generate_synthetic_dataset()
    print(f"Generated {len(generated):,} synthetic AI API records -> {RAW_DATASET_PATH}")
