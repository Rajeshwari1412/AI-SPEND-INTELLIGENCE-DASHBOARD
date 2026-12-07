# AICostIQ — Algorithm Evaluation, Explainability & Limitations

This document records the empirical evaluation results obtained by running `python -m ml.evaluate` against the 12,000-record AICostIQ SQLite database (`2026-06-01` to `2026-11-30`), explains how each algorithm produces interpretable outputs, and documents known limitations.

---

## 1. Anomaly Detection — Isolation Forest (`ml/anomaly_detection.py`)

### Algorithm & Explainability Design
- **Features Used (6 standardized inputs):** `input_tokens`, `output_tokens`, `total_cost`, `response_time_ms`, `cost_per_1k_tokens`, and `user_hourly_calls`.
- **Scaling:** `StandardScaler` normalizes token counts (thousands) and dollar costs (fractions of a cent) onto zero-mean unit-variance scales so no single feature dominates tree splits.
- **Per-Record Explainability:**
  - `anomaly_score`: Inverted `decision_function` (higher = more anomalous).
  - `anomaly_reason`: Domain rule tags (`Token Surge`, `High Cost`, `Latency Spike`, `Request Burst`).
  - `feature_drivers`: Top 2 contributing standardized Z-scores per call (e.g., `input_tokens (+5.4σ), total_cost (+4.9σ)`).

### Empirical Evaluation Results
1. **Live Database Sensitivity Sweep (`n = 12,000` records, Total Spend = `\$143.54`):**

| Contamination | Flagged Calls | Flagged (%) | Share of Total Spend (%) | Cost Separation Ratio | Token Separation Ratio |
|---:|---:|---:|---:|---:|---:|
| `0.010` | 120 | 1.0% | 42.21% | 72.30× | 27.06× |
| `0.015` | 180 | 1.5% | 45.30% | 54.39× | 25.71× |
| **`0.020`** | **240** | **2.0%** | **47.93%** | **45.10×** | **19.96×** |
| `0.030` | 360 | 3.0% | 51.89% | 34.88× | 13.91× |
| `0.050` | 600 | 5.0% | 55.78% | 23.97× | 8.80× |

   At the default `contamination = 0.02`, the top 2% flagged requests account for **47.93%** (`\$68.80`) of total AI spend, averaging `\$0.2867/call` vs. `\$0.0064/call` for normal requests.

2. **Controlled Labeled-Injection Benchmark (`n = 1,000` clean baseline rows, `30` injected anomalies):**
   - **Precision:** `0.7667`
   - **Recall:** `0.7667`
   - **F1-Score:** `0.7667`
   - **ROC-AUC:** `0.9838`
   - *Interpretation:* High ROC-AUC (`0.9838`) shows strong ranking separation between normal and anomalous calls; the `0.7667` Precision/Recall reflects boundary overlap between subtle injected anomalies and natural heavy-tail requests at a fixed cutoff.

### Limitations
- **No Production Ground Truth:** Unsupervised logs lack labeled anomaly flags, requiring periodic human review or synthetic injection checks.
- **Contamination Sensitivity:** Threshold choice directly trades false-positive alert fatigue against missed tail spend.
- **Global Scaling Bias:** Comparing all departments in one scaler can flag naturally long-context Engineering/Research RAG calls more often than short HR classifications.
- **Point-in-Time Scope:** Captures hourly burst counts per user, not multi-day gradual prompt-bloat drift.

---

## 2. Cost Forecasting — Chronological 3-Model Comparison (`ml/forecasting.py`)

### Validation Methodology (Leakage-Free)
- Daily spend (`n = 183` days) is split strictly chronologically into **146 training days** (80%) and **37 holdout test days** (20%).
- Compares:
  1. **7-Day Moving Average (Baseline)**
  2. **Ridge Regression** (linear time trend + weekend indicator + weekly & monthly Fourier terms)
  3. **Holt-Winters Exponential Smoothing** (additive trend + 7-day additive seasonality)

### Empirical Holdout Results

| Model | MAE (USD) | RMSE (USD) | MAPE (%) | R² Score |
|---|---:|---:|---:|---:|
| **Holt-Winters (Exponential Smoothing)** | **\$0.4660** | **\$0.6656** | **54.10%** | **0.1882** |
| Ridge Regression (Trend + Seasonality) | \$0.4752 | \$0.6714 | 59.03% | 0.1741 |
| 7-Day Moving Average (Baseline) | \$0.5371 | \$0.8001 | 79.40% | -0.1728 |

- **Selected Winner:** Holt-Winters achieves the lowest holdout RMSE (`\$0.6656`) and MAE (`\$0.4660`), outperforming the naive 7-day baseline across every metric (next 30-day projection: **\$29.95**).

### Limitations
- **Outlier-Driven Variance:** Daily AI spend contains sporadic multi-dollar token spikes (~1.5% of requests), which caps daily $R^2$ (`0.1882`) and elevates percentage error (`MAPE = 54.10%`) even when the weekly trend is captured accurately.
- **Stationarity Assumption:** Cannot anticipate sudden model price changes, prompt rewrites, or product launches.
- **Horizon Uncertainty:** 90-day forecasts extrapolate beyond half of the 6-month training span and carry widening error bands.

---

## 3. Usage Segmentation — K-Means Clustering (`ml/clustering.py`)

### Empirical Evaluation (`n = 116` active users)

| Clusters (`K`) | Silhouette Score | Inertia |
|---:|---:|---:|
| **`2`** | **`0.6511`** | `306.33` |
| `3` | `0.4547` | `207.44` |
| `4` | `0.4437` | `127.10` |
| `5` | `0.4060` | `95.44` |
| `6` | `0.3361` | `82.71` |

- **Interpretation & Trade-off:** `K = 2` maximizes Silhouette Score (`0.6511`) by cleanly separating high-activity power users from routine users, while `K = 4` (`0.4437`) provides finer FinOps persona granularity (`Heavy High-Spend Power Users`, `High-ROI Active Builders`, `Moderate Steady Adopters`, `Light Occasional Users`).
- **Limitations:** Assumes spherical clusters in standardized space and is sensitive to extreme power-user outliers.

---

## 4. Model Comparison & Explainable Cost Optimization (`analysis/insights.py`)

### Workload-Normalized & Balanced Model Comparison
- Instead of picking the cheapest model, the **Efficiency Index (0–100)** weights **Quality (`35%`) + Cost Efficiency (`30%`) + Speed (`20%`) + Reliability (`15%`)**, and `compare_models_by_workload` evaluates `63` `(request_type, model)` pairs within identical tasks.
- Top balanced leaders observed: `gemini-1.5-flash` (`91.0/100`), `llama-3-8b-instruct` (`90.9/100`), and `gpt-4o-mini` (`89.3/100`).

### Explainable Counterfactual Savings Observed
- **Model Right-Sizing:** Migrating `749` routine/low-value `claude-3-opus` & `gpt-4-turbo` calls (`\$68.62`) to `gpt-4o-mini` (`\$0.8213`) yields **\$67.79** estimated savings.
- **Token Guardrails:** Capping `240` anomalous prompt spikes (`\$68.80`) with a conservative 65% RAG-chunking reduction yields **\$44.72** estimated savings.
- **ROI & Failure Audits:** `844` top-decile negative-margin calls (`-\$84.12` net margin) and `576` non-success calls (`\$1.97` wasted input cost).

### Optimization Limitations
- **Non-Additivity of Savings:** Counterfactual estimates overlap (e.g., an anomalous `claude-3-opus` call appears in both Model Right-Sizing and Token Guardrails) and must **not** be summed naively as independent savings.
- **Static Quality Priors:** Catalog quality scores (`7.5–9.4`) do not replace task-specific A/B evaluation before migrating production prompts.
- **Revenue Proxy Assumptions:** `estimated_revenue` is an attributed business value metric rather than direct audited accounting cashflow.
