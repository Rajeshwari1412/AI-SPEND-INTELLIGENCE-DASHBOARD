# AICostIQ — Technical Project Documentation

## Abstract
**AICostIQ** is an end-to-end AI FinOps, Data Analytics, and Machine Learning platform built to monitor, diagnose, forecast, and optimize enterprise Large Language Model (LLM) API expenditure. Combining Python ETL pipelines, a normalized PostgreSQL/SQLite relational warehouse, 25 analytical SQL queries, Exploratory Data Analysis (12 visualizations), Isolation Forest anomaly detection, chronological cost forecasting, K-Means user segmentation, Power BI star-schema exports, and a 10-page interactive Streamlit application, AICostIQ transforms raw token logs into actionable ROI decisions.

---

## 1. Introduction
As enterprises integrate generative AI into Engineering, Sales, Customer Support, Marketing, Finance, HR, and Research workflows, API token spending grows unpredictably. Without granular telemetry tying model pricing and token consumption to business outcomes, organizations experience silent budget overruns and suboptimal model routing.

## 2. Existing System & Limitations
Traditional cloud billing portals provide only coarse monthly vendor invoices:
- No cross-provider unified view across OpenAI, Anthropic, Google, and Meta.
- No linkage between API spend, department budgets, request outcomes, and business ROI.
- No automated anomaly detection for unchunked prompts or retry loops.
- No counterfactual cost-saving guidance comparing models on comparable workloads.

## 3. Proposed System
AICostIQ introduces a unified analytics architecture featuring:
1. Automated ETL validation, cleaning, deduplication, and derived cost-unit enrichment.
2. A normalized 6-table relational schema supporting PostgreSQL and zero-setup SQLite fallback.
3. Interactive multi-page Streamlit dashboards driven live by parameterized SQL queries.
4. Machine Learning diagnostics with quantitative evaluation and transparent limitations.
5. Exportable Power BI star-schema tables, SQL views, and 16 DAX measures.

## 4. Methodology
1. **Data Modeling & Generation:** Simulated 12,000 realistic API calls across 6 calendar months (`2026-06-01` to `2026-11-30`) with fixed seed `42`, modeling weekday/weekend traffic, seasonal peaks, realistic per-1M token pricing, ~4.8% failure/rate-limit/timeout rates, and ~1.5% anomalous token/latency spikes.
2. **ETL Pipeline:** `extract.py` ingests CSV/Excel files safely; `transform.py` deduplicates `request_id`, parses timestamps, repairs invalid numeric fields, computes `cost_per_1k_tokens` and `net_benefit`, and flags IQR outliers; `load.py` loads dimensions and facts idempotently.
3. **SQL Analytics & EDA:** `queries.sql` implements 25 queries using CTEs, window functions (`OVER`, `LAG`, `RANK`), `CASE`, and joins; `eda.py` produces 12 Matplotlib/Seaborn charts.
4. **Machine Learning:**
   - *Isolation Forest* flags multi-feature cost/token/latency/burst outliers with Z-score attribution.
   - *Chronological Forecasting* compares 7-Day Moving Average, Ridge Regression, and Holt-Winters Exponential Smoothing on an 80/20 time-ordered split.
   - *K-Means Clustering* segments users by request frequency, tokens, spend, and revenue.
5. **Explainable Optimization:** Generates counterfactual savings calculations with explicit quality/latency trade-offs and non-additivity caveats.

## 5. Implementation Summary
- **Backend & Data:** `config.py`, `utils/`, `etl/`, `database/`
- **Analytics & ML:** `analysis/`, `ml/`
- **Frontend:** `app.py` and `dashboard/` (10 modular views)
- **BI & QA:** `powerbi/`, `tests/` (unit, SQL, ML, ETL, and safety tests)

## 6. Results
- **Dataset Scale:** 12,000 records, 28,357,062 tokens, `$143.54` total AI spend, `$310.41` estimated revenue (`116.3%` overall ROI).
- **Anomaly Detection:** Isolation Forest (`contamination=0.02`) isolates 240 calls capturing `47.93%` (`$68.80`) of total AI spend (`45.10x` cost separation; `0.9838` ROC-AUC on injection benchmark).
- **Forecasting:** Holt-Winters outperforms baseline (`RMSE $0.6656` vs. `$0.8001`; `MAE $0.4660` vs. `$0.5371`).
- **Optimization:** Identifies `$67.79` potential counterfactual savings by migrating 749 routine/low-value `claude-3-opus` and `gpt-4-turbo` calls to `gpt-4o-mini`.

## 7. Limitations
- Synthetic dataset simulates enterprise patterns; production deployments must connect to real LLM gateway telemetry.
- Estimated revenue is an attribution proxy rather than audited financial ledger revenue.
- Counterfactual optimization savings across overlapping rules are non-additive.
- Forecasting assumes historical weekly seasonality continues without abrupt pricing or traffic shifts.

## 8. Conclusion & Future Scope
AICostIQ demonstrates a production-style enterprise AI FinOps analytics platform uniting Data Engineering, SQL, EDA, Machine Learning, Power BI, and interactive SaaS visualization. Future iterations can add live OpenTelemetry LLM gateway streaming, automated budget webhook alerts, and online A/B prompt quality evaluation.
