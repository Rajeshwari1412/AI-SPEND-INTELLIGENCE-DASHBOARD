# AICostIQ — Intelligent AI Usage, Token Cost Optimization & Business ROI Analytics Platform

[![Python 3.12](https://img.shields.io/badge/Python-3.12-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)
[![Database](https://img.shields.io/badge/Database-PostgreSQL%20%7C%20SQLite-336791.svg)](https://www.postgresql.org/)
[![Scikit-Learn](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20Statsmodels-F7931E.svg)](https://scikit-learn.org/)

---

## 1. Project Introduction
**AICostIQ** is an end-to-end enterprise AI FinOps and Data Analytics platform designed to monitor, analyze, forecast, and optimize Artificial Intelligence API usage and expenditure across LLMs (`OpenAI`, `Anthropic`, `Google`, `Meta`). It transforms raw API request logs into executive KPIs, SQL analytics, EDA insights, ML anomaly alerts, spend forecasts, business ROI tracking, and explainable cost-saving recommendations.

## 2. Problem Statement
Organizations adopting LLMs across multiple departments face recurring operational challenges:
- Rapidly escalating token costs with limited per-team or per-model visibility.
- Overuse of expensive flagship/legacy models (`claude-3-opus`, `gpt-4-turbo`) on routine tasks.
- Uncontrolled token spikes from unchunked prompts and retry loops.
- Departmental budget overruns and wasted spend on failed/rate-limited calls.
- Lack of quantitative Business ROI measurement and reliable spend forecasting.

## 3. Objectives
- Generate and validate a realistic, reproducible **12,000-record** multi-provider AI API usage dataset spanning 6 months.
- Build a modular Python **ETL pipeline** supporting CSV/Excel ingestion, cleaning, and deduplication.
- Design a **6-table normalized relational schema** (PostgreSQL primary + SQLite fallback) with **25+ analytical SQL queries**.
- Perform **Exploratory Data Analysis (EDA)** producing 12 labeled statistical visualizations.
- Build a **10-module interactive Streamlit + Plotly dashboard** powered directly by live database queries.
- Implement and benchmark **Machine Learning modules** (Isolation Forest anomaly detection, 3-model chronological forecasting, K-Means user segmentation) with explainable optimization and documented limitations.
- Provide **Power BI-ready star-schema CSV exports**, SQL views, and **16 DAX measures**.

## 4. Key Features
- **Live Database-Backed Streamlit Dashboard** (Light & Dark themes, dynamic date/department/provider/model/status filters, custom budget limit multiplier, one-click filtered CSV export).
- **Balanced Model Comparison & Workload Normalization:** Evaluates Efficiency Index (`35% Quality + 30% Cost + 20% Speed + 15% Reliability`) globally and within identical `request_type` workloads.
- **Explainable Cost Optimization & Offline NL Assistant:** Counterfactual savings math, quality/latency trade-offs, and a deterministic DB-grounded Q&A assistant (optional OpenAI enhancement via `.env`).
- **CSV / Excel Upload Center:** Downloadable sample template, schema validation, missing-column warnings, data cleaning preview, instant charts, cleaned CSV download, and idempotent DB ingestion.
- **Zero-Cost Safe ROI Analytics:** `ROI = ((Estimated Revenue - AI Cost) / AI Cost) * 100` across departments and models.

## 5. Technology Stack
- **Programming:** Python 3.12, Pandas, NumPy, OpenPyXL
- **Databases:** PostgreSQL (primary via `SQLAlchemy` + `psycopg2-binary`), SQLite (zero-setup fallback)
- **Visualization & UI:** Streamlit, Plotly, Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`IsolationForest`, `Ridge`, `KMeans`, `StandardScaler`), Statsmodels (`ExponentialSmoothing`)
- **BI & Testing:** Power BI Desktop (CSV / PostgreSQL views + DAX), Pytest

## 6. Architecture Diagram

```mermaid
flowchart LR
    A["Raw Logs / CSV / Excel\n(data/raw/ or User Upload)"] --> B["ETL Pipeline\n(etl/extract.py, transform.py)"]
    B --> C["Cleaned CSV\n(data/processed/ai_usage_clean.csv)"]
    B --> D["Idempotent DB Loader\n(etl/load.py)"]
    D --> E[("Relational DB\nPostgreSQL / SQLite\n6 Tables + 2 BI Views")]
    E --> F["Parameterized SQL Layer\n(database/db_queries.py & queries.sql)"]
    F --> G["ML & Insights Engine\n(Isolation Forest, Forecasting, K-Means, ROI)"]
    G --> H["Interactive Streamlit App\n(app.py — 10 Pages)"]
    E --> I["Power BI Exports\n(data/exports/ + DAX Measures)"]
```

See [docs/architecture.md](./docs/architecture.md) for full component details.

## 7. Folder Structure

```text
AICostIQ/
├── app.py                      # Main Streamlit application & global sidebar filters
├── config.py                   # Central pricing catalog, budgets, paths & DB config
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template (never commit .env)
├── .gitignore                  # Git exclusion rules
├── README.md                   # Project overview & Windows run guide
├── .streamlit/config.toml        # Streamlit theme & upload settings
├── data/
│   ├── raw/                    # Raw generated dataset (ai_usage_raw.csv)
│   ├── processed/              # Cleaned dataset (ai_usage_clean.csv) & eda_summary.json
│   └── exports/                # Power BI star-schema CSVs & filtered exports
├── database/
│   ├── schema.sql              # 6 normalized relational tables + indexes
│   ├── powerbi_views.sql       # Power BI analytical SQL views
│   ├── queries.sql             # 25 documented analytical SQL queries
│   ├── db_connection.py        # PostgreSQL primary + SQLite fallback manager
│   └── db_queries.py           # Parameterized SQL query layer for Streamlit
├── etl/
│   ├── extract.py              # CSV / Excel extraction & format validation
│   ├── transform.py            # Cleaning, deduplication, cost math & derived features
│   └── load.py                 # Idempotent DB loading without duplicates
├── analysis/
│   ├── eda.py                  # Statistical summary + 12 Matplotlib/Seaborn charts
│   └── insights.py             # Balanced efficiency, ROI, counterfactual recs & Q&A
├── ml/
│   ├── anomaly_detection.py    # Isolation Forest + Z-score drivers + benchmark
│   ├── forecasting.py          # 7-Day MA vs. Ridge vs. Holt-Winters forecasting
│   ├── clustering.py           # K-Means segmentation + Silhouette evaluation
│   └── evaluate.py             # Full quantitative ML benchmark runner
├── dashboard/                  # 10 modular Streamlit page views
├── utils/                      # Synthetic generator, validators & UI helpers
├── powerbi/                    # 16 DAX measures & Power BI Desktop setup guide
├── tests/                      # Pytest unit & integration tests
└── docs/                       # Data dictionary, architecture, ML evaluation & report
```

## 8. Installation Instructions (Windows PowerShell)

```powershell
# 1. Navigate to the project folder
cd "AICostIQ"

# 2. Create & activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure environment variables (optional for PostgreSQL / LLM assistant)
Copy-Item .env.example .env
```

## 9. Database Setup
- **Zero-Setup Mode (Default):** `.env.example` uses `DB_BACKEND=sqlite`, which automatically creates and initializes `data/aicostiq.db` locally.
- **PostgreSQL Mode (Optional Primary):** Create a PostgreSQL database named `aicostiq`, set `DB_BACKEND=postgresql` and your `POSTGRES_*` credentials in `.env` (never commit `.env`), then run the loader.

## 10. Exact Commands to Run the Project (Windows PowerShell)

```powershell
# Step 1: Generate 12,000 reproducible synthetic AI usage records -> data/raw/ai_usage_raw.csv
python -m utils.data_generator

# Step 2: Run the ETL pipeline (clean, validate, enrich -> data/processed/ai_usage_clean.csv)
python -m etl.transform

# Step 3: Load records into PostgreSQL/SQLite idempotently
python -c "import pandas as pd; from etl.load import load_to_database; print(load_to_database(pd.read_csv('data/processed/ai_usage_clean.csv')))"

# Step 4: Run Exploratory Data Analysis (generates 12 charts in docs/screenshots/eda/)
python -m analysis.eda

# Step 5: Run ML & Optimization Benchmark Evaluation
python -m ml.evaluate

# Step 6: Export Power BI CSV datasets & create SQL views -> data/exports/
python -m powerbi.export_powerbi

# Step 7: Run all automated tests
python -m pytest -v

# Step 8: Launch the interactive Streamlit Dashboard
streamlit run app.py
```

## 11. Machine Learning Implementation & Evaluation
Detailed empirical benchmarks and honest algorithm limitations are documented in [docs/ml_evaluation_and_limitations.md](./docs/ml_evaluation_and_limitations.md):
- **Anomaly Detection (`IsolationForest`):** At `contamination=0.02`, isolates 240 requests (2.0%) representing **47.93%** (`$68.80`) of total AI spend (`45.10x` cost separation); achieves **0.9838 ROC-AUC** (`0.7667` F1) on controlled injection benchmarks.
- **Cost Forecasting (Chronological 80/20 Split):** Compares 7-Day Moving Average (`RMSE $0.8001`), Ridge Regression (`RMSE $0.6714`), and Holt-Winters (`RMSE $0.6656`, `MAE $0.4660`, `MAPE 54.10%`).
- **Usage Segmentation (`KMeans`):** Evaluates `K=2..6` via Silhouette Score (`0.6511` at `K=2`; `0.4437` at `K=4` for 4 FinOps user personas).

## 12. Power BI Integration
- Export datasets via `python -m powerbi.export_powerbi` into `data/exports/`.
- Connect Power BI Desktop to the CSVs or PostgreSQL views (`v_powerbi_api_requests`, `v_powerbi_department_monthly_budget`) and add the 16 measures from [powerbi/dax_measures.md](./powerbi/dax_measures.md) following [powerbi/powerbi_setup.md](./powerbi/powerbi_setup.md).

## 13. Key Results & Insights (Observed on 12,000-Record Dataset)
- **Total Spend vs. Value:** `$143.54` total AI cost across `12,000` API calls (`28.36M` tokens) generating `$310.41` estimated revenue (**+116.3% overall ROI**).
- **Departmental ROI Leaders:** `Sales` (`+269.7%` ROI) and `Customer Support` (`+242.9%` ROI) lead, while `Research` (`+5.2%` ROI) and `Finance` (`+17.6%` ROI) lag due to heavy-model usage.
- **Optimization Opportunity:** Migrating `749` routine/low-value `claude-3-opus` & `gpt-4-turbo` calls (`$68.62`) to `gpt-4o-mini` (`$0.82`) yields an estimated **`$67.79`** in counterfactual savings.

## 14. Deployment (Streamlit Community Cloud)
1. Push the repository to GitHub (`.gitignore` excludes `.env`, `.streamlit/secrets.toml`, and `*.db`).
2. Create a new app on [Streamlit Community Cloud](https://share.streamlit.io/) pointing to `app.py`.
3. Optionally configure PostgreSQL credentials in Streamlit **App Secrets** (`DB_BACKEND="postgresql"`, `POSTGRES_*`); if omitted, AICostIQ automatically initializes and runs on its built-in SQLite engine.

## 15. Documentation & Screenshots
- [Data Dictionary](./docs/data_dictionary.md)
- [System Architecture](./docs/architecture.md)
- [Project Technical Documentation](./docs/project_documentation.md)
- [ML Evaluation & Limitations](./docs/ml_evaluation_and_limitations.md)
- EDA Visualizations: `docs/screenshots/eda/01_token_distribution.png` through `12_outliers_tokens_vs_cost.png`

## 16. Future Enhancements
- Real-time webhook / OpenTelemetry log ingestion from live LLM gateways (LiteLLM / OpenRouter).
- Automated Slack/Teams alerts when departmental spend crosses 85% or 100% monthly budget.
- Live human-in-the-loop prompt evaluation benchmarks replacing static model quality priors.

## 17. Author
Developed as a portfolio-ready end-to-end **Data Analytics, SQL, Python ETL & Machine Learning** project (**AICostIQ**).
