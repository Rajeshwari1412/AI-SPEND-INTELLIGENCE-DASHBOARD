# AICostIQ — System Architecture

## 1. High-Level Architecture
AICostIQ separates **data ingestion**, **relational storage**, **analytical SQL**, **ML modeling**, and **interactive visualization** into independent, testable Python modules:

```mermaid
flowchart TD
    subgraph Ingestion ["1. Data Generation & ETL"]
        GEN["utils/data_generator.py\n(12,000 Reproducible Rows)"]
        EXT["etl/extract.py\n(CSV / Excel Reader)"]
        TRN["etl/transform.py\n(Clean, Dedup, Enrich)"]
        VAL["utils/validators.py\n(Schema & Quality Checks)"]
        GEN --> EXT --> TRN --> VAL
    end

    subgraph Storage ["2. Relational Storage"]
        DBCON["database/db_connection.py\n(PostgreSQL Primary / SQLite Fallback)"]
        SCHEMA["database/schema.sql\n(6 Normalized Tables + Indexes)"]
        LOAD["etl/load.py\n(Idempotent Batch Loader)"]
        VAL --> LOAD --> DBCON --> SCHEMA
    end

    subgraph Analytics ["3. SQL, EDA & ML"]
        SQLQ["database/db_queries.py & queries.sql\n(Parameterized Queries & 25 Reports)"]
        EDA["analysis/eda.py\n(12 Matplotlib/Seaborn Charts)"]
        ML["ml/\n(Isolation Forest, Forecasting, K-Means)"]
        INS["analysis/insights.py\n(Efficiency Index, ROI, Counterfactuals)"]
        DBCON --> SQLQ --> ML --> INS
        TRN --> EDA
    end

    subgraph Presentation ["4. Consumption Layer"]
        UI["app.py + dashboard/\n(10 Interactive Streamlit Pages)"]
        PBI["powerbi/ + data/exports/\n(Star-Schema CSVs, Views & 16 DAX)"]
        SQLQ --> UI
        INS --> UI
        DBCON --> PBI
    end
```

## 2. Relational Database Design (`database/schema.sql`)
- **`ai_providers` (`provider_id` PK):** Vendor metadata (`OpenAI`, `Anthropic`, `Google`, `Meta`).
- **`ai_models` (`model_id` PK, `provider_id` FK):** Token pricing per 1M input/output tokens, context window, quality tier, quality score.
- **`departments` (`department_id` PK):** 7 business units with cost-center codes and leads.
- **`users` (`user_id` PK, `department_id` FK):** 116 employee/service accounts mapped to teams and countries.
- **`budgets` (`budget_id` PK, `department_id` FK):** Monthly USD budget ceilings and alert thresholds per `(department_id, fiscal_month)`.
- **`api_requests` (`request_id` PK, FKs to `users`, `departments`, `ai_providers`, `ai_models`):** Fact table storing 12,000 timestamped usage, token, cost, latency, status, and revenue records.

## 3. Security & Reliability Design
- **No Hardcoded Secrets:** Database credentials and optional LLM API keys are loaded via `.env` (`python-dotenv`), excluded from Git via `.gitignore`, and never echoed in sanitized database fallback warnings.
- **SQL Injection Protection:** All dynamic dashboard filters use SQLAlchemy bound parameters (`:param` and `expanding=True` `IN` clauses).
- **Zero-Cost & Empty-Slice Safety:** Division helpers (`safe_divide`, `calculate_roi_pct`) and UI pages handle zero-cost and empty-filter slices gracefully without crashing.
