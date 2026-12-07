# AICostIQ — Power BI Desktop Setup Guide

Follow this step-by-step guide to build the 5 interactive Power BI report pages using AICostIQ's exported CSV files or PostgreSQL SQL views.

> **Important:** AICostIQ generates the cleaned star-schema CSV exports, SQL views, and DAX measure definitions. The `.pbix` visual dashboard itself is created inside **Power BI Desktop** by following the steps below.

---

## Step 1: Generate the Power BI Exports
Run from the `AICostIQ/` root folder:
```powershell
python -m powerbi.export_powerbi
```
This populates `data/exports/` with:
- `fact_api_requests.csv` (12,000 denormalized request rows)
- `summary_department_monthly_budget.csv` (department × month spend vs. budget)
- `dim_providers.csv`, `dim_models.csv`, `dim_departments.csv`, `dim_users.csv`, `dim_budgets.csv`

---

## Step 2: Connect Data in Power BI Desktop

### Option A: Connect via Exported CSVs (Fastest on Windows)
1. Open **Power BI Desktop → Home → Get Data → Text/CSV**.
2. Import `fact_api_requests.csv` and `dim_budgets.csv` (and optionally the `dim_*` tables).
3. In **Power Query Editor**, verify `timestamp` is typed as `Date/Time`, `request_date` as `Date`, and cost/revenue columns as `Decimal Number`.

### Option B: Connect Directly to PostgreSQL
1. Ensure `DB_BACKEND=postgresql` in `.env` and PostgreSQL has been loaded via `etl/load.py`.
2. Open **Power BI Desktop → Get Data → Database → PostgreSQL database**.
3. Enter your server (`localhost:5432`) and database (`aicostiq`).
4. Select the pre-built views `v_powerbi_api_requests` and `v_powerbi_department_monthly_budget` (created by `database/powerbi_views.sql`).

---

## Step 3: Create Date Table & Model Relationships
Create a calculated `Calendar` table in **Modeling → New Table**:
```dax
Calendar = CALENDAR(DATE(2026, 6, 1), DATE(2026, 11, 30))
```
- Mark `Calendar` as a Date Table (`Date` column) and link `Calendar[Date]` (`1`) → `fact_api_requests[request_date]` (`*`).
- Link `dim_departments[department_id]` (`1`) → `dim_budgets[department_id]` (`*`) if using the full star schema.

---

## Step 4: Add DAX Measures & Build the 5 Report Pages
Copy all 16 measures from [dax_measures.md](./dax_measures.md), then build 5 report tabs:
1. **Executive Overview:** KPI cards (`Total AI Cost`, `Total Requests`, `Total Tokens`, `Total Revenue`, `ROI Percentage`), Monthly Cost trend, Provider Donut, Department Bar chart.
2. **Department Analytics:** Matrix by `department` showing `Total AI Cost`, `Budget Utilization`, `Total Revenue`, `ROI Percentage`, and `Total Failed Requests` with conditional formatting (>100% red).
3. **AI Cost Analytics:** Line chart of `Cumulative AI Cost`, `Month-over-Month Growth`, `Cost per 1000 Tokens`, and Top 20 highest-cost requests table.
4. **Model Performance:** Scatter plot of `Average Response Time` vs. `Cost per 1000 Tokens` by `model_name`, plus `Total Requests` and `Total Failed Requests`.
5. **ROI Analytics:** Funnel/Bar chart of `Net Benefit` and `ROI Percentage` by `department` and `model_name`, with `business_value` slicer.
