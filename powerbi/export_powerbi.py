"""
AICostIQ Power BI Export Utility.

Creates Power BI SQL views in the active database and exports clean
star-schema & pre-aggregated CSV datasets to `data/exports/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

from config import BASE_DIR, EXPORTS_DATA_DIR
from database.db_connection import execute_schema, fetch_dataframe, get_engine


def export_powerbi_datasets(output_dir: Path | str = EXPORTS_DATA_DIR) -> Dict[str, int]:
    """Create Power BI views and export clean CSV tables for Power BI Desktop."""
    engine, _ = get_engine()
    views_sql = BASE_DIR / "database" / "powerbi_views.sql"
    if views_sql.exists():
        execute_schema(engine, schema_path=views_sql)

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    exports = {
        "dim_providers.csv": "SELECT * FROM ai_providers ORDER BY provider_id",
        "dim_models.csv": "SELECT * FROM ai_models ORDER BY model_id",
        "dim_departments.csv": "SELECT * FROM departments ORDER BY department_id",
        "dim_users.csv": "SELECT * FROM users ORDER BY user_id",
        "dim_budgets.csv": "SELECT * FROM budgets ORDER BY budget_id",
        "fact_api_requests.csv": "SELECT * FROM v_powerbi_api_requests ORDER BY timestamp",
        "summary_department_monthly_budget.csv": "SELECT * FROM v_powerbi_department_monthly_budget ORDER BY fiscal_month, department_name",
    }

    row_counts: Dict[str, int] = {}
    for filename, query in exports.items():
        df = fetch_dataframe(engine, query)
        df.to_csv(out / filename, index=False)
        row_counts[filename] = int(len(df))

    engine.dispose()
    return row_counts


if __name__ == "__main__":
    counts = export_powerbi_datasets()
    print(f"Exported Power BI CSV datasets -> {EXPORTS_DATA_DIR}")
    for fname, cnt in counts.items():
        print(f"  - {fname}: {cnt:,} rows")
