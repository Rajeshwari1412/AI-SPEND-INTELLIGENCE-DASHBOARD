"""Tests for relational schema creation, loading, and idempotency."""

from __future__ import annotations

from database.db_connection import execute_schema, fetch_dataframe, get_engine, get_table_counts
from etl.load import load_to_database
from utils.data_generator import generate_synthetic_dataset


def test_schema_load_and_idempotency(tmp_path):
    db_file = tmp_path / "test_aicostiq.db"
    engine, info = get_engine(sqlite_path=db_file)
    assert info["backend"] == "sqlite"

    execute_schema(engine)
    initial_counts = get_table_counts(engine)
    assert all(count == 0 for count in initial_counts.values())

    sample_df = generate_synthetic_dataset(n_records=300, seed=42, output_path=None)
    first_load = load_to_database(sample_df, engine=engine)
    assert first_load["inserted_requests"] == 300
    assert first_load["skipped_duplicates"] == 0
    assert first_load["table_counts"]["api_requests"] == 300
    assert first_load["table_counts"]["departments"] > 0
    assert first_load["table_counts"]["ai_models"] > 0
    assert first_load["table_counts"]["ai_providers"] > 0
    assert first_load["table_counts"]["users"] > 0
    assert first_load["table_counts"]["budgets"] > 0

    # Re-loading the exact same DataFrame must insert 0 new requests
    second_load = load_to_database(sample_df, engine=engine)
    assert second_load["inserted_requests"] == 0
    assert second_load["skipped_duplicates"] == 300
    assert second_load["table_counts"]["api_requests"] == 300

    # Verify normalized foreign-key joins return expected aggregates
    joined = fetch_dataframe(
        engine,
        """
        SELECT d.department_name, COUNT(*) AS req_count, ROUND(SUM(r.total_cost), 4) AS spend
        FROM api_requests r
        JOIN departments d ON r.department_id = d.department_id
        GROUP BY d.department_name
        """,
    )
    assert int(joined["req_count"].sum()) == 300
    engine.dispose()


def test_all_25_analytical_queries_and_powerbi_views(tmp_path):
    from config import BASE_DIR

    db_file = tmp_path / "queries_test.db"
    engine, _ = get_engine(sqlite_path=db_file)
    sample_df = generate_synthetic_dataset(n_records=400, seed=42, output_path=None)
    load_to_database(sample_df, engine=engine)

    # Create Power BI views and verify queries against them
    execute_schema(engine, schema_path=BASE_DIR / "database" / "powerbi_views.sql")
    v_req = fetch_dataframe(engine, "SELECT * FROM v_powerbi_api_requests")
    assert len(v_req) == 400
    v_budget = fetch_dataframe(engine, "SELECT * FROM v_powerbi_department_monthly_budget")
    assert not v_budget.empty

    # Execute every SQL statement in database/queries.sql
    queries_text = (BASE_DIR / "database" / "queries.sql").read_text(encoding="utf-8")
    statements = [s.strip() for s in queries_text.split(";") if s.strip() and not s.strip().startswith("--") or ("SELECT" in s.upper())]
    executed = 0
    for stmt in statements:
        lines = [ln for ln in stmt.splitlines() if not ln.strip().startswith("--")]
        clean_sql = "\n".join(lines).strip()
        if not clean_sql:
            continue
        res = fetch_dataframe(engine, clean_sql)
        assert res is not None
        executed += 1

    assert executed == 25, f"Expected 25 analytical queries, executed {executed}"
    engine.dispose()
