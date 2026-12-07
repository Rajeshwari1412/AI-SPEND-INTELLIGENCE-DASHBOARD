"""
AICostIQ Database Connection Manager.

Supports PostgreSQL as the primary database and SQLite as an automatic,
zero-setup local fallback. Handles schema initialization, foreign-key
enforcement, and safe DataFrame querying.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine
from sqlalchemy.exc import SQLAlchemyError

from config import (
    DB_BACKEND,
    POSTGRES_DB,
    POSTGRES_HOST,
    POSTGRES_PASSWORD,
    POSTGRES_PORT,
    POSTGRES_USER,
    SCHEMA_SQL_PATH,
    SQLITE_DB_PATH,
)

logger = logging.getLogger(__name__)


def build_postgres_url() -> str:
    """Build PostgreSQL SQLAlchemy connection URL from environment variables."""
    explicit_url = os.getenv("DATABASE_URL", "").strip()
    if explicit_url:
        return explicit_url
    safe_user = quote_plus(POSTGRES_USER)
    safe_pass = quote_plus(POSTGRES_PASSWORD)
    return (
        f"postgresql+psycopg2://{safe_user}:{safe_pass}"
        f"@{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}"
    )


def build_sqlite_url(sqlite_path: Optional[Path | str] = None) -> str:
    """Build SQLite SQLAlchemy connection URL and ensure parent directory exists."""
    target = Path(sqlite_path) if sqlite_path is not None else Path(SQLITE_DB_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    return f"sqlite:///{target.as_posix()}"


def _attach_sqlite_fk_pragma(engine: Engine) -> None:
    """Ensure SQLite enforces FOREIGN KEY constraints on every connection."""
    @event.listens_for(engine, "connect")
    def _set_sqlite_pragma(dbapi_connection, _connection_record):
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA foreign_keys=ON;")
        cursor.close()


def get_engine(
    prefer_postgres: Optional[bool] = None,
    sqlite_path: Optional[Path | str] = None,
    allow_fallback: bool = True,
) -> Tuple[Engine, Dict[str, Any]]:
    """
    Create and test a SQLAlchemy Engine.

    Args:
        prefer_postgres: Override config DB_BACKEND (`True` to try PostgreSQL first).
        sqlite_path: Custom SQLite file path (useful for isolated tests).
        allow_fallback: If True, fall back to SQLite when PostgreSQL is unavailable.

    Returns:
        Tuple of `(engine, info_dict)` describing the active database backend.
    """
    if sqlite_path is not None:
        engine = create_engine(build_sqlite_url(sqlite_path), future=True)
        _attach_sqlite_fk_pragma(engine)
        return engine, {
            "backend": "sqlite",
            "location": str(sqlite_path),
            "fallback_used": False,
            "message": "Connected to SQLite database.",
        }

    use_pg = (DB_BACKEND == "postgresql") if prefer_postgres is None else prefer_postgres
    if use_pg or os.getenv("DATABASE_URL", "").strip():
        pg_url = build_postgres_url()
        try:
            pg_engine = create_engine(pg_url, future=True, pool_pre_ping=True)
            with pg_engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return pg_engine, {
                "backend": "postgresql",
                "location": f"{POSTGRES_HOST}:{POSTGRES_PORT}/{POSTGRES_DB}",
                "fallback_used": False,
                "message": "Connected to PostgreSQL primary database.",
            }
        except SQLAlchemyError as exc:
            safe_err = exc.__class__.__name__
            if not allow_fallback:
                raise ConnectionError(
                    f"PostgreSQL connection failed ({safe_err}) and fallback is disabled."
                ) from exc
            logger.warning("PostgreSQL unavailable (%s). Falling back to SQLite.", safe_err)
            sqlite_engine = create_engine(build_sqlite_url(), future=True)
            _attach_sqlite_fk_pragma(sqlite_engine)
            return sqlite_engine, {
                "backend": "sqlite",
                "location": str(SQLITE_DB_PATH),
                "fallback_used": True,
                "message": f"PostgreSQL unavailable ({safe_err}); using SQLite fallback.",
            }

    sqlite_engine = create_engine(build_sqlite_url(), future=True)
    _attach_sqlite_fk_pragma(sqlite_engine)
    return sqlite_engine, {
        "backend": "sqlite",
        "location": str(SQLITE_DB_PATH),
        "fallback_used": False,
        "message": "Connected to local SQLite database.",
    }


def execute_schema(engine: Engine, schema_path: Path | str = SCHEMA_SQL_PATH) -> None:
    """Execute DDL statements from `schema.sql` to create tables and indexes."""
    sql_text = Path(schema_path).read_text(encoding="utf-8")
    # Split safely on semicolons while ignoring empty blocks/comments
    statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]
    with engine.begin() as conn:
        for stmt in statements:
            conn.execute(text(stmt))


def fetch_dataframe(engine: Engine, query: str, params: Optional[Dict[str, Any]] = None) -> pd.DataFrame:
    """Run a SELECT query and return the result as a pandas DataFrame."""
    with engine.connect() as conn:
        return pd.read_sql_query(text(query), conn, params=params or {})


def get_table_counts(engine: Engine) -> Dict[str, int]:
    """Return row counts for all six core AICostIQ relational tables."""
    tables = [
        "ai_providers",
        "ai_models",
        "departments",
        "users",
        "budgets",
        "api_requests",
    ]
    counts: Dict[str, int] = {}
    with engine.connect() as conn:
        for tbl in tables:
            result = conn.execute(text(f"SELECT COUNT(*) FROM {tbl}"))
            counts[tbl] = int(result.scalar_one())
    return counts
