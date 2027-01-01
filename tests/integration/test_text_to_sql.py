"""Integration tests: Text-to-SQL guardrails against the live warehouse.

Skipped automatically when PostgreSQL or the ``nexus_readonly`` role is
unreachable. These pin the four layers that cannot be tested offline:

* the **catalog** is privilege-derived (oid-based) and therefore contains
  the warehouse but never ``auth``/``reporting``;
* the **static guard** rejects before execution (a rejected statement
  never reaches the database);
* the **statement timeout** cancels a slow query;
* the **read-only transaction** blocks writes even when the static layer
  is bypassed, and both settings reset on rollback (no pool leakage).
"""

from __future__ import annotations

import json

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.ai.text_to_sql import (
    FORBIDDEN_KEYWORDS,
    MAX_ROWS,
    SchemaCatalog,
    SqlExecutionError,
    SqlGuardError,
    SqlTimeoutError,
    begin_readonly,
    run_query,
    schema_catalog,
)
from nexus.db.connection import get_readonly_engine


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def ro() -> Engine:
    eng = get_readonly_engine()
    if not _reachable(eng):
        pytest.skip("readonly role not reachable — set NEXUS_DB_RO_* and apply sql/ddl.sql")
    return eng


@pytest.fixture(scope="module")
def catalog(ro: Engine) -> SchemaCatalog:
    """Refreshing reads the warehouse through ``nexus_readonly`` (``_build``
    uses ``get_readonly_engine()``) — the ``ro`` probe skips honestly when
    the role or warehouse is unreachable (Task-10.2 CI-parity run)."""
    return schema_catalog(refresh=True)


# ------------------------------------------------------------------- catalog


def test_catalog_covers_the_warehouse_but_not_restricted_schemas(
    catalog: SchemaCatalog,
) -> None:
    schemas = {table.schema for table in catalog.tables}
    assert schemas <= {"analytics", "ops", "public", "raw", "staging"}, schemas
    # 8.1 audit: 27 base tables across those schemas (8+9+9+1) — allow slack
    # for views and environment drift, but never a silent collapse.
    assert len(catalog.tables) >= 25, f"catalog shrank to {len(catalog.tables)}"
    assert not any(table.schema in {"auth", "reporting"} for table in catalog.tables)


def test_catalog_tables_have_columns_and_foreign_keys_resolve(
    catalog: SchemaCatalog,
) -> None:
    qualified = {table.qualified_name for table in catalog.tables}
    for table in catalog.tables:
        assert table.columns, f"{table.qualified_name} has no columns"
        assert table.kind in {"table", "view", "materialized view"}, table.kind
        assert table.estimated_rows >= 0
    for table in catalog.tables:
        for fk in table.foreign_keys:
            assert f"{fk.ref_schema}.{fk.ref_table}" in qualified, fk


def test_dim_date_is_catalogued_with_its_columns(catalog: SchemaCatalog) -> None:
    dim = next(
        (t for t in catalog.tables if t.qualified_name == "analytics.dim_date"), None
    )
    assert dim is not None, "analytics.dim_date missing from catalog"
    assert dim.kind == "table"
    assert dim.columns


def test_render_lists_only_readable_relations(catalog: SchemaCatalog) -> None:
    rendered = catalog.render()
    assert "analytics." in rendered
    assert "auth." not in rendered
    assert "reporting." not in rendered


def test_no_warehouse_column_collides_with_a_forbidden_keyword(
    catalog: SchemaCatalog,
) -> None:
    """The blanket keyword scan is false-positive-free only while no real
    column is named after a DML/DDL keyword (ADR-042)."""
    columns = {col.name.lower() for t in catalog.tables for col in t.columns}
    collisions = columns & {kw.lower() for kw in FORBIDDEN_KEYWORDS}
    assert not collisions, collisions


def test_catalog_as_dict_is_json_serialisable(catalog: SchemaCatalog) -> None:
    json.dumps(catalog.as_dict())  # Task 8.6 serves this shape over the API


# ----------------------------------------------------------------- execution


def test_run_query_returns_a_cited_bounded_result(ro: Engine) -> None:
    result = run_query(
        "SELECT count(*) AS n FROM analytics.dim_date LIMIT 1", engine=ro
    )
    assert result.columns == ("n",)
    assert result.row_count == 1
    value = result.rows[0][0]
    assert isinstance(value, int) and value >= 1


def test_run_query_enforces_the_row_cap(ro: Engine) -> None:
    result = run_query("SELECT generate_series(1, 5000) AS i LIMIT 10", engine=ro)
    assert result.row_count == 10 == len(result.rows)
    assert result.rows[0][0] == 1 and result.rows[-1][0] == 10
    payload = result.as_dict()
    assert payload["columns"] == ["i"] and payload["row_count"] == 10
    json.dumps(payload)


def test_run_query_max_rows_boundary(ro: Engine) -> None:
    result = run_query("SELECT generate_series(1, 5000) AS i LIMIT 1000", engine=ro)
    assert result.row_count == MAX_ROWS
    with pytest.raises(SqlGuardError, match="between 1 and"):
        run_query("SELECT generate_series(1, 5000) AS i LIMIT 1001", engine=ro)


def test_guard_rejects_before_execution(ro: Engine) -> None:
    """Rejected statements never reach the warehouse (engine is unused)."""
    with pytest.raises(SqlGuardError, match="only SELECT"):
        run_query("DELETE FROM analytics.dim_date", engine=ro)
    with pytest.raises(SqlGuardError, match="exactly one"):
        run_query("SELECT 1 LIMIT 1; DELETE FROM analytics.dim_date", engine=ro)
    with pytest.raises(SqlGuardError, match="LIMIT"):
        run_query("SELECT count(*) FROM analytics.dim_date", engine=ro)


def test_execution_error_is_translated_not_swallowed(ro: Engine) -> None:
    with pytest.raises(SqlExecutionError) as exc:
        run_query("SELECT * FROM analytics.no_such_table LIMIT 1", engine=ro)
    assert "no_such_table" in str(exc.value)
    assert not isinstance(exc.value, SqlGuardError)


def test_timeout_is_enforced(ro: Engine) -> None:
    with pytest.raises(SqlTimeoutError) as exc:
        run_query("SELECT pg_sleep(2) LIMIT 1", engine=ro, timeout_ms=250)
    assert "timeout" in str(exc.value)


# ------------------------------------------------------- defence in depth


def test_readonly_transaction_blocks_writes(ro: Engine) -> None:
    """Layer 2 in isolation: works even with validate_sql bypassed."""
    with ro.connect() as conn:
        begin_readonly(conn, timeout_ms=5000)
        assert conn.execute(text("SHOW transaction_read_only")).scalar() == "on"
        assert conn.execute(text("SHOW statement_timeout")).scalar() != "0"
        with pytest.raises(Exception) as exc:  # noqa: B017, PT011 - driver error
            conn.execute(text("DELETE FROM analytics.dim_date"))
        assert "read-only" in str(exc.value).lower()
        conn.rollback()


def test_settings_reset_on_rollback_for_the_same_connection(ro: Engine) -> None:
    """SET LOCAL + read-only must not leak to the next user of the pooled
    connection (observed reset: off / 0 after rollback)."""
    with ro.connect() as conn:
        begin_readonly(conn, timeout_ms=1234)
        dbapi = conn.connection.driver_connection
        conn.rollback()
        with dbapi.cursor() as cursor:
            cursor.execute("SHOW transaction_read_only")
            assert cursor.fetchone()[0] == "off"
            cursor.execute("SHOW statement_timeout")
            assert cursor.fetchone()[0] == "0"
