"""Integration tests: schema exists with expected tables.

Skipped automatically when PostgreSQL is unreachable or not yet set up.
"""

from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine, get_readonly_engine

DDL_PATH = Path(__file__).resolve().parents[2] / "sql" / "ddl.sql"

EXPECTED_TABLES = {
    "raw": {
        "olist_customers",
        "olist_orders",
        "olist_order_items",
        "olist_order_payments",
        "olist_order_reviews",
        "olist_products",
        "olist_sellers",
        "olist_geolocation",
        "product_category_name_translation",
    },
    "staging": {
        "customers",
        "orders",
        "order_items",
        "order_payments",
        "order_reviews",
        "products",
        "sellers",
        "category_translation",
        "geolocation_zip",
    },
    "analytics": {
        "dim_date",
        "dim_customer",
        "dim_product",
        "dim_seller",
        "dim_zip",
        "fact_order_items",
        "fact_orders",
        "fact_payments",
    },
}


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = get_engine()
    if not _reachable(eng):
        pytest.skip("PostgreSQL not reachable — start service and apply sql/ddl.sql")
    return eng


def _tables(engine: Engine, schema: str) -> set[str]:
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                "SELECT table_name FROM information_schema.tables "
                "WHERE table_schema = :s AND table_type = 'BASE TABLE'"
            ),
            {"s": schema},
        )
    return {r[0] for r in rows}


def test_all_expected_tables_exist(engine: Engine) -> None:
    for schema, expected in EXPECTED_TABLES.items():
        actual = _tables(engine, schema)
        missing = expected - actual
        assert not missing, f"schema {schema} missing tables: {missing}"


def test_star_schema_fks_resolve(engine: Engine) -> None:
    """Every FK in analytics must reference an existing table."""
    with engine.connect() as conn:
        rows = conn.execute(
            text(
                """
                SELECT tc.table_name, kcu.column_name,
                       ccu.table_schema, ccu.table_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name
                JOIN information_schema.constraint_column_usage ccu
                  ON tc.constraint_name = ccu.constraint_name
                WHERE tc.constraint_type = 'FOREIGN KEY'
                  AND tc.table_schema = 'analytics'
                """
            )
        )
        fks = list(rows)
    # 4 (items) + 4 (orders) + 2 (payments) = 10 FKs by design
    assert len(fks) >= 10
    for _, _, ref_schema, ref_table in fks:
        assert ref_schema == "analytics", (
            f"FK references non-analytics table {ref_schema}.{ref_table}"
        )


def test_readonly_role_can_select_but_not_write(engine: Engine) -> None:
    """nexus_readonly: SELECT allowed, INSERT rejected (Phase 8 security)."""
    ro = get_readonly_engine()
    if not _reachable(ro):
        pytest.skip("readonly role not reachable")
    with ro.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM analytics.dim_date")).scalar()
        assert isinstance(n, int)
        with pytest.raises(Exception) as exc:  # noqa: B017, PT011 - driver-specific error
            conn.execute(text("DELETE FROM analytics.dim_date"))
        assert "permission" in str(exc.value).lower() or "read-only" in str(exc.value).lower()


def test_ddl_file_exists_and_is_idempotent_markers() -> None:
    sql = DDL_PATH.read_text(encoding="utf-8")
    assert "DROP SCHEMA IF EXISTS analytics CASCADE" in sql
    assert "CREATE SCHEMA raw" in sql
    assert "GRANT SELECT ON ALL TABLES IN SCHEMA analytics TO nexus_readonly" in sql
