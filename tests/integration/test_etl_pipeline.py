"""Integration test: full ETL pipeline against live PostgreSQL.

Runs the real pipeline (truncates + reloads) and asserts observed
Phase 1 facts. Skips when the database is unreachable.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ingestion.etl import run_pipeline
from nexus.ingestion.etl_analytics import EXPECTED_ANALYTICS_ROWS
from nexus.ingestion.etl_raw import CSV_TO_TABLE, EXPECTED_RAW_ROWS
from nexus.ingestion.etl_staging import EXPECTED_STAGING_ROWS

# load_raw returns counts keyed by table name; expected dict is keyed by CSV
EXPECTED_RAW_BY_TABLE = {
    CSV_TO_TABLE[csv]: n for csv, n in EXPECTED_RAW_ROWS.items()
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
        pytest.skip("PostgreSQL not reachable")
    return eng


@pytest.fixture(scope="module")
def counts(engine: Engine) -> dict[str, dict[str, int]]:
    return run_pipeline(engine)


def test_raw_counts(counts: dict) -> None:
    assert counts["raw"] == EXPECTED_RAW_BY_TABLE


def test_staging_counts(counts: dict) -> None:
    assert counts["staging"] == EXPECTED_STAGING_ROWS


def test_analytics_counts(counts: dict) -> None:
    assert counts["analytics"] == EXPECTED_ANALYTICS_ROWS


def test_itemless_orders_survive(engine: Engine) -> None:
    """775 orders without items must exist with n_items=0 (no survivorship bias)."""
    with engine.connect() as conn:
        n = conn.execute(
            text("SELECT count(*) FROM analytics.fact_orders WHERE n_items = 0")
        ).scalar()
    assert n == 775


def test_late_order_count(engine: Engine) -> None:
    with engine.connect() as conn:
        n = conn.execute(
            text("SELECT count(*) FROM analytics.fact_orders WHERE late_flag")
        ).scalar()
    assert n == 7_827  # observed quality report §3


def test_revenue_consistency(engine: Engine) -> None:
    """Item-grain revenue must equal order-grain revenue and observed total."""
    with engine.connect() as conn:
        items_rev = conn.execute(
            text("SELECT sum(price + freight_value) FROM analytics.fact_order_items")
        ).scalar()
        orders_rev = conn.execute(
            text("SELECT sum(revenue) FROM analytics.fact_orders")
        ).scalar()
    assert abs(float(items_rev) - float(orders_rev)) < 0.01
    assert abs(float(items_rev) - 15_843_553.24) < 0.01  # EDA observed total


def test_customer_dim_is_person_grain(engine: Engine) -> None:
    """dim_customer keyed on customer_unique_id: 96,096 rows, not 99,441."""
    with engine.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM analytics.dim_customer")).scalar()
        dup = conn.execute(
            text(
                "SELECT count(*) FROM (SELECT customer_unique_id "
                "FROM analytics.dim_customer GROUP BY 1 HAVING count(*) > 1) d"
            )
        ).scalar()
    assert n == 96_096
    assert dup == 0


def test_readonly_cannot_write_after_etl(engine: Engine) -> None:
    """Security invariant holds on the populated warehouse."""
    from nexus.db.connection import get_readonly_engine

    ro = get_readonly_engine()
    if not _reachable(ro):
        pytest.skip("readonly role not reachable")
    with ro.connect() as conn:
        with pytest.raises(Exception) as exc:  # noqa: B017, PT011
            conn.execute(text("DELETE FROM analytics.fact_orders"))
        assert "permission" in str(exc.value).lower()


def test_successful_run_is_logged(engine: Engine) -> None:
    """The module-scoped pipeline run must appear as success with counts."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT status, layers, counts FROM ops.etl_runs "
                "WHERE status = 'success' ORDER BY run_id DESC LIMIT 1"
            )
        ).fetchone()
    assert row is not None, "no successful run logged"
    assert row[0] == "success"
    assert set(row[1]) == {"raw", "staging", "analytics"}
    assert row[2]["analytics"]["fact_orders"] == 99_441
    assert row[2]["raw"]["olist_geolocation"] == 1_000_163


def test_simulated_failure_is_logged_and_reraised(
    engine: Engine, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A layer exception must: (1) re-raise, (2) log status=failed, (3) keep data."""
    import nexus.ingestion.etl as etl_mod

    def boom(*_args: object, **_kwargs: object) -> dict[str, int]:
        raise RuntimeError("simulated layer failure")

    monkeypatch.setattr(etl_mod, "load_raw", boom)
    with pytest.raises(RuntimeError, match="simulated layer failure"):
        etl_mod.run_pipeline(engine, layers=["raw"])

    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT status, error FROM ops.etl_runs "
                "ORDER BY run_id DESC LIMIT 1"
            )
        ).fetchone()
        raw_rows = conn.execute(
            text("SELECT count(*) FROM raw.olist_orders")
        ).scalar()
    assert row[0] == "failed"
    assert "simulated layer failure" in row[1]
    # loader was replaced BEFORE truncate: warehouse data untouched
    assert raw_rows == 99_441


def test_count_mismatch_aborts_layer(engine: Engine) -> None:
    """Wrong expected count -> RuntimeError naming the table; state restored."""
    from nexus.ingestion import etl_staging
    from nexus.ingestion.etl_staging import load_staging

    original = etl_staging.EXPECTED_STAGING_ROWS["customers"]
    try:
        etl_staging.EXPECTED_STAGING_ROWS["customers"] = 1
        with pytest.raises(RuntimeError, match="staging.customers"):
            load_staging(engine)
    finally:
        etl_staging.EXPECTED_STAGING_ROWS["customers"] = original
        load_staging(engine)  # restore warehouse for subsequent tests

    with engine.connect() as conn:
        n = conn.execute(text("SELECT count(*) FROM staging.customers")).scalar()
    assert n == 99_441


def test_selective_layer_rerun(engine: Engine) -> None:
    """--layer staging: only staging executed; counts returned for it only."""
    from nexus.ingestion.etl import run_pipeline

    counts = run_pipeline(engine, layers=["staging"])
    assert set(counts) == {"staging"}
    assert counts["staging"]["geolocation_zip"] == 19_015

    with engine.connect() as conn:
        row = conn.execute(
            text(
                "SELECT layers FROM ops.etl_runs "
                "ORDER BY run_id DESC LIMIT 1"
            )
        ).fetchone()
    assert list(row[0]) == ["staging"]
