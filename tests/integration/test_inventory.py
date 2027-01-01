"""Integration guards for Task 6.4 — inventory & demand engine (live PostgreSQL)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from sqlalchemy import text

from nexus.db.connection import get_engine
from nexus.prescriptive.inventory import DECISIONS_DIR, OUTPUT_NAME, run_inventory_task
from nexus.prescriptive.retention import sha256_file

pytestmark = pytest.mark.integration

ARTIFACT = DECISIONS_DIR / OUTPUT_NAME
FORECAST_EVIDENCE = Path(__file__).resolve().parents[2] / "models" / "forecast_metrics.json"


@pytest.fixture(scope="module")
def engine():
    """Project pattern: skip when the warehouse is unreachable.

    ``get_engine()`` is lazy — it builds the engine without connecting, so
    the old try/except never fired and a dead warehouse errored the tests
    instead of skipping them (observed in the Task-10.2 CI-parity run).
    """
    eng = get_engine()
    try:
        with eng.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
    except Exception as exc:  # noqa: BLE001 - any connection failure means skip
        pytest.skip(f"PostgreSQL not reachable ({exc})")
    return eng


@pytest.fixture(scope="module")
def payload(engine, tmp_path_factory):
    out_dir = tmp_path_factory.mktemp("inventory")
    return run_inventory_task(engine, out_dir=out_dir), out_dir


def test_categories_match_warehouse(engine, payload):
    result, _ = payload
    with engine.connect() as conn:
        n = conn.execute(
            text(
                """
                SELECT count(DISTINCT dp.category_name_en)
                FROM analytics.fact_order_items foi
                JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
                JOIN analytics.dim_product dp ON dp.product_key = foi.product_key
                WHERE fo.order_purchase_timestamp <= '2018-06-01'
                """
            )
        ).scalar()
    assert result["summary"]["categories_total"] == n == len(result["categories"])


def test_window_units_match_sql(engine, payload):
    result, _ = payload
    with engine.connect() as conn:
        units = conn.execute(
            text(
                """
                SELECT count(*)
                FROM analytics.fact_order_items foi
                JOIN analytics.fact_orders fo ON fo.order_id = foi.order_id
                WHERE fo.order_purchase_timestamp > '2018-03-03'
                  AND fo.order_purchase_timestamp <= '2018-06-01'
                """
            )
        ).scalar()
    assert result["summary"]["total_units_90d"] == units


def test_no_inventory_tables_claim_is_runtime_verified(engine, payload):
    result, _ = payload
    inputs = result["inputs"]
    assert inputs["inventory_like_tables_found"] == 0
    assert inputs["inventory_like_tables"] == []
    assert len(inputs["absent_inputs"]) >= 4


def test_lead_time_proxy_matches_sql(engine, payload):
    result, _ = payload
    proxy = result["inputs"]["lead_time_proxy"]
    with engine.connect() as conn:
        n = conn.execute(
            text(
                """
                SELECT count(*)
                FROM analytics.fact_orders
                WHERE order_purchase_timestamp <= '2018-06-01'
                  AND order_delivered_customer_date IS NOT NULL
                """
            )
        ).scalar()
    assert proxy["n_delivered_orders"] == n
    assert proxy["p90_days"] > proxy["p50_days"] > 0


def test_category_flags_recompute_from_payload(payload):
    result, _ = payload
    stockout = [c for c in result["categories"] if c["flags"]["stockout_risk"]]
    excess = [c for c in result["categories"] if c["flags"]["excess_risk"]]
    assert result["summary"]["stockout_risk"] == len(stockout)
    assert result["summary"]["excess_risk"] == len(excess)
    for c in stockout:
        assert c["empirical_lt_demand_p90_units"] > c["reorder_point_units"]
        assert not c["flags"]["no_recent_demand"]
    # zero-window category is counted, never dropped
    assert result["summary"]["no_recent_demand_categories"] == ["security_and_services"]


def test_records_are_sorted_and_ranked(payload):
    result, _ = payload
    cats = result["categories"]
    assert [c["priority_rank"] for c in cats] == list(range(1, len(cats) + 1))
    keys = [
        (not c["flags"]["stockout_risk"], -c["lead_time_demand_units"], c["category"])
        for c in cats
    ]
    assert keys == sorted(keys)


def test_every_record_explains_itself_without_causal_language(payload):
    from nexus.prescriptive.retention import CAUSAL_BANNED

    result, _ = payload
    for c in result["categories"]:
        assert c["reasoning"]
        assert c["assumptions"] and c["uncertainty"] and c["limitations"]
        lowered = c["reasoning"].lower()
        for phrase in CAUSAL_BANNED:
            assert phrase not in lowered, (c["category"], phrase)


def test_forecast_evidence_is_quoted_not_modified(engine, payload):
    result, _ = payload
    assert result["evidence"]["forecast_metrics.json_sha256"] == sha256_file(FORECAST_EVIDENCE)
    reuse = result["inputs"]["forecast_reuse"]
    assert reuse["best_model"] == "ridge"
    assert "aggregate" in reuse["role"]


def test_determinism_and_artifact_roundtrip(engine, tmp_path):
    a = run_inventory_task(engine, out_dir=tmp_path / "a")
    b = run_inventory_task(engine, out_dir=tmp_path / "b")
    bytes_a = (tmp_path / "a" / OUTPUT_NAME).read_bytes()
    bytes_b = (tmp_path / "b" / OUTPUT_NAME).read_bytes()
    assert bytes_a == bytes_b
    assert a == b
    # artefact parses strictly (no NaN/Infinity tokens)
    parsed = json.loads(bytes_a.decode("utf-8"))
    assert parsed["task"] == "6.4_inventory_and_demand_decision_engine"


def test_committed_artifact_is_current(engine, payload):
    """The checked-in artefact must equal a fresh run (post-suite regeneration)."""
    result, out_dir = payload
    fresh = (out_dir / OUTPUT_NAME).read_bytes()
    assert ARTIFACT.exists(), "run the CLI to generate decisions/inventory_recommendations.json"
    assert ARTIFACT.read_bytes() == fresh, (
        "stale artefact — rerun `uv run python -m nexus.prescriptive.inventory`"
    )
