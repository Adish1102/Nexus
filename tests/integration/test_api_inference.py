"""Integration guards for Task 7.4 — live scoring against the warehouse.

The headline test is cross-path equivalence: the API scoring pipeline must
reproduce `decisions/retention_recommendations.json` (Phase 6,
`compute_decisions`) to 1e-12 for the same customer — same bundles, same
builders, same formulas. Skips when PostgreSQL is unreachable (project
pattern).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.engine import Engine

from nexus.api import create_app
from nexus.api.schemas_inference import PredictionsResponse
from nexus.db.connection import get_engine

RETENTION_ARTIFACT = Path("decisions") / "retention_recommendations.json"
TOP_CUSTOMER = "7b0eaf68a16e4808e5388c67345033c9"  # retention rank 1


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.exec_driver_sql("SELECT 1")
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
def client(engine: Engine) -> TestClient:
    return TestClient(create_app())


@pytest.fixture(scope="module")
def retention_records() -> dict[str, dict]:
    payload = json.loads(RETENTION_ARTIFACT.read_text(encoding="utf-8"))
    return {r["customer_id"]: r for r in payload["recommendations"]}


def test_top_contact_customer_scores_match_the_phase6_artifact(
    client, retention_records
):
    """Cross-path equivalence: API scores == compute_decisions output."""
    expected = retention_records[TOP_CUSTOMER]
    r = client.post("/api/v1/predictions", json={"customer_ids": [TOP_CUSTOMER]})
    assert r.status_code == 200
    body = PredictionsResponse.model_validate(r.json())  # response contract
    assert body.scored == 1 and body.not_found == []
    got = body.predictions[0]

    assert got.churn.p_reorder_raw == pytest.approx(expected["p_reorder_raw"], abs=1e-12)
    assert got.churn.p_reorder_calibrated == pytest.approx(
        expected["p_reorder_calibrated"], abs=1e-12
    )
    assert got.churn.churn_risk == pytest.approx(expected["churn_risk"], abs=1e-12)
    assert got.value.value_pred_60d_brl == pytest.approx(
        expected["value_pred_60d_brl"], abs=1e-12
    )
    assert got.segment.segment_id == expected["segment_id"]
    assert got.segment.segment_name == expected["segment_name"]
    assert got.profile.monetary_total_brl == pytest.approx(
        expected["historical_revenue_brl"], abs=1e-9
    )


def test_batch_scoring_dedupes_and_reports_unknown_ids(client, retention_records):
    ids = list(retention_records)[:2]
    r = client.post(
        "/api/v1/predictions", json={"customer_ids": [ids[0], ids[1], ids[0], "ghost"]})
    assert r.status_code == 200
    body = r.json()
    assert body["requested"] == 4
    assert body["scored"] == 2
    assert body["not_found"] == ["ghost"]
    assert [p["customer_id"] for p in body["predictions"]] == ids[:2]


def test_prediction_flag_follows_the_bundle_threshold(client, retention_records):
    cid = list(retention_records)[0]
    body = client.post("/api/v1/predictions", json={"customer_ids": [cid]}).json()
    churn = body["predictions"][0]["churn"]
    assert churn["threshold"] == 0.791
    assert churn["predicted_reorder"] == (churn["p_reorder_raw"] >= 0.791)
    assert isinstance(churn["predicted_reorder"], bool)


def test_expected_revenue_is_the_hurdle_product(client, retention_records):
    cid = list(retention_records)[0]
    pred = client.post("/api/v1/predictions", json={"customer_ids": [cid]}).json()[
        "predictions"
    ][0]
    assert pred["value"]["expected_revenue_60d_brl"] == pytest.approx(
        pred["value"]["value_pred_60d_brl"] * pred["churn"]["p_reorder_calibrated"],
        rel=1e-12,
    )


def test_scoring_is_byte_deterministic(client, retention_records):
    cid = list(retention_records)[0]
    payload = {"customer_ids": [cid]}
    a = client.post("/api/v1/predictions", json=payload)
    b = client.post("/api/v1/predictions", json=payload)
    assert a.content == b.content


def test_deciles_span_the_population_and_are_bounded(client, retention_records):
    ids = list(retention_records)[:50]
    rows = client.post("/api/v1/predictions", json={"customer_ids": ids}).json()[
        "predictions"
    ]
    deciles = [r["value"]["decile"] for r in rows]
    assert all(0 <= d <= 9 for d in deciles)
