"""Integration guards for Task 7.5 — decision endpoints over the committed
Phase-6 artefacts (file-backed, no database required)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.api.schemas_decisions import DecisionDetailResponse, DecisionsResponse
from nexus.prescriptive.retention import DECISIONS_DIR, sha256_file

EXPECTED_COUNTS = {
    "retention": {"recommendations": 2000},
    "inventory": {"categories": 73},
    "campaign": {"campaign_objectives": 3},
    "unified": {"recommendations": 2076},
    "strategy-evaluation": {"strategy_comparison": 5},
}


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app())


def test_catalogue_shas_match_the_committed_files(client):
    body = DecisionsResponse.model_validate(client.get("/api/v1/decisions").json())
    assert len(body.decisions) == 5
    for entry in body.decisions:
        path = DECISIONS_DIR / entry.artefact.split("/", 1)[1]
        assert entry.sha256 == sha256_file(path)
        assert entry.counts == EXPECTED_COUNTS[entry.engine]


def test_unified_catalogue_sha_equals_the_summary_endpoint_sha(client):
    """One artefact, one sha — both endpoints must agree (live)."""
    catalogue = client.get("/api/v1/decisions").json()["decisions"]
    cat_sha = next(d["sha256"] for d in catalogue if d["engine"] == "unified")
    summary_sha = client.get("/api/v1/summary").json()["artefact_sha256"]
    assert cat_sha == summary_sha


def test_retention_detail_is_small_complete_and_anchored(client):
    r = client.get("/api/v1/decisions/retention")
    assert r.status_code == 200
    body = DecisionDetailResponse.model_validate(r.json())
    assert len(r.content) < 500_000  # never the 4.57 MB raw file
    assert "recommendations" not in body.payload
    s = body.payload["summary"]
    assert s["contact_list_size"] == 2000
    assert s["total_cost_brl"] == pytest.approx(5351.672816666667, abs=1e-9)
    assert s["total_expected_benefit_brl"] == pytest.approx(99591.97200000002, abs=1e-6)
    assert s["actioned"] == 13380
    assert body.payload["rules"]  # decision rules travel with the payload


def test_campaign_detail_carries_the_honesty_block(client):
    body = client.get("/api/v1/decisions/campaign").json()
    assert body["counts"] == {"campaign_objectives": 3}
    assert body["payload"]["honesty"]["causal_evidence_available"] is False
    assert body["payload"]["summary"]["overall_conversion_n"] == 317
    assert body["payload"]["ab_testing"]["experiment_data_available"] is False


def test_strategy_evaluation_detail_reproduces_phase6_anchors(client):
    rows = client.get("/api/v1/decisions/strategy-evaluation").json()["payload"][
        "strategy_comparison"
    ]
    assert len(rows) == 5
    top = rows[0]
    assert top["intervention"] == "automated_reengagement"
    assert top["contact_list_count"] == 1858
    assert top["benefit_cost_ratio"] == pytest.approx(50.056682454251884, rel=1e-9)
    assert top["incremental_effect"] is None
    assert all(r["incremental_effect"] is None for r in rows)


def test_decision_endpoints_are_byte_deterministic(client):
    assert client.get("/api/v1/decisions").content == client.get(
        "/api/v1/decisions"
    ).content
    a = client.get("/api/v1/decisions/inventory")
    b = client.get("/api/v1/decisions/inventory")
    assert a.content == b.content
