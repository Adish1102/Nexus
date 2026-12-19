"""Unit guards for Task 7.5 — decision-artefact endpoints (file-backed)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.api.app import TOKEN_ENV_VAR
from nexus.api.schemas_decisions import DecisionDetailResponse, DecisionsResponse
from nexus.api.services import decisions as decisions_service
from nexus.api.services.decisions import DECISION_ARTEFACTS, DECISIONS_DIR, sha256_file

EXPECTED_COUNTS = {
    "retention": {"recommendations": 2000},
    "inventory": {"categories": 73},
    "campaign": {"campaign_objectives": 3},
    "unified": {"recommendations": 2076},
    "strategy-evaluation": {"strategy_comparison": 5},
}


@pytest.fixture
def client() -> TestClient:
    return TestClient(create_app())


# ------------------------------------------------------------- catalogue


def test_catalogue_lists_all_five_artefacts_with_live_provenance(client):
    r = client.get("/api/v1/decisions")
    assert r.status_code == 200
    body = DecisionsResponse.model_validate(r.json())  # response contract
    engines = [d.engine for d in body.decisions]
    assert engines == list(DECISION_ARTEFACTS)
    for entry in body.decisions:
        spec = DECISION_ARTEFACTS[entry.engine]
        path = DECISIONS_DIR / str(spec["file"])
        assert entry.artefact == f"decisions/{spec['file']}"
        assert entry.sha256 == sha256_file(path)  # exact bytes on disk
        assert entry.bytes == path.stat().st_size
        payload = json.loads(path.read_text(encoding="utf-8"))
        assert entry.task == payload["task"]  # no invented task ids
        assert entry.counts == EXPECTED_COUNTS[entry.engine]


def test_catalogue_summaries_match_the_artefacts(client):
    rows = {d["engine"]: d["summary"] for d in client.get("/api/v1/decisions").json()["decisions"]}
    assert rows["retention"]["contact_list_size"] == 2000
    assert rows["inventory"]["categories_total"] == 73
    assert rows["campaign"]["overall_conversion_n"] == 317
    assert rows["unified"]["total_recommendations"] == 2076
    assert rows["strategy-evaluation"] is None  # artefact has no summary


def test_catalogue_is_byte_deterministic(client):
    a = client.get("/api/v1/decisions")
    b = client.get("/api/v1/decisions")
    assert a.content == b.content


# --------------------------------------------------------------- detail


def test_retention_detail_omits_the_multi_megabyte_record_array(client):
    r = client.get("/api/v1/decisions/retention")
    assert r.status_code == 200
    body = DecisionDetailResponse.model_validate(r.json())
    assert "recommendations" not in body.payload  # served elsewhere, paginated
    assert body.payload["summary"]["contact_list_size"] == 2000
    assert body.counts == {"recommendations": 2000}  # count survives the omission
    assert len(r.content) < 500_000  # raw file is 4.57 MB — never served whole


def test_strategy_evaluation_detail_is_served_whole(client):
    body = client.get("/api/v1/decisions/strategy-evaluation").json()
    rows = body["payload"]["strategy_comparison"]
    assert len(rows) == 5
    assert rows[0]["intervention"] == "automated_reengagement"
    assert rows[0]["benefit_cost_ratio"] == pytest.approx(50.056682454251884, rel=1e-9)
    assert rows[0]["incremental_effect"] is None  # structurally null, by design
    assert len(body["payload"]) > 5  # whole artefact, nothing stripped


def test_unknown_engine_is_404_listing_valid_ids(client):
    r = client.get("/api/v1/decisions/nope")
    assert r.status_code == 404
    detail = r.json()["detail"]
    assert "campaign" in detail and "strategy-evaluation" in detail


# ------------------------------------------------------------- auth


def test_decisions_routes_require_the_token_when_configured(client, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "secret-token")
    assert client.get("/api/v1/decisions").status_code == 401
    assert client.get("/api/v1/decisions/retention").status_code == 401
    ok = client.get("/api/v1/decisions", headers={"Authorization": "Bearer secret-token"})
    assert ok.status_code == 200


# --------------------------------------------------- failure mappings


def test_missing_artefact_maps_to_503_with_regenerate_hint(client, monkeypatch, tmp_path):
    decisions_service.reset_cache()
    monkeypatch.setattr(decisions_service, "DECISIONS_DIR", tmp_path)
    r = client.get("/api/v1/decisions/retention")
    assert r.status_code == 503
    assert "regenerate" in r.json()["detail"] or "run" in r.json()["detail"]


def test_corrupt_artefact_maps_to_500_without_leaking_the_path(client, monkeypatch, tmp_path):
    decisions_service.reset_cache()
    monkeypatch.setattr(decisions_service, "DECISIONS_DIR", tmp_path)
    (tmp_path / "retention_recommendations.json").write_text(
        '{"task": NaN, "bad": }', encoding="utf-8"
    )
    r = client.get("/api/v1/decisions/retention")
    assert r.status_code == 500
    assert "retention_recommendations" not in r.text
    assert str(tmp_path) not in r.text
