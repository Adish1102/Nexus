"""Unit guards for Task 6.7 — decision-engine API (no database, temp artefacts)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.api.__main__ import build_parser
from nexus.api.__main__ import main as api_main
from nexus.api.app import TOKEN_ENV_VAR
from nexus.prescriptive.retention import sha256_file

# ------------------------------------------------------------ fixtures


def _record(
    rid: str,
    source: str,
    rtype: str,
    entity_type: str,
    entity_id: str,
    pct: float | None,
    rank: int,
) -> dict:
    return {
        "recommendation_id": rid,
        "source_engine": source,
        "recommendation_type": rtype,
        "target_entity": {"entity_type": entity_type, "entity_id": entity_id},
        "priority": {
            "source_rank": rank,
            "source_basis": "fixture basis",
            "priority_percentile": pct,
            "percentile_note": "fixture note",
        },
        "supporting_metrics": {"metric": 1.0},
        "reasoning": "observed baseline only",
        "assumptions": ["a"],
        "uncertainty": "u",
        "limitations": ["l"],
        "global_rank": rank,
    }


FIXTURE_RECORDS = [
    _record("retention:customer:c1", "retention", "discount_10pct",
            "customer", "c1", 1.0, 1),
    _record("retention:customer:c2", "retention", "no_action",
            "customer", "c2", 0.5, 2),
    _record("inventory:category:cat", "inventory", "reorder_point_plan",
            "product_category", "cat", 0.25, 3),
    _record("campaign:objective:obj", "campaign", "obj",
            "campaign_objective", "obj", None, 4),
]


def _payload(records: list[dict], task: str = "6.6_unified_recommendation_engine") -> dict:
    return {
        "task": task,
        "business_problem": "fixture stream",
        "inputs": {"sources": {}, "role": "fixture", "cross_engine_scope_rule": "s"},
        "rules": {
            "schema": [],
            "ranking": "r",
            "percentile_meaning": "p",
            "dedupe": "d",
            "contradiction_rules": [],
            "filtering": "f",
        },
        "declared_assumptions": ["merge adds no claims"],
        "uncertainty_statement": "u",
        "limitations": ["l"],
        "integrity": {
            "schema_violations": 0,
            "duplicate_violations": 0,
            "contradiction_violations": 0,
            "banned_language_violations": 0,
            "violations": [],
            "banned_language_scan": "passed",
            "duplicate_entities": 0,
        },
        "summary": {"total_recommendations": len(records)},
        "recommendations": records,
    }


@pytest.fixture
def artefact(tmp_path: Path) -> Path:
    path = tmp_path / "unified_recommendations.json"
    path.write_text(json.dumps(_payload(FIXTURE_RECORDS)), encoding="utf-8")
    return path


@pytest.fixture
def client(artefact: Path) -> TestClient:
    return TestClient(create_app(artefact))


# ------------------------------------------------------------- health/root


def test_health_is_open_and_reports_artefact_presence(client, artefact):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "artefact_present": True}


def test_root_lists_endpoints(client):
    r = client.get("/")
    assert r.status_code == 200
    endpoints = r.json()["endpoints"]
    assert any("/api/v1/recommendations" in e for e in endpoints)


# ------------------------------------------------------------------ auth


def test_token_auth_required_when_env_set(client, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV_VAR, "secret-token")
    r = client.get("/api/v1/summary")
    assert r.status_code == 401
    assert r.headers.get("WWW-Authenticate") == "Bearer"
    r = client.get("/api/v1/summary", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    r = client.get("/api/v1/recommendations", headers={"Authorization": "Bearer secret-token"})
    assert r.status_code == 200
    # detail route is protected too
    r = client.get("/api/v1/recommendations/x", headers={"Authorization": "Bearer wrong"})
    assert r.status_code == 401
    # health stays open for probes
    assert client.get("/health").status_code == 200


def test_auth_disabled_when_env_unset(client, monkeypatch):
    monkeypatch.delenv(TOKEN_ENV_VAR, raising=False)
    assert client.get("/api/v1/summary").status_code == 200


# -------------------------------------------------------- list & filtering


def test_list_returns_all_with_default_paging(client):
    r = client.get("/api/v1/recommendations")
    j = r.json()
    assert r.status_code == 200
    assert j["total"] == 4
    assert j["returned"] == 4
    assert j["offset"] == 0
    assert j["limit"] == 100
    ids = [i["recommendation_id"] for i in j["items"]]
    assert ids == [r["recommendation_id"] for r in FIXTURE_RECORDS]


def test_list_pagination_slices_deterministically(client):
    page1 = client.get("/api/v1/recommendations?limit=3&offset=0").json()
    page2 = client.get("/api/v1/recommendations?limit=3&offset=3").json()
    beyond = client.get("/api/v1/recommendations?limit=3&offset=99").json()
    assert page1["total"] == page2["total"] == 4
    assert page1["returned"] == 3 and page2["returned"] == 1
    assert beyond["returned"] == 0 and beyond["items"] == []
    combined = [i["recommendation_id"] for i in page1["items"] + page2["items"]]
    assert combined == [r["recommendation_id"] for r in FIXTURE_RECORDS]


def test_list_filters_by_source_and_entity(client):
    r = client.get("/api/v1/recommendations?source_engine=retention").json()
    assert r["total"] == 2
    assert {i["source_engine"] for i in r["items"]} == {"retention"}
    r = client.get("/api/v1/recommendations?entity_type=product_category").json()
    assert r["total"] == 1
    r = client.get("/api/v1/recommendations?recommendation_type=no_action").json()
    assert r["total"] == 1


def test_percentile_filter_excludes_unranked(client):
    r = client.get("/api/v1/recommendations?min_priority_percentile=0.4").json()
    assert r["total"] == 2  # pct 1.0 and 0.5; 0.25 and null excluded
    ids = [i["recommendation_id"] for i in r["items"]]
    assert "campaign:objective:obj" not in ids


@pytest.mark.parametrize(
    "query",
    [
        "limit=0",
        "limit=1001",
        "offset=-1",
        "source_engine=bogus",
        "entity_type=bogus",
        "min_priority_percentile=1.5",
        "min_priority_percentile=-0.1",
        "recommendation_type=",
    ],
)
def test_invalid_query_is_rejected_with_422(client, query):
    assert client.get(f"/api/v1/recommendations?{query}").status_code == 422


# ---------------------------------------------------------------- detail


def test_detail_roundtrips_a_record(client):
    r = client.get("/api/v1/recommendations/retention:customer:c1")
    assert r.status_code == 200
    body = r.json()
    assert body == FIXTURE_RECORDS[0]
    # campaign record: unranked percentile survives the roundtrip
    r = client.get("/api/v1/recommendations/campaign:objective:obj")
    assert r.status_code == 200
    assert r.json()["priority"]["priority_percentile"] is None


def test_detail_unknown_id_is_404_with_actionable_message(client):
    r = client.get("/api/v1/recommendations/retention:customer:ghost")
    assert r.status_code == 404
    detail = r.json()["detail"]
    assert "retention:customer:ghost" in detail
    assert "GET /api/v1/recommendations" in detail


# ------------------------------------------------------------ store errors


def test_missing_artefact_returns_503_not_crash(tmp_path):
    app = create_app(tmp_path / "absent.json")
    c = TestClient(app)
    assert c.get("/health").json()["artefact_present"] is False
    r = c.get("/api/v1/summary")
    assert r.status_code == 503
    assert "nexus.prescriptive.unified" in r.json()["detail"]
    assert c.get("/api/v1/recommendations").status_code == 503


def test_wrong_task_artefact_returns_500(tmp_path):
    path = tmp_path / "unified_recommendations.json"
    path.write_text(
        json.dumps(_payload(FIXTURE_RECORDS, task="something_else")),
        encoding="utf-8",
    )
    c = TestClient(create_app(path))
    r = c.get("/api/v1/summary")
    assert r.status_code == 500
    assert "unreadable" in r.json()["detail"]


def test_malformed_record_fails_response_validation(tmp_path):
    """A record missing a P4 field must fail response validation (500),
    not silently serialize wrong data."""
    records = [dict(FIXTURE_RECORDS[0])]
    del records[0]["reasoning"]
    path = tmp_path / "unified_recommendations.json"
    path.write_text(json.dumps(_payload(records)), encoding="utf-8")
    c = TestClient(create_app(path), raise_server_exceptions=False)
    r = c.get("/api/v1/recommendations")
    assert r.status_code == 500
    # generic body — no internals leaked
    assert r.json() == {"detail": "internal server error"}


# ---------------------------------------------------- summary & provenance


def test_summary_exposes_integrity_and_artefact_sha(client, artefact):
    r = client.get("/api/v1/summary")
    j = r.json()
    assert r.status_code == 200
    assert j["task"] == "6.6_unified_recommendation_engine"
    assert j["integrity"]["violations"] == []
    assert j["integrity"]["duplicate_entities"] == 0
    assert j["artefact_sha256"] == sha256_file(artefact)
    assert j["declared_assumptions"] == ["merge adds no claims"]
    assert "recommendations" not in j  # record bodies are never in summary


def test_responses_are_deterministic(client):
    a = client.get("/api/v1/recommendations?limit=10")
    b = client.get("/api/v1/recommendations?limit=10")
    assert a.content == b.content
    a = client.get("/api/v1/summary")
    b = client.get("/api/v1/summary")
    assert a.content == b.content


# ------------------------------------------------------------------- CLI


def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    assert args.host == "127.0.0.1" and args.port == 8000
    args = build_parser().parse_args(["--host", "0.0.0.0", "--port", "9001"])
    assert args.host == "0.0.0.0" and args.port == 9001


def test_cli_main_passes_host_port_to_uvicorn(monkeypatch):
    captured = {}

    def fake_run(app, **kwargs):
        captured.update(kwargs)

    import uvicorn

    monkeypatch.setattr(uvicorn, "run", fake_run)
    api_main(["--port", "8123"])
    assert captured["host"] == "127.0.0.1"
    assert captured["port"] == 8123
    assert captured["log_level"] == "info"
