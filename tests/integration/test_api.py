"""Integration guards for Task 6.7 — decision-engine API (committed artefact)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nexus.api import create_app
from nexus.prescriptive.retention import DECISIONS_DIR, sha256_file
from nexus.prescriptive.unified import OUTPUT_NAME

ARTIFACT = DECISIONS_DIR / OUTPUT_NAME


@pytest.fixture(scope="module")
def client():
    if not ARTIFACT.exists():
        pytest.skip("run `uv run python -m nexus.prescriptive.unified` first")
    return TestClient(create_app(ARTIFACT))


@pytest.fixture(scope="module")
def artefact_payload() -> dict:
    if not ARTIFACT.exists():
        pytest.skip("run `uv run python -m nexus.prescriptive.unified` first")
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_health_reports_committed_artefact(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "artefact_present": True}


def test_total_and_source_counts_match_artefact(client, artefact_payload):
    body = client.get("/api/v1/recommendations?limit=1").json()
    assert body["total"] == len(artefact_payload["recommendations"]) == 2076
    for engine, expected in (("retention", 2000), ("inventory", 73), ("campaign", 3)):
        page = client.get(f"/api/v1/recommendations?source_engine={engine}").json()
        assert page["total"] == expected


def test_records_are_byte_faithful_to_the_artefact(client, artefact_payload):
    """Serving must not alter a record: response == artefact dict, verbatim."""
    source = artefact_payload["recommendations"][0]
    r = client.get(f"/api/v1/recommendations/{source['recommendation_id']}")
    assert r.status_code == 200
    assert r.json() == source
    # a campaign objective keeps its null percentile through the API
    campaign = next(
        rec for rec in artefact_payload["recommendations"]
        if rec["source_engine"] == "campaign"
    )
    r = client.get(f"/api/v1/recommendations/{campaign['recommendation_id']}")
    assert r.json()["priority"]["priority_percentile"] is None


def test_first_page_is_the_ranked_top_of_stream(client, artefact_payload):
    page = client.get("/api/v1/recommendations?limit=3").json()
    expected = [
        rec["recommendation_id"] for rec in artefact_payload["recommendations"][:3]
    ]
    assert [item["recommendation_id"] for item in page["items"]] == expected
    assert page["items"][0]["global_rank"] == 1
    assert page["items"][0]["recommendation_id"].startswith("inventory:")


def test_pagination_covers_the_whole_stream_in_order(client, artefact_payload):
    ids: list[str] = []
    offset = 0
    while True:
        page = client.get(
            f"/api/v1/recommendations?limit=1000&offset={offset}"
        ).json()
        if not page["items"]:
            break
        ids.extend(item["recommendation_id"] for item in page["items"])
        offset += 1000
    assert ids == [rec["recommendation_id"] for rec in artefact_payload["recommendations"]]


def test_percentile_filter_excludes_unranked_population_strategies(client):
    # every ranked record has pct >= 1/2000 = 0.0005, so 0.0001 keeps all
    # ranked records while null-percentile campaign objectives are excluded
    page = client.get("/api/v1/recommendations?min_priority_percentile=0.0001").json()
    assert page["total"] == 2073
    assert all(item["source_engine"] != "campaign" for item in page["items"])
    # percentiles are within-engine positions: a mid threshold keeps only the
    # top of each engine's own queue (observed: 1001 retention + 37 inventory;
    # retention rank 1001 sits exactly at pct 0.5 and is kept)
    page = client.get("/api/v1/recommendations?min_priority_percentile=0.5").json()
    assert page["total"] == 1038
    assert all(item["source_engine"] != "campaign" for item in page["items"])


def test_summary_provenance_matches_current_source_shas(client, artefact_payload):
    j = client.get("/api/v1/summary").json()
    assert j["task"] == artefact_payload["task"]
    assert j["artefact_sha256"] == sha256_file(ARTIFACT)
    assert j["integrity"] == artefact_payload["integrity"]
    assert j["integrity"]["violations"] == []
    # the API serves provenance verbatim from the artefact...
    assert j["inputs"] == artefact_payload["inputs"]
    # ...and the recorded source shas still match the files on disk (chain intact)
    for meta in artefact_payload["inputs"]["sources"].values():
        path: Path = DECISIONS_DIR / meta["file"]
        assert meta["sha256"] == sha256_file(path)


def test_unknown_id_is_404_and_invalid_filter_is_422(client):
    assert client.get("/api/v1/recommendations/retention:customer:ghost").status_code == 404
    assert client.get("/api/v1/recommendations?source_engine=bogus").status_code == 422
    assert client.get("/api/v1/recommendations?limit=0").status_code == 422


def test_responses_are_deterministic(client):
    a = client.get("/api/v1/recommendations?limit=50")
    b = client.get("/api/v1/recommendations?limit=50")
    assert a.content == b.content
    a = client.get("/api/v1/summary")
    b = client.get("/api/v1/summary")
    assert a.content == b.content
