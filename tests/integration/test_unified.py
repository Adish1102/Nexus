"""Integration guards for Task 6.6 — unified recommendation engine (file-based)."""

from __future__ import annotations

import json

import pytest

from nexus.evaluation.model_reports import _load
from nexus.prescriptive.retention import CAUSAL_BANNED, DECISIONS_DIR, sha256_file
from nexus.prescriptive.unified import (
    OUTPUT_NAME,
    SCHEMA_FIELDS,
    check_banned_language,
    check_contradictions,
    check_duplicates,
    check_schema,
    filter_recommendations,
    load_sources,
    run_unified_task,
)

ARTIFACT = DECISIONS_DIR / OUTPUT_NAME


@pytest.fixture(scope="module")
def payload(tmp_path_factory):
    if not ARTIFACT.exists():
        pytest.skip("run `uv run python -m nexus.prescriptive.unified` first")
    out_dir = tmp_path_factory.mktemp("unified")
    return run_unified_task(out_dir=out_dir), out_dir


def test_summary_counts_match_source_invariants(payload):
    result, _ = payload
    ret = _load(DECISIONS_DIR / "retention_recommendations.json")
    inv = _load(DECISIONS_DIR / "inventory_recommendations.json")
    cam = _load(DECISIONS_DIR / "campaign_recommendations.json")
    summary = result["summary"]
    assert summary["total_recommendations"] == (
        int(ret["summary"]["contact_list_size"])
        + int(inv["summary"]["categories_total"])
        + int(cam["summary"]["objectives"])
    )
    assert summary["by_source"] == {"campaign": 3, "inventory": 73, "retention": 2000}
    assert summary["ranked"] + summary["unranked_population_strategies"] == (
        summary["total_recommendations"]
    )
    assert summary["unranked_population_strategies"] == 3


def test_every_record_carries_the_full_p4_schema(payload):
    result, _ = payload
    records = result["recommendations"]
    assert len(records) == result["summary"]["total_recommendations"]
    violations = check_schema(records)
    assert violations == [], violations[:5]
    for r in records:
        for field in SCHEMA_FIELDS:
            assert field in r


def test_global_ranking_is_deterministic_and_transparent(payload):
    result, _ = payload
    records = result["recommendations"]
    assert [r["global_rank"] for r in records] == list(range(1, len(records) + 1))
    ranked = [r for r in records if r["priority"]["priority_percentile"] is not None]
    unranked = [r for r in records if r["priority"]["priority_percentile"] is None]
    # all unranked records sort after every ranked record
    assert records == ranked + unranked
    # ranked percentiles are non-increasing (ties broken by engine then id)
    pcts = [r["priority"]["priority_percentile"] for r in ranked]
    assert pcts == sorted(pcts, reverse=True)
    assert len(unranked) == 3
    assert {r["source_engine"] for r in unranked} == {"campaign"}


def test_integrity_block_proves_zero_violations(payload):
    result, _ = payload
    integrity = result["integrity"]
    assert integrity["schema_violations"] == 0
    assert integrity["duplicate_violations"] == 0
    assert integrity["contradiction_violations"] == 0
    assert integrity["banned_language_violations"] == 0
    assert integrity["violations"] == []
    assert integrity["duplicate_entities"] == 0
    assert integrity["banned_language_scan"] == "passed"
    # re-runnable checks agree with the stored block
    records = result["recommendations"]
    assert check_schema(records) == []
    assert check_duplicates(records) == []
    assert check_contradictions(records) == []
    assert check_banned_language(records) == []


def test_records_are_verbatim_copies_of_source_explanations(payload):
    """The merge adds no claims: reasoning/assumptions/uncertainty/limitations
    must be byte-equal to the source engine's own text."""
    result, _ = payload
    by_id = {r["recommendation_id"]: r for r in result["recommendations"]}
    ret = _load(DECISIONS_DIR / "retention_recommendations.json")
    for src in ret["recommendations"]:
        rec = by_id[f"retention:customer:{src['customer_id']}"]
        assert rec["reasoning"] == src["reasoning"]
        assert rec["assumptions"] == src["assumptions"]
        assert rec["uncertainty"] == src["uncertainty"]
        assert rec["limitations"] == src["limitations"]
        assert rec["recommendation_type"] == src["intervention"]
    inv = _load(DECISIONS_DIR / "inventory_recommendations.json")
    for src in inv["categories"]:
        rec = by_id[f"inventory:category:{src['category']}"]
        assert rec["reasoning"] == src["reasoning"]
        assert rec["recommendation_type"] == src["recommendation"]
    cam = _load(DECISIONS_DIR / "campaign_recommendations.json")
    for src in cam["campaign_objectives"]:
        rec = by_id[f"campaign:objective:{src['objective_id']}"]
        assert rec["reasoning"] == src["reasoning"]
        assert rec["recommendation_type"] == src["objective_id"]
        assert rec["priority"]["priority_percentile"] is None


def test_filtering_works_on_the_real_stream(payload):
    result, _ = payload
    records = result["recommendations"]
    assert len(filter_recommendations(records, source_engine="retention")) == 2000
    assert len(filter_recommendations(records, source_engine="inventory")) == 73
    assert len(filter_recommendations(records, entity_type="campaign_objective")) == 3
    # a percentile threshold excludes the unranked population strategies
    top = filter_recommendations(records, min_priority_percentile=0.999)
    assert all(r["priority"]["priority_percentile"] is not None for r in top)
    assert all(r["source_engine"] != "campaign" for r in top)
    limited = filter_recommendations(records, limit=10)
    assert len(limited) == 10
    assert [r["global_rank"] for r in limited] == list(range(1, 11))


def test_source_shas_recorded_and_sources_not_modified(payload, tmp_path):
    result, out_dir = payload
    sources = result["inputs"]["sources"]
    assert set(sources) == {"retention", "inventory", "campaign"}
    for name, meta in sources.items():
        path = DECISIONS_DIR / meta["file"]
        assert meta["sha256"] == sha256_file(path), name
    # a second run against the same sources yields identical bytes
    again = run_unified_task(out_dir=tmp_path / "again")
    assert again == result
    assert (tmp_path / "again" / OUTPUT_NAME).read_bytes() == (
        out_dir / OUTPUT_NAME
    ).read_bytes()


def test_committed_artifact_is_current(tmp_path):
    """The checked-in artefact must equal a fresh run (post-suite regeneration)."""
    if not ARTIFACT.exists():
        pytest.skip("run the CLI first")
    fresh = run_unified_task(out_dir=tmp_path / "fresh")
    committed = json.loads(ARTIFACT.read_text(encoding="utf-8"))
    assert committed == fresh, (
        "stale artefact — rerun `uv run python -m nexus.prescriptive.unified`"
    )


def test_no_banned_language_in_merged_stream(payload):
    result, _ = payload
    for r in result["recommendations"]:
        lowered = str(r["reasoning"]).lower()
        for phrase in CAUSAL_BANNED:
            assert phrase not in lowered, (r["recommendation_id"], phrase)
    for phrase in CAUSAL_BANNED:
        assert phrase not in result["uncertainty_statement"].lower()
        assert phrase not in json.dumps(result["limitations"]).lower()


def test_load_sources_reports_missing_artefacts_clearly(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        load_sources(tmp_path)
    assert "6.2/6.4/6.5" in str(exc.value)
