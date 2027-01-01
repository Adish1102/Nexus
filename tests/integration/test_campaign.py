"""Integration guards for Task 6.5 — campaign engine (live PostgreSQL)."""

from __future__ import annotations

import json

import pytest

from nexus.db.connection import get_engine
from nexus.evaluation.model_reports import _load
from nexus.ml.churn import MODELS_DIR
from nexus.prescriptive.campaign import DECISIONS_DIR, OUTPUT_NAME, run_campaign_task
from nexus.prescriptive.retention import CAUSAL_BANNED, sha256_file

pytestmark = pytest.mark.integration

ARTIFACT = DECISIONS_DIR / OUTPUT_NAME
RFM_EVIDENCE = MODELS_DIR / "rfm_segments.json"
CLV_EVIDENCE = MODELS_DIR / "clv_metrics.json"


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
    out_dir = tmp_path_factory.mktemp("campaign")
    return run_campaign_task(engine, out_dir=out_dir), out_dir


def test_experiment_data_probe_is_runtime_verified(payload):
    result, _ = payload
    probe = result["inputs"]["campaign_data_probe"]
    assert probe["campaign_like_tables"] == []
    assert probe["experiment_data_available"] is False
    # the only column hit is the inspected CSAT NPS ratio, not campaign data
    for col in probe["campaign_like_columns"]:
        assert "promoter_pct" in col, col
    assert "promoter_pct" in probe["column_matches_note"]
    assert result["summary"]["experiment_data_available"] is False


def test_anchors_match_phase4_evidence(payload):
    result, _ = payload
    rfm = _load(RFM_EVIDENCE)
    clv = _load(CLV_EVIDENCE)
    seg_rows = result["segment_suitability"]["per_segment"]
    for row, expected in zip(seg_rows, rfm["validation"]["per_segment"], strict=True):
        assert row["segment_id"] == expected["segment"]
        assert row["scored"] == expected["n"]
        assert row["conversion_n"] == expected["reorder_n"]
        assert row["conversion_rate_60d"] == pytest.approx(expected["reorder_rate"])
    summary = result["summary"]
    assert summary["scored_customers"] == clv["population"]["customers"] == 77808
    assert summary["overall_conversion_n"] == clv["population"]["reorderers"] == 317
    assert summary["overall_conversion_rate_60d"] == pytest.approx(
        clv["population"]["reorder_rate"]
    )
    assert summary["overall_revenue_60d_brl"] == pytest.approx(
        clv["population"]["window_revenue_total"], rel=1e-9
    )


def test_association_test_matches_rfm_validation(payload):
    result, _ = payload
    rfm = _load(RFM_EVIDENCE)
    assoc = result["segment_suitability"]["association_test"]
    assert assoc["statistic"] == pytest.approx(rfm["validation"]["test"]["statistic"])
    assert assoc["pvalue"] == pytest.approx(rfm["validation"]["test"]["pvalue"])
    assert assoc["effect_size"] == pytest.approx(rfm["validation"]["test"]["effect_size"])
    assert assoc["effect_size_name"] == "cramers_v"


def test_objectives_sorted_complete_and_explained(payload):
    result, _ = payload
    objectives = result["campaign_objectives"]
    ids = [o["objective_id"] for o in objectives]
    assert ids == sorted(ids) == [
        "first_to_second_purchase",
        "grow_repeat_value",
        "reactivate_dormant",
    ]
    for obj in objectives:
        assert obj["list_size"] > 0
        assert obj["incremental_impact"] is None
        assert obj["incremental_impact_reason"]
        for field in ("reasoning", "assumptions", "uncertainty", "limitations",
                      "evaluation_metrics"):
            assert obj[field], (obj["objective_id"], field)
        # eligibility uses pre-snapshot observables only
        rule = obj["eligibility_rule"].lower()
        assert "segment_id" in rule or "recency_days" in rule
        lowered = obj["reasoning"].lower()
        for phrase in CAUSAL_BANNED:
            assert phrase not in lowered, (obj["objective_id"], phrase)


def test_dormant_objective_partitions_consistently(payload):
    result, _ = payload
    objectives = {o["objective_id"]: o for o in result["campaign_objectives"]}
    dormant = objectives["reactivate_dormant"]
    overlaps = dormant["overlaps_segments"]
    assert sum(overlaps.values()) == dormant["list_size"]
    assert set(overlaps) == {"segment_0", "segment_1"}
    assert dormant["list_size"] == result["summary"]["dormant_customers"]
    assert objectives["first_to_second_purchase"]["list_size"] == 75435
    assert objectives["grow_repeat_value"]["list_size"] == 2373
    # dormants are a strict subset of the scored population
    assert dormant["list_size"] < result["summary"]["scored_customers"]


def test_ab_module_status_declares_no_real_data(payload):
    result, _ = payload
    ab = result["ab_testing"]
    assert ab["status"] == "analysis_ready_fixture_validated"
    assert ab["experiment_data_available"] is False
    assert ab["real_assignment_data_result"] is None
    assert "no campaign" in ab["real_assignment_data_reason"]
    assert "analyze_ab_conversion" in ab["module"]["conversion"]
    assert "analyze_ab_revenue" in ab["module"]["revenue"]


def test_honesty_block_and_evidence_shas(payload):
    result, _ = payload
    assert result["honesty"]["causal_evidence_available"] is False
    for name in ("churn_metrics.json", "clv_metrics.json", "rfm_segments.json"):
        assert result["inputs"]["evidence"][f"{name}_sha256"] == sha256_file(
            MODELS_DIR / name
        )


def test_determinism_and_strict_json(engine, tmp_path):
    a = run_campaign_task(engine, out_dir=tmp_path / "a")
    b = run_campaign_task(engine, out_dir=tmp_path / "b")
    bytes_a = (tmp_path / "a" / OUTPUT_NAME).read_bytes()
    bytes_b = (tmp_path / "b" / OUTPUT_NAME).read_bytes()
    assert bytes_a == bytes_b
    assert a == b
    parsed = json.loads(bytes_a.decode("utf-8"))
    assert parsed["task"] == "6.5_marketing_campaign_decision_engine"


def test_committed_artifact_is_current(engine, payload):
    """The checked-in artefact must equal a fresh run (post-suite regeneration)."""
    _, out_dir = payload
    fresh = (out_dir / OUTPUT_NAME).read_bytes()
    assert ARTIFACT.exists(), "run the CLI to generate decisions/campaign_recommendations.json"
    assert ARTIFACT.read_bytes() == fresh, (
        "stale artefact — rerun `uv run python -m nexus.prescriptive.campaign`"
    )
