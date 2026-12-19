"""Integration tests for nexus.prescriptive.retention (Task 6.2, live warehouse).

Runs the full engine twice against the real PostgreSQL and the committed
bundles, proving:
  1. population counts cross-check independent evidence (CLV population
     in clv_metrics.json, the observed 60-day eligible probe);
  2. byte-determinism across reruns (framework S2);
  3. evidence files stay byte-identical (Rule 14) and payload provenance
     shas match the files on disk;
  4. every contact record passes the cost gate, carries all four
     explanation fields, and no banned causal language appears (S4/S5);
  5. ranks are contiguous and within the declared contact cap.

Skips when PostgreSQL is unreachable (project convention).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.evaluation.model_reports import _load
from nexus.ml.churn import MODELS_DIR
from nexus.prescriptive.retention import (
    CAUSAL_BANNED,
    OUTPUT_NAME,
    run_retention_task,
)

# every input the engine reads — sha256-guarded before/after the runs
GUARD_PATHS = [
    MODELS_DIR / name
    for name in (
        "churn_metrics.json",
        "clv_metrics.json",
        "forecast_metrics.json",
        "rfm_segments.json",
        "churn_model.joblib",
        "clv_model.joblib",
        "rfm_model.joblib",
    )
]

# observed independently by raw SQL probes (read-only, Task 6.2):
#   any window order            = 13,448 customers (original probe)
#   window revenue > 0 (the
#   engine's eligibility rule)  = 13,425 customers, 2,275,290.86 BRL
# the 23-customer delta = customers whose window orders are all zero-revenue
EXPECTED_ELIGIBLE = 13_425
EXPECTED_TOTAL_RAR_BRL = 2_275_290.86


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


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
def runs(engine: Engine, tmp_path_factory: pytest.TempPathFactory) -> dict:
    """Two full runs; evidence shas asserted before == after."""
    for path in GUARD_PATHS:
        assert path.is_file(), f"missing input: {path}"
    before = {path: _sha256(path) for path in GUARD_PATHS}

    first_dir = tmp_path_factory.mktemp("retention1")
    second_dir = tmp_path_factory.mktemp("retention2")
    first = run_retention_task(engine, out_dir=first_dir)
    second = run_retention_task(engine, out_dir=second_dir)

    after = {path: _sha256(path) for path in GUARD_PATHS}
    assert before == after, "engine inputs were modified (Rule 14 violation)"
    return {
        "payload": first,
        "second": second,
        "first_bytes": (first_dir / OUTPUT_NAME).read_bytes(),
        "second_bytes": (second_dir / OUTPUT_NAME).read_bytes(),
        "shas": after,
    }


def test_population_counts_cross_check_evidence(runs: dict) -> None:
    payload = runs["payload"]
    pop = payload["population"]
    clv_evidence = _load(MODELS_DIR / "clv_metrics.json")

    # scored population == CLV population (same snapshot contract)
    assert pop["scored"] == clv_evidence["population"]["customers"]
    # eligible == independently observed SQL probe (revenue > 0 rule)
    assert pop["eligible"] == EXPECTED_ELIGIBLE
    assert pop["revenue_at_risk_total_brl"] == pytest.approx(
        EXPECTED_TOTAL_RAR_BRL, abs=1e-6
    )
    assert pop["excluded_no_recent_revenue"] == pop["scored"] - pop["eligible"]
    # segment splits sum back to the totals
    assert sum(s["scored"] for s in pop["by_segment"].values()) == pop["scored"]
    assert sum(s["eligible"] for s in pop["by_segment"].values()) == pop["eligible"]
    # churn/CLV part-1 consistency: identical models => identical raw scores
    assert payload["evidence"]["churn_vs_clv_raw_proba_max_abs_diff"] == 0.0


def test_output_is_byte_deterministic(runs: dict) -> None:
    assert runs["first_bytes"] == runs["second_bytes"], "rerun produced different bytes"
    assert json.loads(runs["first_bytes"]) == runs["payload"]


def test_payload_provenance_shas_match_files_on_disk(runs: dict) -> None:
    evidence = runs["payload"]["evidence"]
    checked = 0
    for key, digest in evidence.items():
        if not key.endswith("_sha256"):
            continue  # the consistency metric is not a file digest
        source = MODELS_DIR / key.removesuffix("_sha256")
        assert source.is_file(), f"provenance names a missing file: {source.name}"
        assert digest == _sha256(source), f"stale provenance sha for {source.name}"
        checked += 1
    assert checked == 6  # 3 evidence JSONs + 3 bundles


def test_contact_list_cap_ranks_and_selection(runs: dict) -> None:
    payload = runs["payload"]
    records = payload["recommendations"]
    cap = payload["parameters"]["max_contacts"]

    assert 0 < len(records) <= cap
    assert [r["rank"] for r in records] == list(range(1, len(records) + 1))
    assert all(r["within_budget"] for r in records)
    assert all(r["intervention"] != "no_action" for r in records)
    assert payload["summary"]["contact_list_size"] == len(records)
    assert payload["summary"]["beyond_budget"] >= 0
    # declared totals equal the sum of the emitted records
    assert payload["summary"]["total_cost_brl"] == pytest.approx(
        sum(r["cost_brl"] for r in records), abs=1e-9
    )
    assert payload["summary"]["total_expected_benefit_brl"] == pytest.approx(
        sum(r["expected_benefit_brl"] for r in records), abs=1e-9
    )
    # priority is non-increasing down the contact list
    scores = [r["priority_score"] for r in records]
    assert scores == sorted(scores, reverse=True)


def test_cost_gate_holds_and_segment0_never_gets_discounts(runs: dict) -> None:
    payload = runs["payload"]
    rate = payload["parameters"]["recovery_rate"]
    for record in payload["recommendations"]:
        if record["cost_brl"] > 0:
            assert record["expected_benefit_brl"] >= record["cost_brl"], record["customer_id"]
            assert record["expected_benefit_brl"] == pytest.approx(
                rate * record["revenue_at_risk_brl"], abs=1e-9
            )
        if record["segment_id"] == 0:
            assert record["intervention"] != "discount_10pct"
    # intervention counts across the eligible population sum back
    counts = payload["summary"]["intervention_counts_all_eligible"]
    assert sum(counts.values()) == payload["population"]["eligible"]


def test_every_record_is_explained_and_free_of_causal_claims(runs: dict) -> None:
    for record in runs["payload"]["recommendations"]:
        assert record["reasoning"].strip()
        assert record["assumptions"] and all(a.strip() for a in record["assumptions"])
        assert record["uncertainty"].strip()
        assert record["limitations"] and all(x.strip() for x in record["limitations"])
        assert "projection" in record["expected_benefit_basis"]
    blob = runs["first_bytes"].decode("utf-8").lower()
    for phrase in CAUSAL_BANNED:
        assert phrase not in blob, f"banned causal phrase in artefact: {phrase}"
