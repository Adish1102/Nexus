"""Integration tests for nexus.prescriptive.strategy_evaluation (Task 6.3).

Runs the full evaluation twice against the real PostgreSQL and the saved
bundles, proving:
  1. observed outcomes reproduce the Phase-4 CLV evidence exactly
     (317 reorderers, 52,079.18 BRL window revenue — same label window,
     different consumer);
  2. population/intervention/cost figures match the Task-6.2 artefact;
  3. the sensitivity row at the base recovery rate reproduces the engine's
     own counts and totals;
  4. byte-determinism across reruns and unchanged input files (Rule 14);
  5. every strategy row carries a NULL incremental effect with a reason,
     and the artefact contains no banned causal language (rule 4).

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
    BUNDLES,
    CAUSAL_BANNED,
    DECISIONS_DIR,
    EVIDENCE_JSONS,
)
from nexus.prescriptive.retention import (
    OUTPUT_NAME as RECOMMENDATIONS_NAME,
)
from nexus.prescriptive.strategy_evaluation import (
    CRITERIA,
    OUTPUT_NAME,
    run_evaluation,
)

GUARD_PATHS = [
    MODELS_DIR / name for name in (*EVIDENCE_JSONS, *BUNDLES)
] + [DECISIONS_DIR / RECOMMENDATIONS_NAME]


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
    for path in GUARD_PATHS:
        assert path.is_file(), f"missing input: {path} (run the 6.2 CLI first)"
    before = {path: _sha256(path) for path in GUARD_PATHS}

    first_dir = tmp_path_factory.mktemp("eval1")
    second_dir = tmp_path_factory.mktemp("eval2")
    first = run_evaluation(engine, out_dir=first_dir)
    second = run_evaluation(engine, out_dir=second_dir)

    after = {path: _sha256(path) for path in GUARD_PATHS}
    assert before == after, "evaluation modified an input file (Rule 14 violation)"
    return {
        "payload": first,
        "second": second,
        "first_bytes": (first_dir / OUTPUT_NAME).read_bytes(),
        "second_bytes": (second_dir / OUTPUT_NAME).read_bytes(),
        "shas": after,
    }


def test_outcome_anchors_match_clv_evidence(runs: dict) -> None:
    """Same label window, different consumer -> identical observed outcomes."""
    outcomes = runs["payload"]["population_outcomes_60d"]
    clv = _load(MODELS_DIR / "clv_metrics.json")["population"]

    assert outcomes["scored"]["n"] == clv["customers"] == 77_808
    assert outcomes["scored"]["observed_reorders_60d"] == clv["reorderers"] == 317
    assert outcomes["scored"]["observed_future_revenue_brl"] == pytest.approx(
        clv["window_revenue_total"], abs=1e-6
    )
    # rate is internally consistent with its own counts
    assert outcomes["scored"]["observed_reorder_rate_60d"] == pytest.approx(
        317 / 77_808, abs=1e-12
    )


def test_population_and_costs_match_the_retention_artefact(runs: dict) -> None:
    payload = runs["payload"]
    rec = json.loads(
        (DECISIONS_DIR / RECOMMENDATIONS_NAME).read_text(encoding="utf-8")
    )

    outcomes = payload["population_outcomes_60d"]
    assert outcomes["eligible"]["n"] == rec["population"]["eligible"] == 13_425
    assert outcomes["contact_list"]["n"] == rec["summary"]["contact_list_size"] == 2_000

    strategy_counts = {
        row["intervention"]: row["eligible_count"]
        for row in payload["strategy_comparison"]
    }
    assert strategy_counts == rec["summary"]["intervention_counts_all_eligible"]
    assert sum(strategy_counts.values()) == rec["population"]["eligible"]

    contacted_cost = sum(
        row["contact_list_cost_brl"] for row in payload["strategy_comparison"]
    )
    contacted_benefit = sum(
        row["contact_list_declared_benefit_brl"] for row in payload["strategy_comparison"]
    )
    assert contacted_cost == pytest.approx(rec["summary"]["total_cost_brl"], abs=1e-9)
    assert contacted_benefit == pytest.approx(
        rec["summary"]["total_expected_benefit_brl"], abs=1e-9
    )


def test_sensitivity_base_rate_reproduces_engine_totals(runs: dict) -> None:
    payload = runs["payload"]
    rec = json.loads(
        (DECISIONS_DIR / RECOMMENDATIONS_NAME).read_text(encoding="utf-8")
    )
    base = next(
        row
        for row in payload["sensitivity_recovery_rate"]
        if row["recovery_rate"] == payload["inputs"]["parameters"]["recovery_rate"]
    )
    assert base["intervention_counts"] == rec["summary"]["intervention_counts_all_eligible"]
    assert base["total_cost_brl"] == pytest.approx(rec["summary"]["total_cost_brl"], abs=1e-9)
    assert base["total_declared_benefit_brl"] == pytest.approx(
        rec["summary"]["total_expected_benefit_brl"], abs=1e-9
    )
    # monotone on real data: a higher declared recovery rate never actioned fewer
    actioned = [row["actioned"] for row in payload["sensitivity_recovery_rate"]]
    assert actioned == sorted(actioned)


def test_output_is_byte_deterministic(runs: dict) -> None:
    assert runs["first_bytes"] == runs["second_bytes"], "rerun produced different bytes"
    assert json.loads(runs["first_bytes"]) == runs["payload"]


def test_evidence_shas_match_files_on_disk(runs: dict) -> None:
    evidence = runs["payload"]["evidence"]
    checked = 0
    for key, digest in evidence.items():
        assert key.endswith("_sha256")
        if key.startswith(RECOMMENDATIONS_NAME):
            source = DECISIONS_DIR / RECOMMENDATIONS_NAME
        else:
            source = MODELS_DIR / key.removesuffix("_sha256")
        assert source.is_file(), f"provenance names a missing file: {source.name}"
        assert digest == _sha256(source), f"stale provenance sha for {source.name}"
        checked += 1
    assert checked == 7  # 3 evidence JSONs + 3 bundles + the 6.2 artefact


def test_every_strategy_effect_is_null_and_reasoned(runs: dict) -> None:
    honesty = runs["payload"]["honesty"]
    assert honesty["causal_evidence_available"] is False
    assert "incremental treatment effect" in honesty["predicted_vs_incremental"]
    for row in runs["payload"]["strategy_comparison"]:
        assert row["incremental_effect"] is None
        assert row["incremental_effect_reason"].strip()
        # prediction and observation are both present but separately keyed
        assert "predicted_reorder_rate" in row
        assert "observed_reorder_rate_60d" in row


def test_artefact_contains_no_banned_causal_language(runs: dict) -> None:
    blob = runs["first_bytes"].decode("utf-8").lower()
    for phrase in CAUSAL_BANNED:
        assert phrase not in blob, f"banned causal phrase in artefact: {phrase}"


def test_ranking_criteria_are_structurally_sound(runs: dict) -> None:
    payload = runs["payload"]
    rows = payload["ranking_criteria_comparison"]
    assert [row["criterion"] for row in rows] == list(CRITERIA)

    eligible_n = payload["population_outcomes_60d"]["eligible"]["n"]
    cap = payload["inputs"]["parameters"]["max_contacts"]
    total_observed = payload["population_outcomes_60d"]["eligible"]["observed_reorders_60d"]
    for row in rows:
        assert row["top_k"] == min(cap, eligible_n)
        for share_key in ("share_of_at_risk_revenue", "share_of_observed_future_revenue"):
            share = row[share_key]
            assert share is None or 0.0 <= share <= 1.0
        assert 0 <= row["top_k_observed_reorders_60d"] <= total_observed
        assert "incremental_effect" not in row  # criteria rows claim no effect
        assert "no intervention was delivered" in row["interpretation"]
