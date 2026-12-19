"""Task 6.9 — cross-cutting validation of the Phase-6 decision engines.

Three groups (decision_framework.md §5, criterion S1 in particular):

1. **Independent arithmetic** — every headline number is recomputed here from
   first principles (literal formulas, hand sums, closed-form Wilson) and
   compared against the committed `decisions/*.json` artefacts. The tests never
   call the engine functions they are checking.
2. **Missing data / edge cases / invalid inputs** — corrupt and non-finite
   artefacts fail loudly, empty streams pass the integrity checks, and
   `filter_recommendations` now fails fast on invalid bounds (Task 6.9
   hardening; the API layer already validated these).
3. **Conflicting recommendations** — the duplicate checker distinguishes a
   plain duplicate from a *conflicting* duplicate (same target, different
   action).

Reproducibility (byte-identical reruns) is covered per engine in
tests/integration/*; the PBIP generator's byte-determinism lives in
tests/unit/test_pbip_build.py.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from nexus.evaluation.model_reports import _load
from nexus.prescriptive.retention import DECISIONS_DIR
from nexus.prescriptive.unified import (
    check_contradictions,
    check_duplicates,
    check_schema,
    filter_recommendations,
    percentile_from_rank,
)

# 95% two-sided normal quantile (same value scipy/statsmodels use)
Z_95 = 1.959963984540054


# --------------------------------------------------- independent arithmetic


def _unified() -> dict:
    return _load(DECISIONS_DIR / "unified_recommendations.json")


def test_percentile_formula_recomputed_for_every_ranked_record():
    """percentile == 1 - (rank-1)/n within each engine, recomputed here."""
    payload = _unified()
    n_by_engine = payload["summary"]["by_source"]
    checked = 0
    for rec in payload["recommendations"]:
        pct = rec["priority"]["priority_percentile"]
        if pct is None:
            continue  # campaign population strategies are declared unranked
        rank = rec["priority"]["source_rank"]
        n = n_by_engine[rec["source_engine"]]
        assert pct == pytest.approx(1.0 - (rank - 1) / n, rel=1e-15), (
            rec["recommendation_id"],
            pct,
            1.0 - (rank - 1) / n,
        )
        checked += 1
    assert checked == 2073  # 2,076 records minus the 3 unranked strategies


def test_percentile_hand_examples():
    # rank 1 of 73 -> 1.0 ; last of 73 -> 1/73 ; middle -> 37/73
    assert percentile_from_rank(1, 73) == 1.0
    assert percentile_from_rank(73, 73) == pytest.approx(
        0.013698630136986302, rel=1e-15
    )  # literal 1/73
    assert percentile_from_rank(37, 73) == pytest.approx(37 / 73, rel=1e-15)
    assert percentile_from_rank(1, 2000) == 1.0
    assert percentile_from_rank(2000, 2000) == pytest.approx(0.0005, rel=1e-15)


def test_benefit_cost_ratio_recomputed_and_hand_anchored():
    ev = _load(DECISIONS_DIR / "retention_strategy_evaluation.json")
    rows = {r["intervention"]: r for r in ev["strategy_comparison"]}
    for name, row in rows.items():
        cost = row["contact_list_cost_brl"]
        benefit = row["contact_list_declared_benefit_brl"]
        if cost > 0:
            assert row["benefit_cost_ratio"] == pytest.approx(
                benefit / cost, rel=1e-12
            ), name
        else:
            assert row["benefit_cost_ratio"] in (None, 0), name

    # hand anchor on the published (displayed) numbers: 93,005.32 / 1,858.00
    auto = rows["automated_reengagement"]
    assert auto["contact_list_cost_brl"] == 1858.0
    assert auto["contact_list_declared_benefit_brl"] == pytest.approx(
        93005.316, abs=1e-9
    )
    assert auto["benefit_cost_ratio"] == pytest.approx(
        93005.32 / 1858.00, abs=1e-4
    )  # displayed hand division -> 50.0567 (%.6g)


def test_contact_list_totals_hand_summed():
    """Per-intervention rows must add up to the engine's own totals."""
    ev = _load(DECISIONS_DIR / "retention_strategy_evaluation.json")
    ret = _load(DECISIONS_DIR / "retention_recommendations.json")
    rows = ev["strategy_comparison"]

    count_sum = sum(r["contact_list_count"] for r in rows)
    assert count_sum == 2000
    assert count_sum == ret["summary"]["contact_list_size"]

    # hand addition of the five rows vs the engine total (display-scale
    # tolerance: totals are computed from unrounded values)
    cost_sum = sum(r["contact_list_cost_brl"] for r in rows)
    benefit_sum = sum(r["contact_list_declared_benefit_brl"] for r in rows)
    assert cost_sum == pytest.approx(ret["summary"]["total_cost_brl"], abs=0.01)
    assert benefit_sum == pytest.approx(
        ret["summary"]["total_expected_benefit_brl"], abs=0.01
    )
    # displayed anchors (Rule 11): 5,351.67 cost / 99,591.97 benefit
    assert round(cost_sum, 2) == 5351.67
    assert round(benefit_sum, 2) == 99591.97


def test_s7_ratio_recomputed_independently():
    """S7 preliminary: contact-list observed rate vs eligible base rate."""
    ev = _load(DECISIONS_DIR / "retention_strategy_evaluation.json")
    pop = ev["population_outcomes_60d"]
    contact_rate = pop["contact_list"]["observed_reorders_60d"] / pop["contact_list"]["n"]
    eligible_rate = pop["eligible"]["observed_reorders_60d"] / pop["eligible"]["n"]

    assert contact_rate == pytest.approx(
        pop["contact_list"]["observed_reorder_rate_60d"], rel=1e-15
    )
    assert eligible_rate == pytest.approx(
        pop["eligible"]["observed_reorder_rate_60d"], rel=1e-15
    )
    # displayed anchors: 19/2,000 = 0.0095 and 101/13,425 = 0.00752328
    assert pop["contact_list"]["observed_reorders_60d"] == 19
    assert pop["eligible"]["observed_reorders_60d"] == 101
    assert contact_rate == pytest.approx(0.0095, rel=1e-15)
    assert eligible_rate == pytest.approx(0.007523277467411545, rel=1e-15)

    stored = pop["S7_preliminary"]["contact_list_vs_eligible_base_rate_ratio"]
    hand = (19 / 2000) / (101 / 13425)
    assert stored == pytest.approx(hand, rel=1e-12)
    assert stored == pytest.approx(1.2627475247524753, rel=1e-12)


def test_s8_coverage_denominators_counted_not_imputed():
    """Coverage (S8): count targets with >= 1 decision, state denominators."""
    uni = _unified()
    ret = _load(DECISIONS_DIR / "retention_recommendations.json")
    inv = _load(DECISIONS_DIR / "inventory_recommendations.json")
    cam = _load(DECISIONS_DIR / "campaign_recommendations.json")
    ev = _load(DECISIONS_DIR / "retention_strategy_evaluation.json")
    by_type = uni["summary"]["by_type"]

    # retention: every eligible customer received exactly one decision rule;
    # the denominator is cross-checked against the evaluation artefact's own
    # population count (13,425 — observed anchor from Task 6.3)
    counts = ret["summary"]["intervention_counts_all_eligible"]
    assert sum(counts.values()) == 13425
    assert sum(counts.values()) == ev["population_outcomes_60d"]["eligible"]["n"]
    # ... of which the P4 stream exposes the budget-capped contact list
    assert ret["summary"]["contact_list_size"] == 2000
    assert uni["summary"]["by_source"]["retention"] == 2000

    # inventory: every category has exactly one recommendation (incl. the
    # zero-sales category counted, not dropped)
    assert by_type["reorder_point_plan"] + by_type["no_replenishment"] == 73
    assert by_type["reorder_point_plan"] + by_type["no_replenishment"] == (
        inv["summary"]["categories_total"]
    )

    # campaign: all 3 population objectives are present
    campaign_types = [t for t in by_type if t in {
        "first_to_second_purchase", "grow_repeat_value", "reactivate_dormant"
    }]
    assert len(campaign_types) == 3
    assert sum(by_type[t] for t in campaign_types) == cam["summary"]["objectives"] == 3


def test_wilson_intervals_recomputed_from_counts():
    """Closed-form Wilson score interval, recomputed for every objective."""
    cam = _load(DECISIONS_DIR / "campaign_recommendations.json")
    for obj in cam["campaign_objectives"]:
        n = obj["list_size"]
        k = obj["observed_baseline"]["conversion_n"]
        p = k / n
        z2 = Z_95 * Z_95
        center = (p + z2 / (2 * n)) / (1 + z2 / n)
        margin = (Z_95 / (1 + z2 / n)) * math.sqrt(
            p * (1 - p) / n + z2 / (4 * n * n)
        )
        ci = obj["observed_baseline"]["conversion_ci95"]
        assert ci["method"] == "wilson_score"
        assert ci["low"] == pytest.approx(center - margin, rel=1e-9), obj["objective_id"]
        assert ci["high"] == pytest.approx(center + margin, rel=1e-9), obj["objective_id"]
        assert ci["low"] <= p <= ci["high"]
        assert obj["observed_baseline"]["conversion_rate_60d"] == pytest.approx(p, rel=1e-15)


# ------------------------------------- missing data / invalid / edge cases


def test_empty_stream_passes_every_integrity_check():
    assert check_schema([]) == []
    assert check_duplicates([]) == []
    assert check_contradictions([]) == []


def test_conflicting_duplicate_reported_with_kind():
    def _rec(action: str) -> dict:
        return {
            "recommendation_id": f"retention:customer:{action}",
            "source_engine": "retention",
            "recommendation_type": action,
            "target_entity": {"entity_type": "customer", "entity_id": "c1"},
        }

    plain = check_duplicates([_rec("loyalty_recognition"), _rec("loyalty_recognition")])
    assert len(plain) == 1
    assert plain[0].startswith("duplicate:")
    assert "conflicting" not in plain[0]

    conflicting = check_duplicates(
        [_rec("loyalty_recognition"), _rec("discount_10pct")]
    )
    assert len(conflicting) == 1
    assert conflicting[0].startswith("conflicting duplicate:")


def test_corrupt_artefact_fails_loudly(tmp_path: Path):
    bad = tmp_path / "unified_recommendations.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(json.JSONDecodeError):
        _load(bad)


def test_non_finite_literal_refused(tmp_path: Path):
    bad = tmp_path / "retention_recommendations.json"
    bad.write_text('{"total_cost_brl": NaN}', encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        _load(bad)
    assert "refused non-finite literal" in str(exc.value)


def test_filter_invalid_inputs_fail_fast():
    records = _unified()["recommendations"]
    with pytest.raises(ValueError, match="limit 0 must be >= 1"):
        filter_recommendations(records, limit=0)
    with pytest.raises(ValueError, match="limit -1 must be >= 1"):
        filter_recommendations(records, limit=-1)
    with pytest.raises(ValueError, match="outside 0..1"):
        filter_recommendations(records, min_priority_percentile=-0.1)
    with pytest.raises(ValueError, match="outside 0..1"):
        filter_recommendations(records, min_priority_percentile=1.5)
    # valid boundaries still work
    assert len(filter_recommendations(records, limit=1)) == 1
    top = filter_recommendations(records, min_priority_percentile=1.0)
    assert len(top) > 0
    assert all(
        r["priority"]["priority_percentile"] == 1.0 for r in top
    )


def test_filter_unknown_values_are_empty_results():
    """Unknown *values* are ordinary filtering, not errors (declared)."""
    records = _unified()["recommendations"]
    assert filter_recommendations(records, source_engine="no_such_engine") == []
    assert filter_recommendations(records, recommendation_type="no_such_action") == []
    assert filter_recommendations(records, entity_type="no_such_entity") == []
