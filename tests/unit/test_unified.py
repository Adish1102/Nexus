"""Unit guards for Task 6.6 — unified recommendation engine (no database)."""

from __future__ import annotations

import collections
import json

import pytest

from nexus.prescriptive.retention import CAUSAL_BANNED, DECISIONS_DIR
from nexus.prescriptive.unified import (
    METRIC_CLASSES,
    OUTPUT_NAME,
    SCHEMA_FIELDS,
    _campaign_unified,
    _inventory_unified,
    _retention_unified,
    check_banned_language,
    check_contradictions,
    check_duplicates,
    check_schema,
    classify_metrics,
    filter_recommendations,
    global_sort_key,
    load_sources,
    percentile_from_rank,
    priority_band,
)

# ------------------------------------------------------------- percentiles


def test_percentile_endpoints():
    assert percentile_from_rank(1, 2000) == 1.0
    assert percentile_from_rank(2000, 2000) == pytest.approx(0.0005)
    assert percentile_from_rank(73, 73) == pytest.approx(1 / 73)


def test_percentile_rejects_out_of_range():
    with pytest.raises(ValueError):
        percentile_from_rank(0, 10)
    with pytest.raises(ValueError):
        percentile_from_rank(11, 10)
    with pytest.raises(ValueError):
        percentile_from_rank(1, 0)


# ------------------------------------------------------------ global order


def _rec(rid: str, source: str, pct: float | None, rtype: str = "x") -> dict:
    return {
        "recommendation_id": rid,
        "source_engine": source,
        "recommendation_type": rtype,
        "target_entity": {"entity_type": "customer", "entity_id": rid},
        "priority": {"priority_percentile": pct},
        "supporting_metrics": {"metric": 1.0},
        "reasoning": "observed baseline only",
        "assumptions": ["a"],
        "uncertainty": "u",
        "limitations": ["l"],
    }


def test_global_sort_ranked_first_then_percentile_then_source_then_id():
    records = [
        _rec("retention:customer:b", "retention", 0.5),
        _rec("campaign:objective:z", "campaign", None),
        _rec("inventory:category:a", "inventory", 1.0),
        _rec("retention:customer:a", "retention", 1.0),
        _rec("inventory:category:b", "inventory", 0.9),
    ]
    ordered = sorted(records, key=global_sort_key)
    ids = [r["recommendation_id"] for r in ordered]
    assert ids == [
        "inventory:category:a",   # pct 1.0, source "inventory" < "retention"
        "retention:customer:a",   # pct 1.0
        "inventory:category:b",   # pct 0.9
        "retention:customer:b",   # pct 0.5
        "campaign:objective:z",   # unranked -> always last
    ]


def test_unranked_sorts_last_even_with_earlier_source():
    records = [
        _rec("campaign:objective:a", "campaign", None),
        _rec("retention:customer:z", "retention", 0.001),
    ]
    ordered = sorted(records, key=global_sort_key)
    assert ordered[-1]["source_engine"] == "campaign"


# --------------------------------------------------------------- filtering


def _stream() -> list[dict]:
    ret_a = _rec("retention:customer:a", "retention", 1.0, "discount_10pct")
    ret_a["supporting_metrics"] = {
        "segment_id": 1,
        "cost_brl": 10.0,
        "expected_benefit_brl": 50.0,
    }
    ret_b = _rec("retention:customer:b", "retention", 0.5, "no_action")
    ret_b["supporting_metrics"] = {"segment_id": 0, "cost_brl": 0.0,
                                   "expected_benefit_brl": 0.0}
    inv = _rec("inventory:category:a", "inventory", 0.9, "reorder_point_plan")
    inv["target_entity"] = {"entity_type": "product_category", "entity_id": "category:a"}
    inv["supporting_metrics"] = {
        "flags": {"no_recent_demand": False, "excess_risk": False, "stockout_risk": True}
    }
    camp = _rec("campaign:objective:objective:a", "campaign", None, "objective:a")
    camp["target_entity"] = {"entity_type": "campaign_objective", "entity_id": "objective:a"}
    return [ret_a, ret_b, inv, camp]


def test_filter_by_source_type_and_entity():
    stream = _stream()
    assert len(filter_recommendations(stream, source_engine="retention")) == 2
    assert len(filter_recommendations(stream, recommendation_type="discount_10pct")) == 1
    assert len(filter_recommendations(stream, entity_type="product_category")) == 1
    assert len(filter_recommendations(stream, source_engine="nope")) == 0


def test_filter_by_percentile_excludes_unranked():
    stream = _stream()
    hits = filter_recommendations(stream, min_priority_percentile=0.8)
    assert [r["recommendation_id"] for r in hits] == [
        "retention:customer:a",
        "inventory:category:a",
    ]  # campaign objective (null) excluded — declared semantics


def test_filter_limit_applies_last():
    stream = _stream()
    assert len(filter_recommendations(stream, limit=2)) == 2


# ------------------------------------------------------- schema/dedupe/checks


def test_schema_check_accepts_complete_records():
    assert check_schema(_stream()) == []


def test_schema_check_flags_missing_and_empty_fields():
    bad = _rec("retention:customer:a", "retention", 1.0)
    del bad["uncertainty"]
    bad["assumptions"] = []
    violations = check_schema([bad])
    assert len(violations) == 2
    assert any("uncertainty" in v for v in violations)
    assert any("assumptions" in v for v in violations)


def test_duplicates_unique_stream_is_clean():
    assert check_duplicates(_stream()) == []


def test_duplicates_flags_same_entity_same_action():
    stream = _stream() + [_rec("retention:customer:a", "retention", 1.0, "discount_10pct")]
    violations = check_duplicates(stream)
    assert len(violations) == 1
    assert violations[0].startswith("duplicate:")


def test_duplicates_flags_conflicting_action():
    stream = _stream() + [_rec("retention:customer:a", "retention", 1.0, "no_action")]
    violations = check_duplicates(stream)
    assert len(violations) == 1
    assert violations[0].startswith("conflicting duplicate:")


def _ret_record(**over) -> dict:
    base = {
        "recommendation_id": "retention:customer:c1",
        "source_engine": "retention",
        "recommendation_type": "discount_10pct",
        "target_entity": {"entity_type": "customer", "entity_id": "c1"},
        "priority": {"priority_percentile": 1.0},
        "supporting_metrics": {
            "segment_id": 1,
            "cost_brl": 10.0,
            "expected_benefit_brl": 50.0,
        },
        "reasoning": "observed baseline only",
        "assumptions": ["a"],
        "uncertainty": "u",
        "limitations": ["l"],
    }
    base.update(over)
    return base


def test_contradictions_clean_stream_has_no_violations():
    assert check_contradictions(_stream()) == []  # synthetic defaults are valid


def test_contradiction_discount_outside_segment_one():
    bad = _ret_record(**{"supporting_metrics": {"segment_id": 0, "cost_brl": 10.0,
                                                 "expected_benefit_brl": 50.0}})
    violations = check_contradictions([bad])
    assert any("segment 1" in v for v in violations)


def test_contradiction_paid_intervention_must_pass_cost_gate():
    bad = _ret_record(**{"supporting_metrics": {"segment_id": 1, "cost_brl": 10.0,
                                                 "expected_benefit_brl": 5.0}})
    violations = check_contradictions([bad])
    assert any("cost gate" in v for v in violations)


def test_contradiction_inventory_type_flag_consistency():
    good_flags = {"no_recent_demand": False, "excess_risk": False, "stockout_risk": True}
    bad = _rec("inventory:category:x", "inventory", 1.0, "no_replenishment")
    bad["target_entity"] = {"entity_type": "product_category", "entity_id": "x"}
    bad["supporting_metrics"] = {"flags": good_flags}
    violations = check_contradictions([bad])
    assert any("no_recent_demand" in v for v in violations)
    assert any("stockout" in v for v in violations)


def test_contradiction_engine_scope():
    bad = _ret_record()
    bad["target_entity"] = {"entity_type": "product_category", "entity_id": "x"}
    violations = check_contradictions([bad])
    assert any("scope" in v for v in violations)


def test_contradiction_unknown_retention_type():
    bad = _ret_record(**{"recommendation_type": "free_shipping"})
    violations = check_contradictions([bad])
    assert any("unknown retention type" in v for v in violations)


def test_contradiction_campaign_type_must_equal_objective_id():
    bad = _rec("campaign:objective:a", "campaign", None, "something_else")
    bad["target_entity"] = {"entity_type": "campaign_objective", "entity_id": "a"}
    violations = check_contradictions([bad])
    assert any("objective id" in v for v in violations)


# ----------------------------------------------------------- banned language


def test_banned_language_clean_and_contaminated():
    assert check_banned_language(_stream()) == []
    dirty = _rec("retention:customer:a", "retention", 1.0)
    dirty["reasoning"] = "this will increase revenue for sure"
    violations = check_banned_language([dirty])
    assert len(violations) == 1
    for phrase in CAUSAL_BANNED:  # every banned phrase is caught
        dirty["reasoning"] = f"claim: {phrase} here"
        assert check_banned_language([dirty]), phrase


# --------------------------------------------------------- record builders


def _source_ret() -> dict:
    return {
        "customer_id": "abc123",
        "rank": 5,
        "priority_score": 88.5,
        "segment_id": 1,
        "segment_name": "Recent · High-value · Repeat-heavy",
        "churn_risk": 0.6,
        "revenue_at_risk_brl": 250.0,
        "cost_brl": 25.0,
        "expected_benefit_brl": 25.0,
        "expected_benefit_basis": "declared 10% x observed 60-day revenue at risk",
        "intervention": "discount_10pct",
        "reasoning": "observed baseline only",
        "assumptions": ["a"],
        "uncertainty": "u",
        "limitations": ["l"],
    }


def test_retention_builder_schema_and_percentile():
    rec = _retention_unified(_source_ret(), n=2000)
    for field in SCHEMA_FIELDS:
        assert field in rec, field
    assert rec["recommendation_id"] == "retention:customer:abc123"
    assert rec["recommendation_type"] == "discount_10pct"
    assert rec["priority"]["source_rank"] == 5
    assert rec["priority"]["priority_percentile"] == pytest.approx(1 - 4 / 2000)
    assert "NOT a cross-domain" in rec["priority"]["percentile_note"]


def test_inventory_builder_carries_flags():
    source = {
        "category": "cine_photo",
        "priority_rank": 1,
        "recommendation": "reorder_point_plan",
        "units_90d": 100,
        "daily_demand_mean": 1.1,
        "lead_time_demand_units": 14.9,
        "safety_stock_units": 3.0,
        "reorder_point_units": 17.9,
        "flags": {"no_recent_demand": False, "excess_risk": False, "stockout_risk": True},
        "reasoning": "observed baseline only",
        "assumptions": ["a"],
        "uncertainty": "u",
        "limitations": ["l"],
    }
    rec = _inventory_unified(source, n=73)
    assert rec["target_entity"] == {"entity_type": "product_category", "entity_id": "cine_photo"}
    assert rec["priority"]["priority_percentile"] == 1.0
    assert rec["supporting_metrics"]["flags"]["stockout_risk"] is True


def test_campaign_builder_is_unranked_with_reason():
    source = {
        "objective_id": "reactivate_dormant",
        "list_size": 38486,
        "eligibility_rule": "recency_days > 180",
        "observed_baseline": {
            "conversion_rate_60d": 0.003,
            "conversion_ci95": {"low": 0.002, "high": 0.004},
            "revenue_60d_total_brl": 1234.5,
        },
        "reasoning": "observed baseline only",
        "assumptions": ["a"],
        "uncertainty": "u",
        "limitations": ["l"],
    }
    rec = _campaign_unified(source, source_rank=3)
    assert rec["priority"]["priority_percentile"] is None
    assert "population strategies" in rec["priority"]["percentile_note"]
    assert rec["priority"]["source_rank"] == 3


# ------------------------------------------------------------- file loading


def test_load_sources_missing_artefacts_raises(tmp_path):
    with pytest.raises(FileNotFoundError) as exc:
        load_sources(tmp_path)
    assert "6.2/6.4/6.5" in str(exc.value)


# ------------------------------------- metric classes & bands (Task 6.8)


def test_priority_band_boundaries():
    assert priority_band(None) == "unranked"
    assert priority_band(1.0) == "high"
    assert priority_band(0.75) == "high"
    assert priority_band(0.7499) == "medium"
    assert priority_band(0.25) == "medium"
    assert priority_band(0.2499) == "low"
    assert priority_band(0.0005) == "low"


def test_classify_metrics_flat_nested_and_exclusions():
    metrics = {
        "churn_risk": 0.4,
        "segment_id": 1,  # declared dimension - not a metric
        "segment_name": "Recent - Low-value",  # text context
        "flags": {"stockout_risk": True, "excess_risk": False},  # rule flags
        "conversion_ci95": {
            "low": 0.1,
            "high": 0.2,
            "level": 0.95,  # declared parameter - excluded
            "method": "wilson",  # text context
        },
        "expected_benefit_basis": "declared rate x observed revenue",
    }
    out = classify_metrics(metrics)
    assert [m["metric_name"] for m in out] == [
        "churn_risk",
        "conversion_ci95.low",
        "conversion_ci95.high",
    ]
    assert {m["metric_class"] for m in out} == {
        "model_prediction",
        "estimated_outcome",
    }
    for m in out:
        assert m["provenance"] == METRIC_CLASSES[m["metric_name"]][1]
        assert m["provenance"]  # non-empty declared basis


def test_classify_metrics_fails_on_unclassified_numeric():
    with pytest.raises(KeyError) as exc:
        classify_metrics({"mystery_metric": 1.0})
    assert "mystery_metric" in str(exc.value)
    assert "METRIC_CLASSES" in str(exc.value)


def test_classify_metrics_on_real_artefact_completeness():
    """Every numeric leaf of every record is classified or explicitly excluded."""
    path = DECISIONS_DIR / OUTPUT_NAME
    assert path.exists(), (
        f"{path} missing - run: uv run python -m nexus.prescriptive.unified"
    )
    records = json.loads(path.read_text(encoding="utf-8"))["recommendations"]
    counts: collections.Counter = collections.Counter()
    total = 0
    for rec in records:
        for m in classify_metrics(rec["supporting_metrics"]):
            assert m["metric_class"] in {
                "actual",
                "model_prediction",
                "estimated_outcome",
            }
            counts[m["metric_class"]] += 1
            total += 1
    assert total == 10380  # observed anchor (5 classified metrics x 2,076)
    assert dict(counts) == {
        "actual": 2155,
        "model_prediction": 4000,
        "estimated_outcome": 4225,
    }
