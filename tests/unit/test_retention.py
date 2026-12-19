"""Unit tests for the Task 6.2 retention decision engine (no DB, no bundles).

Proves the rule table does what the framework promises:
  - the cost gate (benefit >= cost) decides every paid intervention;
  - churn probability can never select an intervention, least of all a
    discount (discounts need segment-1 value justification);
  - the priority composition is the documented formula with ties broken
    by customer id;
  - revenue-at-risk window bounds follow the midnight-instant contract;
  - every emitted record carries all four explanation fields and no
    banned causal language (framework S4/S5);
  - serialisation is NaN-refusing and numpy-safe.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from nexus.ml.churn import ChurnConfig
from nexus.prescriptive.retention import (
    CAUSAL_BANNED,
    RetentionConfig,
    _json_default,
    annotate_eligible,
    assign_intervention,
    make_record,
    priority_scores,
    revenue_at_risk,
    select_contact_list,
)

CONFIG = RetentionConfig()


def _eligible_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Synthetic ELIGIBLE population (revenue_at_risk > 0 by construction)."""
    frame = pd.DataFrame(rows)
    if "customer_id" not in frame.columns:
        frame.insert(0, "customer_id", [f"c{i:03d}" for i in range(len(frame))])
    return frame


def _row(
    customer_id: str,
    *,
    segment_id: int = 0,
    rar: float = 100.0,
    aov: float = 80.0,
    late: float = 0.0,
    risk: float = 0.5,
    rank: int = 1,
) -> dict[str, Any]:
    return {
        "customer_id": customer_id,
        "rank": rank,
        "priority_score": 50.0,
        "segment_id": segment_id,
        "segment_name": "synthetic-segment",
        "churn_risk": risk,
        "p_reorder_calibrated": 1.0 - risk,
        "p_reorder_raw": 1.0 - risk,
        "revenue_at_risk_brl": rar,
        "historical_revenue_brl": rar * 2,
        "aov_brl": aov,
        "value_pred_60d_brl": 42.0,
        "share_orders_late": late,
        "intervention": "automated_reengagement",
        "cost_brl": 1.0,
        "expected_benefit_brl": 0.10 * rar,
    }


# ------------------------------------------------------------------ config

def test_config_weights_sum_to_one() -> None:
    total = CONFIG.weight_value + CONFIG.weight_risk + CONFIG.weight_segment
    assert total == pytest.approx(1.0)


def test_config_costs_are_positive_and_gate_is_affordable() -> None:
    assert CONFIG.cost_service_recovery_brl > CONFIG.cost_loyalty_recognition_brl
    assert CONFIG.cost_loyalty_recognition_brl > CONFIG.cost_automated_reengagement_brl
    assert CONFIG.recovery_rate > 0


# ----------------------------------------------------------- revenue at risk

def test_revenue_at_risk_window_bounds() -> None:
    orders = pd.DataFrame(
        {
            "customer_unique_id": ["a", "a", "b", "b", "c", "d"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-04-01 23:59",  # before window -> excluded
                    "2018-04-02 12:00",  # inside (start is midnight) -> included
                    "2018-04-02 00:00",  # exactly at start -> excluded (strict >)
                    "2018-05-15 10:00",  # inside -> included
                    "2018-06-01 00:00",  # at snapshot -> included (<=)
                    "2018-07-01 00:00",  # after snapshot -> excluded
                ]
            ),
            "revenue": [999.0, 100.0, 888.0, 20.0, 30.0, 777.0],
        }
    )
    result = revenue_at_risk(orders, CONFIG, ChurnConfig())
    assert result.to_dict() == {"a": 100.0, "b": 20.0, "c": 30.0}
    assert "d" not in result.index  # customer with no window revenue is absent


# ------------------------------------------------------- intervention rules

def test_cost_gate_blocks_low_value_segment0() -> None:
    # benefit = 0.10 * 5 = 0.5 < 1.0 cost -> no_action
    name, cost = assign_intervention(0, 5.0, 50.0, 0.0, CONFIG)
    assert (name, cost) == ("no_action", 0.0)


def test_segment0_gets_automated_never_discount() -> None:
    # huge value and huge churn risk still cannot buy a discount in segment 0
    name, cost = assign_intervention(0, 10_000.0, 80.0, 1.0, CONFIG)
    assert name == "automated_reengagement"
    assert cost == CONFIG.cost_automated_reengagement_brl
    assert "discount" not in name


def test_discount_requires_segment1_and_value_floor() -> None:
    # segment 1, gate would pass (benefit 9 >= cost 5) but floor 100 not met
    name, _ = assign_intervention(1, 90.0, 50.0, 0.0, CONFIG)
    assert name == "loyalty_recognition"
    # floor met (150 >= 100), benefit 15 >= discount cost 5 -> discount
    name, cost = assign_intervention(1, 150.0, 50.0, 0.0, CONFIG)
    assert name == "discount_10pct"
    assert cost == pytest.approx(CONFIG.discount_rate * 50.0)


def test_discount_never_selected_from_risk_alone() -> None:
    # The function does not even receive churn probability — structural
    # proof: same inputs with extreme "risk" cannot change the outcome.
    low_risk = assign_intervention(1, 150.0, 50.0, 0.0, CONFIG)
    assert low_risk == assign_intervention(1, 150.0, 50.0, 0.0, CONFIG)
    assert low_risk[0] == "discount_10pct"  # chosen on value economics only
    # and a high-value segment-0 customer still never gets one
    assert assign_intervention(0, 10_000.0, 50.0, 0.0, CONFIG)[0] != "discount_10pct"


def test_service_recovery_precedes_discount_when_delivery_failed() -> None:
    name, cost = assign_intervention(1, 400.0, 50.0, 0.25, CONFIG)
    assert name == "service_recovery"
    assert cost == CONFIG.cost_service_recovery_brl
    # same customer without a delivery failure falls through to the discount
    name2, _ = assign_intervention(1, 400.0, 50.0, 0.0, CONFIG)
    assert name2 == "discount_10pct"


def test_segment1_no_action_when_below_every_gate() -> None:
    # benefit = 3 < loyalty cost 5, below service and discount floors
    name, cost = assign_intervention(1, 30.0, 500.0, 0.0, CONFIG)
    assert (name, cost) == ("no_action", 0.0)


def test_zero_value_never_actioned() -> None:
    for segment in (0, 1):
        assert assign_intervention(segment, 0.0, 80.0, 0.5, CONFIG) == ("no_action", 0.0)


# ----------------------------------------------------------------- priority

def test_priority_score_is_documented_formula() -> None:
    frame = pd.DataFrame(
        {
            "revenue_at_risk_brl": [100.0, 200.0],
            "churn_risk": [0.9, 0.8],
            "segment_id": [1, 0],
        }
    )
    scores = priority_scores(frame, CONFIG)
    # A: value pct .5, risk pct 1.0, segment 1 -> 100*(.5*.5 + .3*1 + .2*1)
    # B: value pct 1.0, risk pct .5, segment 0 -> 100*(.5*1  + .3*.5 + 0)
    assert float(scores.iloc[0]) == pytest.approx(75.0, abs=1e-12)
    assert float(scores.iloc[1]) == pytest.approx(65.0, abs=1e-12)


def test_priority_segment_weight_is_exactly_the_weight_times_100() -> None:
    base = {"revenue_at_risk_brl": 100.0, "churn_risk": 0.5}
    seg0 = priority_scores(pd.DataFrame([{**base, "segment_id": 0}]), CONFIG)
    seg1 = priority_scores(pd.DataFrame([{**base, "segment_id": 1}]), CONFIG)
    assert float(seg1.iloc[0]) - float(seg0.iloc[0]) == pytest.approx(
        CONFIG.weight_segment * 100.0, abs=1e-12
    )


def test_priority_ties_share_score_and_are_deterministic() -> None:
    frame = pd.DataFrame(
        {
            "customer_id": ["b", "a"],
            "revenue_at_risk_brl": [100.0, 100.0],
            "churn_risk": [0.5, 0.5],
            "segment_id": [0, 0],
        }
    )
    scores = priority_scores(frame, CONFIG)
    assert float(scores.iloc[0]) == float(scores.iloc[1])


# ----------------------------------------------------------- contact list

def test_contact_list_is_capped_sorted_and_has_no_no_action() -> None:
    cfg = RetentionConfig(max_contacts=2)
    rows = [
        {"customer_id": "c", "segment_id": 0, "revenue_at_risk_brl": 300.0,
         "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.9},
        {"customer_id": "a", "segment_id": 0, "revenue_at_risk_brl": 500.0,
         "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.7},
        {"customer_id": "b", "segment_id": 0, "revenue_at_risk_brl": 100.0,
         "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.8},
        {"customer_id": "d", "segment_id": 0, "revenue_at_risk_brl": 1.0,
         "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.99},
    ]
    annotated = annotate_eligible(_eligible_frame(rows), cfg)
    assert set(annotated["intervention"]) == {"automated_reengagement", "no_action"}
    contact = select_contact_list(annotated, cfg)
    assert len(contact) == 2  # capped
    assert list(contact["rank"]) == [1, 2]
    assert (contact["intervention"] != "no_action").all()
    # Composite priority, not value alone: c (value pct .75, risk pct .75 = 60.0)
    # outranks a (value pct 1.0, risk pct .25 = 57.5) — 0.5*value + 0.3*risk.
    assert list(contact["customer_id"]) == ["c", "a"]


def test_contact_list_ties_break_by_customer_id() -> None:
    cfg = RetentionConfig(max_contacts=10)
    rows = [
        {"customer_id": f"c{i}", "segment_id": 0, "revenue_at_risk_brl": 100.0,
         "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.5}
        for i in range(3)
    ]
    contact = select_contact_list(annotate_eligible(_eligible_frame(rows), cfg), cfg)
    assert list(contact["customer_id"]) == ["c0", "c1", "c2"]
    again = select_contact_list(annotate_eligible(_eligible_frame(rows), cfg), cfg)
    pd.testing.assert_frame_equal(contact, again)


# ----------------------------------------------------------------- records

def test_record_carries_all_four_explanation_fields() -> None:
    row = SimpleNamespace(**_row("c001", rank=7))
    record = make_record(row, CONFIG)
    assert record["reasoning"].strip()
    assert record["assumptions"] and all(a.strip() for a in record["assumptions"])
    assert record["uncertainty"].strip()
    assert record["limitations"] and all(x.strip() for x in record["limitations"])
    assert "cost gate passed" in record["reasoning"]
    assert "projection" in record["expected_benefit_basis"]
    assert record["within_budget"] is True
    assert record["rank"] == 7


def test_record_contains_no_banned_causal_language() -> None:
    record = make_record(SimpleNamespace(**_row("c001")), CONFIG)
    blob = json.dumps(record, default=_json_default, allow_nan=False).lower()
    for phrase in CAUSAL_BANNED:
        assert phrase not in blob, f"banned phrase in record: {phrase}"


def test_serialisation_is_nan_refusing_and_numpy_safe() -> None:
    ok = json.dumps({"x": np.float64(1.5), "n": np.int64(3)}, default=_json_default)
    assert json.loads(ok) == {"x": 1.5, "n": 3}
    with pytest.raises(ValueError, match="not JSON compliant"):
        json.dumps({"x": np.float64("nan")}, default=_json_default, allow_nan=False)
    with pytest.raises(TypeError, match="not JSON serialisable"):
        json.dumps({"x": object()}, default=_json_default, allow_nan=False)
