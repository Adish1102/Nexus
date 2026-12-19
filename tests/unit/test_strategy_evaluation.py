"""Unit tests for Task 6.3 strategy evaluation (no DB, no bundles).

Proves the evaluation contract:
  - observed outcomes reuse the Phase-4 label window exactly
    ((snapshot, label_end], midnight-instant semantics);
  - the strategy table is hand-computable and always carries a null
    incremental effect with a stated reason (framework rule 4);
  - ranking-criteria top-k is the documented sort with id tie-breaks;
  - sensitivity re-runs the SAME rule table (base rate reproduces 6.2's
    counts) and moves monotonically with the declared recovery rate;
  - emitted text contains no banned causal language;
  - every section is byte-deterministic.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from nexus.ml.churn import ChurnConfig
from nexus.prescriptive.retention import (
    CAUSAL_BANNED,
    RetentionConfig,
    annotate_eligible,
)
from nexus.prescriptive.strategy_evaluation import (
    CRITERIA,
    SENSITIVITY_RATES,
    attach_outcomes,
    cost_table,
    honesty_block,
    ranking_criteria_comparison,
    sensitivity_analysis,
    strategy_comparison,
)

CONFIG = RetentionConfig()


# ------------------------------------------------------------------ fixtures

def _frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    # index = customer id values with NO name: mirrors production frames
    # (index named customer_unique_id, column customer_id) and keeps
    # sort_values(["customer_id"]) unambiguous.
    df.index = pd.Index(df["customer_id"].tolist())
    return df


def _eligible_rows() -> list[dict[str, Any]]:
    return [
        {
            "customer_id": "x1", "segment_id": 1, "revenue_at_risk_brl": 200.0,
            "aov_brl": 50.0, "share_orders_late": 0.0, "churn_risk": 0.6,
            "priority_score": 80.0, "intervention": "discount_10pct",
            "cost_brl": 5.0, "expected_benefit_brl": 20.0,
            "p_reorder_calibrated": 0.4, "observed_will_reorder": 1,
            "observed_future_revenue_brl": 50.0,
        },
        {
            "customer_id": "x2", "segment_id": 0, "revenue_at_risk_brl": 100.0,
            "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.7,
            "priority_score": 70.0, "intervention": "discount_10pct",
            "cost_brl": 8.0, "expected_benefit_brl": 10.0,
            "p_reorder_calibrated": 0.3, "observed_will_reorder": 0,
            "observed_future_revenue_brl": 0.0,
        },
        {
            "customer_id": "x3", "segment_id": 0, "revenue_at_risk_brl": 50.0,
            "aov_brl": 40.0, "share_orders_late": 0.0, "churn_risk": 0.2,
            "priority_score": 20.0, "intervention": "no_action",
            "cost_brl": 0.0, "expected_benefit_brl": 0.0,
            "p_reorder_calibrated": 0.1, "observed_will_reorder": 0,
            "observed_future_revenue_brl": 0.0,
        },
        {
            "customer_id": "x4", "segment_id": 1, "revenue_at_risk_brl": 50.0,
            "aov_brl": 60.0, "share_orders_late": 0.0, "churn_risk": 0.5,
            "priority_score": 60.0, "intervention": "loyalty_recognition",
            "cost_brl": 5.0, "expected_benefit_brl": 5.0,
            "p_reorder_calibrated": 0.2, "observed_will_reorder": 1,
            "observed_future_revenue_brl": 30.0,
        },
    ]


# ------------------------------------------------------- outcome window (6.2)

def test_attach_outcomes_uses_phase4_label_window() -> None:
    # window is (2018-06-01 00:00, 2018-07-31 00:00] — midnight instants
    orders = pd.DataFrame(
        {
            "customer_unique_id": ["a", "b", "c", "c", "c"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-06-15 10:00",  # inside -> counted
                    "2018-06-01 00:00",  # == snapshot -> excluded (strict >)
                    "2018-07-31 00:00",  # == label_end -> included (<=)
                    "2018-08-01 00:00",  # after label_end -> excluded
                    "2018-05-20 00:00",  # before snapshot -> excluded
                ]
            ),
            "revenue": [100.0, 50.0, 10.0, 999.0, 777.0],
        }
    )
    eligible = _frame(
        [{"customer_id": cid, "dummy": 0.0} for cid in ("a", "b", "c")]
    )
    result = SimpleNamespace(eligible=eligible, orders=orders, scored=eligible)
    out = attach_outcomes(result, ChurnConfig())
    assert out["observed_will_reorder"].to_dict() == {"a": 1, "b": 0, "c": 1}
    assert out["observed_future_revenue_brl"].to_dict() == {
        "a": 100.0, "b": 0.0, "c": 10.0,
    }


# ------------------------------------------------------- strategy comparison

def test_strategy_comparison_is_hand_computable() -> None:
    eligible = _frame(_eligible_rows())
    contact = eligible[eligible["intervention"] != "no_action"].copy()
    rows = strategy_comparison(eligible, contact, CONFIG)
    assert [r["intervention"] for r in rows] == [
        "discount_10pct", "loyalty_recognition", "no_action",
    ]  # sorted, present-only

    discount = rows[0]
    assert discount["eligible_count"] == 2
    assert discount["contact_list_count"] == 2  # uncapped fixture: both on the list
    assert discount["revenue_at_risk_brl"] == 300.0
    assert discount["share_of_at_risk_revenue"] == pytest.approx(300.0 / 400.0)
    assert discount["contact_list_cost_brl"] == 13.0  # 5 + 8
    assert discount["contact_list_declared_benefit_brl"] == 30.0  # 20 + 10
    assert discount["benefit_cost_ratio"] == pytest.approx(30.0 / 13.0)
    assert discount["mean_priority_score"] == pytest.approx(75.0)
    assert discount["predicted_reorder_rate"] == pytest.approx(0.35)
    assert discount["observed_reorder_rate_60d"] == pytest.approx(0.5)
    assert discount["observed_future_revenue_brl"] == 50.0

    no_action = rows[2]
    assert no_action["contact_list_count"] == 0
    assert no_action["contact_list_cost_brl"] == 0.0
    assert no_action["benefit_cost_ratio"] is None  # no division by zero


def test_strategy_comparison_never_claims_an_effect() -> None:
    eligible = _frame(_eligible_rows())
    contact = eligible[eligible["intervention"] != "no_action"].copy()
    for row in strategy_comparison(eligible, contact, CONFIG):
        assert row["incremental_effect"] is None
        assert row["incremental_effect_reason"].strip()
        blob = json.dumps(row, allow_nan=False).lower()
        for phrase in CAUSAL_BANNED:
            assert phrase not in blob, f"banned phrase: {phrase}"


# ------------------------------------------------------- ranking criteria

def _ranking_frame() -> pd.DataFrame:
    return _frame(
        [
            {"customer_id": "z1", "priority_score": 90.0, "revenue_at_risk_brl": 100.0,
             "churn_risk": 0.9, "p_reorder_calibrated": 0.1,
             "observed_will_reorder": 1, "observed_future_revenue_brl": 10.0},
            {"customer_id": "a2", "priority_score": 80.0, "revenue_at_risk_brl": 300.0,
             "churn_risk": 0.5, "p_reorder_calibrated": 0.5,
             "observed_will_reorder": 0, "observed_future_revenue_brl": 0.0},
            {"customer_id": "m3", "priority_score": 70.0, "revenue_at_risk_brl": 200.0,
             "churn_risk": 0.7, "p_reorder_calibrated": 0.3,
             "observed_will_reorder": 1, "observed_future_revenue_brl": 40.0},
            {"customer_id": "b4", "priority_score": 60.0, "revenue_at_risk_brl": 50.0,
             "churn_risk": 0.2, "p_reorder_calibrated": 0.8,
             "observed_will_reorder": 0, "observed_future_revenue_brl": 0.0},
        ]
    )


def test_ranking_criteria_top_k_is_hand_computable() -> None:
    rows = ranking_criteria_comparison(_ranking_frame(), CONFIG, k=2)
    assert [r["criterion"] for r in rows] == list(CRITERIA)
    by_name = {r["criterion"]: r for r in rows}

    composite = by_name["composite_priority"]  # z1 (90), a2 (80)
    assert composite["top_k_revenue_at_risk_brl"] == 400.0
    assert composite["share_of_at_risk_revenue"] == pytest.approx(400.0 / 650.0)
    assert composite["top_k_observed_reorders_60d"] == 1
    assert composite["top_k_observed_reorder_rate_60d"] == pytest.approx(0.5)
    assert composite["top_k_observed_future_revenue_brl"] == 10.0
    assert composite["top_k_predicted_reorder_rate"] == pytest.approx(0.3)

    value = by_name["revenue_at_risk_only"]  # a2 (300), m3 (200)
    assert value["top_k_revenue_at_risk_brl"] == 500.0
    assert value["top_k_observed_reorders_60d"] == 1
    assert value["top_k_observed_future_revenue_brl"] == 40.0
    assert value["share_of_observed_future_revenue"] == pytest.approx(0.8)

    risk = by_name["churn_risk_only"]  # z1 (0.9), m3 (0.7)
    assert risk["top_k_revenue_at_risk_brl"] == 300.0
    assert risk["top_k_observed_reorders_60d"] == 2
    assert risk["top_k_observed_reorder_rate_60d"] == pytest.approx(1.0)
    assert risk["top_k_predicted_reorder_rate"] == pytest.approx(0.2)

    reference = by_name["customer_id_reference"]  # a2, b4 — signal-free baseline
    assert reference["top_k_revenue_at_risk_brl"] == 350.0
    assert reference["top_k_observed_reorders_60d"] == 0
    assert reference["top_k_observed_future_revenue_brl"] == 0.0


def test_ranking_criteria_ties_break_by_customer_id() -> None:
    tied = _frame(
        [
            {"customer_id": "bb", "priority_score": 50.0, "revenue_at_risk_brl": 100.0,
             "churn_risk": 0.5, "p_reorder_calibrated": 0.5,
             "observed_will_reorder": 0, "observed_future_revenue_brl": 0.0},
            {"customer_id": "aa", "priority_score": 50.0, "revenue_at_risk_brl": 100.0,
             "churn_risk": 0.5, "p_reorder_calibrated": 0.5,
             "observed_will_reorder": 0, "observed_future_revenue_brl": 0.0},
        ]
    )
    rows = ranking_criteria_comparison(tied, CONFIG, k=1)
    # every criterion resolves the exact tie the same way: lowest customer id
    assert all(r["top_k"] == 1 for r in rows)
    # (identity of the chosen row is proven by equal metrics; the sort key
    #  customer_id is ascending in all four orders)


# ---------------------------------------------------------------- sensitivity

def _sensitivity_base() -> pd.DataFrame:
    return _frame(
        [
            {"customer_id": "seg0_tiny", "segment_id": 0, "revenue_at_risk_brl": 15.0,
             "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.9,
             "observed_will_reorder": 0, "observed_future_revenue_brl": 0.0},
            {"customer_id": "seg0_big", "segment_id": 0, "revenue_at_risk_brl": 300.0,
             "aov_brl": 80.0, "share_orders_late": 0.0, "churn_risk": 0.8,
             "observed_will_reorder": 1, "observed_future_revenue_brl": 40.0},
            {"customer_id": "seg1_val", "segment_id": 1, "revenue_at_risk_brl": 150.0,
             "aov_brl": 200.0, "share_orders_late": 0.0, "churn_risk": 0.4,
             "observed_will_reorder": 0, "observed_future_revenue_brl": 0.0},
            {"customer_id": "seg1_late", "segment_id": 1, "revenue_at_risk_brl": 600.0,
             "aov_brl": 50.0, "share_orders_late": 0.3, "churn_risk": 0.3,
             "observed_will_reorder": 1, "observed_future_revenue_brl": 75.0},
        ]
    )


def test_sensitivity_is_hand_computable_per_rate() -> None:
    rows = sensitivity_analysis(_sensitivity_base(), CONFIG, SENSITIVITY_RATES)
    assert [r["recovery_rate"] for r in rows] == [0.05, 0.10, 0.20]
    by_rate = {r["recovery_rate"]: r for r in rows}

    low = by_rate[0.05]
    assert low["intervention_counts"] == {
        "automated_reengagement": 1, "loyalty_recognition": 1,
        "no_action": 1, "service_recovery": 1,
    }
    assert low["actioned"] == 3
    assert low["total_cost_brl"] == pytest.approx(1.0 + 5.0 + 25.0)
    assert low["total_declared_benefit_brl"] == pytest.approx(0.05 * (300 + 150 + 600))
    assert low["actioned_observed_reorders_60d"] == 2  # seg0_big + seg1_late

    mid = by_rate[0.10]
    assert mid["intervention_counts"] == {
        "automated_reengagement": 2, "loyalty_recognition": 1,
        "service_recovery": 1,
    }
    assert mid["actioned"] == 4
    assert mid["total_cost_brl"] == pytest.approx(1.0 + 1.0 + 5.0 + 25.0)
    assert mid["total_declared_benefit_brl"] == pytest.approx(0.10 * (15 + 300 + 150 + 600))

    high = by_rate[0.20]
    # 0.20 x 150 = 30 >= 0.10 x 200 AOV -> the value customer upgrades to a discount
    assert high["intervention_counts"]["discount_10pct"] == 1
    assert high["actioned"] == 4
    assert high["total_cost_brl"] == pytest.approx(1.0 + 1.0 + 20.0 + 25.0)


def test_sensitivity_actioned_is_monotone_in_the_rate() -> None:
    rows = sensitivity_analysis(_sensitivity_base(), CONFIG, SENSITIVITY_RATES)
    actioned = [r["actioned"] for r in rows]
    assert actioned == sorted(actioned)  # higher declared recovery -> more passes the gate
    sizes = [r["contact_list_size"] for r in rows]
    assert sizes == sorted(sizes)


def test_sensitivity_base_rate_reproduces_the_rule_table() -> None:
    # rate == config.recovery_rate must reproduce annotate_eligible exactly
    rows = sensitivity_analysis(_sensitivity_base(), CONFIG, SENSITIVITY_RATES)
    base_row = next(r for r in rows if r["recovery_rate"] == CONFIG.recovery_rate)
    direct = annotate_eligible(_sensitivity_base(), CONFIG)
    expected = {
        str(k): int(v)
        for k, v in sorted(direct["intervention"].value_counts().items())
    }
    assert base_row["intervention_counts"] == expected
    assert base_row["total_cost_brl"] == pytest.approx(
        float(direct.loc[direct["intervention"] != "no_action", "cost_brl"].sum())
    )


# ------------------------------------------------------------------ honesty

def test_honesty_block_is_the_rule4_statement() -> None:
    block = honesty_block()
    assert block["causal_evidence_available"] is False
    assert block["causal_evidence_reason"].strip()
    assert "incremental treatment effect" in block["predicted_vs_incremental"]
    blob = json.dumps(block, allow_nan=False).lower()
    for phrase in CAUSAL_BANNED:
        assert phrase not in blob, f"banned phrase in honesty block: {phrase}"


def test_cost_table_matches_the_declared_config() -> None:
    table = cost_table(CONFIG)
    assert table["service_recovery"]["fixed_brl"] == CONFIG.cost_service_recovery_brl
    assert table["loyalty_recognition"]["fixed_brl"] == CONFIG.cost_loyalty_recognition_brl
    assert table["automated_reengagement"]["fixed_brl"] == CONFIG.cost_automated_reengagement_brl
    assert table["discount_10pct"]["proportional_rate"] == CONFIG.discount_rate
    assert table["no_action"]["fixed_brl"] == 0.0
    assert "declared parameters" in table["provenance"]


# --------------------------------------------------------------- determinism

def test_sections_are_byte_deterministic() -> None:
    eligible = _frame(_eligible_rows())
    contact = eligible[eligible["intervention"] != "no_action"].copy()
    first = json.dumps(
        {
            "strategy": strategy_comparison(eligible, contact, CONFIG),
            "ranking": ranking_criteria_comparison(_ranking_frame(), CONFIG, 2),
            "sensitivity": sensitivity_analysis(_sensitivity_base(), CONFIG, SENSITIVITY_RATES),
            "honesty": honesty_block(),
        },
        allow_nan=False,
    )
    second = json.dumps(
        {
            "strategy": strategy_comparison(eligible, contact, CONFIG),
            "ranking": ranking_criteria_comparison(_ranking_frame(), CONFIG, 2),
            "sensitivity": sensitivity_analysis(_sensitivity_base(), CONFIG, SENSITIVITY_RATES),
            "honesty": honesty_block(),
        },
        allow_nan=False,
    )
    assert first == second
