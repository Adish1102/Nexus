"""Unit guards for Task 6.4 — inventory & demand decision engine (no database)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from nexus.prescriptive.inventory import (
    InventoryConfig,
    build_record,
    classify_flags,
    demand_matrix,
    reorder_point,
    rolling_lead_time_p90,
    safety_stock,
    sort_records,
)
from nexus.prescriptive.retention import CAUSAL_BANNED

_LT = {
    "n_delivered_orders": 77873,
    "mean_days": 13.4967,
    "std_days": 10.0125,
    "p50_days": 11.18,
    "p90_days": 24.55,
    "max_days": 209.63,
}


def _stats(units: int = 900, mean: float = 10.0, std: float = 4.0, p90: float = 20.0):
    return {
        "units": units,
        "active_days": 90,
        "daily_mean": mean,
        "daily_std": std,
        "lt_p90": p90,
    }


def _ctx(units_history: int = 5000):
    return {
        "orders": 800,
        "sellers": 40,
        "products": 120,
        "revenue_brl": 100000.0,
        "median_weight": 500.0,
        "weight_nulls": 2,
        "units_history": units_history,
    }


# ------------------------------------------------------------------ formulas

def test_safety_stock_matches_hand_computation():
    # z*sqrt(L*sd_d^2 + d^2*sd_L^2) with z=1.6448536269514722 (service 0.95)
    z = 1.6448536269514722
    ss = safety_stock(daily_mean=10.0, daily_std=4.0, lt_mean=13.4967, lt_std=10.0125, z=z)
    expected = z * math.sqrt(13.4967 * 4.0**2 + 10.0**2 * 10.0125**2)
    assert math.isclose(ss, expected, rel_tol=1e-12)


def test_safety_stock_zero_variability_is_zero():
    assert safety_stock(10.0, 0.0, 13.0, 0.0, 1.6449) == 0.0


def test_reorder_point_is_lt_demand_plus_safety_stock():
    assert math.isclose(reorder_point(10.0, 13.4967, 5.0), 139.967, rel_tol=1e-9)


def test_rolling_p90_of_known_series():
    # 10 values, window 3 -> 8 windows: sums 6,9,12,15,18,21,24,27
    # np.percentile(..., 90) linear: index 0.9*(8-1)=6.3 -> 24 + 0.3*3 = 24.9
    daily = np.arange(1.0, 11.0)
    p90 = rolling_lead_time_p90(daily, lt_days=3.0)
    assert p90 is not None
    assert math.isclose(p90, 24.9, rel_tol=1e-9)


def test_rolling_p90_none_when_window_exceeds_series():
    assert rolling_lead_time_p90(np.ones(3), lt_days=5.0) is None


# --------------------------------------------------------------------- flags

def test_flag_no_recent_demand_implies_excess_and_no_stockout():
    flags = classify_flags(units=0, lt_demand=0.0, rop=0.0, emp_p90=None, config=InventoryConfig())
    assert flags.no_recent_demand is True
    assert flags.excess_risk is True
    assert flags.stockout_risk is False


def test_flag_stockout_when_empirical_p90_exceeds_plan():
    flags = classify_flags(
        units=900, lt_demand=134.0, rop=140.0, emp_p90=150.0, config=InventoryConfig()
    )
    assert flags.stockout_risk is True
    assert flags.excess_risk is False


def test_flag_excess_when_lt_demand_below_threshold():
    flags = classify_flags(units=5, lt_demand=0.5, rop=3.0, emp_p90=1.0, config=InventoryConfig())
    assert flags.excess_risk is True
    assert flags.stockout_risk is False


def test_flags_are_independent_low_volume_category_can_carry_both():
    flags = classify_flags(units=10, lt_demand=0.8, rop=1.2, emp_p90=2.0, config=InventoryConfig())
    assert flags.stockout_risk is True and flags.excess_risk is True


def test_clean_plan_has_no_flags():
    flags = classify_flags(
        units=900, lt_demand=134.0, rop=200.0, emp_p90=150.0, config=InventoryConfig()
    )
    assert not (flags.no_recent_demand or flags.excess_risk or flags.stockout_risk)


# -------------------------------------------------------------------- matrix

def test_demand_matrix_zero_fills_missing_category_and_dates():
    daily = pd.DataFrame(
        {
            "category": ["a", "a", "b"],
            "day": pd.to_datetime(["2018-05-01", "2018-05-02", "2018-05-02"]),
            "units": [3, 2, 7],
        }
    )
    dates = pd.date_range("2018-05-01", "2018-05-03", freq="D")
    matrix = demand_matrix(daily, ["a", "b", "c"], dates)
    assert matrix.shape == (3, 3)
    assert matrix.loc["a", pd.Timestamp("2018-05-01")] == 3.0
    assert matrix.loc["c"].sum() == 0.0  # observed zeros, not imputation
    assert matrix.loc["a", pd.Timestamp("2018-05-03")] == 0.0


# ------------------------------------------------------------------- records

def test_record_carries_explanations_and_no_causal_language():
    record = build_record("toys", _stats(), _ctx(), _LT, InventoryConfig())
    assert record["recommendation"] == "reorder_point_plan"
    for field in ("reasoning", "assumptions", "uncertainty", "limitations"):
        assert record[field], field
    text = record["reasoning"].lower()
    for phrase in CAUSAL_BANNED:
        assert phrase not in text, phrase


def test_record_no_recent_demand_recommends_no_replenishment():
    record = build_record(
        "ghost",
        _stats(units=0, mean=0.0, std=0.0, p90=0.0),
        _ctx(units_history=42),
        _LT,
        InventoryConfig(),
    )
    assert record["recommendation"] == "no_replenishment"
    assert record["flags"]["no_recent_demand"] is True
    assert "ADR-011" in record["reasoning"]  # documented, not invented


def test_rop_ceil_is_ceiling_of_rop():
    record = build_record("toys", _stats(), _ctx(), _LT, InventoryConfig())
    assert record["reorder_point_units_ceil"] == math.ceil(record["reorder_point_units"])


# --------------------------------------------------------------------- order

def test_sort_puts_stockout_risk_first_then_demand_then_name():
    def rec(name, stockout, lt_demand):
        return {
            "category": name,
            "flags": {"stockout_risk": stockout},
            "lead_time_demand_units": lt_demand,
        }

    ordered = sort_records(
        [rec("b", False, 50.0), rec("a", True, 1.0), rec("c", False, 50.0), rec("d", True, 9.0)]
    )
    # stockout first (d before a: higher lead-time demand), then name asc on ties
    assert [r["category"] for r in ordered] == ["d", "a", "b", "c"]
    assert [r["priority_rank"] for r in ordered] == [1, 2, 3, 4]


def test_config_defaults_are_declared_parameters():
    cfg = InventoryConfig()
    assert cfg.demand_window_days == 90
    assert cfg.service_level == 0.95
    assert cfg.min_lead_time_demand_units == 1.0
