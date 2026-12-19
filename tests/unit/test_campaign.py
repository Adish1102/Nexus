"""Unit guards for Task 6.5 — campaign decision engine (no database)."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import chi2 as scipy_chi2

from nexus.prescriptive.campaign import (
    CampaignConfig,
    _assert_no_causal_language,
    _ci_dict,
    _objective_record,
    analyze_ab_conversion,
    analyze_ab_revenue,
    sort_objectives,
)
from nexus.prescriptive.retention import CAUSAL_BANNED

# ----------------------------------------------------------- A/B: conversion


def test_ab_conversion_rates_difference_and_lift():
    result = analyze_ab_conversion(t_success=100, t_n=1000, c_success=80, c_n=1000)
    assert result["treatment"]["rate"] == pytest.approx(0.10)
    assert result["control"]["rate"] == pytest.approx(0.08)
    assert result["risk_difference"] == pytest.approx(0.02)
    assert result["relative_lift"] == pytest.approx(0.25)
    # no causal claim without randomization
    assert result["incremental_impact"] is None
    assert "randomized" in result["incremental_impact_reason"]


def test_ab_conversion_chi2_matches_closed_form():
    t_s, t_n, c_s, c_n = 100, 1000, 80, 1000
    result = analyze_ab_conversion(t_success=t_s, t_n=t_n, c_success=c_s, c_n=c_n)
    # 2x2 chi-square WITH Yates' continuity correction (scipy default — the
    # same behaviour Phase 4 documented): n(|ad-bc| - n/2)^2 / row*col products
    a, b, c, d = t_s, t_n - t_s, c_s, c_n - c_s
    n = t_n + c_n
    expected = n * (abs(a * d - b * c) - n / 2) ** 2 / (
        (a + b) * (c + d) * (a + c) * (b + d)
    )
    assert result["test"]["statistic"] == pytest.approx(expected, rel=1e-12)
    assert result["test"]["pvalue"] == pytest.approx(
        float(scipy_chi2.sf(expected, df=1)), rel=1e-10
    )
    assert result["test"]["effect_size"] == pytest.approx(
        math.sqrt(expected / n), rel=1e-12
    )


def test_ab_conversion_wilson_intervals_bracket_rates():
    result = analyze_ab_conversion(t_success=10, t_n=100, c_success=5, c_n=100)
    for group in ("treatment", "control"):
        ci = result[f"{group}_ci95"]
        rate = result[group]["rate"]
        assert ci["method"] == "wilson_score"
        assert 0.0 <= ci["low"] < rate < ci["high"] <= 1.0


def test_ab_conversion_zero_control_rate_has_null_lift():
    result = analyze_ab_conversion(t_success=5, t_n=100, c_success=0, c_n=100)
    assert result["relative_lift"] is None  # never divide by zero
    assert result["risk_difference"] == pytest.approx(0.05)


def test_ab_conversion_rejects_impossible_inputs():
    with pytest.raises(ValueError):
        analyze_ab_conversion(t_success=0, t_n=0, c_success=0, c_n=10)
    with pytest.raises(ValueError):
        analyze_ab_conversion(t_success=11, t_n=10, c_success=0, c_n=10)
    with pytest.raises(ValueError):
        analyze_ab_conversion(t_success=-1, t_n=10, c_success=0, c_n=10)


# ------------------------------------------------------------- A/B: revenue


def test_ab_revenue_welch_matches_closed_form():
    t = np.array([10.0, 20.0, 30.0])
    c = np.array([5.0, 15.0, 25.0])
    result = analyze_ab_revenue(t, c)
    assert result["treatment"]["mean_revenue_brl"] == pytest.approx(20.0)
    assert result["control"]["mean_revenue_brl"] == pytest.approx(15.0)
    assert result["mean_difference_brl"] == pytest.approx(5.0)
    # Welch t = diff / sqrt(s1^2/n1 + s2^2/n2); both sample vars are 100 here
    se = math.sqrt(100 / 3 + 100 / 3)
    assert result["test"]["statistic"] == pytest.approx(5.0 / se, rel=1e-12)
    assert result["incremental_impact"] is None
    assert "randomized" in result["incremental_impact_reason"]


def test_ab_revenue_needs_at_least_two_observations():
    with pytest.raises(ValueError):
        analyze_ab_revenue([1.0], [1.0, 2.0])


# ------------------------------------------------------- objective records


def _fixture_frames():
    index = pd.Index([f"c{i}" for i in range(10)], dtype=object)
    conversion = pd.Series([1, 0, 1, 0, 0, 1, 0, 0, 0, 1], index=index, dtype=int)
    revenue = pd.Series(
        [10.0, 0.0, 20.0, 0.0, 0.0, 30.0, 0.0, 0.0, 0.0, 40.0], index=index
    )
    mask = pd.Series([True] * 5 + [False] * 5, index=index)
    return mask, conversion, revenue


def test_objective_record_carries_observed_baseline_and_null_impact():
    mask, conversion, revenue = _fixture_frames()
    record = _objective_record(
        objective_id="fixture_objective",
        objective="fixture",
        target="fixture target",
        eligibility_rule="segment_id == 0",
        mask=mask,
        conversion=conversion,
        window_revenue=revenue,
        config=CampaignConfig(),
    )
    base = record["observed_baseline"]
    assert record["list_size"] == 5
    assert base["conversion_n"] == 2
    assert base["conversion_rate_60d"] == pytest.approx(0.4)
    ci = base["conversion_ci95"]
    assert ci["low"] < 0.4 < ci["high"] and 0 <= ci["low"] and ci["high"] <= 1
    assert base["revenue_60d_total_brl"] == pytest.approx(30.0)
    assert base["revenue_per_customer_60d_brl"] == pytest.approx(6.0)
    assert record["incremental_impact"] is None
    assert "structurally unobservable" in record["incremental_impact_reason"]
    assert record["evaluation_metrics"] and record["assumptions"]
    assert record["uncertainty"] and record["limitations"]
    assert "incremental_impact = null" in record["reasoning"]


def test_objective_reasoning_never_uses_causal_language():
    mask, conversion, revenue = _fixture_frames()
    record = _objective_record(
        objective_id="x",
        objective="x",
        target="x",
        eligibility_rule="x",
        mask=mask,
        conversion=conversion,
        window_revenue=revenue,
        config=CampaignConfig(),
    )
    lowered = record["reasoning"].lower()
    for phrase in CAUSAL_BANNED:
        assert phrase not in lowered, phrase


def test_objective_record_rejects_empty_group():
    mask, conversion, revenue = _fixture_frames()
    with pytest.raises(AssertionError):
        _objective_record(
            objective_id="empty",
            objective="x",
            target="x",
            eligibility_rule="x",
            mask=pd.Series([False] * len(mask), index=mask.index),
            conversion=conversion,
            window_revenue=revenue,
            config=CampaignConfig(),
        )


def test_banned_phrase_helper_raises():
    with pytest.raises(AssertionError):
        _assert_no_causal_language("this campaign will increase revenue", "fixture")
    _assert_no_causal_language("observed baseline only", "fixture")  # no raise


def test_sort_objectives_orders_by_id():
    records = [{"objective_id": "zeta"}, {"objective_id": "alpha"}, {"objective_id": "mid"}]
    ordered = sort_objectives(records)
    assert [r["objective_id"] for r in ordered] == ["alpha", "mid", "zeta"]


# -------------------------------------------------------------- parameters


def test_config_defaults_are_declared_parameters():
    cfg = CampaignConfig()
    assert cfg.dormancy_recency_days == 180
    assert cfg.conversion_window_days == 60
    assert cfg.confidence == 0.95
    assert cfg.alpha == 0.05


def test_ci_dict_is_wilson():
    ci = _ci_dict(50, 100, confidence=0.95)
    assert ci["method"] == "wilson_score"
    # known Wilson interval for 50/100 at 95%
    assert ci["low"] == pytest.approx(0.4038, abs=5e-4)
    assert ci["high"] == pytest.approx(0.5962, abs=5e-4)
    assert ci["level"] == 0.95
