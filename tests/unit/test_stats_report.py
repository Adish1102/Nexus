"""Unit tests for nexus.stats.report (no database required).

Synthetic frames with directions guaranteed by construction. The
report functions are pure over DataFrames; only load_frames() touches
PostgreSQL (covered by the integration test).
"""

import re

import numpy as np
import pandas as pd

from nexus.stats.report import (
    analyse,
    question_delivery_distribution,
    question_late_vs_review,
    question_price_freight,
    question_repeat_vs_one_time,
    question_revenue_outliers,
    question_state_late_rates,
    render_markdown,
)


def _orders_frame() -> pd.DataFrame:
    """Small order-grain frame: 6 orders, 3 persons, mixed lateness."""
    return pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(1, 7)],
            "revenue": [100.0, 110.0, 90.0, 105.0, 95.0, 5_000.0],
            "delivery_days": [8.0, 9.0, 10.0, 11.0, 12.0, 30.0],
            "late_flag": [True, True, False, False, False, True],
            "review_score": [2.0, 3.0, 5.0, 4.0, np.nan, 1.0],
            "n_items": [1, 1, 2, 1, 3, 1],
            # person A: two orders (o1, o2); B: one; C: one -> A is repeat
            "customer_unique_id": ["A", "A", "B", "B2", "C", "D"],
            "customer_state": ["SP", "SP", "RJ", "RJ", "BA", "BA"],
        }
    )


def _items_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {"price": [10.0, 20.0, 30.0, 40.0],
         "freight_value": [5.0, 10.0, 15.0, 20.0]}
    )


def test_late_review_drops_missing_and_detects_direction() -> None:
    """Late mean = (2+3+1)/3 = 2.0; on-time = (5+4)/2 = 4.5 -> negative diff."""
    f = question_late_vs_review(_orders_frame())
    assert f["id"] == "Q1"
    welch = f["tests"][0]
    assert welch.sample_sizes == (3, 2)  # NaN review dropped
    assert welch.effect_size < 0  # late scores lower by construction
    assert welch.significant
    numbers = dict(f["numbers"])
    assert numbers["mean score, late"] == "2.000"
    assert numbers["mean score, on-time"] == "4.500"
    assert numbers["late orders with a score"] == "3"


def _state_frame() -> pd.DataFrame:
    """Larger frame so per-state tests have power (n=6 is under-powered:
    Yates' correction alone zeroes the chi-square on tiny tables)."""
    rows = []
    for state, late_n in [("SP", 40), ("RJ", 2), ("BA", 20)]:
        for i in range(100):
            rows.append({"customer_state": state, "late_flag": i < late_n})
    return pd.DataFrame(rows)


def test_state_late_rates_flags_high_state_with_fdr() -> None:
    """SP 40% late vs BA 20% vs RJ 2% (national ~20.7%): SP high, RJ low."""
    f = question_state_late_rates(_state_frame())
    numbers = dict(f["numbers"])
    assert numbers["states analysed"] == "3"
    assert "SP (40.0%" in numbers["FDR-significant, HIGHER than national"]
    assert "RJ (2.0%" in numbers["FDR-significant, LOWER than national"]
    assert numbers["FDR-significant, HIGHER than national"].count("adj p") == 1
    overall = f["tests"][0]
    assert overall.sample_sizes == (300,)
    assert overall.significant


def test_price_freight_perfect_association() -> None:
    f = question_price_freight(_items_frame())
    numbers = dict(f["numbers"])
    assert numbers["pairs (complete observations)"] == "4"
    assert numbers["Pearson r"].startswith("1.0000")
    assert numbers["Spearman rho"].startswith("1.0000")
    assert f["summary"]["effect"] == "strong"


def test_revenue_outliers_count_is_exact() -> None:
    """Fences on [90,95,100,105,110,5000]: Q1=96.25, Q3=108.75, IQR=12.5
    -> [81.25, 127.5]: only 5000 is flagged (exactly 1)."""
    f = question_revenue_outliers(_orders_frame())
    numbers = dict(f["numbers"])
    assert numbers["IQR-flagged outlier orders"].startswith("1 (")
    assert numbers["orders"] == "6"
    assert numbers["total revenue"] == "5,500.00 BRL"
    assert "5,000.00" in numbers["top 5 orders by revenue"]


def test_repeat_grouping_uses_person_key() -> None:
    """Person A has orders o1+o2 -> those 2 orders are 'repeat'."""
    f = question_repeat_vs_one_time(_orders_frame())
    numbers = dict(f["numbers"])
    assert numbers["orders from repeat persons"] == "2"
    assert numbers["orders from one-time persons"] == "4"
    assert f["tests"][0].sample_sizes == (2, 4)


def test_delivery_distribution_reports_skew_and_median_ci() -> None:
    f = question_delivery_distribution(_orders_frame())
    numbers = dict(f["numbers"])
    assert numbers["delivered orders"] == "6"
    assert numbers["missing delivery days (kept out, ADR-011)"] == "0"
    assert numbers["median"].startswith("10.50")
    # lognormal sample must be flagged as non-normal with n large
    skewed = question_delivery_distribution(
        pd.DataFrame(
            {"delivery_days": np.random.default_rng(1).lognormal(2, 1, 5_000)}
        )
    )
    assert skewed["tests"][0].significant


def test_analyse_returns_all_six_questions_in_order() -> None:
    findings = analyse({"orders": _orders_frame(), "items": _items_frame()})
    assert [f["id"] for f in findings] == ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6"]


def test_render_markdown_contains_contract_and_no_bare_nan() -> None:
    findings = analyse({"orders": _orders_frame(), "items": _items_frame()})
    md = render_markdown(findings)
    assert md.startswith("# NEXUS — Statistical Analysis Report")
    assert "2016-09 to 2018-10" in md
    assert "**association**, not a causal effect" in md
    assert md.count("## Q") == 6
    assert "Assumptions:**" in md and "Limitations:**" in md
    # no literal nan may reach the document (format guard)
    assert re.search(r"\bnan\b", md) is None


def test_render_markdown_is_deterministic() -> None:
    findings = analyse({"orders": _orders_frame(), "items": _items_frame()})
    assert render_markdown(findings) == render_markdown(findings)
