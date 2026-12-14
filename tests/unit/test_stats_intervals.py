"""Unit tests for nexus.stats.intervals (no database required).

mean_ci expectations are hand-computed from the Student-t formula:
mean(1..5) = 3, s = sqrt(2.5), se = s/sqrt(5) = 0.70711,
t(0.975, df=4) = 2.776445 -> margin = 1.963248 -> [1.0368, 4.9632].
"""

import numpy as np
import pandas as pd
import pytest

from nexus.stats.intervals import bootstrap_ci, mean_ci, mean_difference_ci, proportion_ci


def test_mean_ci_hand_computed() -> None:
    ci = mean_ci(pd.Series([1, 2, 3, 4, 5]), confidence=0.95)
    assert ci.method == "student_t"
    assert ci.n == 5
    assert ci.estimate == pytest.approx(3.0)
    assert ci.low == pytest.approx(1.0368, abs=1e-3)
    assert ci.high == pytest.approx(4.9632, abs=1e-3)
    assert ci.contains(3.0)
    assert ci.width == pytest.approx(3.9264, abs=1e-3)


def test_mean_ci_widens_as_confidence_grows() -> None:
    lo90 = mean_ci(pd.Series([1, 2, 3, 4, 5]), confidence=0.90)
    lo99 = mean_ci(pd.Series([1, 2, 3, 4, 5]), confidence=0.99)
    assert lo99.width > lo90.width
    assert lo90.low > lo99.low and lo90.high < lo99.high


def test_mean_ci_rejects_bad_input() -> None:
    with pytest.raises(ValueError):
        mean_ci(pd.Series([1, 2, 3]), confidence=1.0)
    with pytest.raises(ValueError):
        mean_ci(pd.Series([1.0]), confidence=0.95)


def test_proportion_ci_wilson_for_observed_late_rate() -> None:
    """Observed warehouse fact: 7,827 late of 96,476 delivered."""
    n, successes = 96_476, 7_827
    ci = proportion_ci(successes, n, confidence=0.95)
    assert ci.method == "wilson_score"
    assert ci.estimate == pytest.approx(successes / n, abs=1e-12)
    assert ci.low < ci.estimate < ci.high
    assert 0.0 <= ci.low < ci.high < 1.0
    assert ci.width < 0.005  # +/- ~0.17pp at this n


def test_proportion_ci_valid_at_boundaries() -> None:
    zero = proportion_ci(0, 10)
    assert zero.low == pytest.approx(0.0)
    assert 0.0 < zero.high < 1.0
    full = proportion_ci(10, 10)
    assert 0.0 < full.low < full.high == pytest.approx(1.0)


def test_proportion_ci_rejects_invalid_counts() -> None:
    with pytest.raises(ValueError):
        proportion_ci(11, 10)
    with pytest.raises(ValueError):
        proportion_ci(-1, 10)
    with pytest.raises(ValueError):
        proportion_ci(1, 0)


def test_bootstrap_ci_is_deterministic_and_brackets_estimate() -> None:
    values = pd.Series(rng_sample())
    first = bootstrap_ci(values, statistic=np.median, seed=42)
    second = bootstrap_ci(values, statistic=np.median, seed=42)
    assert (first.low, first.high) == (second.low, second.high)
    assert first.method == "percentile_bootstrap"
    assert first.low <= first.estimate <= first.high
    assert first.low < first.high


def test_bootstrap_ci_works_on_skewed_data() -> None:
    """Median of a lognormal sample: no closed-form CI exists."""
    rng = np.random.default_rng(7)
    values = pd.Series(rng.lognormal(3.0, 1.0, 2_000))
    ci = bootstrap_ci(values, statistic=np.median, n_resamples=500, seed=7)
    assert ci.contains(float(values.median()))
    assert ci.width > 0


def test_bootstrap_ci_rejects_unstable_resample_count() -> None:
    with pytest.raises(ValueError):
        bootstrap_ci(pd.Series([1, 2, 3]), n_resamples=10)


def test_mean_difference_ci_detects_known_shift() -> None:
    """Group b = a + 0.5 -> observed difference exactly -0.5 (a - b)."""
    rng = np.random.default_rng(9)
    a = rng.normal(0, 1, 500)
    ci = mean_difference_ci(a, a + 0.5, seed=9)
    assert ci.method == "percentile_bootstrap_2sample"
    assert ci.estimate == pytest.approx(-0.5)
    assert ci.high < 0  # CI entirely below zero -> shift is resolved
    assert ci.n == 1_000  # combined sample size


def test_mean_difference_ci_spans_zero_for_identical_groups() -> None:
    rng = np.random.default_rng(10)
    a = rng.normal(50, 10, 400)
    ci = mean_difference_ci(a, a.copy(), seed=10)
    assert ci.low < 0 < ci.high
    assert ci.estimate == pytest.approx(0.0)


def test_mean_difference_ci_rejects_tiny_group() -> None:
    with pytest.raises(ValueError):
        mean_difference_ci([1.0], [1.0, 2.0])


def rng_sample() -> np.ndarray:
    return np.random.default_rng(42).normal(10, 2, 500)
