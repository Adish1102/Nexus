"""Unit tests for nexus.stats.descriptive (no database required).

Expected values are hand-computed from the formulas, not copied from
the implementation output.
"""

import numpy as np
import pandas as pd
import pytest

from nexus.stats.descriptive import (
    EmptySampleError,
    clean_numeric,
    describe,
    iqr_outlier_mask,
    modified_z_scores,
)


def test_describe_known_sample() -> None:
    """Hand-computed summary of 1..10.

    mean = 5.5, sample var = 9.1667 -> std = 3.0277,
    quartiles (linear): Q1 = 3.25, median = 5.5, Q3 = 7.75, IQR = 4.5,
    symmetric -> skewness = 0.
    """
    s = describe(pd.Series(range(1, 11)))
    assert s.n == 10
    assert s.n_missing == 0
    assert s.mean == pytest.approx(5.5)
    assert s.std == pytest.approx(3.0277, abs=1e-3)
    assert s.min == 1 and s.max == 10
    assert s.q1 == pytest.approx(3.25)
    assert s.median == pytest.approx(5.5)
    assert s.q3 == pytest.approx(7.75)
    assert s.iqr == pytest.approx(4.5)
    assert s.skewness == pytest.approx(0.0, abs=1e-9)
    assert s.spread == pytest.approx(9.0)
    assert s.cv == pytest.approx(3.0277 / 5.5, abs=1e-3)
    assert not s.is_right_skewed


def test_describe_counts_missing_without_imputing() -> None:
    s = describe(pd.Series([1.0, 2.0, 3.0, np.nan]))
    assert s.n == 3
    assert s.n_missing == 1
    assert s.mean == pytest.approx(2.0)  # dropped, not filled


def test_describe_zero_mean_has_no_cv() -> None:
    s = describe(pd.Series([-2.0, -1.0, 1.0, 2.0]))
    assert s.mean == pytest.approx(0.0)
    assert s.cv is None


def test_describe_rejects_empty_sample() -> None:
    with pytest.raises(EmptySampleError):
        describe(pd.Series([np.nan, np.nan]))
    with pytest.raises(EmptySampleError):
        describe([])


def test_clean_numeric_coerces_and_drops() -> None:
    arr = clean_numeric(pd.Series(["1", "2", None, "bad"], dtype=object))
    assert arr.tolist() == [1.0, 2.0]


def test_iqr_outlier_flags_only_extreme_value() -> None:
    """Fences for [1,2,3,4,100]: Q1=2, Q3=4, IQR=2 -> [-1, 7]."""
    mask = iqr_outlier_mask(pd.Series([1, 2, 3, 4, 100]))
    assert mask.tolist() == [False, False, False, False, True]
    assert mask.name == "is_outlier"


def test_iqr_mask_never_flags_majority() -> None:
    """By construction at least the middle 50% lies inside the fences."""
    rng = np.random.default_rng(0)
    values = pd.Series(rng.lognormal(mean=3.0, sigma=1.5, size=5_000))
    mask = iqr_outlier_mask(values)
    assert mask.sum() <= len(values) // 2
    assert mask.dtype == bool


def test_iqr_mask_ignores_missing_values() -> None:
    mask = iqr_outlier_mask(pd.Series([1.0, 2.0, np.nan]))
    assert mask.tolist() == [False, False, False]


def test_iqr_rejects_nonpositive_k() -> None:
    with pytest.raises(ValueError):
        iqr_outlier_mask(pd.Series([1, 2, 3]), k=0)


def test_modified_z_scores_flag_the_extreme() -> None:
    """median = 3, MAD = 1 -> z(100) = 0.6745 * 97 >> 3.5 (outlier cut)."""
    scores = modified_z_scores(pd.Series([1, 2, 3, 4, 100]))
    assert scores.idxmax() == 4
    assert scores.loc[4] > 3.5
    assert scores.loc[2] == pytest.approx(0.0)  # median maps to 0


def test_modified_z_scores_degenerate_sample_is_nan() -> None:
    scores = modified_z_scores(pd.Series([5.0, 5.0, 5.0]))
    assert scores.isna().all()
