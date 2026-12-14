"""Descriptive statistics and outlier detection (Module C, Task 4.1).

Pure functions over array-likes so unit tests need no database
(ADR-012 pattern). Missing values are dropped and counted, never
imputed (ADR-011).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats as sps

ArrayLike = pd.Series | np.ndarray | list[float]


class EmptySampleError(ValueError):
    """Raised when a sample has no usable (non-missing) numeric values."""


def clean_numeric(values: ArrayLike, name: str = "values") -> np.ndarray:
    """Coerce to float64, drop missing values, raise if nothing remains.

    Shared NaN policy for the whole stats package: coerce, drop, count —
    never impute.
    """
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    arr = s.to_numpy(dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        raise EmptySampleError(f"{name}: no non-missing numeric values")
    return arr


@dataclass(frozen=True)
class DescriptiveSummary:
    """Five-number summary plus shape statistics for one numeric sample."""

    n: int
    n_missing: int
    mean: float
    std: float
    min: float
    q1: float
    median: float
    q3: float
    max: float
    iqr: float
    skewness: float
    excess_kurtosis: float
    cv: float | None  # std / mean; None when mean == 0

    @property
    def spread(self) -> float:
        """max - min."""
        return self.max - self.min

    @property
    def is_right_skewed(self) -> bool:
        """Rule-of-thumb flag: skewness > 1 is strong right skew."""
        return bool(np.isfinite(self.skewness) and self.skewness > 1)


def describe(values: ArrayLike) -> DescriptiveSummary:
    """Compute a descriptive summary of `values`.

    skewness / excess kurtosis use bias-corrected (Fisher) estimators:
    a normal sample has skewness 0 and excess kurtosis 0.
    """
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    n_missing = int(s.isna().sum())
    a = clean_numeric(s)
    n = int(a.size)

    mean = float(a.mean())
    std = float(a.std(ddof=1)) if n > 1 else float("nan")
    q1, med, q3 = (float(v) for v in np.percentile(a, [25, 50, 75]))
    skew = float(sps.skew(a, bias=False)) if n >= 3 else float("nan")
    kurt = float(sps.kurtosis(a, bias=False)) if n >= 4 else float("nan")
    cv = (std / mean) if (mean != 0 and np.isfinite(std)) else None

    return DescriptiveSummary(
        n=n,
        n_missing=n_missing,
        mean=mean,
        std=std,
        min=float(a.min()),
        q1=q1,
        median=med,
        q3=q3,
        max=float(a.max()),
        iqr=q3 - q1,
        skewness=skew,
        excess_kurtosis=kurt,
        cv=cv,
    )


def iqr_outlier_mask(values: ArrayLike, k: float = 1.5) -> pd.Series:
    """Tukey fence outlier flags: < Q1 - k*IQR or > Q3 + k*IQR.

    Missing values are NOT flagged (they are reported as n_missing by
    describe) — they are a data-quality issue, not an extreme value.
    By construction at least the middle 50% of non-missing values are
    never flagged.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    a = clean_numeric(s)
    q1, q3 = np.percentile(a, [25, 75])
    iqr = q3 - q1
    low, high = q1 - k * iqr, q3 + k * iqr
    mask = (s < low) | (s > high)
    return mask.fillna(False).rename("is_outlier")


def modified_z_scores(values: ArrayLike) -> pd.Series:
    """Robust z-scores using median and MAD (Iglewicz & Hoaglin).

    0.6745 * (x - median) / MAD — the 0.6745 constant makes MAD-based
    scores comparable to standard z-scores for normal data. Unlike
    mean/std, a single extreme value cannot inflate the scale, so this
    is the preferred robust detector for skewed business metrics.

    Returns all-NaN when MAD == 0 (degenerate sample) instead of
    dividing by zero.
    """
    s = pd.to_numeric(pd.Series(values), errors="coerce")
    a = clean_numeric(s)
    med = float(np.median(a))
    mad = float(np.median(np.abs(a - med)))
    if mad == 0:
        return pd.Series(np.nan, index=s.index, name="modified_z")
    return pd.Series(0.6745 * (s - med) / mad, index=s.index, name="modified_z")
