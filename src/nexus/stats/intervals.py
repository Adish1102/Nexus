"""Confidence intervals: mean (Student-t), proportion (Wilson), bootstrap.

Every interval returns its method and level so downstream consumers
(API, AI analyst) can state exactly how the interval was built.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats as sps
from statsmodels.stats.proportion import proportion_confint

from nexus.stats.descriptive import ArrayLike, clean_numeric


@dataclass(frozen=True)
class ConfidenceInterval:
    low: float
    high: float
    level: float
    method: str
    n: int
    estimate: float

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def as_text(self) -> str:
        pct = f"{self.level:.0%}"
        return f"{self.estimate:.4f} ({pct} CI [{self.low:.4f}, {self.high:.4f}], {self.method})"


def _check_level(confidence: float) -> None:
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between 0 and 1")


def mean_ci(values: ArrayLike, confidence: float = 0.95) -> ConfidenceInterval:
    """Student-t confidence interval for the mean.

    Assumptions: independent observations; the sampling distribution of
    the mean is approximately normal. The latter holds for large n via
    the CLT even when the population is skewed — for small n with strong
    skew, prefer bootstrap_ci (which makes no normality assumption).
    """
    _check_level(confidence)
    a = clean_numeric(values)
    if a.size < 2:
        raise ValueError("mean_ci needs at least 2 observations")
    n = int(a.size)
    mean = float(a.mean())
    se = float(a.std(ddof=1)) / np.sqrt(n)
    t_crit = float(sps.t.ppf((1 + confidence) / 2, df=n - 1))
    margin = t_crit * se
    return ConfidenceInterval(
        low=mean - margin,
        high=mean + margin,
        level=confidence,
        method="student_t",
        n=n,
        estimate=mean,
    )


def proportion_ci(successes: int, n: int, confidence: float = 0.95) -> ConfidenceInterval:
    """Wilson score interval for a binomial proportion.

    Preferred over p_hat +/- z*SE because it keeps valid coverage when
    p_hat is near 0 or 1 and when n per group is small (e.g. late rate
    in a low-volume state) — the normal approximation can even leave
    [0, 1] there. Implemented by statsmodels (not hand-rolled).
    """
    _check_level(confidence)
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be in [0, n]")
    low, high = proportion_confint(successes, n, alpha=1 - confidence, method="wilson")
    return ConfidenceInterval(
        low=float(low),
        high=float(high),
        level=confidence,
        method="wilson_score",
        n=int(n),
        estimate=successes / n,
    )


def bootstrap_ci(
    values: ArrayLike,
    statistic: Callable[[np.ndarray], float] = np.mean,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> ConfidenceInterval:
    """Percentile bootstrap confidence interval for any statistic.

    Makes no distributional assumption — the right tool for skewed
    metrics like median delivery days (no closed-form CI exists).

    Deterministic for a given `seed` (reproducibility, Rule 8).
    Resamples are drawn in a loop instead of one (n_resamples x n)
    array to keep memory at O(n) for warehouse-sized samples (~100k
    rows would otherwise need ~768 MB at B=1000).
    """
    _check_level(confidence)
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100 for a stable interval")
    a = clean_numeric(values)
    if a.size < 2:
        raise ValueError("bootstrap_ci needs at least 2 observations")

    rng = np.random.default_rng(seed)
    n = int(a.size)
    boot = np.empty(n_resamples, dtype=float)
    for b in range(n_resamples):
        sample = a[rng.integers(0, n, size=n)]
        boot[b] = float(statistic(sample))

    alpha = (1 - confidence) / 2
    low, high = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return ConfidenceInterval(
        low=float(low),
        high=float(high),
        level=confidence,
        method="percentile_bootstrap",
        n=n,
        estimate=float(statistic(a)),
    )


def mean_difference_ci(
    a: ArrayLike,
    b: ArrayLike,
    confidence: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Percentile bootstrap CI for mean(a) - mean(b), two-sample.

    The correct companion to a two-sample test: it quantifies the
    difference directly instead of eyeballing whether two separate
    group intervals overlap (overlapping CIs are not a test).

    Each group is resampled independently, so unequal group sizes are
    fine. Deterministic for a given `seed` (Rule 8). `n` reports the
    combined sample size. As with any percentile bootstrap, the interval
    and a hypothesis test can disagree near the boundary — when they do,
    report both rather than picking the convenient one.
    """
    _check_level(confidence)
    if n_resamples < 100:
        raise ValueError("n_resamples must be >= 100 for a stable interval")
    x, y = clean_numeric(a, "group_a"), clean_numeric(b, "group_b")
    if x.size < 2 or y.size < 2:
        raise ValueError("mean_difference_ci needs >= 2 observations per group")

    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=float)
    for i in range(n_resamples):
        bx = x[rng.integers(0, x.size, size=x.size)]
        by = y[rng.integers(0, y.size, size=y.size)]
        boot[i] = float(bx.mean() - by.mean())

    alpha = (1 - confidence) / 2
    low, high = np.percentile(boot, [100 * alpha, 100 * (1 - alpha)])
    return ConfidenceInterval(
        low=float(low),
        high=float(high),
        level=confidence,
        method="percentile_bootstrap_2sample",
        n=int(x.size + y.size),
        estimate=float(x.mean() - y.mean()),
    )
