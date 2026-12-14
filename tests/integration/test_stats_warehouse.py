"""Integration tests: Module C statistics against the live warehouse.

Only OBSERVED facts from Phase 1-3 are asserted (96,476 delivered orders,
7,827 late, median 10.22 days, 27 states) plus mathematical invariants
that hold by construction. Skips when PostgreSQL is unreachable; loads
data only if the warehouse is empty (same convention as
test_sql_analytics).
"""

import numpy as np
import pandas as pd
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ingestion.etl import run_pipeline
from nexus.stats import (
    bootstrap_ci,
    chi_square_independence,
    describe,
    iqr_outlier_mask,
    proportion_ci,
    welch_ttest,
)
from nexus.stats.hypothesis import benjamini_hochberg

DELIVERED_N = 96_476
LATE_N = 7_827
MEDIAN_DAYS = 10.22
N_STATES = 27


def _reachable(engine: Engine) -> bool:
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception:  # noqa: BLE001 - skip on any connection failure
        return False


@pytest.fixture(scope="module")
def engine() -> Engine:
    eng = get_engine()
    if not _reachable(eng):
        pytest.skip("PostgreSQL not reachable")
    return eng


@pytest.fixture(scope="module")
def delivered(engine: Engine) -> pd.DataFrame:
    """Delivered orders with lateness flag (one row per order)."""
    with engine.connect() as conn:
        n_orders = conn.execute(text("SELECT count(*) FROM analytics.fact_orders")).scalar()
    if not n_orders:
        run_pipeline(engine)
    query = text(
        """
        SELECT fo.delivery_days, fo.late_flag, dc.customer_state
        FROM analytics.fact_orders fo
        JOIN analytics.dim_customer dc ON dc.customer_key = fo.customer_key
        WHERE fo.delivery_days IS NOT NULL
        """
    )
    with engine.connect() as conn:
        return pd.read_sql(query, conn)


def test_describe_matches_observed_delivery_fact(delivered: pd.DataFrame) -> None:
    s = describe(delivered["delivery_days"])
    assert s.n == DELIVERED_N
    assert s.n_missing == 0
    assert s.median == pytest.approx(MEDIAN_DAYS, abs=0.01)
    assert np.isfinite(s.skewness)
    assert np.isfinite(s.excess_kurtosis)


def test_iqr_mask_never_flags_majority_of_real_data(delivered: pd.DataFrame) -> None:
    mask = iqr_outlier_mask(delivered["delivery_days"])
    assert len(mask) == DELIVERED_N
    assert mask.sum() <= DELIVERED_N // 2  # middle 50% is inside fences by construction


def test_welch_late_vs_ontime_is_self_consistent(delivered: pd.DataFrame) -> None:
    late = delivered.loc[delivered["late_flag"], "delivery_days"]
    on_time = delivered.loc[~delivered["late_flag"], "delivery_days"]
    res = welch_ttest(late, on_time)
    assert res.sample_sizes == (LATE_N, DELIVERED_N - LATE_N)
    assert 0.0 <= res.pvalue <= 1.0
    assert np.isfinite(res.effect_size)
    # internal consistency: Cohen's d sign must match the mean difference
    sign = np.sign(late.mean() - on_time.mean())
    assert np.sign(res.effect_size) == sign
    assert "Welch" in res.summary()


def test_late_rate_wilson_interval_contains_point_estimate() -> None:
    ci = proportion_ci(LATE_N, DELIVERED_N, confidence=0.95)
    assert ci.contains(LATE_N / DELIVERED_N)
    assert ci.width < 0.005
    assert ci.low > 0 and ci.high < 1


def test_state_late_rate_association_with_bh_correction(
    delivered: pd.DataFrame,
) -> None:
    """Late rate differs across the 27 states (AL observed at 23.93%).

    Overall chi-square + per-state 2x2 tests with FDR correction.
    """
    table = pd.crosstab(delivered["customer_state"], delivered["late_flag"])
    assert table.shape == (N_STATES, 2)

    overall = chi_square_independence(table.to_numpy())
    assert overall.sample_sizes == (DELIVERED_N,)
    assert overall.pvalue < 0.001  # heterogeneity across states
    assert overall.effect_size > 0.05  # some association, however small

    # per-state vs rest, then FDR correction across the 27 tests
    pvalues = []
    for state in table.index:
        rest = table.drop(index=state)
        state_row = table.loc[[state]]
        table_2x2 = pd.concat([state_row, rest.sum().to_frame().T])
        pvalues.append(chi_square_independence(table_2x2.to_numpy()).pvalue)
    adjusted = benjamini_hochberg(pvalues)
    assert adjusted.shape == (N_STATES,)
    assert np.all((adjusted >= 0) & (adjusted <= 1))
    assert (adjusted < 0.05).sum() >= 1  # at least one state stands out


def test_bootstrap_median_ci_brackets_observed_median(
    delivered: pd.DataFrame,
) -> None:
    ci = bootstrap_ci(delivered["delivery_days"], statistic=np.median, seed=42)
    assert ci.contains(MEDIAN_DAYS)
    assert ci.low < ci.high
