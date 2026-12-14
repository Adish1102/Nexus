"""Unit tests for nexus.ml.rfm (no database required).

Synthetic frames with hand-computed expectations. Priorities:
  1. leakage — orders after the snapshot never reach RFM;
  2. tie-safe scoring — fixed percentile bins, degenerate dimensions;
  3. deterministic naming and K selection.
"""

import numpy as np
import pandas as pd
import pytest

from nexus.ml.churn import ChurnConfig
from nexus.ml.rfm import (
    RFMConfig,
    best_k,
    build_rfm,
    fit_segments,
    profile_segments,
    quintile_scores,
    rfm_matrix,
    rfm_scores,
    select_k,
    validate_against_churn,
)

CONFIG = ChurnConfig()  # snapshot 2018-06-01, horizon 60 -> label end 2018-07-31


def _orders() -> pd.DataFrame:
    """Three customers with a post-snapshot order each must not leak.

    cust_x  two pre-snapshot orders (2017-06-01, 2018-05-15) -> F=2, M=300,
            R = 17 days.
    cust_z  one pre-snapshot order (2018-01-01, 50 BRL) + one AFTER the
            snapshot (2018-07-01, 999 BRL) -> F=1, M=50, R = 151 days.
    cust_y  only a post-snapshot order (2018-09-01) -> absent entirely.
    """
    return pd.DataFrame(
        {
            "order_id": ["o1", "o2", "o3", "o4", "o5"],
            "customer_unique_id": ["cust_x", "cust_x", "cust_z", "cust_z", "cust_y"],
            "order_purchase_timestamp": pd.to_datetime(
                ["2017-06-01", "2018-05-15", "2018-01-01", "2018-07-01", "2018-09-01"]
            ),
            "revenue": [100.0, 200.0, 50.0, 999.0, 77.0],
            "n_items": [1, 1, 1, 1, 1],
        }
    )


# ---------------------------------------------------------------- features

def test_build_rfm_excludes_orders_after_snapshot() -> None:
    rfm = build_rfm(_orders(), CONFIG)
    assert list(rfm.index) == ["cust_x", "cust_z"]  # cust_y absent
    x = rfm.loc["cust_x"]
    assert x["frequency_orders"] == 2
    assert x["monetary_total"] == 300.0  # NOT 300 + anything post
    assert x["recency_days"] == 17  # 2018-05-15 -> 2018-06-01
    z = rfm.loc["cust_z"]
    assert z["frequency_orders"] == 1  # the 2018-07-01 order must not count
    assert z["monetary_total"] == 50.0  # NOT 1049.0
    assert z["recency_days"] == 151  # 2018-01-01 -> 2018-06-01
    assert (rfm["recency_days"] >= 0).all()


def test_build_rfm_rejects_empty_population() -> None:
    future = _orders()
    future["order_purchase_timestamp"] = pd.Timestamp("2019-01-01")
    with pytest.raises(ValueError, match="no orders"):
        build_rfm(future, CONFIG)


# ----------------------------------------------------------------- scores

def test_quintile_scores_direction_and_range() -> None:
    values = pd.Series([10, 20, 30, 40, 50])
    # higher_is_better: ascending values -> ascending scores
    assert list(quintile_scores(values)) == [1, 2, 3, 4, 5]
    # recency: lower is better -> inverted
    assert list(quintile_scores(values, higher_is_better=False)) == [5, 4, 3, 2, 1]


def test_quintile_scores_ties_get_identical_scores() -> None:
    """The degenerate F dimension: 8 one-timers, 2 two-timers.

    Hand-computed: ones occupy ranks 1-8 (avg pct 0.45 -> bin 3),
    twos occupy ranks 9-10 (avg pct 0.95 -> bin 5). Each tie block
    gets ONE score; the blocks differ because their values differ.
    """
    values = pd.Series([1] * 8 + [2] * 2)
    scores = quintile_scores(values)
    assert list(scores) == [3] * 8 + [5] * 2


def test_quintile_scores_constant_input_neutral_and_no_crash() -> None:
    """qcut would raise 'Bin edges must be unique' here; fixed bins do not."""
    values = pd.Series([7.0] * 10)
    scores = quintile_scores(values)
    assert scores.nunique() == 1
    assert scores.iloc[0] == 3  # average rank percentile ~0.55 -> middle bin


def test_rfm_scores_align_and_stay_in_range() -> None:
    rfm = build_rfm(_orders(), CONFIG)
    scores = rfm_scores(rfm)
    assert list(scores.columns) == ["r_score", "f_score", "m_score"]
    assert scores.index.equals(rfm.index)
    assert scores.to_numpy().min() >= 1
    assert scores.to_numpy().max() <= 5


# ------------------------------------------------------------------ matrix

def test_rfm_matrix_columns_scaled_and_deterministic() -> None:
    rfm = build_rfm(_orders(), CONFIG)
    X1, scaler1 = rfm_matrix(rfm)
    X2, _ = rfm_matrix(rfm)
    assert list(X1.columns) == ["recency_days", "log1p_frequency", "log1p_monetary"]
    assert "customer_unique_id" not in X1.columns
    pd.testing.assert_frame_equal(X1, X2)
    # standardised: mean 0, std 1 (population std, ddof=0)
    assert np.allclose(X1.mean(), 0.0, atol=1e-9)
    assert np.allclose(X1.std(ddof=0), 1.0, atol=1e-9)
    assert scaler1.mean_.shape == (3,)
    assert scaler1.scale_.shape == (3,)


def test_log1p_compresses_monetary_tail() -> None:
    """Without log1p, one whale dominates Euclidean distance.

    Raw: the whale is 1000x the small customer. log1p: ~2.7x — the
    relative gap shrinks before standardisation ever runs.
    """
    rfm = pd.DataFrame(
        {
            "recency_days": [10, 20, 30],
            "frequency_orders": [1, 1, 4],
            "monetary_total": [50.0, 80.0, 50_000.0],
        },
        index=["a", "b", "c"],
    )
    X, _ = rfm_matrix(rfm)
    assert np.isfinite(X.to_numpy()).all()
    raw_ratio = 50_000.0 / 50.0
    log_ratio = np.log1p(50_000.0) / np.log1p(50.0)
    assert raw_ratio == 1000.0
    assert log_ratio < 3.0


# -------------------------------------------------------------- clustering

def _blobs(n_per: int = 100, seed: int = 0) -> pd.DataFrame:
    """Three WELL-separated 2-D blobs -> true k = 3."""
    rng = np.random.default_rng(seed)
    centers = np.array([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]])
    points = np.vstack(
        [center + rng.normal(0, 0.5, size=(n_per, 2)) for center in centers]
    )
    return pd.DataFrame(points, columns=["x", "y"])


def test_select_k_is_deterministic_and_in_range() -> None:
    X = _blobs()
    config = RFMConfig(k_min=2, k_max=6, silhouette_sample=300)
    first = select_k(X, config)
    second = select_k(X, config)
    pd.testing.assert_frame_equal(first, second)  # seeded, reproducible
    assert list(first["k"]) == [2, 3, 4, 5, 6]
    assert first["silhouette"].between(-1.0, 1.0).all()
    assert (first["calinski_harabasz"] > 0).all()
    assert (first["davies_bouldin"] > 0).all()
    assert (first["inertia"] > 0).all()
    # inertia must decrease monotonically as k grows (property of k-means)
    assert first["inertia"].is_monotonic_decreasing


def test_best_k_picks_well_separated_blobs() -> None:
    X = _blobs()
    selection = select_k(X, RFMConfig(k_min=2, k_max=6, silhouette_sample=300))
    assert best_k(selection) == 3


def test_best_k_prefers_smaller_k_on_tie() -> None:
    selection = pd.DataFrame({"k": [2, 3, 4], "silhouette": [0.5, 0.5, 0.4]})
    assert best_k(selection) == 2


def test_fit_segments_is_seeded_and_labelled_zero_based() -> None:
    X = _blobs()
    config = RFMConfig()
    _, labels1 = fit_segments(X, 3, config)
    _, labels2 = fit_segments(X, 3, config)
    assert np.array_equal(labels1, labels2)
    assert set(np.unique(labels1)) == {0, 1, 2}


# ----------------------------------------------------------------- naming

def test_profile_segments_names_follow_population_medians() -> None:
    """Hand-computed: pop median R = 160, pop median M = 60, repeat = 25%."""
    rfm = pd.DataFrame(
        {
            "recency_days": [10, 20, 300, 400],
            "frequency_orders": [1, 1, 1, 2],
            "monetary_total": [100.0, 200.0, 10.0, 20.0],
        },
        index=["a", "b", "c", "d"],
    )
    labels = np.array([0, 0, 1, 1])
    profile = profile_segments(rfm, labels)

    seg0 = profile.loc[profile["segment"] == 0].iloc[0]
    assert seg0["name"] == "Recent · High-value"  # med R 15 <= 160, med M 150 >= 60
    assert seg0["n"] == 2
    assert seg0["share"] == pytest.approx(0.5)
    assert seg0["repeat_share"] == 0.0  # not above pop 0.25 -> no suffix

    seg1 = profile.loc[profile["segment"] == 1].iloc[0]
    # med R 350 > 160 -> Lapsed; med M 15 < 60 -> Low-value;
    # repeat share 0.5 > pop 0.25 -> Repeat-heavy suffix
    assert seg1["name"] == "Lapsed · Low-value · Repeat-heavy"
    assert seg1["repeat_share"] == pytest.approx(0.5)

    # structural invariants
    assert profile["n"].sum() == len(rfm)
    assert profile["share"].sum() == pytest.approx(1.0)
    assert profile["revenue_share"].sum() == pytest.approx(1.0)


# ------------------------------------------------------------- validation

def test_validate_against_churn_aligns_segments_and_outcome() -> None:
    """Two customers reorder in the window, two do not -> rate 0.5."""
    orders = pd.DataFrame(
        {
            "order_id": ["a1", "a2", "b1", "c1", "c2", "d1"],
            "customer_unique_id": ["a", "a", "b", "c", "c", "d"],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-01-01",  # a pre
                    "2018-06-10",  # a in window -> reorder
                    "2018-02-01",  # b pre only -> inactive
                    "2018-03-01",  # c pre
                    "2018-07-15",  # c in window -> reorder
                    "2018-04-01",  # d pre only -> inactive
                ]
            ),
            "revenue": [10.0, 10.0, 10.0, 10.0, 10.0, 10.0],
            "n_items": [1] * 6,
        }
    )
    rfm = build_rfm(orders, CONFIG)
    assert len(rfm) == 4  # the in-window orders are excluded from features
    labels = np.array([0, 0, 1, 1])  # a,b in segment 0; c,d in segment 1

    result = validate_against_churn(rfm, labels, orders, CONFIG)

    assert result["overall_n"] == 4
    assert result["overall_reorder_n"] == 2
    assert result["overall_rate"] == pytest.approx(0.5)
    per_segment = {row["segment"]: row for row in result["per_segment"]}
    assert per_segment[0]["reorder_rate"] == pytest.approx(0.5)
    assert per_segment[1]["reorder_rate"] == pytest.approx(0.5)
    for row in result["per_segment"]:
        assert row["n"] == 2
        assert 0.0 <= row["ci_low"] <= row["reorder_rate"] <= row["ci_high"] <= 1.0
    # balanced 2x2 table -> chi-square statistic 0, no effect
    test = result["test"]
    assert test["statistic"] == pytest.approx(0.0)
    assert test["pvalue"] == pytest.approx(1.0)
    assert test["effect_size"] == pytest.approx(0.0)
    assert test["effect_size_name"] == "cramers_v"
    assert test["assumptions"]  # assumptions always travel with the result
    # verdict/significant are properties added manually after asdict —
    # regression guard for the KeyError that crashed the first CLI run
    assert test["verdict"] == "fail to reject H0"
    assert test["significant"] is False
