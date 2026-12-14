"""Unit tests for nexus.ml.clv (no database required).

Priorities:
  1. label window semantics — identical to churn.build_labels
     ((snapshot, label_end], strictly after the instant);
  2. the hurdle contract — product identity, guards, value clipping;
  3. hand-computed decile capture / calibration / combined metrics;
  4. selection rules (validation MAE, ties -> baseline declaration order).
"""

import numpy as np
import pandas as pd
import pytest

from nexus.ml.churn import ChurnConfig, build_labels
from nexus.ml.clv import (
    apply_platt_calibrator,
    assign_deciles,
    build_revenue_labels,
    decile_table,
    evaluate_combined,
    evaluate_value,
    fit_platt_calibrator,
    hurdle_scores,
    predict_value,
    select_value_model,
    value_candidates,
)

CONFIG = ChurnConfig()  # snapshot 2018-06-01, horizon 60 -> label end 2018-07-31


def _orders() -> pd.DataFrame:
    """Label-window edge cases, one customer each.

    cust_a  pre + two in-window orders        -> 50 + 30 = 80
    cust_b  pre-snapshot only                  -> 0 (no window order)
    cust_c  order AT the snapshot instant only -> 0 (window is strictly after)
    cust_d  pre + order AT the label-end MIDNIGHT instant -> 60 (instant is
            inclusive; ADR-023: every cutoff is a midnight instant)
    cust_e  first order AFTER the label end    -> not eligible at all
    cust_f  in-window order with 0 BRL         -> 0 revenue but a REORDERER
    cust_g  pre + order on the label-end DAY but after midnight -> 0
            (the 61st day is outside the 60x24h horizon)
    """
    return pd.DataFrame(
        {
            "order_id": [f"o{i}" for i in range(1, 11)],
            "customer_unique_id": [
                "cust_a", "cust_a", "cust_a",
                "cust_b",
                "cust_c",
                "cust_d", "cust_d",
                "cust_f",
                "cust_g", "cust_g",
            ],
            "order_purchase_timestamp": pd.to_datetime(
                [
                    "2018-05-01",  # a pre
                    "2018-06-10",  # a in-window
                    "2018-07-01",  # a in-window
                    "2018-04-01",  # b pre only
                    "2018-06-01 00:00:00",  # c AT snapshot -> excluded
                    "2018-03-01",  # d pre
                    "2018-07-31 00:00:00",  # d AT label_end instant -> included
                    "2018-07-05",  # f in-window, zero revenue
                    "2018-05-15",  # g pre
                    "2018-07-31 12:00:00",  # g noon on label_end DAY -> outside
                ],
                format="mixed",  # pandas 4: mixed date precisions
            ),
            "revenue": [100.0, 50.0, 30.0, 77.0, 40.0, 20.0, 60.0, 0.0, 10.0, 99.0],
        }
    )


ELIGIBLE = pd.Index(["cust_a", "cust_b", "cust_c", "cust_d", "cust_f", "cust_g"])


# ------------------------------------------------------------------ labels
def test_revenue_labels_respect_window_boundaries() -> None:
    labels = build_revenue_labels(_orders(), ELIGIBLE, CONFIG)
    assert list(labels.index) == list(ELIGIBLE)  # cust_e (new customer) absent
    assert labels["cust_a"] == pytest.approx(80.0)  # 50 + 30, pre excluded
    assert labels["cust_b"] == pytest.approx(0.0)  # no window order
    assert labels["cust_c"] == pytest.approx(0.0)  # snapshot instant excluded
    assert labels["cust_d"] == pytest.approx(60.0)  # label_end INSTANT included
    assert labels["cust_f"] == pytest.approx(0.0)  # 0-BRL order sums to 0
    # midnight contract: noon on the label_end calendar day is the 61st
    # day — outside a window that ends at 2018-07-31 00:00:00
    assert labels["cust_g"] == pytest.approx(0.0)
    assert labels.isna().sum() == 0
    assert (labels >= 0).all()


def test_revenue_labels_share_the_window_with_build_labels() -> None:
    """revenue > 0 must be a SUBSET of will_reorder — and the 0-BRL
    reorderer (the 317 vs 316 case) must appear as reorder=1, value=0."""
    orders = _orders()
    revenue = build_revenue_labels(orders, ELIGIBLE, CONFIG)
    inactive = build_labels(orders, ELIGIBLE, CONFIG)
    will_reorder = 1 - inactive

    # identical window: anyone with positive revenue reordered...
    assert set(revenue[revenue > 0].index) <= set(will_reorder[will_reorder == 1].index)
    # ...but the zero-BRL reorderer reverses nothing: cust_f reordered
    assert int(will_reorder["cust_f"]) == 1
    assert revenue["cust_f"] == 0.0
    # cust_c did NOT reorder (snapshot-instant order is outside the window)
    assert int(will_reorder["cust_c"]) == 0
    # population split: 3 reorderers (a, d, f), 2 revenue-positive
    assert int(will_reorder.sum()) == 3
    assert int((revenue > 0).sum()) == 2


# ------------------------------------------------------------ hurdle score
def test_hurdle_scores_is_the_product_identity() -> None:
    scores = hurdle_scores(np.array([0.5, 0.1]), np.array([200.0, 100.0]))
    assert list(scores) == [100.0, 10.0]  # E[revenue] = p * value


def test_hurdle_scores_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        hurdle_scores(np.array([0.5, 0.1]), np.array([100.0]))
    with pytest.raises(ValueError, match="outside"):
        hurdle_scores(np.array([1.5]), np.array([100.0]))
    with pytest.raises(ValueError, match="non-negative"):
        hurdle_scores(np.array([0.5]), np.array([-1.0]))
    with pytest.raises(ValueError, match="non-finite"):
        hurdle_scores(np.array([np.nan]), np.array([100.0]))


def test_predict_value_clips_negatives_everywhere() -> None:
    """Ridge can overshoot below 0 — revenue cannot, so clip once at
    prediction time (part-2 metrics and the score then agree)."""

    class _Stub:
        def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: ARG002
            return np.array([-5.0, 10.0])

    out = predict_value(_Stub(), pd.DataFrame({"x": [1, 2]}))
    assert list(out) == [0.0, 10.0]


def test_predict_value_rejects_nan_prediction() -> None:
    class _Stub:
        def predict(self, X: pd.DataFrame) -> np.ndarray:  # noqa: ARG002
            return np.array([np.nan])

    with pytest.raises(ValueError, match="non-finite"):
        predict_value(_Stub(), pd.DataFrame({"x": [1]}))


# ------------------------------------------------------------- part 2
def test_value_candidates_are_pre_registered_and_baseline_first() -> None:
    models = value_candidates(CONFIG)
    assert list(models) == ["mean_value", "ridge_value", "lightgbm_value"]
    assert models["mean_value"].strategy == "mean"
    assert "scale" in models["ridge_value"].named_steps  # train-fitted scaler
    assert models["lightgbm_value"].random_state == 42
    assert models["lightgbm_value"].min_child_samples == 20  # survives n=89


def test_evaluate_value_hand_computed() -> None:
    result = evaluate_value(
        np.array([100.0, 200.0]), np.array([150.0, 250.0])
    )
    assert result["n"] == 2
    assert result["mae"] == pytest.approx(50.0)  # (50 + 50) / 2
    assert result["rmse"] == pytest.approx(50.0)
    assert result["mean_error"] == pytest.approx(50.0)  # over-predicts
    assert result["mean_actual"] == pytest.approx(150.0)
    assert result["mean_predicted"] == pytest.approx(200.0)


def test_evaluate_value_rejects_shape_mismatch_and_empty() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_value(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="no observations"):
        evaluate_value(np.array([]), np.array([]))


def test_select_value_model_min_mae_and_tie_to_declaration_order() -> None:
    metrics = {
        "mean_value": {"mae": 150.0},
        "ridge_value": {"mae": 140.0},
        "lightgbm_value": {"mae": 140.0},  # tie with ridge, declared later
    }
    assert select_value_model(metrics) == "ridge_value"  # baseline-first order
    metrics["mean_value"]["mae"] = 130.0
    assert select_value_model(metrics) == "mean_value"


# ---------------------------------------------------------------- deciles
def test_assign_deciles_equal_count_and_top_is_zero() -> None:
    scores = np.arange(20, 0, -1, dtype=float)  # already descending
    dec = assign_deciles(scores)
    assert list(dec) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9]
    assert dec[0] == 0  # highest score -> top decile


def test_assign_deciles_ranks_by_score_not_position() -> None:
    scores = np.array([1.0, 3.0, 2.0])
    dec = assign_deciles(scores)
    assert dec[1] == 0  # 3.0 is the highest score -> top decile
    # for n < 10 the labels are floor(rank*10/n) — assert the ORDERING,
    # which is what capture analysis depends on
    assert dec[1] < dec[2] < dec[0]


def test_assign_deciles_ties_keep_input_order_deterministically() -> None:
    scores = np.ones(20)
    dec = assign_deciles(scores)
    # stable sort: rows keep their input order across deciles
    assert list(dec) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9]


def test_assign_deciles_rejects_bad_shapes() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        assign_deciles(np.array([]))
    with pytest.raises(ValueError, match="non-empty"):
        assign_deciles(np.ones((3, 2)))


def test_decile_table_hand_computed() -> None:
    scores = np.arange(10, 0, -1, dtype=float)  # one customer per decile
    actual = np.array([100.0, 0, 0, 0, 0, 0, 0, 0, 0, 50.0])
    rows = decile_table(scores, actual)
    assert len(rows) == 10
    assert sum(r["n"] for r in rows) == 10
    top = rows[0]
    assert top["n"] == 1
    assert top["revenue"] == pytest.approx(100.0)
    assert top["mean_actual"] == pytest.approx(100.0)
    assert top["mean_score"] == pytest.approx(10.0)
    assert top["cumulative_capture_pct"] == pytest.approx(100 / 150 * 100)
    # deciles 2..9 (0 revenue) do not move the cumulative capture
    assert rows[1]["cumulative_capture_pct"] == pytest.approx(100 / 150 * 100)
    assert rows[9]["cumulative_capture_pct"] == pytest.approx(100.0)  # all captured


def test_decile_table_rejects_zero_total_and_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        decile_table(np.array([1.0, 2.0]), np.array([1.0]))
    with pytest.raises(ValueError, match="positive"):
        decile_table(np.array([1.0, 2.0]), np.array([0.0, 0.0]))


# ------------------------------------------------------------- combined
def test_evaluate_combined_hand_computed() -> None:
    scores = np.arange(10, 0, -1, dtype=float)  # sum = 55
    actual = np.array([100.0, 0, 0, 0, 0, 0, 0, 0, 0, 50.0])  # sum = 150
    result = evaluate_combined(scores, actual)
    assert result["n"] == 10
    assert result["total_predicted_revenue"] == pytest.approx(55.0)
    assert result["total_actual_revenue"] == pytest.approx(150.0)
    assert result["calibration_ratio"] == pytest.approx(55 / 150)
    # MAE = mean(|score - actual|) = (90+9+8+7+6+5+4+3+2+49)/10
    assert result["mae"] == pytest.approx(18.3)
    assert result["top_decile_capture_pct"] == pytest.approx(100 / 150 * 100)
    assert result["top_decile_lift"] == pytest.approx((100 / 150 * 100) / 10)
    assert -1.0 <= result["spearman"] <= 1.0
    assert len(result["deciles"]) == 10
    # components are optional
    assert "propensity_component" not in result
    assert "value_component" not in result


def test_evaluate_combined_reports_component_decomposition() -> None:
    actual = np.array([100.0, 0, 0, 0, 0, 0, 0, 0, 0, 50.0])
    perfect = actual.copy()  # a component that ranks exactly right
    inverse = -actual  # ...and one that ranks exactly wrong
    result = evaluate_combined(
        np.arange(10, 0, -1, dtype=float),
        actual,
        propensity=perfect,
        value=inverse,
    )
    assert result["propensity_component"]["spearman"] == pytest.approx(1.0)
    assert result["propensity_component"]["top_decile_capture_pct"] == (
        pytest.approx(100 / 150 * 100)
    )
    assert result["value_component"]["spearman"] == pytest.approx(-1.0)
    # inverted ranks put the zero-revenue mass on top (0 > -50 > -100),
    # so the top decile of the inverted component captures NOTHING
    assert result["value_component"]["top_decile_capture_pct"] == pytest.approx(0.0)


def test_evaluate_combined_rejects_constant_component() -> None:
    with pytest.raises(ValueError, match="constant component"):
        evaluate_combined(
            np.array([1.0, 2.0, 3.0]),
            np.array([10.0, 0.0, 5.0]),
            propensity=np.ones(3),
        )


# ---------------------------------------------------------- calibration
def test_platt_calibrator_is_monotone_and_preserves_ranks() -> None:
    """The whole point: calibration may move the LEVEL, never the ORDER."""
    rng = np.random.default_rng(0)
    p_raw = np.clip(rng.uniform(0.01, 0.99, size=500), 0, 1)
    y = (rng.uniform(size=500) < p_raw * 0.3).astype(int)  # rare event
    y[0], y[1] = 0, 1  # guarantee both classes
    cal = fit_platt_calibrator(p_raw, y)
    p_cal = apply_platt_calibrator(cal, p_raw)

    assert np.all((p_cal >= 0) & (p_cal <= 1))
    # ranks identical => every ranking metric invariant
    assert pd.Series(p_cal).rank().equals(pd.Series(p_raw).rank())
    # level moves toward the (low) event rate
    assert p_cal.mean() < p_raw.mean()


def test_platt_calibrator_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    p_raw = rng.uniform(0.01, 0.99, size=200)
    # labels must be CORRELATED with p_raw: an independent draw can fit a
    # (correctly) rank-inverting weight, which apply then refuses to use
    y = (rng.uniform(size=200) < p_raw * 0.5).astype(int)
    y[0], y[1] = 0, 1
    a = apply_platt_calibrator(fit_platt_calibrator(p_raw, y), p_raw)
    b = apply_platt_calibrator(fit_platt_calibrator(p_raw, y), p_raw)
    assert np.array_equal(a, b)


def test_platt_calibrator_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        fit_platt_calibrator(np.array([0.1, 0.2]), np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="empty"):
        fit_platt_calibrator(np.array([]), np.array([]))
    with pytest.raises(ValueError, match="finite"):
        fit_platt_calibrator(np.array([0.5, np.nan]), np.array([0, 1]))
    with pytest.raises(ValueError, match="outside|finite"):
        fit_platt_calibrator(np.array([0.5, 1.7]), np.array([0, 1]))
    with pytest.raises(ValueError, match="both classes"):
        fit_platt_calibrator(np.array([0.1, 0.2, 0.3]), np.array([1, 1, 1]))


def test_apply_platt_calibrator_refuses_a_rank_inverting_calibrator() -> None:
    """A decreasing logistic weight would flip every rank — must fail,
    not silently corrupt the decile table."""

    class _Inverted:
        def predict_proba(self, X: np.ndarray) -> np.ndarray:  # noqa: ARG002
            # probability DECREASING in the logit input
            z = X[:, 0]
            p = 1.0 / (1.0 + np.exp(z))  # sigma(-z)
            return np.column_stack([1 - p, p])

    with pytest.raises(ValueError, match="not monotone"):
        apply_platt_calibrator(_Inverted(), np.array([0.1, 0.5, 0.9]))
    with pytest.raises(ValueError, match="finite"):
        apply_platt_calibrator(_Inverted(), np.array([np.nan]))


def test_evaluate_combined_rejects_constant_actual_and_zero_total() -> None:
    with pytest.raises(ValueError, match="positive"):
        evaluate_combined(np.array([1.0, 2.0]), np.array([0.0, 0.0]))
    # constant actual -> Spearman undefined (would serialise as NaN)
    with pytest.raises(ValueError, match="Spearman undefined"):
        evaluate_combined(np.array([1.0, 2.0, 3.0]), np.array([5.0, 5.0, 5.0]))
