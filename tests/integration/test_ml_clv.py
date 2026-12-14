"""Integration tests for nexus.ml.clv against the live warehouse.

Anchors are OBSERVED values from real runs of
`uv run python -m nexus.ml.clv` (2026-12-14), reproduced twice with
identical metrics before being encoded here.

Headline observations:
  * population 77,808 eligible customers, 317 reorderers (0.41%) —
    the EXACT same 89+57+171 as Task 4.3 (cross-task anchor asserted
    against models/churn_metrics.json, bit-for-bit);
  * 316 reorderers generate revenue, ONE generates exactly 0 BRL;
    window revenue 52,079.18 BRL over 325 orders;
  * part 1 reproduces Task 4.3 exactly (logistic_regression chosen,
    val AP 0.0156, test AP 0.0086 vs base 0.0033/0.0051);
  * part 2: lightgbm_value chosen by validation MAE (105.68 vs the
    mean baseline's 111.35), test 104.15 vs 107.40 — but the PAIRED
    improvement CI [-3.50, +10.37] spans 0, so on the test split the
    chosen value model is NOT distinguishable from predicting the
    train mean (reported, not hidden);
  * combined score: Spearman -0.0063 (does NOT rank test revenue
    above chance), top decile captures 10.6% (1.06x the 10% anchor);
    decomposition: propensity alone +0.0096, value alone -0.0131;
  * calibration: class-weighted raw p averages 0.5436 vs base rate
    0.0051 (~107x level error) — Platt on validation fixes the level
    (score ratio 85.15 -> 0.574) with ranks provably invariant.
"""

import json
from pathlib import Path

import joblib
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ml.clv import render_markdown, run_clv_task

SNAPSHOT = "2018-06-01"
LABEL_END = "2018-07-31"

CUSTOMERS = 77_808
REORDERERS = 317
REORDER_RATE = 0.00407413119473576
REVENUE_POSITIVE = 316
ZERO_REVENUE_REORDERERS = 1
WINDOW_REVENUE_TOTAL = 52_079.18

COHORTS = {
    "train": {"n": 26_666, "reorderers": 89, "revenue_total": 12_924.96},
    "val": {"n": 17_295, "reorderers": 57, "revenue_total": 9_523.96},
    "test": {"n": 33_847, "reorderers": 171, "revenue_total": 29_630.26},
}

BEST_PROPENSITY = "logistic_regression"
# validation AP (selection) and test AP for every part-1 candidate
PROPENSITY_VAL_AP = {
    "majority_baseline": 0.003295750216825672,
    "logistic_regression": 0.015610829623097483,
    "random_forest": 0.008704391482392063,
    "lightgbm": 0.003928101325462439,
}
PROPENSITY_TEST_AP = {
    "majority_baseline": 0.005052146423612137,
    "logistic_regression": 0.008610484038091764,
    "random_forest": 0.006744808008018819,
    "lightgbm": 0.006495145527165576,
}
LIFT_AT_K_LOGISTIC = 1.520782353835732

BEST_VALUE = "lightgbm_value"
VALUE_VAL_MAE = {
    "mean_value": 111.35395623891189,
    "ridge_value": 118.81397924116752,
    "lightgbm_value": 105.68110686781729,
}
VALUE_TEST_MAE = {
    "mean_value": 107.40127472238649,
    "ridge_value": 124.59238525178829,
    "lightgbm_value": 104.15475542947873,
}
# paired improvement (baseline MAE - chosen MAE) over the same 171
# test reorderers: CI SPANS 0 -> not distinguishable from baseline
IMPROVEMENT = {"estimate": 3.2465192929077644, "low": -3.50403002442933,
               "high": 10.366740917223227}
TEST_MAE_CI = {"estimate": 104.15475542947873, "low": 80.91317447739868,
               "high": 133.47484697923323}

MEAN_P_RAW = 0.5436279063234829
MEAN_P_CAL = 0.003674366067264133
SCORE_RATIO_RAW = 85.15466108364406
SCORE_RATIO_CAL = 0.5735222121302168

SPEARMAN = -0.0062603411868040375
TOP_DECILE_CAPTURE = 10.601391955386148
TOP_DECILE_LIFT = 1.0601391955386148
SPEARMAN_PROPENSITY = 0.009624583683889795
SPEARMAN_VALUE = -0.01310303295196004
CAPTURE_VALUE_COMPONENT = 5.066172217186079

N_FEATURES = 21
FEATURE_NAMES = [
    "recency_days", "tenure_days", "frequency_orders", "monetary_total",
    "monetary_mean", "monetary_max", "n_items_total", "share_orders_weekend",
    "share_orders_late", "avg_delivery_days", "has_delivered_order",
    "n_distinct_categories", "n_distinct_sellers",
    "avg_payment_installments", "state_SP", "state_RJ", "state_MG",
    "state_RS", "state_PR", "state_SC", "state_other",
]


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
def payload(engine: Engine) -> dict:
    """Full pipeline once (four propensity models + LightGBM value)."""
    return run_clv_task(engine)


@pytest.fixture(scope="module")
def second_run(engine: Engine) -> dict:
    """Independent second execution — determinism evidence."""
    return run_clv_task(engine)


# ------------------------------------------------------- population anchors


def test_population_and_cohort_anchors(payload: dict) -> None:
    pop = payload["population"]
    assert pop["customers"] == CUSTOMERS
    assert pop["reorderers"] == REORDERERS
    assert pop["reorder_rate"] == pytest.approx(REORDER_RATE)
    assert pop["revenue_positive"] == REVENUE_POSITIVE
    assert pop["zero_revenue_reorderers"] == ZERO_REVENUE_REORDERERS
    assert pop["window_revenue_total"] == pytest.approx(
        WINDOW_REVENUE_TOTAL, abs=0.01
    )
    # the mass at zero is the whole reason for the hurdle design
    assert pop["customers"] - pop["reorderers"] == 77_491
    assert pop["revenue_positive"] < pop["reorderers"]  # 316 < 317

    for name, expected in COHORTS.items():
        cohort = payload["cohorts"][name]
        assert cohort["n"] == expected["n"], name
        assert cohort["reorderers"] == expected["reorderers"], name
        assert cohort["revenue_total"] == pytest.approx(
            expected["revenue_total"], abs=0.01
        ), name
    # cohorts are entity-disjoint and partition the population
    assert sum(c["n"] for c in payload["cohorts"].values()) == CUSTOMERS
    assert sum(c["reorderers"] for c in payload["cohorts"].values()) == REORDERERS

    window = payload["label_window"]
    assert window["start_exclusive"] == SNAPSHOT
    assert window["end_inclusive"] == LABEL_END
    assert window["horizon_days"] == 60


def test_window_anchors_reproduced_by_independent_sql(
    payload: dict, engine: Engine
) -> None:
    """Recompute eligibility, positives and window revenue WITHOUT the
    task's own loader — an independent check that label windows agree."""
    with engine.connect() as conn:
        row = conn.execute(
            text(
                """
                WITH eligible AS (
                  SELECT dc.customer_unique_id
                  FROM analytics.fact_orders fo
                  JOIN analytics.dim_customer dc
                    ON dc.customer_key = fo.customer_key
                  WHERE fo.order_purchase_timestamp <= :snap
                  GROUP BY 1
                ), per_cust AS (
                  SELECT dc.customer_unique_id, sum(fo.revenue) AS fut_rev
                  FROM analytics.fact_orders fo
                  JOIN analytics.dim_customer dc
                    ON dc.customer_key = fo.customer_key
                  JOIN eligible e
                    ON e.customer_unique_id = dc.customer_unique_id
                  WHERE fo.order_purchase_timestamp > :snap
                    AND fo.order_purchase_timestamp <= :end
                  GROUP BY 1
                )
                SELECT (SELECT count(*) FROM eligible),
                       (SELECT count(*) FROM per_cust),
                       coalesce((SELECT sum(fut_rev) FROM per_cust), 0),
                       (SELECT count(*) FROM per_cust WHERE fut_rev = 0)
                """
            ),
            {"snap": SNAPSHOT, "end": LABEL_END},
        ).fetchone()
    assert row[0] == CUSTOMERS
    assert row[1] == REORDERERS
    assert float(row[2]) == pytest.approx(WINDOW_REVENUE_TOTAL, abs=0.01)
    assert row[3] == ZERO_REVENUE_REORDERERS


# --------------------------------------------------------------- part 1


def test_part1_selection_and_metric_anchors(payload: dict) -> None:
    prop = payload["propensity"]
    assert prop["best"] == BEST_PROPENSITY
    assert "validation average precision" in prop["selection"]
    assert "test never selects" in prop["selection"]
    # selection contract: argmax of validation AP, recomputed independently
    recomputed = max(
        prop["candidates"],
        key=lambda name: prop["candidates"][name]["validation"]["avg_precision"],
    )
    assert recomputed == BEST_PROPENSITY
    for name in PROPENSITY_VAL_AP:
        assert prop["candidates"][name]["validation"]["avg_precision"] == (
            pytest.approx(PROPENSITY_VAL_AP[name], rel=1e-12)
        ), name
        assert prop["candidates"][name]["test"]["avg_precision"] == (
            pytest.approx(PROPENSITY_TEST_AP[name], rel=1e-12)
        ), name
    assert (
        prop["candidates"][BEST_PROPENSITY]["test"]["lift_at_k_reorder"]
        == pytest.approx(LIFT_AT_K_LOGISTIC, rel=1e-12)
    )
    # lift above the 1.0 random anchor — weak but real
    assert LIFT_AT_K_LOGISTIC > 1.0


def test_part1_reproduces_task_4_3_bit_for_bit(payload: dict) -> None:
    """Provenance: CLV's part 1 IS Task 4.3's model — the recorded
    evidence files must agree exactly, not approximately."""
    churn = json.loads(
        Path("models/churn_metrics.json").read_text(encoding="utf-8")
    )
    assert payload["propensity"]["best"] == churn["best_model"]
    for split in ("validation", "test"):
        for metric in ("avg_precision", "base_rate_reorder", "recall",
                       "precision", "lift_at_k_reorder", "threshold"):
            a = payload["propensity"]["candidates"]["logistic_regression"][split]
            b = churn["candidates"]["logistic_regression"][split]
            assert a[metric] == b[metric], (split, metric)


# --------------------------------------------------------------- part 2


def test_part2_selection_and_metric_anchors(payload: dict) -> None:
    value = payload["value"]
    assert value["best"] == BEST_VALUE
    assert "validation MAE" in value["selection"]
    assert value["train_positives"] == 89
    assert value["val_positives"] == 57
    assert value["test_positives"] == 171
    # selection contract: argmax -> min validation MAE, recomputed
    recomputed = min(
        value["validation"], key=lambda name: value["validation"][name]["mae"]
    )
    assert recomputed == BEST_VALUE
    for name in VALUE_VAL_MAE:
        assert value["validation"][name]["mae"] == pytest.approx(
            VALUE_VAL_MAE[name], rel=1e-12
        ), name
        assert value["test"][name]["mae"] == pytest.approx(
            VALUE_TEST_MAE[name], rel=1e-12
        ), name
    ci = value["test_mae_ci"]
    assert ci["estimate"] == pytest.approx(TEST_MAE_CI["estimate"], rel=1e-9)
    assert ci["low"] == pytest.approx(TEST_MAE_CI["low"], rel=1e-9)
    assert ci["high"] == pytest.approx(TEST_MAE_CI["high"], rel=1e-9)
    assert ci["level"] == 0.95 and ci["n"] == 171


def test_part2_beats_baseline_on_both_splits_but_not_significantly(
    payload: dict,
) -> None:
    """The honest effect size: point estimates favour the chosen model
    on validation AND test, but the paired CI spans zero."""
    value = payload["value"]
    assert VALUE_VAL_MAE[BEST_VALUE] < VALUE_VAL_MAE["mean_value"]
    assert VALUE_TEST_MAE[BEST_VALUE] < VALUE_TEST_MAE["mean_value"]
    imp = value["test_mae_improvement_vs_mean_value"]
    assert imp["estimate"] == pytest.approx(IMPROVEMENT["estimate"], rel=1e-9)
    assert imp["low"] == pytest.approx(IMPROVEMENT["low"], rel=1e-9)
    assert imp["high"] == pytest.approx(IMPROVEMENT["high"], rel=1e-9)
    # THE finding: the interval includes 0 -> not distinguishable
    assert imp["low"] <= 0 <= imp["high"]
    assert "positive = chosen better" in imp["definition"]


# ----------------------------------------------------------- calibration


def test_calibration_fixes_the_level_and_is_documented(payload: dict) -> None:
    cal = payload["calibration"]
    assert "Platt scaling on validation" in cal["method"]
    assert "monotone" in cal["method"]
    assert cal["fit_cohort"] == "validation"
    assert cal["mean_p_raw_test"] == pytest.approx(MEAN_P_RAW, rel=1e-12)
    assert cal["mean_p_calibrated_test"] == pytest.approx(MEAN_P_CAL, rel=1e-12)
    assert cal["test_base_rate"] == pytest.approx(0.005052146423612137, rel=1e-12)
    # the level error is ~107x before calibration...
    assert cal["mean_p_raw_test"] / cal["test_base_rate"] == pytest.approx(
        107.6, abs=0.5
    )
    # ...and within 2x of the truth after it
    assert 0.5 < cal["mean_p_calibrated_test"] / cal["test_base_rate"] < 2.0
    assert cal["score_ratio_raw"] == pytest.approx(SCORE_RATIO_RAW, rel=1e-12)
    assert cal["score_ratio_calibrated"] == pytest.approx(
        SCORE_RATIO_CAL, rel=1e-12
    )
    assert cal["score_ratio_raw"] > 80  # uncalibrated score is absurd
    assert cal["score_ratio_calibrated"] == pytest.approx(
        payload["combined"]["calibration_ratio"], rel=1e-12
    )


# ------------------------------------------------------------- combined


def test_combined_score_anchors(payload: dict) -> None:
    comb = payload["combined"]
    assert comb["split"] == "test"
    assert comb["n"] == COHORTS["test"]["n"]
    assert comb["spearman"] == pytest.approx(SPEARMAN, rel=1e-9)
    assert comb["top_decile_capture_pct"] == pytest.approx(
        TOP_DECILE_CAPTURE, rel=1e-9
    )
    assert comb["top_decile_lift"] == pytest.approx(TOP_DECILE_LIFT, rel=1e-9)
    assert comb["total_actual_revenue"] == pytest.approx(
        COHORTS["test"]["revenue_total"], abs=0.01
    )
    assert comb["calibration_ratio"] == pytest.approx(SCORE_RATIO_CAL, rel=1e-9)
    # THE finding: the score does not rank test revenue above chance
    assert abs(comb["spearman"]) < 0.05
    assert comb["top_decile_lift"] < 1.10  # ~the 10% random anchor


def test_component_decomposition_explains_the_headline(payload: dict) -> None:
    comb = payload["combined"]
    prop_c = comb["propensity_component"]
    val_c = comb["value_component"]
    assert prop_c["spearman"] == pytest.approx(SPEARMAN_PROPENSITY, rel=1e-9)
    assert val_c["spearman"] == pytest.approx(SPEARMAN_VALUE, rel=1e-9)
    assert val_c["top_decile_capture_pct"] == pytest.approx(
        CAPTURE_VALUE_COMPONENT, rel=1e-9
    )
    # part 1 is weakly positive; part 2's ranking is worse than random
    assert prop_c["spearman"] > 0
    assert val_c["spearman"] < 0
    assert val_c["top_decile_capture_pct"] < 10.0  # below the 10% anchor


def test_decile_table_is_sound(payload: dict) -> None:
    rows = payload["combined"]["deciles"]
    assert len(rows) == 10
    assert sum(r["n"] for r in rows) == COHORTS["test"]["n"]
    # cumulative capture is non-decreasing and ends at 100%
    capture = [r["cumulative_capture_pct"] for r in rows]
    assert all(b >= a for a, b in zip(capture, capture[1:], strict=False))
    assert capture[-1] == pytest.approx(100.0)
    assert capture[0] == pytest.approx(TOP_DECILE_CAPTURE, rel=1e-9)
    # revenue column sums to the cohort total
    assert sum(r["revenue"] for r in rows) == pytest.approx(
        COHORTS["test"]["revenue_total"], abs=0.01
    )


# --------------------------------------------------------------- artefacts


def test_artifacts_round_trip_and_report_purity(payload: dict) -> None:
    model_path = Path(payload["artifacts"]["model_path"])
    metrics_path = Path(payload["artifacts"]["metrics_path"])
    report_path = Path(payload["artifacts"]["report_path"])
    assert model_path.exists() and metrics_path.exists() and report_path.exists()

    bundle = joblib.load(model_path)
    assert bundle["propensity_name"] == BEST_PROPENSITY
    assert bundle["value_name"] == BEST_VALUE
    assert bundle["platt_calibrator"] is not None
    assert bundle["feature_names"] == FEATURE_NAMES
    assert bundle["config"]["snapshot"].isoformat() == SNAPSHOT
    assert bundle["config"]["horizon_days"] == 60
    assert bundle["selection"]["propensity"] == "validation average precision"
    assert bundle["selection"]["value"] == "validation MAE (BRL)"
    assert "monotone" in bundle["selection"]["calibration"]
    # fitted models are present and of the expected classes
    assert bundle["propensity_model"].__class__.__name__ == "Pipeline"
    assert bundle["value_model"].__class__.__name__ == "LGBMRegressor"

    on_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert on_disk == payload  # JSON round-trip fidelity
    raw = metrics_path.read_text(encoding="utf-8")
    assert "NaN" not in raw and "Infinity" not in raw

    text_on_disk = report_path.read_text(encoding="utf-8")
    assert text_on_disk == render_markdown(payload)  # pure function
    assert "nan" not in text_on_disk.lower()
    assert "None" not in text_on_disk

    assert payload["artifacts"]["n_features"] == N_FEATURES
    assert payload["artifacts"]["feature_names"] == FEATURE_NAMES


def test_report_states_the_contract_findings_and_limitations(payload: dict) -> None:
    md = render_markdown(payload)
    assert "two parts" in md
    assert "77,808" in md and "317" in md
    assert "## Limitations" in md
    assert "Platt scaling" in md
    assert "Component decomposition" in md
    # the honest negative result must be stated plainly
    assert "NOT statistically distinguishable" in md
    assert "does NOT rank test-cohort revenue above chance" in md
    # deterministic: same payload -> identical bytes
    assert render_markdown(payload) == md


def test_second_run_reproduces_every_number(payload: dict, second_run: dict) -> None:
    """Two independent executions must agree — no hidden randomness."""
    assert json.dumps(second_run, sort_keys=True) == json.dumps(
        payload, sort_keys=True
    )
