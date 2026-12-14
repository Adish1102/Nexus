"""Integration tests for nexus.ml.forecast against the live warehouse.

Anchors are OBSERVED values from real runs of
`uv run python -m nexus.ml.forecast` (2026-12-14), reproduced twice
with byte-identical metrics before being encoded here.

Headline observations:
  * series window 2017-05-01..2018-08-23 = 480 days / 91,055 orders,
    both ends set by re-verified data-derived rules (not hand-picked);
  * chronological splits 360/60/60, contiguous, no shuffling;
  * chosen model = ridge by VALIDATION MAE (26.68), test 27.82,
    MASE 0.761 — beats every baseline on both splits;
  * baseline ordering is a finding: naive_last (yesterday, test MASE
    1.038) beats seasonal_naive (7-day lag, 1.446) — level persistence
    carries this series more than weekly seasonality alone;
  * lightgbm over-forecast badly (test bias +12.35 orders/day) and
    loses to simple ridge — reported, not hidden.
"""

import json
from pathlib import Path

import joblib
import pytest
from sqlalchemy import text
from sqlalchemy.engine import Engine

from nexus.db.connection import get_engine
from nexus.ml.forecast import render_markdown, run_forecast_task

SERIES_START = "2017-05-01"
SERIES_END = "2018-08-23"
SERIES_DAYS = 480
TOTAL_ORDERS = 91_055
MEAN_DAILY = 189.69791666666666
MIN_DAILY = 35
MAX_DAILY = 1176
ZERO_DAYS = 0

END_DAY_ORDERS = 144  # 2018-08-23 (>= 100 -> included)
DAY_AFTER_ORDERS = 99  # 2018-08-24 (< 100 -> extraction cliff)
PRIOR_MONTH_MEAN = 80.13333333333334  # 2017-04 (excluded)
START_MONTH_MEAN = 119.35483870967742  # 2017-05 (included)

SPLIT_DAYS = {"train": 360, "val": 60, "test": 60}
SPLIT_BOUNDS = {
    "train": ("2017-05-01", "2018-04-25"),
    "val": ("2018-04-26", "2018-06-24"),
    "test": ("2018-06-25", "2018-08-23"),
}

MASE_SCALE = 36.54957507082153
N_FEATURES = 18
FEATURE_NAMES = [
    "lag_1", "lag_2", "lag_3", "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_mean_7", "roll_mean_28", "roll_std_7",
    "dow_0", "dow_1", "dow_2", "dow_3", "dow_4", "dow_5", "dow_6",
    "day_of_month",
]

BEST_MODEL = "ridge"
# validation MAE (selection) and test MAE for every candidate
VAL_MAE = {
    "naive_last": 36.95,
    "seasonal_naive": 47.95,
    "trailing_mean_7": 46.51666666666667,
    "holt_winters": 31.139609567237223,
    "ridge": 26.68261712782108,
    "lightgbm": 40.835753651068174,
}
TEST_MAE = {
    "naive_last": 37.95,
    "seasonal_naive": 52.86666666666667,
    "trailing_mean_7": 45.70238095238095,
    "holt_winters": 29.095298605546095,
    "ridge": 27.81544382400557,
    "lightgbm": 47.26851514176274,
}
TEST_MASE = {
    "naive_last": 1.0383157649976749,
    "seasonal_naive": 1.446437244871596,
    "trailing_mean_7": 1.2504216769640732,
    "holt_winters": 0.7960502563755829,
    "ridge": 0.7610333025789773,
    "lightgbm": 1.2932712637608315,
}
LGBM_TEST_BIAS = 12.346664674531977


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
    """Full pipeline once (Holt-Winters refits 120 times — slow)."""
    return run_forecast_task(engine)


@pytest.fixture(scope="module")
def second_run(engine: Engine) -> dict:
    """Independent second execution — determinism evidence."""
    return run_forecast_task(engine)


# ------------------------------------------------------------ window rules


def test_window_rules_report_real_excluded_and_included_evidence(
    payload: dict,
) -> None:
    evidence = payload["window_evidence"]
    assert evidence["prior_month"] == "2017-04"
    assert evidence["prior_month_mean"] == pytest.approx(PRIOR_MONTH_MEAN)
    assert evidence["start_month"] == "2017-05"
    assert evidence["start_month_mean"] == pytest.approx(START_MONTH_MEAN)
    assert evidence["start_month_mean"] > 100 > evidence["prior_month_mean"]
    assert evidence["end_day"] == SERIES_END
    assert evidence["end_day_orders"] == END_DAY_ORDERS
    assert evidence["day_after_end"] == "2018-08-24"
    assert evidence["day_after_end_orders"] == DAY_AFTER_ORDERS
    assert evidence["end_day_orders"] >= 100 > evidence["day_after_end_orders"]


def test_series_anchors(payload: dict) -> None:
    series = payload["series"]
    assert series["start"] == SERIES_START
    assert series["end"] == SERIES_END
    assert series["days"] == SERIES_DAYS
    assert series["total_orders"] == TOTAL_ORDERS
    assert series["mean_daily"] == pytest.approx(MEAN_DAILY)
    assert series["min_daily"] == MIN_DAILY
    assert series["max_daily"] == MAX_DAILY
    assert series["zero_days"] == ZERO_DAYS
    assert series["total_orders"] / series["days"] == pytest.approx(
        series["mean_daily"]
    )


def test_series_window_matches_independent_sql(payload: dict, engine: Engine) -> None:
    """Recompute the window sum WITHOUT the task's own loader — an
    independent check that windowing and counting agree."""
    with engine.connect() as conn:
        in_window = conn.execute(
            text(
                "SELECT count(*) FROM analytics.fact_orders "
                "WHERE CAST(order_purchase_timestamp AS date) "
                "BETWEEN :lo AND :hi"
            ),
            {"lo": SERIES_START, "hi": SERIES_END},
        ).scalar()
        end_day = conn.execute(
            text(
                "SELECT count(*) FROM analytics.fact_orders "
                "WHERE CAST(order_purchase_timestamp AS date) = :d"
            ),
            {"d": SERIES_END},
        ).scalar()
        next_day = conn.execute(
            text(
                "SELECT count(*) FROM analytics.fact_orders "
                "WHERE CAST(order_purchase_timestamp AS date) = :d"
            ),
            {"d": "2018-08-24"},
        ).scalar()
    assert in_window == TOTAL_ORDERS
    assert end_day == END_DAY_ORDERS
    assert next_day == DAY_AFTER_ORDERS


# ------------------------------------------------------------------ splits


def test_splits_are_chronological_contiguous_and_cover_series(
    payload: dict,
) -> None:
    splits = payload["splits"]
    for name, (start, end) in SPLIT_BOUNDS.items():
        assert splits[name]["start"] == start
        assert splits[name]["end"] == end
        assert splits[name]["days"] == SPLIT_DAYS[name]
    assert sum(s["days"] for s in splits.values()) == SERIES_DAYS
    # strictly ordered and contiguous (midnight-instant, ADR-023)
    assert splits["train"]["end"] < splits["val"]["start"]
    assert splits["val"]["end"] < splits["test"]["start"]


# --------------------------------------------------------------- features


def test_feature_contract_and_count(payload: dict) -> None:
    features = payload["features"]
    assert features["names"] == FEATURE_NAMES
    assert payload["artifacts"]["n_features"] == N_FEATURES
    assert "end at t-1" in features["contract"]
    assert "known in advance" in features["contract"]
    assert "orders" not in features["names"]  # target never a feature
    assert payload["mase_scale"]["value"] == pytest.approx(MASE_SCALE)
    assert payload["mase_scale"]["seasonal_period"] == 7
    assert "train split only" in payload["mase_scale"]["computed_on"]


# --------------------------------------------------------------- selection


def test_selection_is_lowest_validation_mae(payload: dict) -> None:
    validation = payload["candidates"]["validation"]
    assert payload["best_model"] == BEST_MODEL
    recomputed = min(validation, key=lambda name: validation[name]["mae"])
    assert recomputed == BEST_MODEL
    assert "validation MAE" in payload["selection_metric"]
    assert "test never used" in payload["selection_metric"]


def test_candidate_metric_anchors(payload: dict) -> None:
    validation = payload["candidates"]["validation"]
    test = payload["candidates"]["test"]
    assert set(validation) == set(VAL_MAE) == set(TEST_MAE)
    for name in VAL_MAE:
        assert validation[name]["mae"] == pytest.approx(VAL_MAE[name]), name
        assert test[name]["mae"] == pytest.approx(TEST_MAE[name]), name
        assert test[name]["mase"] == pytest.approx(TEST_MASE[name]), name
        # every metric must be finite and non-negative where it should be
        for key in ("mae", "rmse", "smape", "mase"):
            assert test[name][key] >= 0, (name, key)


def test_baseline_story_and_beaten_anchors(payload: dict) -> None:
    """The findings a stakeholder reads off the table."""
    test = payload["candidates"]["test"]
    # only ridge and Holt-Winters beat the seasonal-naive anchor (MASE<1)
    beating = {n for n, m in test.items() if m["mase"] < 1.0}
    assert beating == {"ridge", "holt_winters"}
    # level persistence beats weekly seasonality on this series
    assert test["naive_last"]["mase"] < test["seasonal_naive"]["mase"]
    # lightgbm over-forecast badly and still loses — to ridge by ~70%
    # AND to the do-nothing naive_last baseline
    assert test["lightgbm"]["mean_error"] == pytest.approx(LGBM_TEST_BIAS)
    assert test["lightgbm"]["mean_error"] > 10
    assert test["lightgbm"]["mae"] > 1.5 * test["ridge"]["mae"]
    assert test["lightgbm"]["mae"] > test["naive_last"]["mae"]
    # chosen model is roughly unbiased
    assert abs(test["ridge"]["mean_error"]) < 1.0


# --------------------------------------------------------------- artefacts


def test_artifacts_round_trip_and_report_purity(payload: dict) -> None:
    model_path = Path(payload["artifacts"]["model_path"])
    metrics_path = Path(payload["artifacts"]["metrics_path"])
    report_path = Path(payload["artifacts"]["report_path"])
    assert model_path.exists() and metrics_path.exists() and report_path.exists()

    bundle = joblib.load(model_path)
    assert bundle["best_model"] == BEST_MODEL
    assert bundle["feature_names"] == FEATURE_NAMES
    assert bundle["mase_scale"] == pytest.approx(MASE_SCALE)
    assert bundle["config"]["series_start"].isoformat() == SERIES_START
    assert bundle["config"]["series_end"].isoformat() == SERIES_END
    assert bundle["config"]["val_days"] == 60
    assert bundle["config"]["test_days"] == 60
    # ridge won -> the bundle holds the fitted pipeline; its scaler is
    # train-fitted (StandardScaler inside the Pipeline, never global)
    assert bundle["model"] is not None
    assert bundle["model"].named_steps["model"].__class__.__name__ == "Ridge"

    on_disk = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert on_disk == payload  # JSON round-trip fidelity

    text_on_disk = report_path.read_text(encoding="utf-8")
    assert text_on_disk == render_markdown(payload)  # pure function
    assert "nan" not in text_on_disk.lower()
    assert "None" not in text_on_disk


def test_report_states_protocol_rules_and_limitations(payload: dict) -> None:
    md = render_markdown(payload)
    assert "walk-forward one-day-ahead" in md
    assert "validation MAE only" in md
    assert "Chosen: `ridge`" in md
    assert "2017-05-01 → 2018-08-23" in md
    assert "extraction cliff" in md
    assert "## Limitations" in md
    assert "fixed-origin multi-step forecasts are not evaluated" in md
    # deterministic: same payload -> identical bytes
    assert render_markdown(payload) == md


def test_second_run_reproduces_every_number(payload: dict, second_run: dict) -> None:
    """Two independent executions must agree — no hidden randomness."""
    assert second_run["best_model"] == payload["best_model"]
    assert second_run["series"] == payload["series"]
    assert second_run["splits"] == payload["splits"]
    assert second_run["mase_scale"] == payload["mase_scale"]
    assert second_run["window_evidence"] == payload["window_evidence"]
    for split in ("validation", "test"):
        assert set(second_run["candidates"][split]) == set(
            payload["candidates"][split]
        )
        for name, metrics in payload["candidates"][split].items():
            for metric, value in metrics.items():
                assert second_run["candidates"][split][name][metric] == pytest.approx(
                    value, rel=1e-12
                ), (split, name, metric)
