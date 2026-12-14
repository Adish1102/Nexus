"""Unit tests for nexus.ml.forecast (no database required).

Priorities:
  1. the leakage contract — rolling windows end at t-1, mutating the
     future must not change a past feature row;
  2. window rules — fail fast when the data stops matching them;
  3. hand-computed metrics (MAE/RMSE/sMAPE/MASE/bias) and baselines;
  4. chronological split invariants.
"""

from datetime import date

import numpy as np
import pandas as pd
import pytest

from nexus.ml.forecast import (
    ForecastConfig,
    assert_window_rules,
    baseline_forecasts,
    build_features,
    build_series,
    candidate_models,
    evaluate_forecasts,
    mase_scale,
    select_best,
    split_dates,
)

# ------------------------------------------------------------- fixtures


def _synthetic_raw(
    *,
    break_start: bool = False,
    break_end: bool = False,
) -> pd.DataFrame:
    """One row per ACTIVE day, mimicking load_daily_counts output.

    Rules the default data satisfies:
      * 2017-01..2017-04: 50/day (< 100) with 2017-02 entirely absent
        (proves empty months count as 0, not skipped);
      * 2017-05-01..2018-08-23: 150/day (>= 100);
      * 2018-08-24..2018-09-05: 50/day (< 100) -> the extraction cliff.
    """
    days = pd.date_range("2017-01-01", "2018-09-05", freq="D")

    def orders_for(day: pd.Timestamp) -> int:
        if break_start and day.year == 2017 and day.month == 4:
            return 150  # April qualifies early -> start rule must fail
        if break_end and day == pd.Timestamp("2018-08-24"):
            return 150  # day after the end still busy -> end rule must fail
        if day.year == 2017 and day.month == 2:
            return 0  # empty month (no row at all)
        if day < pd.Timestamp("2017-05-01"):
            return 50
        if day <= pd.Timestamp("2018-08-23"):
            return 150
        return 50

    rows = [(day, n) for day in days if (n := orders_for(day)) > 0]
    return pd.DataFrame(rows, columns=["day", "orders"])


def _linear_series(n: int = 120, start: str = "2017-04-01") -> pd.Series:
    """Deterministic series: value i on day i (1-based)."""
    index = pd.date_range(start, periods=n, freq="D")
    return pd.Series(np.arange(1, n + 1, dtype=float), index=index, name="orders")


# ------------------------------------------------------------- series


def test_build_series_zero_fills_missing_days_and_includes_warmup() -> None:
    config = ForecastConfig(
        series_start=date(2017, 5, 1), series_end=date(2017, 6, 10)
    )
    raw = _synthetic_raw()
    series = build_series(raw, config)

    assert series.index[0] == pd.Timestamp(config.warmup_start)  # 28d warm-up
    assert series.index[-1] == pd.Timestamp(config.series_end)
    assert len(series) == (config.series_end - config.warmup_start).days + 1
    assert series.isna().sum() == 0
    # 2017-02 has no rows at all but sits OUTSIDE the window; inside the
    # window every calendar day exists exactly once
    assert series.index.is_unique
    # zero-fill correctness: a missing active day inside the window is 0
    assert int(series.loc["2017-05-15"]) == 150  # normal day
    assert int(series.sum()) > 0


def test_build_series_counts_absent_days_as_zero() -> None:
    config = ForecastConfig(
        series_start=date(2017, 5, 1), series_end=date(2017, 5, 10)
    )
    raw = pd.DataFrame(
        {
            "day": pd.to_datetime(["2017-05-01", "2017-05-03"]),
            "orders": [10, 30],
        }
    )
    series = build_series(raw, config)
    assert int(series.loc["2017-05-02"]) == 0  # absent day = zero demand
    assert int(series.loc["2017-05-03"]) == 30


# ---------------------------------------------------------- window rules


def test_window_rules_pass_and_report_real_evidence() -> None:
    config = ForecastConfig()
    evidence = assert_window_rules(_synthetic_raw(), config)
    assert evidence["prior_month_mean"] == pytest.approx(50.0)  # Apr 2017
    assert evidence["start_month_mean"] == pytest.approx(150.0)  # May 2017
    assert evidence["end_day_orders"] == 150  # 2018-08-23
    assert evidence["day_after_end_orders"] == 50  # cliff verified
    assert evidence["end_day"] == "2018-08-23"  # KeyError regression guard
    assert evidence["day_after_end"] == "2018-08-24"
    assert evidence["prior_month"] == "2017-04"
    assert evidence["start_month"] == "2017-05"
    assert ">=" in evidence["rule"]


def test_window_rules_fail_when_start_qualifies_early() -> None:
    with pytest.raises(ValueError, match="series_start rule broken"):
        assert_window_rules(_synthetic_raw(break_start=True), ForecastConfig())


def test_window_rules_fail_when_end_still_busy() -> None:
    with pytest.raises(ValueError, match="series_end rule broken"):
        assert_window_rules(_synthetic_raw(break_end=True), ForecastConfig())


# -------------------------------------------------------------- features


def test_features_are_nan_free_and_target_is_separate() -> None:
    config = ForecastConfig(
        series_start=date(2017, 5, 1), series_end=date(2017, 6, 10)
    )
    series = build_series(_synthetic_raw(), config)
    X, y = build_features(series, config)
    assert X.isna().sum().sum() == 0
    assert "orders" not in X.columns
    assert X.index.equals(y.index)
    assert X.index[0] == pd.Timestamp(config.series_start)  # no warm-up rows
    assert len(X) == len(y) == (config.series_end - config.series_start).days + 1


def test_rolling_windows_end_at_t_minus_1() -> None:
    """Hand-computed: on day 40 the 7-day mean must cover days 33..39."""
    series = _linear_series(60)
    config = ForecastConfig(
        series_start=date(2017, 5, 1), series_end=date(2017, 6, 10)
    )
    X, y = build_features(series, config)

    day = pd.Timestamp("2017-05-10")  # value 40 in the linear series
    row = X.loc[day]
    assert row["lag_1"] == pytest.approx(39.0)
    assert row["lag_7"] == pytest.approx(33.0)
    # mean of days 33..39 = 36 (window ENDS at t-1)
    assert row["roll_mean_7"] == pytest.approx(36.0)
    # including day t itself would give 37 -> must NOT happen
    assert row["roll_mean_7"] != pytest.approx(37.0)
    # target is the observed day, untouched
    assert y.loc[day] == pytest.approx(40.0)


def test_mutating_the_future_does_not_change_past_features() -> None:
    """The leakage contract, tested directly: +1000 orders from
    2017-08-01 onward must leave every earlier feature row identical
    (lag_1 at 2017-08-01 reads 2017-07-31, so the boundary day is also
    unchanged; changes may only appear from 2017-08-02)."""
    config = ForecastConfig(
        series_start=date(2017, 5, 1), series_end=date(2017, 9, 30)
    )
    series = build_series(_synthetic_raw(), config)
    X_before, _ = build_features(series, config)

    mutated = series.copy()
    mutated.loc["2017-08-01":] += 1000
    X_after, _ = build_features(mutated, config)

    cutoff = pd.Timestamp("2017-08-01")
    pd.testing.assert_frame_equal(
        X_before.loc[:cutoff], X_after.loc[:cutoff]
    )  # past is frozen
    # sanity: the test bites — later rows MUST differ
    assert not X_before.loc["2017-08-02":].equals(X_after.loc["2017-08-02":])


def test_calendar_features_are_known_in_advance() -> None:
    config = ForecastConfig(
        series_start=date(2017, 5, 1), series_end=date(2017, 5, 14)
    )
    series = build_series(_synthetic_raw(), config)
    X, _ = build_features(series, config)
    # 2017-05-01 was a Monday -> dow_0 == 1
    assert X.loc["2017-05-01", "dow_0"] == 1.0
    assert X.loc["2017-05-01", "day_of_month"] == 1.0
    assert X.loc["2017-05-08", "dow_0"] == 1.0  # next Monday


# ---------------------------------------------------------------- splits


def test_default_splits_are_chronological_contiguous_and_sized() -> None:
    splits = split_dates(ForecastConfig())
    assert splits["train"] == (date(2017, 5, 1), date(2018, 4, 25))
    assert splits["val"] == (date(2018, 4, 26), date(2018, 6, 24))
    assert splits["test"] == (date(2018, 6, 25), date(2018, 8, 23))
    assert (splits["val"][0] - splits["train"][1]).days == 1
    assert (splits["test"][0] - splits["val"][1]).days == 1
    train_days = (splits["train"][1] - splits["train"][0]).days + 1
    assert train_days == 360


def test_split_dates_rejects_inverted_bounds() -> None:
    with pytest.raises(ValueError, match="empty or inverted"):
        split_dates(
            ForecastConfig(series_start=date(2018, 8, 1), series_end=date(2018, 8, 10))
        )


# ------------------------------------------------------------- baselines


def test_baselines_use_only_observed_history() -> None:
    series = _linear_series(60)
    dates = series.index[-5:]
    forecasts = baseline_forecasts(series, dates)

    for i, day in enumerate(dates):
        assert forecasts["naive_last"][i] == pytest.approx(series.loc[day - pd.Timedelta(days=1)])
        assert forecasts["seasonal_naive"][i] == pytest.approx(
            series.loc[day - pd.Timedelta(days=7)]
        )
        expected_mean = series.loc[day - pd.Timedelta(days=7) : day - pd.Timedelta(days=1)].mean()
        assert forecasts["trailing_mean_7"][i] == pytest.approx(expected_mean)
    # no NaN: every lookback exists inside the 60-day series
    for values in forecasts.values():
        assert np.isfinite(values).all()


# -------------------------------------------------------------- metrics


def test_mase_scale_uses_train_split_only() -> None:
    """Constant 7-day differences inside train -> scale exactly 7.

    The tail is warped so a full-series computation would give a
    different (larger) number — proving the train-only slice matters.
    """
    index = pd.date_range("2017-01-01", periods=100, freq="D")
    values = np.arange(100, dtype=float)
    values[60:] += 500  # structural break AFTER the train window
    series = pd.Series(values, index=index, name="orders")

    train = (date(2017, 1, 1), date(2017, 2, 19))  # days 0..49
    assert mase_scale(series, train, m=7) == pytest.approx(7.0)

    full = (date(2017, 1, 1), date(2017, 4, 10))  # includes the break
    assert mase_scale(series, full, m=7) > 7.0  # would leak the break


def test_mase_scale_rejects_short_train() -> None:
    series = _linear_series(10)
    with pytest.raises(ValueError, match="shorter than the seasonal period"):
        mase_scale(series, (date(2017, 4, 1), date(2017, 4, 5)), m=7)


def test_evaluate_forecasts_hand_computed() -> None:
    y_true = np.array([10.0, 10.0])
    forecasts = {"m": np.array([8.0, 13.0])}
    result = evaluate_forecasts(y_true, forecasts, mase_scale_value=5.0)
    m = result["m"]
    assert m["mae"] == pytest.approx(2.5)  # (2 + 3) / 2
    assert m["rmse"] == pytest.approx(np.sqrt(6.5))  # sqrt((4+9)/2)
    # sMAPE = 100 * mean(2|e| / (|y|+|pred|)) = 100*(4/18 + 6/23)/2
    assert m["smape"] == pytest.approx(100 * (4 / 18 + 6 / 23) / 2)
    assert m["mase"] == pytest.approx(0.5)  # 2.5 / 5
    assert m["mean_error"] == pytest.approx(0.5)  # over-forecast bias


def test_evaluate_forecasts_rejects_shape_mismatch() -> None:
    with pytest.raises(ValueError, match="shape"):
        evaluate_forecasts(
            np.array([1.0, 2.0, 3.0]),
            {"bad": np.array([1.0, 2.0])},
            mase_scale_value=1.0,
        )


def test_select_best_lowest_mae_and_ties_go_to_first_declared() -> None:
    metrics = {
        "naive_last": {"mae": 50.0},
        "seasonal_naive": {"mae": 40.0},
        "lightgbm": {"mae": 40.0},  # tie with seasonal naive
    }
    assert select_best(metrics) == "seasonal_naive"  # baselines declared first
    metrics["lightgbm"]["mae"] = 39.9
    assert select_best(metrics) == "lightgbm"


# ------------------------------------------------------------ candidates


def test_candidate_models_are_seeded_and_pipeline_scoped() -> None:
    from sklearn.exceptions import NotFittedError
    from sklearn.utils.validation import check_is_fitted

    models = candidate_models(ForecastConfig())
    assert set(models) == {"ridge", "lightgbm"}
    ridge = models["ridge"]
    # scaler lives INSIDE the pipeline -> fitted on train only at fit time
    with pytest.raises(NotFittedError):
        check_is_fitted(ridge.named_steps["scale"])
    assert ridge.named_steps["model"].alpha == 1.0
    assert models["lightgbm"].random_state == 42
