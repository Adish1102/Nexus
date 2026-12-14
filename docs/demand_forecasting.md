# NEXUS — Daily Demand Forecasting

**Module E, Task 4.5** — generated from the live PostgreSQL warehouse by `uv run python -m nexus.ml.forecast`.

**Series:** 2017-05-01 → 2018-08-23 (480 days, 91,055 orders, mean 189.7/day, range 35–1176, 0 zero days).

**Window rules (re-verified on every run):**

- start = first calendar month with mean >= 100 orders/day; end = last day with >= 100 orders
- 2017-04 = 80.1/day (excluded) → 2017-05 = 119.4/day (included)
- 2018-08-23 = 144 orders (included) → 2018-08-24 = 99 (excluded — extraction cliff)

**How to read this report:**

- **Protocol:** walk-forward one-day-ahead: every method sees observed actuals through t-1, including earlier days inside val/test (same information set for all candidates)
- Selection uses **validation MAE only**; the test window never influences any decision.
- **MASE < 1** means the model beats the seasonal-naive anchor (7-day) on that split; `bias` > 0 means systematic over-forecasting (orders/day).

## Splits (chronological, no shuffling)

| split | from | to | days |
|---|---|---|---|
| train | 2017-05-01 | 2018-04-25 | 360 |
| val | 2018-04-26 | 2018-06-24 | 60 |
| test | 2018-06-25 | 2018-08-23 | 60 |

## Feature leakage contract (18 features)

- lags and rolling windows end at t-1; calendar features are known in advance; warm-up days feed features only
- Features: `lag_1, lag_2, lag_3, lag_7, lag_14, lag_21, lag_28, roll_mean_7, roll_mean_28, roll_std_7, dow_0, dow_1, dow_2, dow_3, dow_4, dow_5, dow_6, day_of_month`
- MASE denominator: 36.55 (train split only (seasonal-naive in-sample MAE))

## Model comparison

Validation (selection) — lowest MAE wins:

| model | val MAE | val MASE | val bias |
|---|---|---|---|
| naive_last | 36.95 | 1.011 | +1.42 |
| seasonal_naive | 47.95 | 1.312 | +3.82 |
| trailing_mean_7 | 46.52 | 1.273 | +3.58 |
| holt_winters | 31.14 | 0.852 | +2.86 |
| ridge | 26.68 | 0.730 | -1.32 | ← chosen
| lightgbm | 40.84 | 1.117 | -5.78 |

**Chosen: `ridge`** under `validation MAE (test never used for selection)`.

Test window (reported for every candidate, used by none):

| model | MAE | RMSE | sMAPE % | MASE | bias |
|---|---|---|---|---|---|
| naive_last | 37.95 | 46.61 | 17.44 | 1.038 | +0.92 |
| seasonal_naive | 52.87 | 65.80 | 24.88 | 1.446 | -0.53 |
| trailing_mean_7 | 45.70 | 55.27 | 21.09 | 1.250 | -0.35 |
| holt_winters | 29.10 | 35.91 | 13.62 | 0.796 | +2.05 |
| ridge | 27.82 | 35.07 | 12.68 | 0.761 | -0.65 | ← chosen
| lightgbm | 47.27 | 60.55 | 20.94 | 1.293 | +12.35 |

## Interpretation

- On the test window the chosen model averages **27.8 orders/day** of error (MASE 0.761 vs the 7-day seasonal naive at 1.446).
- Baseline ordering is itself a finding: `naive_last` (yesterday's actual, MASE 1.038) beats `seasonal_naive` (7-day lag, 1.446) — day-to-day level persistence carries this series more than weekly seasonality alone, yet the learned model still improves on both.
- Bias -0.7 orders/day — approximately unbiased.
- With ~360 training days and noisy daily demand, simple seasonal structure is a high bar: a complex model that cannot clearly beat the seasonal naive is reported as such, not dressed up.

## Limitations

- single series from one marketplace (2017-2018); no cross-series generalisation evidence
- walk-forward protocol assumes daily re-forecasting with observed history — fixed-origin multi-step forecasts are not evaluated
- series window excludes the launch ramp and the post-2018-08-23 extraction cliff (rules re-verified on every run)
- hyper-parameters are pre-registered constants — the 360-day train split leaves no data for tuning without leaking validation
- classical decomposition models beyond Holt-Winters (ARIMA/SARIMA) not attempted; baselines cover their naive anchors
- demand shocks (Black Friday, promotions) are visible in history but not forecastable from calendar features alone
