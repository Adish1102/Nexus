# Model Evaluation Report

All values are quoted **read-only** from the Phase-4 metrics artefacts;
the only transformation applied is display rounding (6 significant
digits). No model was retrained and no metric was recomputed to
produce this report (Rule 11).

Sources:

- `models/churn_metrics.json`
- `models/clv_metrics.json`
- `models/forecast_metrics.json`
- `models/rfm_segments.json`

## Cross-model summary

| task | selected | selection criterion | headline (test) |
|---|---|---|---|
| Churn (reorder) | logistic_regression | validation avg_precision (test never used for selection) | test AP 0.00861048 vs base rate 0.00505215 |
| CLV propensity | logistic_regression | validation average precision (ADR-024); test never selects | test AP 0.00861048 vs base rate 0.00505215 |
| CLV value (BRL) | lightgbm_value | validation MAE in BRL; ties -> declaration order | test MAE 104.155 vs baseline 107.401; paired Δ CI [-3.50403, 10.3667] |
| Demand forecast | ridge | validation MAE (test never used for selection) | test MAE 27.8154, MASE 0.761033 |
| RFM segments | KMeans k=2 | highest mean silhouette on the seeded subsample; ties -> smaller k | χ² p=8.95785e-13, cramers_v=0.025617 (reject H0) |

## 1. Customer churn (will_reorder)

- Source: `models/churn_metrics.json` (read-only)
- Positive class: `will_reorder` — is_inactive (1 = no order in horizon); metrics use the minority positive class will_reorder = 1 - is_inactive
- Snapshot 2018-06-01, horizon 60 days
- Selected: **logistic_regression** — validation avg_precision (test never used for selection)

### Cohorts

| cohort | n | first orders | will_reorder n | rate |
|---|---|---|---|---|
| train | 26666 | 2016-09-04 .. 2017-09-29 | 89 | 0.00333758 |
| val | 17295 | 2017-09-30 .. 2017-12-30 | 57 | 0.00329575 |
| test | 33847 | 2017-12-31 .. 2018-05-31 | 171 | 0.00505215 |

### Candidates

| model | val AP | val ROC-AUC | test AP | test ROC-AUC | test lift@K |
|---|---|---|---|---|---|
| majority_baseline | 0.00329575 | 0.5 | 0.00505215 | 0.5 | 1.05285 |
| logistic_regression **best** | 0.0156108 | 0.555822 | 0.00861048 | 0.539284 | 1.52078 |
| random_forest | 0.00870439 | 0.588793 | 0.00674481 | 0.564781 | 1.87173 |
| lightgbm | 0.0039281 | 0.544721 | 0.00649515 | 0.551917 | 1.4038 |

> This is a rare-event problem: the reorder base rate is below 1% in every cohort (Olist is ~96.6% one-time buyers). Read AP against base_rate_reorder, prefer lift@K over accuracy, and treat ROC-AUC as secondary under this imbalance.

## 2. Customer lifetime value (two-part hurdle)

- Source: `models/clv_metrics.json` (read-only)
- Contract: two-part hurdle: score = P(reorder) x E[revenue | reorder]; snapshot/labels/cohorts shared with Tasks 4.3 and 4.4 (midnight instant, window (snapshot, snapshot+60], entity-disjoint cohorts, train-fitted preprocessing)
- Population: 77,808 customers, 317 reorderers (rate 0.00407413), window revenue 52079.2 BRL

### Part 1 — propensity

- Selected: **logistic_regression** — validation average precision (ADR-024); test never selects

| model | val AP | val ROC-AUC | test AP | test ROC-AUC |
|---|---|---|---|---|
| majority_baseline | 0.00329575 | 0.5 | 0.00505215 | 0.5 |
| logistic_regression **best** | 0.0156108 | 0.555822 | 0.00861048 | 0.539284 |
| random_forest | 0.00870439 | 0.588793 | 0.00674481 | 0.564781 |
| lightgbm | 0.0039281 | 0.544721 | 0.00649515 | 0.551917 |

### Part 2 — value given reorder (BRL)

- Selected: **lightgbm_value** — validation MAE in BRL; ties -> declaration order

| model | val MAE | test MAE | val RMSE | test RMSE |
|---|---|---|---|---|
| mean_value | 111.354 | 107.401 | 205.005 | 198.371 |
| ridge_value | 118.814 | 124.592 | 207.927 | 199.371 |
| lightgbm_value **best** | 105.681 | 104.155 | 198.384 | 201.877 |

- Test MAE 95% CI: [80.9132, 133.475] (percentile_bootstrap, 1000 resamples)
- Paired improvement vs mean-value baseline: 3.24652 BRL, CI [-3.50403, 10.3667] — paired bootstrap of |error_baseline| - |error_chosen| over the same test reorderers; positive = chosen better, CI excluding 0 = distinguishable from the baseline

### Calibration (Platt on validation logits)

| quantity | value | ratio vs test base rate |
|---|---|---|
| raw mean p (test) | 0.543628 | 85.1547 |
| calibrated mean p (test) | 0.00367437 | 0.573522 |

- Test base rate: 0.00505215

### Combined score honesty

| metric | value |
|---|---|
| Spearman (score vs actual revenue) | -0.00626034 |
| top-decile capture | 10.6014% (lift 1.06014) |
| propensity component Spearman | 0.00962458 |
| value component Spearman | -0.013103 |
| calibration ratio (predicted/actual) | 0.573522 |

### Limitations (quoted from source)

- the combined score does NOT rank test-cohort revenue above chance (Spearman ~ 0, top-decile ~ 1.06x the 10% anchor): the decomposition shows part 1 contributes a weak positive signal while part 2's ranking among test reorderers is noise — its MAE beats the baseline but predicting near-constant values cannot order customers; at a 0.41% base rate with 89 training reorderers this is the honest ceiling of the pre-registered design, not a tuning failure (the test cohort never influenced any choice)
- the value model trains on 89 reorderers — thin by necessity (0.41% base rate); its test MAE carries a bootstrap CI and the paired improvement vs the mean_value baseline is reported with its own CI — if that CI spans 0 the models are statistically indistinguishable on this split
- one snapshot, one label window: cohorts differ in customer vintage, not in label period, so this is cross-sectional evidence at 2018-06-01, not temporal generalisation
- 11,812 in-window orders belong to customers whose first order is AFTER the snapshot — new customers are unscoreable by construction and excluded from every metric here
- part-1 discrimination is inherently weak at a 0.41% base rate (Task 4.3: lift@5% ~ 1.5) — the decile capture is capped by it, and no modelling choice removes that cap
- 24 in-window orders carry zero payment (775 all-time); revenue includes them, so one reorderer's realised value is exactly 0 BRL
- CLV here is a 60-day revenue extrapolation: no lifetime extrapolation, no discounting, no margin — it is revenue, not profit
- hyper-parameters are pre-registered constants; 89 training rows leave no data for tuning without leaking validation

## 3. Demand forecast (orders/day)

- Source: `models/forecast_metrics.json` (read-only)
- Protocol: walk-forward one-day-ahead: every method sees observed actuals through t-1, including earlier days inside val/test (same information set for all candidates)
- Series: 2017-05-01 .. 2018-08-23 (480 days, mean 189.698 orders/day)
- MASE scale: 36.5496 — train split only (seasonal-naive in-sample MAE)
- Selected: **ridge** — validation MAE (test never used for selection)

### Candidates

| model | val MAE | val MASE | test MAE | test MASE | test sMAPE |
|---|---|---|---|---|---|
| naive_last | 36.95 | 1.01096 | 37.95 | 1.03832 | 17.4448 |
| seasonal_naive | 47.95 | 1.31192 | 52.8667 | 1.44644 | 24.8826 |
| trailing_mean_7 | 46.5167 | 1.2727 | 45.7024 | 1.25042 | 21.0867 |
| holt_winters | 31.1396 | 0.851983 | 29.0953 | 0.79605 | 13.6209 |
| ridge **best** | 26.6826 | 0.730039 | 27.8154 | 0.761033 | 12.6792 |
| lightgbm | 40.8358 | 1.11727 | 47.2685 | 1.29327 | 20.9438 |

### Splits

| split | start | end | days |
|---|---|---|---|
| train | 2017-05-01 | 2018-04-25 | 360 |
| val | 2018-04-26 | 2018-06-24 | 60 |
| test | 2018-06-25 | 2018-08-23 | 60 |

### Limitations (quoted from source)

- single series from one marketplace (2017-2018); no cross-series generalisation evidence
- walk-forward protocol assumes daily re-forecasting with observed history — fixed-origin multi-step forecasts are not evaluated
- series window excludes the launch ramp and the post-2018-08-23 extraction cliff (rules re-verified on every run)
- hyper-parameters are pre-registered constants — the 360-day train split leaves no data for tuning without leaking validation
- classical decomposition models beyond Holt-Winters (ARIMA/SARIMA) not attempted; baselines cover their naive anchors
- demand shocks (Black Friday, promotions) are visible in history but not forecastable from calendar features alone

## 4. RFM segments (KMeans)

- Source: `models/rfm_segments.json` (read-only)
- Selection rule: highest mean silhouette on the seeded subsample; ties -> smaller k
- Chosen k: **2**

### k selection table

| k | silhouette | Calinski-Harabasz | Davies-Bouldin | inertia |
|---|---|---|---|---|
| k=2 **chosen** | 0.71259 | 36611.8 | 0.468742 | 158732 |
| k=3 | 0.395974 | 48665.7 | 0.851057 | 103700 |
| k=4 | 0.372045 | 54668.4 | 0.781752 | 75106.7 |
| k=5 | 0.38277 | 53690.1 | 0.689822 | 62076.3 |
| k=6 | 0.361584 | 55051.5 | 0.766334 | 51439.5 |
| k=7 | 0.34689 | 55735.1 | 0.821343 | 44056.9 |
| k=8 | 0.359684 | 57641 | 0.719274 | 37733.4 |
| k=9 | 0.36026 | 57324.6 | 0.740348 | 33856.7 |
| k=10 | 0.35328 | 58441.5 | 0.748262 | 30077.9 |

### Segments

| id | name | n | share | median recency (d) | median freq | median monetary (BRL) | revenue share | repeat share |
|---|---|---|---|---|---|---|---|---|
| 0 | Recent · Low-value | 75,435 | 0.969502 | 178 | 1 | 104.42 | 0.942906 | 0 |
| 1 | Recent · High-value · Repeat-heavy | 2,373 | 0.0304981 | 161 | 2 | 221.93 | 0.0570941 | 1 |

### External validation (60-day reorder label)

| segment | n | reorder n | reorder rate | Wilson 95% CI |
|---|---|---|---|---|
| 0 | 75435 | 285 | 0.00377809 | [0.00336484, 0.00424187] |
| 1 | 2373 | 32 | 0.013485 | [0.00956827, 0.0189744] |
| **overall** | 77808 | 317 | 0.00407413 | — |

- Test: Chi-square test of independence — statistic 51.0602, p 8.95785e-13 (α 0.05), cramers_v 0.025617 → **reject H0**
- Frequency degeneracy: share of single-order customers 0.969502 (2,373 customers have ≥2 orders)

### Limitations (quoted from source)

- descriptive segmentation: associations only, no causal claim
- frequency dimension is degenerate (~97% single-order customers) — clusters are driven by recency and monetary value
- history truncated at the snapshot; segments describe that population only, not later customers
- scaler fitted on the full population by design (unsupervised, no held-out split); the validation outcome never enters features
- validation window is 60 days (Task 4.3's horizon); long-term segment stability is not assessed
- single marketplace, 2016-2018 — not current market conditions

## Reproducibility

- Command: `uv run python -m nexus.evaluation.model_reports`
- Sources are read-only; tests assert their sha256 is unchanged.
- Output is deterministic: the same inputs produce byte-identical bytes.
