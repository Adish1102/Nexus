# NEXUS — Customer Lifetime Value

**Module E, Task 4.6** — generated from the live PostgreSQL warehouse by `uv run python -m nexus.ml.clv`.

**Scoring instant:** 2018-06-01 (midnight) · **label window:** (2018-06-01, 2018-07-31] (60 days) · **population:** 77,808 eligible customers.

**How to read this report:**

- two-part hurdle: score = P(reorder) x E[revenue | reorder]; snapshot/labels/cohorts shared with Tasks 4.3 and 4.4 (midnight instant, window (snapshot, snapshot+60], entity-disjoint cohorts, train-fitted preprocessing)
- The score is an **expectation, not a promise**: 317 customers (0.41%) reorder in the window; 316 of them generate revenue, 1 generates exactly 0 BRL.
- Selection uses **validation metrics only**; the test cohort never influences any decision.

## Why two parts (the zero-inflation problem)

- 77,491 of 77,808 customers (99.59%) place no order in the window — a single-part regression would minimise MAE by predicting ~0 for everyone and could not rank anyone.
- Part 1 predicts **P(reorder)** (Task 4.3's exact label and contract); part 2 predicts **E[revenue | reorder]** on the 89 training reorderers; the score is their product = E[revenue].

## Data anchors (entity-disjoint cohorts)

| cohort | first order | customers | reorderers | window revenue |
|---|---|---|---|---|
| train | ≤ 2017-09-30 | 26,666 | 89 | 12,924.96 BRL |
| validation | ≤ 2017-12-31 | 17,295 | 57 | 9,523.96 BRL |
| test | ≤ 2018-06-01 | 33,847 | 171 | 29,630.26 BRL |

Window revenue across the population: **52,079.18 BRL** (317 reorderers, mean 164.29 BRL).

## Part 1 — P(reorder): `logistic_regression` (selected by validation average precision (ADR-024); test never selects)

| candidate | val AP | test AP | test lift@5% |
|---|---|---|---|
| majority_baseline | 0.0033 | 0.0051 | 1.05 |
| logistic_regression | 0.0156 | 0.0086 | 1.52 | ← chosen
| random_forest | 0.0087 | 0.0067 | 1.87 |
| lightgbm | 0.0039 | 0.0065 | 1.40 |

Base rate: validation 0.0033, test 0.0051 — a 0.4%-event problem (ADR-024): AP must be read against the base rate, and at threshold 0.791 (tuned on validation) the model finds 3.5% of reorderers with 1.8% precision.

## Part 2 — E[revenue | reorder]: `lightgbm_value` (selected by validation MAE in BRL; ties -> declaration order)

Trained on 89 reorderers, validated on 57, tested on 171 (the only customers for whom a value prediction is defined).

| candidate | val MAE | test MAE | test RMSE | test bias |
|---|---|---|---|---|
| mean_value | 111.35 | 107.40 | 198.37 | -28.05 |
| ridge_value | 118.81 | 124.59 | 199.37 | +24.71 |
| lightgbm_value | 105.68 | 104.15 | 201.88 | -42.21 | ← chosen

Chosen model's test MAE: **104.15 BRL** (bootstrap 95% CI [80.91, 133.47], B=1000, seeded) — it predicts 131.06 BRL on average where actuals average 173.28 BRL.

**Effect size vs the `mean_value` baseline (paired, same 171 test reorderers): +3.25 BRL MAE improvement, 95% CI [-3.50, +10.37]** — the CI spans 0, so on this split the chosen model is NOT statistically distinguishable from the baseline.

## Combined score (test cohort)

- **Spearman ρ(score, revenue) = -0.0063** over 33,847 customers.
- **Top decile captures 10.6% of actual window revenue — 1.06× the 10% random anchor.**
- **Component decomposition** (why the headline number is what it is): propensity alone ρ = +0.0096 (top decile captures 10.6%), value alone ρ = -0.0131 (captures 5.1%). The value model beats the baseline on MAE yet cannot ORDER test customers — predicting near-constant values is a good point forecast and a useless ranking.
- Calibration: raw class-weighted probabilities average 0.5436 against a test base rate of 0.0051 (~108× off), so the score is passed through **Platt scaling fitted on validation** — strictly monotone, so AP, Spearman and every decile above are unchanged; only the level moves: predicted total 16,994 BRL vs actual 29,630 BRL (ratio 0.574; the uncalibrated score would read 85.2×). The residual gap is the validation→test base-rate shift (0.33% → 0.51%).
- Per-customer MAE 1.37 BRL — dominated by the zero mass (99.6% of customers), reported for completeness, not as a quality claim.

| decile | n | mean score | mean actual BRL | revenue captured |
|---|---|---|---|---|
| 1 | 3,385 | 1.0284 | 0.93 | 10.6% |
| 2 | 3,385 | 0.7337 | 0.49 | 16.2% |
| 3 | 3,385 | 0.6123 | 1.03 | 27.9% |
| 4 | 3,384 | 0.5238 | 0.43 | 32.9% |
| 5 | 3,385 | 0.4612 | 0.75 | 41.4% |
| 6 | 3,385 | 0.4118 | 1.29 | 56.1% |
| 7 | 3,384 | 0.3734 | 0.91 | 66.5% |
| 8 | 3,385 | 0.3427 | 1.02 | 78.1% |
| 9 | 3,385 | 0.2996 | 0.56 | 84.5% |
| 10 | 3,384 | 0.2336 | 1.35 | 100.0% |

## Limitations

- the combined score does NOT rank test-cohort revenue above chance (Spearman ~ 0, top-decile ~ 1.06x the 10% anchor): the decomposition shows part 1 contributes a weak positive signal while part 2's ranking among test reorderers is noise — its MAE beats the baseline but predicting near-constant values cannot order customers; at a 0.41% base rate with 89 training reorderers this is the honest ceiling of the pre-registered design, not a tuning failure (the test cohort never influenced any choice)
- the value model trains on 89 reorderers — thin by necessity (0.41% base rate); its test MAE carries a bootstrap CI and the paired improvement vs the mean_value baseline is reported with its own CI — if that CI spans 0 the models are statistically indistinguishable on this split
- one snapshot, one label window: cohorts differ in customer vintage, not in label period, so this is cross-sectional evidence at 2018-06-01, not temporal generalisation
- 11,812 in-window orders belong to customers whose first order is AFTER the snapshot — new customers are unscoreable by construction and excluded from every metric here
- part-1 discrimination is inherently weak at a 0.41% base rate (Task 4.3: lift@5% ~ 1.5) — the decile capture is capped by it, and no modelling choice removes that cap
- 24 in-window orders carry zero payment (775 all-time); revenue includes them, so one reorderer's realised value is exactly 0 BRL
- CLV here is a 60-day revenue extrapolation: no lifetime extrapolation, no discounting, no margin — it is revenue, not profit
- hyper-parameters are pre-registered constants; 89 training rows leave no data for tuning without leaking validation
