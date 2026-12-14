# NEXUS — Statistical Analysis Report

**Module C, Task 4.2** — generated from the live PostgreSQL warehouse by
`uv run python -m nexus.stats.report`.

**Data:** Olist Brazilian e-commerce public dataset, orders 2016-09 to 2018-10.
Historical data from a single marketplace: results describe that period only
and must not be extrapolated to current market conditions.

**How to read this report:**

- Every result is an **association**, not a causal effect.
- p-values always appear **next to an effect size** — with n in the tens of
  thousands, trivial differences become "statistically significant".
- Missing values are dropped and counted, never imputed.
- Each test lists its assumptions; violating them invalidates the verdict.


## Summary

| # | Business question | Method | Key result | Effect size | Verdict |
|---|---|---|---|---|---|
| Q1 | Are late deliveries associated with lower review scores? | Welch + Mann-Whitney | diff -1.729 [-1.768, -1.693] | cohen_d = -1.445 | reject H0 |
| Q2 | Which states deviate from the national late-delivery rate? | chi-square + BH (27 tests) | chi2 = 1621.3, p < 0.001 | cramers_v = 0.130 | reject H0 |
| Q3 | How are item price and freight value associated? | Pearson + Spearman | r = 0.414, rho = 0.434 | moderate | descriptive association |
| Q4 | How extreme are outlier orders by revenue, and do they matter? | IQR + modified z | 7812 outlier orders (7.86% of orders) | share of revenue 33.96% | descriptive |
| Q5 | Do repeat customers place higher-value orders than one-time buyers? | Welch + Mann-Whitney | diff -14.89 [-19.51, -9.51] BRL | cohen_d = -0.068 | reject H0 |
| Q6 | What does the delivery-time distribution look like — and which statistic should KPIs use? | D'Agostino + bootstrap median CI | median 10.22 [10.18, 10.26] days | skewness 3.83 | reject H0 (H0: normal) |

## Q1 — Are late deliveries associated with lower review scores?

**Method:** Welch t-test + Mann-Whitney U + two-sample bootstrap CI for the mean difference

**Why this method:** Review scores are 1-5 ordinal with unequal group sizes and variances. Welch avoids the equal-variance assumption, Mann-Whitney makes no distributional assumption at all, and the bootstrap CI quantifies the difference directly. Agreement between the two tests strengthens the conclusion; disagreement would flag skew or outliers as the driver.

**Assumptions:**

- independent observations within and between groups
- no extreme outliers in either group (check iqr_outlier_mask)
- approximate normality of group means — satisfied via CLT when each n is large; for small or strongly skewed samples use mann_whitney_u
- unequal variances allowed (this is Welch, not Student)
- reviews exist only for reviewed orders (selection into reviewing is not controlled)

**Observed results:**

- **late orders with a score:** 7,662
- **on-time orders with a score:** 88,168
- **mean score, late:** 2.565
- **mean score, on-time:** 4.294
- **mean difference (late - on-time), 95% CI:** -1.729 [-1.768, -1.693]

- Welch two-sample t-test [two-sided]: statistic = -89.4122, p < 1e-300 (underflow) -> reject H0 at alpha = 0.05, cohen_d = -1.445 (n = 7662 / 88168). Assumptions: independent observations within and between groups; no extreme outliers in either group (check iqr_outlier_mask); approximate normality of group means — satisfied via CLT when each n is large; for small or strongly skewed samples use mann_whitney_u; unequal variances allowed (this is Welch, not Student).
- Mann-Whitney U [two-sided]: statistic = 150742922.0000, p < 1e-300 (underflow) -> reject H0 at alpha = 0.05, rank_biserial_r = -0.554 (n = 7662 / 88168). Assumptions: independent observations; outcome at least ordinal; shapes of the two distributions are similar if interpreting the result as a median difference.

**Interpretation:** Late orders scored 1.729 points below on-time orders on average (95% bootstrap CI above). Read the effect size next to the p-value: with this sample size the p-value is guaranteed to be small — the CI width tells the business how large the association actually is.

**Limitations:** Observational: late orders concentrate in certain regions and carriers, and customers who bother reviewing may differ from those who do not. This quantifies an ASSOCIATION — it is not an estimate of the causal effect of lateness on satisfaction.

## Q2 — Which states deviate from the national late-delivery rate?

**Method:** Overall chi-square test of independence + 27 per-state 2x2 tests with Benjamini-Hochberg FDR correction

**Why this method:** Late rates are proportions over 27 states with very unequal order volumes. The overall chi-square first answers WHETHER rates differ anywhere; the per-state tests then localise it. BH controls the false discovery rate across those 27 tests — Bonferroni would be needlessly conservative at this n.

**Assumptions:**

- independent observations
- both variables categorical
- expected count >= 5 in at least 80% of cells
- per-state 2x2 tests assume expected counts >= 5 (checked per table)
- FDR correction assumes the tests are independent or positively dependent (reasonable across geographic regions)

**Observed results:**

- **national late rate, 95% Wilson CI:** 0.0811 (95% CI [0.0794, 0.0829], wilson_score)
- **states analysed:** 27
- **worst state:** AL (23.9%, n = 397)
- **FDR-significant, HIGHER than national:** AL (23.9%, adj p = 1.2e-29), MA (19.6%, adj p = 1.3e-28), PI (16.0%, adj p = 1.5e-09), CE (15.3%, adj p = 1.5e-20), SE (15.2%, adj p = 7.4e-06), BA (14.0%, adj p = 2.6e-35), RJ (13.5%, adj p = 2.4e-119), TO (12.8%, adj p = 0.01), PA (12.4%, adj p = 4.8e-06), ES (12.2%, adj p = 4.2e-11), MS (11.6%, adj p = 0.0018), PB (10.9%, adj p = 0.038), PE (10.9%, adj p = 0.00013), SC (9.8%, adj p = 0.00059)
- **FDR-significant, LOWER than national:** RO (2.9%, adj p = 0.0066), PR (5.0%, adj p = 9.1e-16), MG (5.6%, adj p = 3.1e-24), SP (5.9%, adj p = 4.9e-101), RS (7.1%, adj p = 0.013)

- Chi-square test of independence [two-sided]: statistic = 1621.3382, p < 1e-300 (underflow) -> reject H0 at alpha = 0.05, cramers_v = 0.130 (n = 96476). Assumptions: independent observations; both variables categorical; expected count >= 5 in at least 80% of cells.

**Interpretation:** The chi-square rejects the hypothesis that all states share one late rate, and BH correction identifies which states deviate after paying for 27 comparisons. Those states are candidates for operational investigation (carrier coverage, distance from distribution centres).

**Limitations:** The test localises WHERE rates differ, not WHY: distance, carrier mix, urban/rural split and warehouse locations are uncontrolled confounders. Association only — no causal claim about any state characteristic.

## Q3 — How are item price and freight value associated?

**Method:** Pearson AND Spearman correlation with p-values

**Why this method:** Pearson measures linear association and is sensitive to the strong right-skew of price; Spearman is rank-based and robust to skew and outliers. Reporting both turns their divergence into a diagnostic: if Spearman exceeds Pearson, the relationship is monotone but non-linear or outlier-driven.

**Assumptions:**

- independent observations (items within one order share freight patterns — treat n with caution)
- Pearson additionally assumes roughly linear association and no dominant outliers

**Observed results:**

- **pairs (complete observations):** 112,650
- **Pearson r:** 0.4142 (p < 0.001)
- **Spearman rho:** 0.4342 (p < 0.001)
- **Pearson strength band:** moderate
- **price distribution:** median 74.99, mean 120.65 BRL, skewness 7.92


**Interpretation:** Freight rises with price — but price is a proxy for product size and weight, which is the actual driver of shipping cost. The strength bands give the non-technical reader a magnitude; the p-values add little at this sample size.

**Limitations:** Classic confounding: product weight and dimensions cause both price and freight. Correlation CANNOT say that raising prices would raise freight, or vice versa. Association only.

## Q4 — How extreme are outlier orders by revenue, and do they matter?

**Method:** Tukey IQR fences + MAD-based modified z-scores

**Why this method:** Revenue is right-skewed: mean and standard deviation are themselves pulled by extreme values, so a robust scale (IQR, median/MAD) is required to define 'extreme' without circular reasoning. Two independent detectors that agree increase confidence in the flag count.

**Assumptions:**

- quartile-based fences describe the bulk of the distribution (true by construction: the middle 50% is never flagged)
- modified z uses the 3.5 cutoff (Iglewicz-Hoaglin) for a breakdown point of ~50%

**Observed results:**

- **total revenue:** 15,843,553.24 BRL
- **orders:** 99,441
- **revenue distribution:** mean 159.33, median 104.56, skewness 9.22
- **IQR-flagged outlier orders:** 7812 (7.86% of orders, 33.96% of revenue)
- **modified-z flagged (|z| > 3.5):** 6812
- **top 5 orders by revenue:** 13,664.08; 7,274.88; 6,929.31; 6,922.21; 6,726.66


**Interpretation:** The two detectors flag 7,812 orders (IQR) vs 6,812 (modified z): quartile-based and median/MAD-based scales cut the tail differently, so treat the exact count as approximate — both agree a small share of orders carries a disproportionate share of revenue (34.0% of revenue in 7.9% of orders). That matters for KPI design: the MEAN order value is sensitive to these rows, so dashboards and models should prefer median/quantiles or explicitly segment them.

**Limitations:** Extreme is not the same as wrong: these orders may be legitimate wholesale buyers or data artefacts. Flagging is not a judgement — investigate before excluding, and never drop rows silently.

## Q5 — Do repeat customers place higher-value orders than one-time buyers?

**Method:** Welch t-test + Mann-Whitney U + two-sample bootstrap CI on per-order revenue, grouped by customer_unique_id

**Why this method:** Person-level grouping REQUIRES customer_unique_id — customer_id is order-scoped and would treat every order as a different buyer. Revenue is heavily skewed, so the rank-based Mann-Whitney and the bootstrap CI keep the conclusion honest alongside Welch.

**Assumptions:**

- independent observations within and between groups
- no extreme outliers in either group (check iqr_outlier_mask)
- approximate normality of group means — satisfied via CLT when each n is large; for small or strongly skewed samples use mann_whitney_u
- unequal variances allowed (this is Welch, not Student)
- repeat status is measured over the whole 2016-2018 window (a customer is 'repeat' only after their second order)

**Observed results:**

- **orders from repeat persons:** 6,342
- **orders from one-time persons:** 93,099
- **mean revenue, repeat orders:** 145.39 BRL
- **mean revenue, one-time orders:** 160.28 BRL
- **mean difference (repeat - one-time), 95% CI:** -14.89 [-19.51, -9.51] BRL

- Welch two-sample t-test [two-sided]: statistic = -6.2237, p = 5.111e-10 -> reject H0 at alpha = 0.05, cohen_d = -0.068 (n = 6342 / 93099). Assumptions: independent observations within and between groups; no extreme outliers in either group (check iqr_outlier_mask); approximate normality of group means — satisfied via CLT when each n is large; for small or strongly skewed samples use mann_whitney_u; unequal variances allowed (this is Welch, not Student).
- Mann-Whitney U [two-sided]: statistic = 283289207.0000, p = 6.954e-08 -> reject H0 at alpha = 0.05, rank_biserial_r = -0.040 (n = 6342 / 93099). Assumptions: independent observations; outcome at least ordinal; shapes of the two distributions are similar if interpreting the result as a median difference.

**Interpretation:** The direction and size of the AOV gap between the two groups, with both a parametric and a rank-based test. Business use: retention programmes target the one-time group whose order value distribution is compared here.

**Limitations:** Survivorship and self-selection: customers are labelled 'repeat' only if they came back WITHIN the observation window, so early-period behaviour is misclassified, and loyal customers differ from one-time buyers in many uncontrolled ways. Association only — not the causal value of a retention campaign.

## Q6 — What does the delivery-time distribution look like — and which statistic should KPIs use?

**Method:** Descriptive summary + D'Agostino-Pearson normality test + bootstrap CI for the median + Student-t CI for the mean

**Why this method:** Delivery times are typically right-skewed. Formal normality testing plus skew/kurtosis quantifies the departure; comparing a bootstrap median CI with the t-based mean CI shows directly how much the mean is dragged by the tail — evidence for which number belongs on the executive dashboard.

**Assumptions:**

- independent observations
- n >= 20 for the K^2 approximation
- bootstrap assumes the sample represents the delivery process of 2016-2018 only

**Observed results:**

- **delivered orders:** 96,476
- **missing delivery days (kept out, ADR-011):** 0
- **mean:** 12.56 days (95% t CI [12.50, 12.62])
- **median:** 10.22 days (95% bootstrap CI [10.18, 10.26])
- **p90:** 23.10 days
- **shape:** skewness 3.83, excess kurtosis 39.31

- D'Agostino-Pearson normality test [two-sided]: statistic = 84064.7449, p < 1e-300 (underflow) -> reject H0 at alpha = 0.05 (n = 96476). Assumptions: independent observations; n >= 20 for the K^2 approximation.

**Interpretation:** Right-skewed with a long tail: the median with its bootstrap CI describes the typical order, p90 describes the bad days, and the mean sits above the median because extreme delays pull it up. KPI design should lead with median/p90, not mean.

**Limitations:** Delivered orders only — cancelled, unshipped and other structural-null orders are excluded by construction, so this distribution describes successful deliveries and cannot speak to fulfilment failures.

---

Regenerate with `uv run python -m nexus.stats.report`. Tests: `uv run pytest tests/unit/test_stats_report.py tests/integration/test_stats_report.py`.