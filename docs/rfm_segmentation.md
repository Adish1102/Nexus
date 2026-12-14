# NEXUS — RFM Customer Segmentation

**Module E, Task 4.4** — generated from the live PostgreSQL warehouse by `uv run python -m nexus.ml.rfm`.

**Snapshot:** 2018-06-01 (midnight instant; features use only orders purchased at or before it — same contract as the churn model, Task 4.3).

**Population:** 77,808 customers, 80,450 orders.

**How to read this report:**

- Segments are **descriptive groups**, not causes — belonging to a segment does not cause the observed behaviour.
- The validation below is an **association** between segment membership and a later 60-day outcome.
- Cluster names are rule-derived from population medians (Recent/Lapsed × High/Low-value), never hand-tuned.

## Frequency degeneracy (property of the data)

- 97.0% of customers have exactly ONE order before the snapshot (2,373 have ≥ 2).
- Quintile scores therefore collapse on F — fixed percentile bins keep ties identical instead of crashing:

| F score | customers |
|---|---|
| 3 | 75,435 |
| 5 | 2,373 |

Consequence: **clusters are driven by recency and monetary value**; frequency contributes only the one-time/repeat split.

## Choosing k

Seeded silhouette on a 5,000-row subsample (the same rows score every k); ties resolve to the smaller k.

| k | silhouette | Calinski-Harabasz | Davies-Bouldin | inertia |
|---|---|---|---|---|
| 2 | 0.7126 | 36611.8 | 0.4687 | 158732.2 | ← chosen
| 3 | 0.3960 | 48665.7 | 0.8511 | 103699.8 |
| 4 | 0.3720 | 54668.4 | 0.7818 | 75106.7 |
| 5 | 0.3828 | 53690.1 | 0.6898 | 62076.3 |
| 6 | 0.3616 | 55051.5 | 0.7663 | 51439.5 |
| 7 | 0.3469 | 55735.1 | 0.8213 | 44056.9 |
| 8 | 0.3597 | 57641.0 | 0.7193 | 37733.4 |
| 9 | 0.3603 | 57324.6 | 0.7403 | 33856.7 |
| 10 | 0.3533 | 58441.5 | 0.7483 | 30077.9 |

**Chosen: k = 2** — highest mean silhouette (0.7126) under `highest mean silhouette on the seeded subsample; ties -> smaller k`.

## Segments

| # | Name | customers | share | median R (days) | median F | median M (BRL) | revenue share | repeat share |
|---|---|---|---|---|---|---|---|---|
| 0 | Recent · Low-value | 75,435 | 97.0% | 178 | 1 | 104.42 | 94.3% | 0.0% |
| 1 | Recent · High-value · Repeat-heavy | 2,373 | 3.0% | 161 | 2 | 221.93 | 5.7% | 100.0% |

## Validation against the 60-day reorder outcome

Task 4.3's label (same snapshot, same horizon) is used as an **external** check: do segments differ in who reorders?

| # | customers | reorders | rate | 95% Wilson CI |
|---|---|---|---|---|
| 0 | 75,435 | 285 | 0.38% | [0.34%, 0.42%] |
| 1 | 2,373 | 32 | 1.35% | [0.96%, 1.90%] |

Overall: 317 / 77,808 reorders (0.41%).

- Chi-square test of independence [two-sided]: statistic = 51.0602, p = 8.958e-13 → reject H0 at alpha = 0.05, cramers_v = 0.026
- Assumptions: independent observations; both variables categorical; expected count >= 5 in at least 80% of cells
- **Association, not a causal effect** — segments describe who reordered, they do not make anyone reorder.

## Limitations

- descriptive segmentation: associations only, no causal claim
- frequency dimension is degenerate (~97% single-order customers) — clusters are driven by recency and monetary value
- history truncated at the snapshot; segments describe that population only, not later customers
- scaler fitted on the full population by design (unsupervised, no held-out split); the validation outcome never enters features
- validation window is 60 days (Task 4.3's horizon); long-term segment stability is not assessed
- single marketplace, 2016-2018 — not current market conditions
