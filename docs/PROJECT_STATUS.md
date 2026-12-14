# NEXUS — Project Status

> Rule 5: This document is updated after every completed milestone.
> Last updated: Phase 5 started — Task 5.1 inspection report approved; docs relocated (`PROJECT_STATUS.md` → `docs/`, ADRs → `docs/ARCHITECTURE_DECISIONS.md`)

## Current Phase

**Phase 5: Explainable AI and MLOps — in progress**
Current task: Task 5.2 (SHAP explainability) · Next: Task 5.3 (model evaluation reports)

## Completed Phases

| Phase | Status | Completed On |
|---|---|---|
| Phase 0: Planning & environment setup | **Complete** | 2026-12-10 |
| Phase 1: Dataset understanding and EDA | **Complete** | 2026-12-11 |
| Phase 2: PostgreSQL schema and ETL | **Complete** | 2026-12-12 |
| Phase 3: SQL analytics and Power BI | **Complete** | 2026-12-12 |
| Phase 4: Machine learning and statistics | **Complete** | 2026-12-14 |
| Phase 5: Explainability and model tracking | **In progress (Task 5.1 done)** | — |
| Phase 6: Prescriptive analytics | Not started | — |
| Phase 7: FastAPI backend and React frontend | Not started | — |
| Phase 8: RAG, Text-to-SQL, LangGraph | Not started | — |
| Phase 9: Neo4j knowledge graph | Not started | — |
| Phase 10: Testing, deployment, monitoring | Not started | — |
| Phase 11: Documentation and demonstration | Not started | — |

## Task Log

| Task | Status | Notes |
|---|---|---|
| 0.1 Workspace scaffolding | Completed | Commit 20ce346; uv + Python 3.11.16 verified |
| 0.2 Dependency installation | Completed | Data/ML/backend/notebook stack installed; all imports verified |
| 0.3 Dataset download & verification | Completed | 9/9 CSVs parsed; observed facts recorded below; 11 tests pass |
| 1.1 Data dictionary & grain/PK/FK analysis | Completed | `docs/data_dictionary.md` from observed profiler output; 25 tests pass |
| 1.2 Deep data quality profiling | Completed | `docs/data_quality_report.md`; structural nulls proven; 31 tests pass |
| 1.3 EDA notebooks | Completed | `notebooks/01_eda.ipynb` executed 8/8 cells; eda.py unit-tested; 37 tests pass |
| 2.1 PostgreSQL star schema DDL | Completed | `sql/ddl.sql` applied: raw 9 / staging 9 / analytics 8 tables, 10 FKs; 41 tests pass |
| 2.2 ETL pipeline | Completed | `python -m nexus.ingestion.etl`: raw 1,550,922 + staging 569,223 + analytics 467,986 rows; all 26 count assertions passed; 49 tests pass |
| 2.3 Pipeline hardening | Completed | `ops.etl_runs` audit log, `--layer` selective rerun, failure-path tests; 57 tests pass |
| 3.1 SQL analytics queries | Completed | 6 queries in `sql/analytics/` + `sql_runner.py`; all executed live (revenue total 15,843,553.24 reconciles); 68 tests pass |
| 3.2 Power BI dashboards | Completed | Generated `.pbip` (TMDL model + PBIR report): 6 tables, 16 DAX measures, 4 pages / 24 visuals; Gate A `succeeded` (0 errors), Gate B TE2 `PASSED` + BPA clean, Gate C opened in Desktop + 4 page screenshots verified; `powerbi/README.md` refresh guide; 79 tests pass |
| 4.1 Statistics foundation | Completed | `src/nexus/stats/` (descriptive/intervals/correlation/hypothesis): Welch+Mann-Whitney+χ²+Kruskal+ANOVA with effect sizes, Levene, D'Agostino, Wilson/t/bootstrap CIs, BH-FDR; every result carries assumptions + association-only notes; 48 unit + 6 warehouse tests; full suite **133 passed** (real run, 2026-12-13). Debug note: scipy `chi2_contingency` applies Yates correction on 2×2 (124.82 not 128) — documented in result notes |
| 4.2 Statistical analysis report | Completed | `src/nexus/stats/report.py` → `docs/statistical_analysis.md` (14,377 bytes, deterministic): 6 pre-registered business questions (late↔review: diff −1.729, d = −1.445; 27-state late rates + BH → 14 high/5 low; price↔freight r = 0.414; revenue outliers 7,812 orders = 34.0% of revenue; repeat AOV −14.89 BRL, d = −0.068; delivery median 10.22 [10.18, 10.26] vs mean 12.56, skew 3.83). Added `mean_difference_ci` (2-sample bootstrap). 21 unit + 9 report tests; full suite **155 passed**. Debug: report crashed on n<20 normality (guarded), Q2 test under-powered at n=6 (Yates zeroes χ² — test data fixed), p-value underflow printed as `p = 0` (now `p < 1e-300 (underflow)`), thousands-separator inconsistency |
| 4.3 Customer inactivity/churn prediction | Completed | `src/nexus/ml/churn.py`: snapshot 2018-06-01 + 60d horizon, leakage-safe features (purchase ≤ snapshot; delivery facts only if delivered ≤ snapshot), entity-disjoint chronological cohorts (26,666/17,295/33,847), 4 candidates (dummy/LR/RF/LightGBM), threshold on validation, selection by validation AP → **logistic_regression** (val AP 0.0156 vs base 0.0033; test AP 0.0086 vs base 0.0051, lift@5% 1.52). **Structural finding: reorder base rate < 1% in every cohort** (96.6% of Olist orders are first orders — 96,096/99,441) so this is a rare-event problem; inactive-targeting lift ≈ 1.0 (undiscriminating). Artefacts: `models/churn_model.joblib` + `models/churn_metrics.json`. 14 unit + 9 integration tests; full suite **178 passed** (real run, 2026-12-13). Debug: metrics had positive-class polarity inverted (scored is_inactive → baseline AP 0.995 meaningless), log mislabelled rate, threshold grid floor at 0.01 produced boundary solutions (now per-mille grid) |
| 4.4 RFM customer segmentation | Completed | `src/nexus/ml/rfm.py`: same snapshot/loader/labels as 4.3 (population 77,808 proven identical; overall reorders **317 = 4.3's 89+57+171**), tie-safe fixed-bin rank-percentile RFM scores (qcut would crash on degenerate F), R raw + F/M log1p + StandardScaler, K selection k=2..10 by seeded 5k-subsample silhouette + CH/DB → **k = 2 decisively (silhouette 0.713 vs 0.396 at k=3): the split is exactly one-time (75,435) vs repeat (2,373) buyers**, deterministic population-median names, external validation vs 60-day outcome: reorder 0.38% vs 1.35% (3.5×), χ² = 51.06, p = 8.96e-13, **Cramér's V = 0.026 — significant but tiny**. Artefacts: `models/rfm_model.joblib`, `models/rfm_segments.json`, `docs/rfm_segmentation.md`. 14 unit + 8 integration tests; full suite **200 passed** (real run, 2026-12-14). Debug: `TestResult.verdict/significant` are properties — `asdict` dropped them (KeyError in report render; now added explicitly + regression test), tuple fields broke JSON round-trip equality (now lists) |
| 4.5 Sales/demand forecasting | Completed | `src/nexus/ml/forecast.py`: daily order counts, **window from data-derived rules re-verified every run** (start = first month ≥100 orders/day: 2017-05 = 119.4 vs 2017-04 = 80.1 excluded; end = last day ≥100: 2018-08-23 = 144 vs next day 99 = extraction cliff) → 480 days / 91,055 orders, chronological **360/60/60** splits, **walk-forward one-day-ahead protocol** (all six candidates see observed actuals through t−1, same information set), leakage contract (lags + rolling windows shifted to end at t−1; future-mutation test proves past features frozen), 18 features, MASE scale 36.55 (train-only anchor). Selection by validation MAE → **ridge** (val 26.68 / **test 27.82, MASE 0.761, bias −0.65**); Holt-Winters second (test 29.10, MASE 0.796). **Baseline finding: `naive_last` (test MASE 1.038) beats `seasonal_naive` (1.446)** — day-to-day level persistence carries this series more than weekly seasonality; lightgbm over-forecast badly (test bias +12.35) and loses even to naive_last. Artefacts: `models/forecast_model.joblib`, `models/forecast_metrics.json`, `docs/demand_forecasting.md`. 18 unit + 11 integration tests; full suite **229 passed** (real run, 2026-12-14; pipeline executed twice with byte-identical metrics, plus independent SQL re-count of the window = 91,055). Debug: **pandas index-alignment bug in `mase_scale`** (`iloc[m:] - iloc[:-m]` subtracts Series with different indexes → all zeros → would raise "scale is zero" on every series; caught by unit test before the CLI ever ran, now numpy), `KeyError: end_day` (evidence key the report referenced but `assert_window_rules` never returned; regression assertion added), `statsmodels.exceptions` doesn't exist (→ `statsmodels.tools.sm_exceptions`), `DatetimeIndex.weekday` deprecation, my own test errors (sMAPE expected value halved the numerator, single-day fixture couldn't move a monthly mean, LightGBM "2× ridge" claim exaggerated → actual 1.7×, honest fix 1.5× + loses-to-naive) |
| 4.6 Customer lifetime value prediction | Completed | `src/nexus/ml/clv.py`: **two-part (hurdle) model** — score = P(reorder) × E[revenue \| reorder] = E[revenue], because the target is 99.59% zeros (317 of 77,808 reorder; 316 generate revenue, **exactly 1 at 0 BRL**; window revenue 52,079.18 BRL). Reuses 4.3's temporal contract imported (population 77,808, positives **317 = 89+57+171** proven by test + independent SQL). Part 1 reproduces 4.3 **bit-for-bit** vs `churn_metrics.json` (logistic_regression, val AP 0.0156, test AP 0.0086, lift@5% 1.52). Part 2 by validation MAE → **lightgbm_value** (val 105.68 vs baseline 111.35; test 104.15 vs 107.40) — but paired improvement CI **[−3.50, +10.37] spans 0 → not distinguishable from the baseline** (reported, not hidden). **Calibration:** class-weighted raw p̂ mean 0.5436 vs base 0.0051 (~107× level error) → Platt on validation logits, strictly monotone (rank-invariance enforced at apply time) → score ratio 85.15 → 0.574, all ranking metrics unchanged. **Honest negative:** combined score Spearman −0.0063, top-decile 10.6% (1.06× the 10% anchor) — decomposition p alone +0.0096, v alone −0.0131: the value model beats baseline on MAE yet cannot order test customers. Artefacts: `models/clv_model.joblib`, `models/clv_metrics.json`, `docs/customer_lifetime_value.md`. 24 unit + 13 integration tests; full suite **266 passed** (real run, 2026-12-14; two executions byte-identical, cross-task anchor bit-for-bit). Debug: my own test errors (misread `label_end` as a calendar day — it is a midnight instant per ADR-023, so noon-on-07-31 is correctly excluded; inverted-component decile expectation wrong — zeros rank above −50; Platt determinism test drew labels independent of p̂ → the monotone guard **correctly** refused the rank-inverting fit), ruff F841 unused variable |
| 5.1 ML inspection & status report | Completed | Read-only audit per continuation prompt: repo structure, 4 ML modules (train/inference pipelines), 4 joblib artefacts (contents enumerated), 4 metrics JSONs (heterogeneous schemas noted), SHAP compatibility matrix (3 compatible: logistic→LinearExplainer, LGBM→TreeExplainer, ridge→LinearExplainer; Platt = N/A by design; **RFM KMeans not SHAP-able** → distance-contribution analogue), MLflow/evidently NOT installed (ADR-007 deferral intact), 5 corrections proposed and approved (Phase 4 uncommitted → commit; status doc → `docs/`; ADRs → `docs/ARCHITECTURE_DECISIONS.md`; metrics schemas stay untouched (Rule 12); no inference loader yet → Phase 5/7). No code written |

## Files Created

- `README.md`
- `docs/PROJECT_STATUS.md`
- `docs/ARCHITECTURE_DECISIONS.md` (extracted ADR-001…027, continuation-prompt compliance)
- `.gitignore`
- `.env.example`
- `pyproject.toml`
- `src/nexus/` package skeleton
- Directory tree (data/, notebooks/, sql/, powerbi/, tests/, docs/, pipelines/, docker/, .github/)

## Files Modified

- None yet

## Dependencies

Installed via `uv add` (2026-12-10), all import-verified:

| Group | Packages (key versions) | Used by |
|---|---|---|
| Data engineering | pandas 3.1.2, numpy 2.4.6, sqlalchemy 2.1.10, psycopg 3.3.10, pydantic-settings 2.16.4 | Modules A, B |
| Data science | scipy 1.17.1, statsmodels 0.15.0, scikit-learn 1.9.1, xgboost 3.2.0, lightgbm 4.7.0, shap 0.51.0 | Modules C, E, G |
| Backend | fastapi 0.166.0, uvicorn 0.56.0, pydantic 2.14.4 | Module J |
| Notebooks | jupyter 1.1.1, ipykernel 7.4.0 | Phase 1 EDA |
| Dev tools | pytest 9.2.0, ruff 0.17.6 (dependency-groups) | Testing, linting |

Deferred: airflow (Phase 2, Docker), mlflow/evidently (Phase 5/10), langgraph/pgvector (Phase 8), neo4j (Phase 9), aws (Phase 10).

Python pinned to **3.11** via `pyproject.toml` (managed by uv).

**Note:** pandas 3.x is a major release (CoW default, stricter dtypes). If Phase 1 surfaces API breaks, we pin `pandas<3` deliberately (ADR to be recorded then if it happens).

## Database Schema

**Live** in PostgreSQL 18, database `nexus` (owner `nexus_admin`; read-only role `nexus_readonly` for Phase 8). Applied via `sql/ddl.sql` (destructive reset script).

| Schema | Tables | Contents |
|---|---|---|
| `raw` | 9 | Typed CSV landing (typos preserved, no PK on reviews/geolocation — observed) |
| `staging` | 9 | Cleaned: order flags, review dedup (latest/order), ZIP centroids, DQ flags |
| `analytics` | 8 | `dim_date`, `dim_customer`, `dim_product`, `dim_seller`, `dim_zip` + `fact_order_items` (line), `fact_orders` (order), `fact_payments` (transaction) — 10 FKs |
| `ops` | 1 | `etl_runs` audit log (running/success/failed + counts jsonb + error); never truncated by ETL |

**Loaded 2026-12-11 via `python -m nexus.ingestion.etl`** (all count assertions passed):
raw 1,550,922 rows · staging 569,223 rows · analytics 467,986 rows.
Verified: 775 item-less orders present, 7,827 late flags, revenue 15,843,553.24 BRL (matches EDA exactly).

Credentials in `.env` (gitignored, verified via `git check-ignore`).

## Raw Dataset Inventory (observed 2026-12-10, `data/raw/`)

All 9 CSVs parse. Facts below are **observed**, not assumed (verified by `uv run python -m nexus.ingestion.dataset_check`):

| File | Rows | Cols | Dup rows | Missing cells |
|---|---|---|---|---|
| olist_customers_dataset.csv | 99,441 | 5 | 0 | 0 |
| olist_orders_dataset.csv | 99,441 | 8 | 0 | 4,908 |
| olist_order_items_dataset.csv | 112,650 | 7 | 0 | 0 |
| olist_order_payments_dataset.csv | 103,886 | 5 | 0 | 0 |
| olist_order_reviews_dataset.csv | 99,224 | 7 | 0 | 145,903 |
| olist_products_dataset.csv | 32,951 | 9 | 0 | 2,448 |
| olist_sellers_dataset.csv | 3,095 | 4 | 0 | 0 |
| olist_geolocation_dataset.csv | 1,000,163 | 5 | **261,831** | 0 |
| product_category_name_translation.csv | 71 | 2 | 0 | 0 |

Known quality issues observed (to be analyzed in Phase 1, not fixed yet):
- Geolocation: 261,831 duplicate rows
- Reviews: 145,903 missing cells (title/message fields expected sparse)
- Orders: 4,908 missing cells (timestamp fields — likely cancelled/unshipped orders)
- Products: 2,448 missing cells (category name + dimensions)
- No `olist_order_category_name_translation.csv` exists — actual file is `product_category_name_translation.csv`

## Files Created (Phase 1–2)

- `src/nexus/ingestion/dataset_check.py` — reusable raw CSV verification script
- `src/nexus/ingestion/profile_dataset.py` — empirical PK/FK/grain profiler
- `src/nexus/ingestion/quality_profile.py` — structural missingness, date invariants, money reconciliation, IQR scan
- `src/nexus/analytics/eda.py` — EDA computations (revenue, customers, delivery, correlations)
- `src/nexus/db/connection.py` — engine factory (read-write + read-only) from .env
- `notebooks/01_eda.ipynb` — executed EDA notebook (8/8 cells, outputs committed as evidence)
- `sql/ddl.sql` — three-layer DDL (raw/staging/analytics), idempotent reset, grants
- `docs/data_dictionary.md` — Phase 1.1 deliverable (all observed facts)
- `docs/data_quality_report.md` — Phase 1.2 deliverable (cleaning decisions table for Phase 2)
- `tests/unit/test_dataset_check.py` — 6 unit tests (fixtures, no real data)
- `tests/unit/test_profile_dataset.py` — 7 unit tests for key/FK checks
- `tests/unit/test_quality_profile.py` — 6 unit tests for quality checks
- `tests/unit/test_eda.py` — 6 unit tests for EDA functions
- `tests/unit/test_etl_cli.py` — 4 unit tests for ETL CLI parsing
- `src/nexus/ingestion/etl_raw.py` — CSV → raw via psycopg COPY + count assertions
- `src/nexus/ingestion/etl_staging.py` — cleaning SQL (flags, review dedup, ZIP centroids)
- `src/nexus/ingestion/etl_analytics.py` — star-schema load (dims → facts)
- `src/nexus/ingestion/etl.py` — orchestrator CLI: `uv run python -m nexus.ingestion.etl`
- `tests/integration/test_db_schema.py` — 4 live-DB tests (tables, FKs, readonly enforcement)
- `tests/integration/test_etl_pipeline.py` — 8 tests: counts + 775 itemless + 7,827 late + revenue match
- `tests/data_validation/test_raw_dataset.py` — 5 tests encoding observed dataset facts
- `tests/data_validation/test_key_profile.py` — 7 tests proving data-dictionary claims

## Files Created (Phase 3, Task 3.1)

- `sql/analytics/01_revenue_trends.sql` — monthly revenue/orders/AOV, MoM growth, cumulative; zero-filled from `dim_date`
- `sql/analytics/02_customer_retention_cohorts.sql` — cohort × months_since retention matrix (month 0 = 100% invariant)
- `sql/analytics/03_delivery_kpis_by_state.sql` — late rate, avg/median/p90 days per state + ROLLUP 'ALL' row
- `sql/analytics/04_seller_scorecard.sql` — per-seller volume/revenue/review avg, `rank()` + `ntile(5)` quintiles
- `sql/analytics/05_category_performance.sql` — category revenue Pareto (share + cumulative share)
- `sql/analytics/06_monthly_csat.sql` — monthly avg review score, detractor/promoter %
- `src/nexus/analytics/sql_runner.py` — `load_query` / `run_query` / `run_all` (files → pandas DataFrames)
- `tests/integration/test_sql_analytics.py` — 11 live-DB tests asserting observed Phase 1 facts + construction invariants

## Files Created (Phase 3, Task 3.2)

- `powerbi/build_pbip.py` — deterministic generator for the whole pbip (model + report + self-checks)
- `powerbi/nexus.pbip` + `powerbi/nexus.SemanticModel/` — TMDL: 6 tables (one per reporting view), 16 single-line DAX measures, PostgreSQL M partitions (no credentials embedded)
- `powerbi/nexus.Report/` — PBIR: 4 pages (`executive_overview`, `customers_retention`, `delivery_logistics`, `sellers_categories`), 24 visuals, CY24SU10 base theme
- `powerbi/README.md` — lean open / first-refresh / verify / regenerate / gates guide
- `powerbi/assets/CY24SU10.json` — base theme source (copied into the report at build)
- `powerbi/tools/te-check.cs` — Gate B validation script (empty/duplicate/cyclic measures)
- `tests/unit/test_pbip_build.py` — 6 tests: files, JSON parse, TMDL hygiene, name consistency, no credentials, artifact wiring
- `src/nexus/analytics/deploy_views.py` — creates `reporting.v_*` views from `sql/analytics/*.sql` (CLI: `uv run python -m nexus.analytics.deploy_views`)
- `tests/unit/test_deploy_views.py` — 4 unit tests; `test_sql_analytics.py` grew to 12 tests (views must match query output)
- `sql/analytics/06_monthly_csat.sql` — added `month_start` date axis for the CSAT chart

## Files Created (Phase 4, Task 4.1)

- `src/nexus/stats/__init__.py` — public exports + interpretation contract (association-only, effect sizes always, no imputation)
- `src/nexus/stats/descriptive.py` — `clean_numeric` (shared NaN policy), `describe()`, `iqr_outlier_mask()`, `modified_z_scores()` (MAD)
- `src/nexus/stats/intervals.py` — `mean_ci()` (Student-t), `proportion_ci()` (Wilson via statsmodels), `bootstrap_ci()` (percentile, seeded, looped for O(n) memory)
- `src/nexus/stats/correlation.py` — pairwise Pearson/Spearman with p-value, n, strength bands; square matrix variant
- `src/nexus/stats/hypothesis.py` — `TestResult` (statistic/p-value/effect size/assumptions/notes/summary), Welch t, Mann-Whitney, χ² (Yates on 2×2), Kruskal-Wallis, one-way ANOVA, Levene (Brown-Forsythe), D'Agostino normality, Benjamini-Hochberg FDR
- `tests/unit/test_stats_descriptive.py` (11), `test_stats_intervals.py` (9), `test_stats_correlation.py` (8), `test_stats_hypothesis.py` (20) — synthetic data, hand-computed expectations, no DB
- `tests/integration/test_stats_warehouse.py` (6) — live warehouse: 96,476 delivered / 7,827 late / median 10.22 / 27 states, Welch self-consistency, Wilson CI, χ²+BH across states, bootstrap median CI

## Files Created (Phase 4, Task 4.2)

- `src/nexus/stats/report.py` — 6 pre-registered question functions (pure over DataFrames) + `load_frames` (2 SQL queries) + `render_markdown` + `run_report` CLI (`uv run python -m nexus.stats.report`); deterministic output (seeded bootstraps, no timestamp); literal-`nan` guard raises before writing
- `docs/statistical_analysis.md` — generated deliverable (14,377 bytes): summary table + per-question method/why/assumptions/results/interpretation/limitations
- `tests/unit/test_stats_report.py` (12) — synthetic frames, hand-computed expectations (exact IQR outlier count, repeat-person grouping, direction guarantees)
- `tests/integration/test_stats_report.py` (9) — live anchors: 99,441 orders / 112,650 items / 96,476 delivered / 27 states / revenue 15,843,553.24 / SQL-vs-Python count consistency / contract checks

## Files Modified (Phase 4, Task 4.2)

- `src/nexus/stats/intervals.py` — added `mean_difference_ci` (two-sample percentile bootstrap; CI on the difference, not eyeballed group CIs)
- `src/nexus/stats/__init__.py` — exported `mean_difference_ci`
- `src/nexus/stats/hypothesis.py` — `TestResult.summary()` renders p-value underflow as `p < 1e-300 (underflow)` instead of `p = 0`
- `tests/unit/test_stats_intervals.py` — +3 tests for `mean_difference_ci`
- `tests/unit/test_stats_hypothesis.py` — +1 test for underflow formatting

## Files Created (Phase 4, Task 4.3)

- `src/nexus/ml/churn.py` — `ChurnConfig` (all temporal knobs + midnight-instant semantics), SQL loaders, `build_features` / `build_labels` (leakage contract in module docstring, unit-tested rule by rule), `split_cohorts` (entity-disjoint + chronological assertions), `build_matrix` (train-fitted state categories + medians), 4 candidates, `choose_threshold` (validation-only, 0.001 grid), `evaluate_candidate` (AP/ROC-AUC/F1/precision/recall/balanced accuracy/CM + precision@5% & lift@5% for both reorder and inactive views), `run_churn_task` CLI (`uv run python -m nexus.ml.churn`)
- `models/churn_model.joblib` — best model (logistic_regression) + feature names + train-fitted preprocessing state + threshold + config (gitignored, regenerable)
- `models/churn_metrics.json` — metrics for every candidate on both splits + cohort anchors + rare-event note (tracked: evidence)
- `tests/unit/test_ml_churn.py` (14) — synthetic frames with hand-computed leakage expectations (post-snapshot orders excluded, delivery-after-snapshot facts excluded, horizon-only labels, train-only state categories/medians, cohort disjointness, threshold grid, P@K, polarity-free metric helpers)
- `tests/integration/test_ml_churn.py` (9) — live anchors: cohorts 26,666/17,295/33,847 with 89/57/171 positives, base rates < 1%, baseline AP == base rate (polarity regression guard), validation-only selection, threshold frozen from validation, joblib/JSON self-consistency

## Files Modified (Phase 4, Task 4.3)

- None (first ML task; `src/nexus/ml/__init__.py` existed as an empty placeholder)

## Files Created (Phase 4, Task 4.4)

- `src/nexus/ml/rfm.py` — `RFMConfig`, `build_rfm` (snapshot-filtered, sorted for seeded reproducibility), `quintile_scores` (tie-safe fixed percentile bins), `rfm_scores`, `rfm_matrix` (R raw + F/M log1p + StandardScaler fitted on full population by design), `select_k` (seeded 5k-subsample silhouette + CH + DB + inertia), `best_k` (ties → smaller k), `fit_segments`, `profile_segments` (population-median rule names), `validate_against_churn` (reuses 4.3 labels + `nexus.stats` Wilson/χ²), `run_rfm_task` CLI (`uv run python -m nexus.ml.rfm`), `render_markdown` (deterministic, no timestamp, literal-nan guard)
- `models/rfm_model.joblib` — KMeans + scaler + selection metadata (gitignored, regenerable)
- `models/rfm_segments.json` — k table, degeneracy stats, segment profiles, validation with full TestResult (tracked: evidence)
- `docs/rfm_segmentation.md` — generated report: frequency degeneracy, k-selection table, segment table, validation with CIs + assumptions, limitations
- `tests/unit/test_ml_rfm.py` (14) — leakage (post-snapshot orders excluded), empty-population guard, score direction/ties/constant-dimension, matrix determinism + standardisation, log1p tail compression, select_k determinism + inertia monotonicity, blob test proving k=3 recovery, tie → smaller k, seeded fit, hand-computed naming rules, validation alignment with χ²=0/p=1 on a balanced table + verdict regression guard
- `tests/integration/test_ml_rfm.py` (8) — live anchors: 77,808 customers / 80,450 orders / F-degeneracy {3: 75,435, 5: 2,373} / k=2 (0.7126 vs 0.3960) / segment medians and names / **317 reorders = Task 4.3's 89+57+171** / χ² 51.06, p 8.958e-13, V 0.026 / artefact round-trip + report purity

## Files Modified (Phase 4, Task 4.4)

- None (self-contained; imports the Task 4.3 temporal contract instead of duplicating it)

## Files Created (Phase 4, Task 4.5)

- `src/nexus/ml/forecast.py` — `ForecastConfig` (window rules + split date properties), `load_daily_counts` (whole history, no date filter so rules re-verify), `_monthly_means` (empty months count as 0), `assert_window_rules` (fail-fast evidence: prior/start month means, end-day vs next-day counts), `build_series` (zero-filled calendar), `build_features` (leakage contract: lags 1–28, roll mean/std shifted by 1, dow one-hots, day-of-month; warm-up feeds features only), `split_dates` (contiguous chronological guard), `baseline_forecasts` (naive / seasonal naive / trailing mean-7, all `shift(1)`-safe), `holt_winters_forecasts` (refit each day on observed history through t−1), `candidate_models` (Ridge inside a train-fitted StandardScaler Pipeline + seeded LGBM, pre-registered hyper-parameters), `mase_scale` (train-only seasonal-naive MAE, numpy subtraction), `evaluate_forecasts` (MAE/RMSE/sMAPE/MASE/bias), `select_best` (validation MAE, ties → declaration order), `run_forecast_task` CLI (`uv run python -m nexus.ml.forecast`), `render_markdown` (deterministic, no timestamp, nan/None refusal), `format_comparison`
- `models/forecast_model.joblib` — winning model + feature names + config + MASE scale (gitignored, regenerable)
- `models/forecast_metrics.json` — window evidence, series/splits/features, all six candidates ×2 splits, limitations (tracked: evidence)
- `docs/demand_forecasting.md` — generated report: window-rule evidence, splits, leakage contract, validation + test tables, interpretation (incl. baseline-ordering finding), limitations
- `tests/unit/test_ml_forecast.py` (18) — zero-fill + warm-up, window-rule pass/fail (early-qualifying start, still-busy end), NaN-free features, hand-computed rolling ends at t−1, **future-mutation leakage test** (past features frozen), calendar features, split contiguity/size/inverted-bounds guard, baselines use only history, **MASE train-only proof** (structural break after train would change a full-series scale), hand-computed MAE/RMSE/sMAPE/MASE/bias, shape-mismatch guard, tie → first-declared, unfitted-scaler check
- `tests/integration/test_ml_forecast.py` (11) — live anchors: window evidence (80.1→119.4, 144→99), series 480d/91,055 orders/mean 189.7/range 35–1176, **independent SQL re-count of the window**, split bounds 360/60/60 summing to 480, 18-feature contract, selection = argmin validation MAE, all six candidate metrics, baseline story (only ridge+HW have MASE<1; naive beats seasonal; lgbm bias +12.35), artefact round-trip + report purity, report protocol content, **second full execution reproduces every number**

## Files Modified (Phase 4, Task 4.5)

- None (self-contained; reuses `MODELS_DIR` from Task 4.3)

## Files Created (Phase 4, Task 4.6)

- `src/nexus/ml/clv.py` — `build_revenue_labels` (identical `(snapshot, label_end]` window as 4.3's labels; zero-revenue orders kept so the 0-BRL reorderer averages in), `hurdle_scores` (product identity + shape/range/finite guards), `predict_value` (clip-at-zero everywhere so part-2 metrics and the score use the same numbers), `value_candidates` (mean/ridge/lightgbm pre-registered, baseline declared first → wins ties), `evaluate_value`, `select_value_model` (min validation MAE), `assign_deciles` (stable sort — tie-deterministic), `decile_table`, `evaluate_combined` (+ optional per-component decomposition), `fit_platt_calibrator` / `apply_platt_calibrator` (logit → scaler → sigmoid; **rank-inversion refused at apply time**), `run_clv_task` CLI (`uv run python -m nexus.ml.clv`), `render_markdown` (deterministic, no timestamp, literal-nan/None refusal), `format_comparison`
- `models/clv_model.joblib` — both parts + Platt calibrator + train-fitted preprocessing state + config (gitignored, regenerable)
- `models/clv_metrics.json` — population/cohorts, part-1 candidates (identical to 4.3), part-2 metrics + bootstrap CIs + paired improvement, calibration before/after, combined score + component decomposition + deciles, limitations (tracked: evidence)
- `docs/customer_lifetime_value.md` — generated report: hurdle rationale, data anchors, part-1/part-2 tables, effect-size line with the spanning-zero CI, component decomposition, calibration story, decile capture, limitations
- `tests/unit/test_ml_clv.py` (24) — window semantics incl. midnight-instant `label_end` (ADR-023: noon on 07-31 correctly excluded), new-customer exclusion, 0-BRL reorderer, revenue-vs-relabel subset identity, hurdle guards, clip + non-finite refusal, pre-registered candidates/baseline-first, hand-computed value metrics, selection ties, hand-computed deciles/combined, component decomposition (perfect/inverse), Platt monotonicity + rank invariance + determinism + bad-input guards + **rank-inversion refusal**
- `tests/integration/test_ml_clv.py` (13) — live anchors: population 77,808 / 317 / 316 / 1 / 52,079.18 BRL, cohort partition sums, **independent SQL re-count of eligibility/positives/revenue**, part-1 selection + all candidate APs, **bit-for-bit cross-check against `models/churn_metrics.json`**, part-2 anchors + CI spanning 0, calibration anchors (raw 0.5436 → 0.0037 vs base 0.0051; ratio 85.15 → 0.574), combined/decomposition/decile anchors, artefact round-trip + report purity, **second full execution byte-identical**

## Files Modified (Phase 4, Task 4.6)

- `src/nexus/ml/churn.py` — one factual docstring fix in `candidate_models`: claimed "~10% minority base rate" (actual ~0.4%: 89 reorderers in 26,666 training rows)

## Pending Tasks

- [x] Task 0.1: verify scaffolding (uv sync, git init, commit)
- [x] Task 0.2: install full dependency stack
- [x] Task 0.3: download and verify Olist dataset

### Phase 1
- [x] Task 1.1: data dictionary + grain/PK/FK analysis (`docs/data_dictionary.md`)
- [x] Task 1.2: deep data quality profiling (`docs/data_quality_report.md`)
- [x] Task 1.3: EDA notebooks (`notebooks/01_eda.ipynb`, executed)

### Phase 2
- [x] Task 2.1: PostgreSQL star schema design (DDL)
- [x] Task 2.2: ETL pipeline (raw → staging → analytics layers)
- [x] Task 2.3: ETL tests + pipeline logging + safe reruns

### Phase 3
- [x] Task 3.1: SQL analytics queries (`sql/analytics/` — revenue, customers, delivery, sellers with business meanings)
- [x] Task 3.2: Power BI dashboards (4 reports as generated `.pbip` + refresh guide)

### Phase 4
- [x] Task 4.1: statistics foundation (`src/nexus/stats/` — descriptive, CIs, correlation, tests + effect sizes; 133 tests pass)
- [x] Task 4.2: apply statistics to business questions → `docs/statistical_analysis.md` (6 questions, real numbers; 155 tests pass)
- [x] Task 4.3: customer inactivity/churn prediction (`src/nexus/ml/churn.py`; rare-event finding: <1% reorder rate; 178 tests pass)
- [x] Task 4.4: RFM customer segmentation (`src/nexus/ml/rfm.py`; k=2 = one-time vs repeat split, V=0.026; 200 tests pass)
- [x] Task 4.5: sales/demand forecasting (`src/nexus/ml/forecast.py`; walk-forward protocol, ridge val MAE 26.68 / test 27.82, MASE 0.761; 229 tests pass)
- [x] Task 4.6: customer lifetime value prediction (`src/nexus/ml/clv.py`; hurdle model, part 1 = 4.3 bit-for-bit, honest negative: score Spearman −0.0063 ≈ chance, MAE edge CI spans 0; 266 tests pass)

### Phase 5
- [x] Task 5.1: inspect repo + ML modules + artefacts + SHAP/MLflow readiness → status report approved (2026-12-14; corrections approved: Phase 4 commit, status doc → `docs/`, ADRs → `docs/ARCHITECTURE_DECISIONS.md`)
- [ ] Task 5.2: SHAP explainability (`src/nexus/explainability/` — global + local, all models)
- [ ] Task 5.3: model evaluation reports (read-only aggregation of the 4 metrics JSONs)
- [ ] Task 5.4: MLflow experiment tracking (params/metrics/artifacts; dependency approval required)
- [ ] Task 5.5: model version management + comparison
- [ ] Task 5.6: training/inference workflow documentation

## Known Issues

- None yet

## Important Architectural Decisions

The full ADR table (**ADR-001 … ADR-027**) lives in [docs/ARCHITECTURE_DECISIONS.md](ARCHITECTURE_DECISIONS.md) — single source of truth; append new ADRs there.
