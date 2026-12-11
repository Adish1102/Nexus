# NEXUS — Project Status

> Rule 5: This document is updated after every completed milestone.
> Last updated: Phase 3, Task 3.2 completed — Power BI pbip delivered (4 dashboards)

## Current Phase

**Phase 3: SQL analytics and Power BI — complete**
Next: Phase 4 (Machine learning and statistics)

## Completed Phases

| Phase | Status | Completed On |
|---|---|---|
| Phase 0: Planning & environment setup | **Complete** | 2026-12-10 |
| Phase 1: Dataset understanding and EDA | **Complete** | 2026-12-11 |
| Phase 2: PostgreSQL schema and ETL | **Complete** | 2026-12-12 |
| Phase 3: SQL analytics and Power BI | **Complete** | 2026-12-12 |
| Phase 4: Machine learning and statistics | Not started | — |
| Phase 5: Explainability and model tracking | Not started | — |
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

## Files Created

- `README.md`
- `PROJECT_STATUS.md`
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

## Known Issues

- None yet

## Important Architectural Decisions

| ID | Decision | Rationale |
|---|---|---|
| ADR-001 | Python 3.11 pinned (not system 3.14) | ML/Airflow ecosystem compatibility; uv installs it automatically |
| ADR-002 | uv for environment + lockfile management | Reproducibility, speed, already available on machine |
| ADR-003 | Modular monolith in one repo | Microservices are premature complexity at this stage |
| ADR-004 | Local PostgreSQL 18 for dev | Already installed; Docker reserved for Neo4j/full-stack deploy |
| ADR-005 | src/ layout with `nexus` package | Import discipline, testability, no accidental path issues |
| ADR-006 | .gitignore ignores data contents, not directories | Git cannot re-include files under an excluded directory; `.gitkeep` exceptions require `data/raw/*` style rules |
| ADR-007 | Install deps in phase-sized groups, defer infra tools | Airflow/MLflow/LangGraph each alter the environment; absorbing them early adds risk with no immediate use (Rule 10) |
| ADR-008 | psycopg v3 instead of psycopg2 | Actively maintained, first-class SQLAlchemy 2.0 support; psycopg2 is in maintenance mode |
| ADR-009 | Raw layer = `data/raw/*.csv`, gitignored, immutable | Raw data is evidence; cleaning happens in staging (Phase 2). Git tracks code + tests, not 130MB of CSVs |
| ADR-010 | Data dictionary claims enforced by tests | `test_key_profile.py` fails if re-downloaded data contradicts documented grain/keys — docs cannot silently rot |
| ADR-011 | Structural nulls kept + flagged, never imputed | Null delivery dates are explained by order_status (observed §1 of quality report); imputation would fabricate events |
| ADR-012 | EDA logic in `src/analytics/eda.py`, notebook displays only | Notebooks rot silently; tested functions serve notebook AND future API identically (Rule 3/4) |
| ADR-013 | Review dedup = latest per order by `review_answer_timestamp` | review_id repeats (observed); latest-answer rule is deterministic and documented |
| ADR-014 | Three facts, three grains (items/orders/payments), no fact-to-fact joins | Line grain feeds product analytics; order grain feeds KPIs; payment grain feeds finance — conformed dims join them safely |
| ADR-015 | `sql/ddl.sql` is a destructive reset; ETL is separately rerunnable | Schema changes are rare and deliberate; data loads must rerun without dropping schema |
| ADR-016 | Surrogate keys (identity) on dims, natural keys UNIQUE | BI reports survive upstream re-keying; natural keys still enforce business identity |
| ADR-017 | Cleaning rules as SQL `INSERT…SELECT`, not Python transforms | Set-based, auditable, rerunnable; Python only for bulk COPY of raw CSVs |
| ADR-018 | Row-count assertions against observed Phase 1 facts on every load | Silent partial loads are the #1 warehouse failure mode; fail fast with expected-vs-actual |
| ADR-019 | Operational logs in dedicated `ops` schema | Layer TRUNCATEs target only raw/staging/analytics — audit history survives reruns |
| ADR-020 | Month labels in analytics SQL are cast to plain `date` (`date_trunc(...)::date`) | Session timezone is Asia/Calcutta: PostgreSQL resolves `date_trunc('month', date)` to the **timestamptz** overload, returning labels shifted 5h30 (e.g. `2016-08-31 18:30 UTC` for the 2016-09 bucket). `::date` makes labels timezone-free; also `round(percentile_cont(...))` needs a `::numeric` cast (`round(double precision, int)` does not exist) |
| ADR-021 | Dashboards delivered as a **generated `.pbip`** (TMDL + PBIR text) via `powerbi/build_pbip.py`, validated with Gate A (PBIR schema CLI) → Gate B (Tabular Editor 2 + `te-check.cs`) → Gate C (Desktop open + screenshots) | Text project is diffable, testable, and CI-friendly; `.pbix` is binary and cannot be authored as text. Gate B before every Desktop open prevents the "Issues were found" modal that blocks automation; the generator keeps model and report consistent with the verified SQL views |
| ADR-022 | Visual labels (card text, table headers, axis titles) set via projection **`displayName`**, with `nativeQueryRef` kept alongside | Observed in Desktop 2.160: `nativeQueryRef` alone is ignored at render time (headers showed raw column names like `customer_state`); adding `displayName` immediately produced the friendly labels — verified by re-screenshot after bridge `reload` |
