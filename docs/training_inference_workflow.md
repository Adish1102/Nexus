# Training & Inference Workflow

> Task 5.6 — the operator's view of how NEXUS retrains its four models and
> how inference works today (Phase 5 state). Every command below is a real
> module entry point and every path exists; `tests/unit/test_workflow_docs.py`
> fails the suite if a referenced module, path or ADR disappears (doc-rot
> guard, same idea as ADR-010).

## 1. Prerequisites

- **Tooling:** `uv` + Python 3.11 (`uv python install 3.11 && uv sync`).
  MLflow **3.18.1** is installed as part of the lockfile (user-approved,
  ADR-029).
- **Database:** PostgreSQL 18 running locally with the `nexus` database and
  the `NEXUS_DB_*` settings from `.env` (copy `.env.example` → `.env`).
  Connection code: `nexus.db.connection.get_engine()` (pydantic-settings).
- **Raw data:** `data/raw/*.csv` present (gitignored) — verify with
  `uv run python -m nexus.ingestion.dataset_check`.
- **MLflow store:** a local SQLite file `mlflow.db` + artefact directory
  `mlruns/` at the repo root, both gitignored. No MLflow server is used —
  the tracking URI is chosen in code, not by `.env` (ADR-029/ADR-030).

## 2. Stage 1 — data layer

| Command | Purpose |
|---|---|
| `uv run python -m nexus.ingestion.dataset_check` | Validate raw CSVs against the data dictionary before anything loads them |
| `uv run python -m nexus.ingestion.etl` | Load raw → staging → analytics with cleaning rules, row-count assertions and an `ops` audit log (ADR-015/ADR-017/ADR-018); rerunnable, only layers are reset |
| `uv run python -m nexus.analytics.deploy_views` | Create/refresh the analytics views consumed by SQL, Power BI and the ML feature loaders |

Optional Phase-1 profiling: `uv run python -m nexus.ingestion.profile_dataset`,
`uv run python -m nexus.ingestion.quality_profile`.

## 3. Stage 2 — training (Phase 4)

All four commands are thin CLIs over `run_*_task(get_engine())`; they read the
warehouse (temporal contract ADR-023), select models by validation only, and
write their artefacts to `models/`:

| Command | Outputs | Selection rule |
|---|---|---|
| `uv run python -m nexus.ml.churn` | `models/churn_model.joblib`, `models/churn_metrics.json`, terminal comparison table | validation average precision, minority positive class `will_reorder` (ADR-024) |
| `uv run python -m nexus.ml.clv` | `models/clv_model.joblib`, `models/clv_metrics.json`, `docs/customer_lifetime_value.md` | part 1 validation AP, part 2 validation MAE with paired bootstrap CI, Platt calibration on validation (ADR-027) |
| `uv run python -m nexus.ml.forecast` | `models/forecast_model.joblib`, `models/forecast_metrics.json`, `docs/demand_forecasting.md` | walk-forward one-day-ahead validation MAE; MASE scaled train-only (ADR-026) |
| `uv run python -m nexus.ml.rfm` | `models/rfm_model.joblib`, `models/rfm_segments.json`, `docs/rfm_segmentation.md` | seeded-subsample silhouette, ties → smaller k; external validation vs the 60-day outcome (ADR-025) |

Also regenerable reports: `uv run python -m nexus.stats.report` →
`docs/statistical_analysis.md`.

Notes observed in practice:

- **Retraining overwrites `models/*.joblib`** (gitignored) and may rewrite the
  metrics JSONs with cross-session ULP-level summation noise (observed in
  Tasks 5.3/5.5 — display-level conclusions never changed). Bundle *bytes* are
  not reproducible for churn/clv/rfm (forecast is byte-identical); pin the
  exact bytes you care about via the model registry (Stage 4).
- Training is slow enough that the integration tests run each task **once per
  module** and encode observed anchors (e.g. churn cohorts train 26,666 /
  val 17,295 / test 33,847) — see `tests/integration/test_ml_*.py`.
- The same `run_*_task` functions the CLIs call are what the integration
  tests execute against the live warehouse, so the tests are the executable
  specification of these commands.

## 4. Stage 3 — inference (as of Phase 5)

**There is no standalone scoring service yet** — that arrives with Phase 7
(FastAPI). Today, inference happens (a) inside each `run_*_task` on the
warehouse snapshot, and (b) in the Phase-5 tooling, which loads the *saved*
bundles and never retrains (ADR-028).

### Bundle contracts (exact keys written by `joblib.dump`)

| Bundle | Keys |
|---|---|
| `models/churn_model.joblib` | `model`, `model_name`, `feature_names`, `state_categories`, `fill_values`, `threshold`, `config`, `selection_metric` |
| `models/clv_model.joblib` | `propensity_model`, `propensity_name`, `platt_calibrator`, `value_model`, `value_name`, `feature_names`, `state_categories`, `fill_values`, `config`, `selection` |
| `models/forecast_model.joblib` | `best_model`, `model`, `feature_names`, `config`, `mase_scale`, `selection_metric` |
| `models/rfm_model.joblib` | `kmeans`, `scaler`, `chosen_k`, `feature_names`, `rfm_columns`, `config`, `temporal_config`, `selection_rule` |

Forecast caveat: baselines and Holt-Winters are *recipes over observed
history*, not persisted estimators — if a recipe wins, `model` is `None` and
the bundle records which recipe to apply (observed winner: `ridge`, so the
saved bundle carries a fitted pipeline).

### Scoring helpers (all unit-tested)

- **Churn:** `nexus.ml.churn.positive_proba(model, X)` → P(`will_reorder`)
  (positive class located via `classes_`, never assumed); the bundle's
  `threshold` (F1-optimal on validation only) turns probabilities into labels.
- **CLV:** `apply_platt_calibrator(bundle["platt_calibrator"], p_raw)` →
  calibrated reorder probability; `predict_value(value_model, X)` → revenue
  clipped at 0 (non-finite predictions rejected); `hurdle_scores(p, v)` →
  `p * v` = E[revenue] with shape/range validation; `assign_deciles(scores)`
  → equal-count deciles (ties keep input order, deterministically).
- **RFM:** `scaler.transform` + `kmeans.predict` on the `rfm_columns`
  features; `chosen_k` and `feature_names` are in the bundle. (SHAP refuses
  KMeans, so explainability uses a distance decomposition — ADR-028.)
- **Forecast:** one-day-ahead walk-forward inside the task; for future days
  apply the bundle's `model` (or its recipe) to re-derived features.

### Inference contract

Bundles carry the fitted estimators and the preprocessing metadata
(`feature_names`, `fill_values`, `state_categories`) but **not** a vendored
feature pipeline — score new data with the *same builders* used in training:

```python
import joblib

from nexus.ml.churn import build_features, build_matrix  # same builders as training

bundle = joblib.load("models/churn_model.joblib")
# X must be engineered with the same builders + bundle["fill_values"] /
# bundle["state_categories"], then:
proba = bundle["model"].predict_proba(X[bundle["feature_names"]])[:, 1]
label = proba >= bundle["threshold"]
```

To pin the exact bytes you are serving, use the registry (ADR-030): every
version's source file lives under `mlruns/` and carries
`nexus.bundle_sha256` / `nexus.evidence_sha256` tags; the current production
candidate is addressable as `models:/nexus-churn@champion` (per model).

## 5. Stage 4 — post-training analysis (Phase 5)

Run in this order after any retraining:

| Command | Output | Contract |
|---|---|---|
| `uv run python -m nexus.explainability.shap_explain` | `models/shap_explanations.json`, `docs/model_explainability.md`, `docs/figures/*.png` | explains saved bundles only; additivity gate 1e-6; byte-deterministic (observed Task 5.2) |
| `uv run python -m nexus.evaluation.model_reports` | `docs/model_evaluation_report.md` | read-only aggregation, `%.6g` display rounding, NaN/Infinity refused, sources sha256-guarded |
| `uv run python -m nexus.tracking.mlflow_tracking` | 4 new runs appended to `mlflow.db` | **append-only**: each invocation logs a new generation (exact-float metrics, artefact-sync) |
| `uv run python -m nexus.tracking.model_registry` | registers new runs as versions + `docs/model_version_comparison.md` | idempotent per run id; `champion` alias → latest; report byte-identical until a new run exists |

## 6. Verification

```bash
uv run ruff check src tests
uv run pytest tests/unit -q            # fast, no database needed
uv run pytest tests/integration -q     # requires live PostgreSQL (else skips)
uv run pytest -q                       # full suite: 352 passed (observed 2026-12-15)
```

Per-area targets: `tests/unit/test_ml_*.py`, `tests/integration/test_ml_*.py`,
`tests/integration/test_tracking.py`, `tests/integration/test_registry.py`,
`tests/unit/test_workflow_docs.py` (this document's doc-rot guard).

## 7. Contracts & failure modes

- **Evidence is read-only:** metrics JSONs are inputs to reports/tracking —
  tests assert their sha256 before and after. Missing values are dropped or
  counted, never imputed (ADR-011); generated documents carry no timestamps
  and refuse NaN/Infinity literals.
- **Tracking store:** `mlflow.db`/`mlruns/` are gitignored local state;
  fresh stores colocate artefacts with their DB and experiments are always
  re-activated (ADR-030). Deleting `mlruns/` breaks registered version
  sources — back it up before cleaning.
- **PostgreSQL down:** ETL/ML integration tests skip (observed
  `pytest.skip`), unit tests still run — a green *unit* run is not evidence
  the warehouse is healthy; run the integration target for that.
- **`.env` note:** `NEXUS_MLFLOW_TRACKING_URI` is a reserved placeholder —
  no code reads it; tracking always uses the local SQLite store.
