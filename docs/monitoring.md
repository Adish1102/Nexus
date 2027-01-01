# NEXUS — Operations & Monitoring

> Phase 10, Task 10.4 (approved Q3 decision): **document and pin the monitoring
> stack that already exists** — no new dependencies. Every claim below is
> observed behaviour, pinned by `tests/unit/test_monitoring_doc.py` and the
> guards named in each section. `evidently` and `aws` stay deferred behind a
> fresh ADR-007 gate.

## 1. Health probes (the primary runtime signal)

Both endpoints are **unauthenticated** (`_OPEN_PATHS` in `src/nexus/api/app.py`),
never touched by the token middleware, and pinned by
`tests/unit/test_api_foundation.py`, `tests/unit/test_api_openapi.py`
(`NO_401`) and the e2e suite.

| Probe | Meaning | Contract |
|---|---|---|
| `GET /health` | **Liveness** — process up, artefact file present | Always `200`; body byte-identical: `{"status":"ok","artefact_present":true}` (committed artefact) or `…false` |
| `GET /health/ready` | **Readiness** — artefact loadable **and** warehouse reachable | `200 {"status":"ready","checks":{"recommendation_artefact":{"status":"ok"},"database":{"status":"ok"}}}` when both pass; `503 {"status":"degraded",…}` with the failing check marked `"error"`/`"unavailable"` otherwise |

```bash
curl -s http://127.0.0.1:8000/health          # liveness
curl -s http://127.0.0.1:8000/health/ready    # readiness (503 = degraded)
```

Observed live in the Task-10.3 container smoke (2026-12-31): `/health` → 200
`{"status":"ok","artefact_present":true}`; `/health/ready` → 200 `ready`
against the host warehouse. Degradation is **tested**, not assumed:
`test_ready_degrades_to_503_when_artefact_is_missing` forces the 503 path.

**How to use them:** point a container/orchestrator liveness probe at
`/health` (it never touches the database, so a warehouse outage does not
restart the API) and a readiness probe at `/health/ready` (traffic only when
the artefact and warehouse are actually usable). Both compose services carry
healthchecks already — `api` polls `/health`, `neo4j` runs `cypher-shell`
(`docker/Dockerfile`, `docker-compose.yml`; pinned by
`tests/unit/test_docker_deploy.py`, observed `healthy` in the 10.3 smoke).

## 2. Logging

`configure_logging()` (`src/nexus/api/core/logging.py`) writes **single-line
records to stderr** in the fixed format:

```
%(levelname)s %(name)s: %(message)s     →   INFO nexus.api.app: serving on …
```

- Level comes from **`NEXUS_LOG_LEVEL`** (`.env.example`, default `INFO`);
  an unknown value falls back to `INFO` (observed and tested).
- Idempotent and capture-safe: handlers install only when the root logger
  has none, so pytest's logging capture is never clobbered
  (`tests/unit/test_api_foundation.py::test_configure_logging_*`).
- The CLI logs one startup line (bind address, port, auth posture), and the
  container runs with `PYTHONUNBUFFERED=1` so records reach `docker logs`
  immediately.

This is plain-text logging by design — there is **no JSON/structlog
pipeline** today (see §5).

## 3. MLflow run history (offline experiment tracking)

Local-only tracking from Phase 5 (ADR-029, no server):

- **Store:** SQLite `mlflow.db` + artefacts under `mlruns/` — both gitignored,
  colocated at the repo root (`nexus.tracking.mlflow_tracking.DEFAULT_DB_PATH`).
- **Experiment:** `nexus-model-training` — runs are *artefact-sync*: they mirror
  the four committed metrics JSONs (params from config leaves, metrics as exact
  source floats, artefacts = the JSON + bundle), so tracking never recomputes a
  number (Rule 11).
- **Registry:** `nexus-<task>` versions with sha256 provenance tags
  (`nexus.run_id`, `nexus.bundle_sha256`, `nexus.evidence_sha256`) and the
  **`champion`** alias; the deterministic comparison report is
  `docs/model_version_comparison.md`.
- Guards: 8 unit + 5 integration tests from Tasks 5.4/5.5.

Inspect with `uv run mlflow ui --backend-store-uri sqlite:///mlflow.db` or
read the comparison report; the suite re-logs runs idempotently per run id.

## 4. Artefact freshness & provenance

- **RAG index:** `models/retrieval_index.json` fingerprints every corpus file
  (`docs/*.md`, minus the two volatile reports). `nexus.ai.retrieval.verify_freshness()`
  raises `IndexStaleError` on drift; pinned by
  `tests/unit/test_ai_retrieval.py::test_committed_index_exists_and_is_fresh`.
  Rebuild any time docs change: `uv run python -m nexus.ai.build_index`.
- **Model bundles:** `/api/v1/models` serves the **sha256 of the exact bytes**
  of each `models/*.joblib`; predictions echo snapshot + bundle shas, so a
  served score is always traceable to a frozen artefact.
- **Decision artefacts:** `decisions/*.json` carry declared-assumption
  provenance; the post-suite chain regenerates them and the byte-stable
  business numbers are re-checked each task (see `docs/PROJECT_STATUS.md`).
- **Offline model review:** performance/drift review is an *offline* activity —
  `nexus.prescriptive.phase6_evaluation` and the model reports are regenerated
  by the README chain, not by a runtime loop.

## 5. What is deliberately absent (honesty pin)

- **No `/metrics` endpoint, no Prometheus/Grafana, no alerting or webhooks.**
  Nothing in the dependency tree is used for metrics export.
- **No runtime drift detection:** `evidently` stays deferred (fresh ADR-007
  gate with observed footprint required first).
- **No cloud monitoring:** `aws`/boto3 stays deferred behind the same gate.
- **No JSON logging pipeline.**

These are scope decisions, not oversights: the current stack (probes + logs +
MLflow + freshness guards + CI) covers a single-node, human-operated
deployment. Adding any of the above requires a fresh ADR-007 dependency
approval.

## 6. Outer loops already wired

| Loop | Where | Guard |
|---|---|---|
| CI: ruff + pytest on push/PR | `.github/workflows/ci.yml` (commands == README `## Testing`) | `tests/unit/test_ci_workflow.py` |
| Container health | compose `api`/`neo4j` healthchecks → `docker compose ps` | `tests/unit/test_docker_deploy.py` |
| Doc/count consistency | README ↔ PROJECT_STATUS suite counts, single `*(next)*`, ADR range | `tests/unit/test_decision_engine_docs.py` |
| Post-suite chain | README 8 commands → business numbers + PBIP + Gate A | observed per task in `docs/PROJECT_STATUS.md` |
