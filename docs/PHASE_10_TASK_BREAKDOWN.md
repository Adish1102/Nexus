# NEXUS — Phase 10 Task Breakdown: Testing, deployment and monitoring

> Permanent Phase 10 tracker (execution rule: create and maintain this file).
> Status rows are updated here after every completed task, alongside
> `docs/PROJECT_STATUS.md`.
> Created 2026-12-31 after the Task 10.1 read-only audit was approved; no code
> or data was modified to create it.

## Approved decisions (Task 10.1 review, user-confirmed 2026-12-31)

| # | Decision |
|---|---|
| Q1 | Testing/CI: **GitHub Actions CI** — author `.github/workflows/ci.yml` (ruff + pytest on push/PR), validated in-session by parsing the YAML + a guard pinning its commands to the repo's exact test commands. **Honest disclosure**: the workflow cannot execute here (no GitHub runner in this environment), so its commands are proven by running them locally, never by a green badge. |
| Q2 | Deployment: **Dockerize the app** — a Dockerfile for the API + SPA (python-slim + uv sync + frontend build) and a compose `api` service beside Neo4j, verified with a real local `docker compose up` smoke (health 200, SPA served). |
| Q3 | Monitoring: **existing stack, documented + pinned** — an ops/monitoring doc tying together `/health` + `/health/ready`, structured logs, MLflow run history and artefact freshness, plus tests pinning the health contract. `evidently` and `aws` **stay deferred** (any future dependency needs a fresh ADR-007 gate with footprint observed before asking). |
| Q4 | Shape: **5 tasks, one at a time** — 10.1 audit+tracker → 10.2 CI/testing → 10.3 deployment → 10.4 monitoring → 10.5 tests/guards/closure, each ending in the 12-section report and a stop for confirmation (Rule 10). |

Audit facts the plan rests on (observed 2026-12-31, read-only):
**1068 tests** (unit fakes, live PG + Neo4j integration that skip cleanly,
real-server e2e, doc/freshness/OpenAPI/bundle contract guards, node
cross-checks); pytest markers `integration` + `neo4j` only; `ruff` +
`pytest-cov` configured in `pyproject.toml`; **`.github/` absent** (no CI);
`docker/` and `pipelines/` exist but are **empty** (0 files each);
`docker-compose.yml` covers **Neo4j only** — no app Dockerfile and no deploy
target; the API runs via `python -m nexus.api` (uvicorn) with the SPA served
same-origin; monitoring today = `/health` + `/health/ready` (DB + artefact
checks), structured logging (`api/core/logging.py`), local MLflow
(`mlruns/`, `mlflow.db`, Phase 5), `logs/` (`.gitkeep`); dependencies note
defers **`evidently` (Phase 10)** and **`aws` (Phase 10)** — neither is
installed (`importlib` probe: `evidently: False`, `boto3: False`), so both
would need a fresh ADR-007 approval; the suite baseline to preserve is
**1068 passed**.

## Status

| Task | Status | Completed On |
|---|---|---|
| 10.1 Phase 10 architecture and repository audit | Completed 2026-12-31 | Read-only audit (zero code/data modifications); Q1–Q4 confirmed with the user (GitHub Actions CI · Dockerize the app · existing monitoring stack documented + pinned · 5 tasks one at a time); audit facts observed — `.github/` absent, `docker/`+`pipelines/` empty, compose = Neo4j only, `/health`+`/health/ready` + MLflow local present, `evidently`/`boto3` absent (both deferred to Phase 10, fresh gate needed), suite baseline 1068; Phase-10 tracker created; no ADR, no code |
| 10.2 CI and testing workflow | Completed 2026-12-31 | **Read-only audit first** (Rules 1–2): fresh-clone analysis — `frontend/dist/` gitignored (bundle tests skip "frontend not built"), raw-data tests skip, ML tests PG-gated and regenerate artefacts via `run_churn_task`, MLflow tests all use tmp stores (no repo `mlflow.db` reliance), `.env` optional (pydantic-settings ignores a missing env_file; defaults == `.env.example`, already guarded), e2e `_server_env` inherits `os.environ`, `test_graph_connection` autouse fixture scrubs Neo4j env vars; pyyaml observed in uv.lock (6.0.4); node v24.11.1 / uv 0.12.20 observed. **Deliverables:** `.github/workflows/ci.yml` (checkout@v4 → setup-uv@v5 Python 3.11 → setup-node@v4 Node 24 + npm cache → `npm ci`+`npm run build` → `uv run ruff check src tests` → `uv run pytest -q`; **no services** — a fresh clone ships no schema/data, so a service container would fail confusingly instead of skipping honestly; header comments disclose the workflow has never executed here) + README **`## Testing` section** (parity anchor documenting both exact commands) + `tests/unit/test_ci_workflow.py` **5 guards** (push+pull_request triggers — YAML 1.1 parses `on` as `True`, handled; commands ∈ README ∩ workflow; SPA built before pytest; `python-version: "3.11"` == requires-python; no `continue-on-error`/`|| true` — Rule 11). **CI-parity forced-skip run** (full suite under `NEXUS_DB_HOST=127.0.0.1 NEXUS_DB_PORT=1 NEXUS_NEO4J_URI=bolt://127.0.0.1:1`): run 1 = **867 passed, 180 skipped, 3 failed, 23 errors (248.85s)** — exposed **4 files lacking the project's reachability-skip pattern** (would have been red in CI): `test_campaign.py` + `test_inventory.py` `engine` fixtures caught only `get_engine()`'s lazy construction (never connects) → real `SELECT 1` probe added; `test_text_to_sql.py::catalog` → gated on the existing `ro` fixture (readonly engine, matching `_build_catalog`); `test_e2e_server.py::test_every_endpoint_the_shipped_bundle_calls_answers` → takes the guarded `db` fixture (`/api/v1/ai/schema` → 503 without warehouse). Fixes verified targeted under dead ports (**7 passed, 38 skipped, 0 failed**) → **run 2: 867 passed, 206 skipped, 0 failed, 0 errors (201.07s)**. **Full suite (live services): 1073 passed, 0 failed, 826.52s** (1068 + 5 new guards); chain **CHAIN DONE** (business numbers byte-stable 5,351.67/99,591.97 BRL, 317, 38,486, 2,076, 77,808; PBIP 62 files/2,076 rows; JS sha `df169db238ab55ee`) → **Gate A 0/0** → targeted re-verification caught the expected index staleness (`docs/phase6_evaluation.md` regenerated by the chain) → index **20/365/553,628 B** → guards **38 passed**. **No new ADR** (workflow + test hardening; Q1 already recorded above). README count 1068 → **1073**, Task 10.1 → 10.2; git HEAD `bd18dc7`, **43** entries |
| 10.3 Deployment (Dockerize the app) | Completed 2026-12-31 | **Read-only audit first** (Rules 1–2): runtime file needs mapped (src editable → REPO_ROOT `/app`; API serves `models/`, `decisions/`, `frontend/dist` only), default bind **127.0.0.1** (needs `--host 0.0.0.0` in-container), PG `listen_addresses = *` observed → host-gateway readiness provable, Neo4j healthy, `.env` keys read without printing values. **Deliverables:** `docker/Dockerfile` (node:24-bookworm-slim SPA stage → python:3.11-slim + uv `0.12.20`; `uv sync --frozen --no-dev --no-install-project` deps cache layer → project layer; `PATH=/app/.venv/bin`; CMD `--host 0.0.0.0 --port 8000`) + `.dockerignore` (**guard caught a real bug first run**: `.dockerignore` has no trailing-comment support — the whole line becomes a pattern, so `frontend/dist`/`data`/`docs`/`sql`/`dashboards` were silently unexcluded → full-line comments only) + compose **`api` service** (additive; **no `depends_on`** → `docker compose up api` stays API-only per ADR-048; `host.docker.internal`+`host-gateway`; `bolt://neo4j:7687`; `${VAR:-default}` from `.env`; `/health` healthcheck) + README **Deployment section** + `tests/unit/test_docker_deploy.py` **5 guards** (Dockerfile contract; `.dockerignore` secrets/state; api topology; **neo4j untouched** — pins the 9.6 `1536m` fix (Rule 12); `docker compose config` real-binary check, honest skip without docker, **stderr-only** failure output because config stdout interpolates `.env` secrets). **Live smoke (rule 8):** build 1 failed **`OSError: libgomp.so.1`** (lightgbm/OpenMP absent from slim) → `libgomp1` apt layer → rebuild ✓ → `up -d --wait` **healthy** → observed `/health` **200** `{"status":"ok","artefact_present":true}` · SPA **200** `text/html` `id="root"` · `/dashboard` **200** · `/health/ready` **200** database ok · `/api/v1/graph/stats` **200** (9 labels/9 rel types). Image **6.15 GB** (full dependency set — slimming needs a dependency split + fresh approval; disclosed in README); **`nexus-api` container left running (healthy)**. Targeted ruff clean + **25 passed**; **full suite 1078 passed, 0 failed, 838.52s** (1073 + 5); chain **CHAIN DONE** (byte-stable 5,351.67/99,591.97 BRL, 317, 38,486, 2,076, 77,808; PBIP 62 files/2,076 rows; JS sha `465c518ab489bc1d`) → **Gate A 0/0** → targeted (expected index staleness from chain) → index **20/370/561,052 B** → **33 passed**. **No new ADR** (Q2 recorded above). README 1073 → **1078** + Deployment section; git HEAD `bd18dc7`, **46** entries |
| 10.4 Monitoring (existing stack documented + pinned) | Completed 2027-01-01 | **Read-only audit** (no prometheus/structlog/otel usage in nexus code — uv.lock's copies are transitive MLflow deps; logging `configure_logging` stderr/`NEXUS_LOG_LEVEL` INFO; open `/health` byte-identical + `/health/ready` 200/503 already pinned by foundation/OpenAPI/e2e; MLflow local SQLite `mlflow.db`+`mlruns/`, experiment `nexus-model-training`, registry+`champion` alias+sha256 tags; freshness `verify_freshness()`/`IndexStaleError`; compose healthchecks + CI outer loops; `evidently`/`boto3` absent → fresh ADR-007; no monitoring doc existed). **Deliverables (zero new deps):** `docs/monitoring.md` (probes w/ observed 10.3 smoke outputs · logging · MLflow · freshness/provenance · deliberate-absence honesty — no `/metrics`, no Prometheus, evidently/aws deferred behind ADR-007 · outer-loop guard table) + `tests/unit/test_monitoring_doc.py` **5 doc-vs-code guards** (corpus membership; quoted `/health` body == live TestClient response; readiness keys + 503 claims; `NEXUS_LOG_LEVEL`/AppSettings parity; `DEFAULT_DB_PATH`/`EXPERIMENT_NAME` from code; honesty pins) + README pointer. **Verification (Rule 11):** targeted **30 passed** → index **21/380/576,244 B** + **23 passed** → **Docker Desktop/VM outage 2027-01-01T08:54:45.713Z killed both containers (exit 255, same instant)** → run 1 **1058 passed/25 skipped** (all Neo4j honest skips) → run 2 `-rs` **1 failed/1057 passed/25 skipped** (campaign freshness: run-1 `test_ml_rfm` retrain rewrote `rfm_segments.json`, observed sha A→B→C across runs, invalidating the embedded sha — known alternation) → restored `up -d --wait` both **healthy**, bolt `RETURN 1` ok, container stats **200** → chain → run 3 **2 failed/1081 passed** (expected index staleness: chain regenerated `phase6_evaluation.md` pre-run) → rebuild → run 4 **1 failed/1082 passed** (alternation) → chain#3 + rebuild + targeted **19 passed** → **run 5: 1083 passed, 0 failed, 0 skipped, 1200.10s** → post-suite chain **CHAIN DONE** (business numbers byte-stable; JS sha `6ccce5f660daf829` varies with retrain provenance only) → **Gate A 0/0** → targeted (staleness catch) → index **21/380/576,244 B** → **48 passed**. **No new ADR.** README 1078 → **1083**; git HEAD `bd18dc7`, **49** entries |
| 10.5 Phase 10 tests, guards and closure | Completed 2027-01-01 | **Minimal-closure scope confirmed with the user first** (question offered: minimal closure + tracker guard / docs-only / closure + extra guards; user chose **minimal closure + tracker guard**, mirroring 7.13/8.8/9.7 — no new ADR, no README restructure). **Read-only audit: 11 stale doc items** (README phase list + status paragraph + count + coverage claim; PROJECT_STATUS header/Current-Phase/phase-row/checklist/outstanding; this tracker's 10.5 row; `decision_engine_architecture.md` §9) **+ 1 guard gap** — nothing pinned tracker completeness, so a phase could be marked `**Complete**` while this table still read "Not started". **Deliverables:** `tests/unit/test_phase_trackers.py` (**2 guards**: every task row of every `PHASE_*` tracker must read Completed once PROJECT_STATUS marks that phase Complete — unfinished rows stay legitimate mid-phase, with a parser pin on phases 6–9 so format drift fails loudly instead of vacuously; plus tracker-file existence) + the 11 stale fixes. **Sequencing lesson:** pre-wave phase flips were caught by the existing `test_phase_range_claims_are_current` parity guard → reverted; all closure wording applied together in the status wave. **Verification (observed):** targeted ruff clean + **59 passed** → **full suite with coverage 1085 passed, 0 failed, 0 skipped, 1543.38s**, **TOTAL 1359/49/96%** (identical to README's claim) → chain **CHAIN DONE** → **Gate A 0/0** → targeted (expected chain-induced index staleness) → index **21/384/584,253 B** → **35 passed**. README 1083 → **1085**; **Phase 10 recorded Complete** |

## Dependencies

```
10.1 audit + tracker (approved Q1–Q4)
 └─> 10.2 CI workflow (ruff + pytest parity)
      └─> 10.3 Dockerize the app (image + compose api service + smoke)
           └─> 10.4 monitoring doc + health-contract pins
                └─> 10.5 closure
```

## Execution rules (Phase 10 protocol)

1. One task at a time; every task ends with the 12-section report and stops
   for user confirmation (Rule 10).
2. Read-only inspection precedes any change; never rebuild a completed
   module (Rules 1–3).
3. **No new dependency without a fresh approval** (ADR-007 gate): `evidently`
   and `boto3/aws` stay deferred unless the user approves them with the
   footprint observed first (Q3 decision).
4. Never fabricate metrics or CI results (Rule 11): the GitHub Actions
   workflow is validated by running its exact commands locally and parsing
   the YAML — it is **disclosed as never executed** here, and no green-badge
   claim is ever made; every quoted number comes from in-session output.
5. Preserve backward compatibility (Rule 12): the 1068-test baseline, all
   existing endpoints, artefacts and guards stay green; additions are
   additive (a compose `api` service does not touch the Neo4j service).
6. Per-task verification cycle for **implementation tasks (10.2–10.5)**:
   targeted tests + ruff → full suite → post-suite regeneration chain
   (8 CLIs + `powerbi/build_pbip.py` + dashboard export) → Gate A →
   targeted re-verification → status docs → index rebuild → final
   re-verification → report. The docs-only audit task (10.1) runs the doc
   guards, freshness guard and ruff instead.
7. The warehouse and the graph stay **read-only** (Phase-9 rules carry over):
   deployment/monitoring work never writes to PostgreSQL or Neo4j beyond
   what the existing build CLI already does idempotently.
8. A deployment claim is only made after an **observed live smoke**: the
   container must answer `/health` 200 and serve the SPA in this environment
   before any doc says it works.
9. Integration tests keep skipping cleanly when a dependency is unreachable
   (an observed skip, never a fabricated pass); unit tests never need Docker.
