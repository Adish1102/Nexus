# NEXUS — Enterprise Decision Intelligence Platform

An integrated business intelligence and decision-support platform for an e-commerce business, built on the Brazilian E-Commerce Public Dataset by Olist.

## Purpose

NEXUS transforms raw business data into actionable insights across four fundamental business questions:

1. **What happened?** — Descriptive analytics, SQL analytics, Power BI dashboards
2. **Why did it happen?** — Statistical analysis, diagnostic SQL, knowledge graphs
3. **What is likely to happen?** — Predictive ML (churn, forecasting, CLV)
4. **What should the business do next?** — Prescriptive analytics, decision engine, AI business analyst

## Technology Stack

| Layer | Technologies |
|---|---|
| Languages | Python 3.11, SQL, TypeScript |
| Data Engineering | Pandas, NumPy, SQLAlchemy, PostgreSQL, Apache Airflow |
| Data Science | SciPy, Statsmodels, Scikit-learn, XGBoost, LightGBM, SHAP |
| Business Intelligence | Microsoft Power BI, DAX, Excel |
| Backend | FastAPI, Pydantic |
| Frontend | React, TypeScript |
| AI | LangGraph, LLM API, RAG, Text-to-SQL, pgvector |
| Graph Database | Neo4j |
| MLOps | MLflow, Evidently |
| Infrastructure | Docker, Docker Compose, Git, GitHub, AWS |
| Testing | Pytest, API integration tests, data validation tests |

## Project Phases

- **Phase 0:** Project planning and environment setup — **complete**
- **Phase 1:** Dataset understanding and EDA — **complete**
- **Phase 2:** PostgreSQL schema and ETL pipelines — **complete**
- **Phase 3:** SQL analytics and Power BI dashboards — **complete**
- **Phase 4:** Machine learning and statistical analysis — **complete**
- **Phase 5:** Explainability and model tracking — **complete**
- **Phase 6:** Prescriptive analytics and optimization — **complete**
- **Phase 7:** FastAPI backend and React frontend — **complete**
- **Phase 8:** RAG, Text-to-SQL and LangGraph — **complete**
- **Phase 9:** Neo4j knowledge graph *(next)*
- **Phase 10:** Testing, deployment and monitoring
- **Phase 11:** Documentation and final demonstration

## Decision Engine (Phase 6)

The prescriptive layer answers *"What should the business do next?"* with
three engines (retention contact prioritisation, inventory reorder planning,
campaign segment→objective decisioning) merged into one ranked, fully
explained recommendation stream (**2,076 records** — 2,000 customers,
73 categories, 3 campaign objectives) and exposed through:

- **Artefacts** — the five committed JSONs in `decisions/` (canonical,
  deterministic, sha256-guarded evidence);
- **API** — `uv run python -m nexus.api` → `GET /health`,
  `GET /api/v1/summary`, `GET /api/v1/recommendations[/{id}]`, analytics,
  models, decisions (full list at `/docs`); authentication: either a JWT
  from `POST /api/v1/auth/login` (set `NEXUS_JWT_SECRET`, roles
  admin/analyst/viewer — create users with
  `uv run python -m nexus.api.user_admin create-user <name> --role admin`)
  or the legacy `NEXUS_API_TOKEN` bearer; both unset = open local dev —
  see [`docs/API.md`](docs/API.md) for the full endpoint/auth/error
  reference;
- **Decision Center** — open `dashboards/decision_center.html` directly in a
  browser (no server needed) with filters for engine, action, segment,
  product and priority;
- **Power BI** — `uv run python powerbi/build_pbip.py` regenerates the
  `decision_center` page (see `powerbi/README.md`).

Regenerate everything after a full test run (the suite retrains models):

```powershell
uv run python -m nexus.prescriptive.retention
uv run python -m nexus.prescriptive.strategy_evaluation
uv run python -m nexus.prescriptive.inventory
uv run python -m nexus.prescriptive.campaign
uv run python -m nexus.prescriptive.unified
uv run python -m nexus.prescriptive.phase6_evaluation
uv run python powerbi/build_pbip.py
uv run python -m nexus.prescriptive.dashboard_export
```

Key documentation: [`docs/decision_engine_architecture.md`](docs/decision_engine_architecture.md)
(architecture, business rules, formulas, worked examples),
[`docs/decision_framework.md`](docs/decision_framework.md) (contract and
success criteria), [`docs/phase6_evaluation.md`](docs/phase6_evaluation.md)
(generated S1–S9 status), and
[`docs/interview_technical_explanation.md`](docs/interview_technical_explanation.md)
(short technical brief).

## Frontend (Phase 7)

`frontend/` is a Vite + React 18 + TypeScript SPA (Q1 decision, Task 7.8):

```bash
cd frontend
npm install        # first time (package-lock.json is tracked, node_modules is not)
npm run dev        # http://localhost:5173 — proxies /api and /health to 127.0.0.1:8000
npm run typecheck  # tsc --noEmit (strict)
npm run build      # typecheck + build into frontend/dist (git-ignored)
```

With `frontend/dist` built, FastAPI serves the SPA at the same origin (Q3):
browser navigations to `http://127.0.0.1:8000/` get the app, API clients
keep the JSON info root, deep links fall back to `index.html`, and unknown
`/api` paths keep their JSON 404s. Without a build the API behaves exactly
as before (no mount).

The first page is the **executive dashboard** at `/dashboard` (Task 7.9):
headline KPIs from `GET /api/v1/dashboard/overview` plus the monthly revenue
trend from `GET /api/v1/analytics/sales`, rendered with recharts in its own
lazy-loaded chunk (the entry bundle stays ~183 kB). All figures come from
the API at their declared grain — nothing is hardcoded in the page.

The **customer intelligence** page at `/customers` (Task 7.10) shows the
RFM segment evidence (with its limitations), retention cohorts pivoted to a
per-cohort table, and a scoring form that POSTs customer ids to
`/api/v1/predictions` (analyst role required; unknown ids reported, never
imputed). Its id-parsing and cohort-pivot helpers are pure TypeScript,
executed by the Python suite through node's type stripping.

The **decision center** at `/decisions` (Task 7.11) is the React version of
the Phase-6 static `dashboards/decision_center.html`: all 2,076
recommendations streamed from `GET /api/v1/recommendations` (paged), with
facets, priority bands, class-labelled metric chips and a detail panel that
shows each metric's declared provenance. The honesty layer — metric classes,
`%.6g` rounding, the band rule, impact wording — is shared with the static
page through `frontend/src/lib/decisions.ts`, and a parity test pins its
embedded class map against `unified.METRIC_CLASSES` so the browser can never
silently disagree with the Python export layer.

The **ask** page at `/ask` (Task 8.7) is the analyst surface for the
Phase-8 pipeline: a question (or an explicit pasted SELECT) POSTs to
`/api/v1/ai/ask` and the route, evidence citations, SQL result table and
answer are all rendered from the state the server returns — 400/503
failures carry that same state, so route and evidence survive an error.
An offline answer always shows its provider disclosure, and the
"Show readable schema" panel renders the privilege-derived catalog from
`/api/v1/ai/schema`. Its pure helpers live in `frontend/src/lib/ask.ts`
and are executed by the Python suite through node's type stripping.

**End-to-end validation** (Task 7.12) runs against a *real* server rather than
the in-process test client: `tests/integration/test_e2e_server.py` spawns the
production entry point (`python -m nexus.api`) on a free port and drives it
over HTTP. It checks liveness/readiness, content negotiation, all five nav
routes plus a nested deep link, every asset `index.html` references, the JSON
404s that must not be swallowed by the SPA, the 20-path OpenAPI surface, the
absence of CORS headers in the single-origin default, that **every endpoint
string baked into the built bundle answers**, and — in a second,
fail-closed (JWT) server — the full `login → JWT → RBAC` flow down to the
Phase-6 scoring anchor. ADR-039's "no JS test framework" stands: this is the
serving contract pinned from the Python side.

## Quick Start

```bash
# Prerequisites: uv, Git, PostgreSQL 18, Docker (the Neo4j runtime, Phase 9)

uv python install 3.11
uv sync
cp .env.example .env   # then edit with your local settings
docker compose up -d --wait   # Phase 9: start the Neo4j knowledge graph
```

Detailed setup instructions will be expanded in later phases.

## Project Status

Phases 0–8 are complete (planning → EDA → warehouse → analytics/Power BI →
ML/statistics → explainability/tracking → prescriptive decision engine →
FastAPI backend + React frontend → RAG, Text-to-SQL and LangGraph);
Phase 9 is in progress and Phases 10–11
are planned. The test suite
stands at **960 passing tests** (Task 9.3; ruff clean), Power BI Gate A
validates with 0 errors. Backend coverage of `nexus.api` is **96%**
(1,246 statements, 49 missed — measured with
`uv run pytest -q --cov=nexus.api --cov-report=term-missing`; the remainder
is defensive branches such as the DB-down paths in the health probes).

See [docs/PROJECT_STATUS.md](docs/PROJECT_STATUS.md) for the live development
tracker (task log, pending tasks, known issues), and
[docs/ARCHITECTURE_DECISIONS.md](docs/ARCHITECTURE_DECISIONS.md) for the ADR
table (ADR-001…ADR-047). Phase-6 deliverables:
[architecture](docs/decision_engine_architecture.md) ·
[framework](docs/decision_framework.md) ·
[evaluation](docs/phase6_evaluation.md) ·
[interview brief](docs/interview_technical_explanation.md).

## Important Limitations

- The Olist dataset is historical (2016–2018). All findings are retrospective.
- The M5 Walmart forecasting dataset (if used) is a **separate extension** and is never merged with Olist data.
- No analytical findings, model metrics, or business impacts are fabricated — all results come from actual experiments.

## License

Dataset: Brazilian E-Commerce Public Dataset by Olist (Kaggle). Platform code: to be determined.
