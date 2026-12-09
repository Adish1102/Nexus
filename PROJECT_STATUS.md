# NEXUS — Project Status

> Rule 5: This document is updated after every completed milestone.
> Last updated: Phase 0, Task 0.2 completed

## Current Phase

**Phase 0: Project planning and environment setup**
Current task: Task 0.2 — Dependency installation (completed)

## Completed Phases

| Phase | Status | Completed On |
|---|---|---|
| Phase 0: Planning & environment setup | In progress | — |
| Phase 1: Dataset understanding and EDA | Not started | — |
| Phase 2: PostgreSQL schema and ETL | Not started | — |
| Phase 3: SQL analytics and Power BI | Not started | — |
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
| 0.3 Dataset download & verification | Not started | Olist CSVs into data/raw |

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

Not yet created (Phase 2).

## Pending Tasks

- [x] Task 0.1: verify scaffolding (uv sync, git init, commit)
- [x] Task 0.2: install full dependency stack
- [ ] Task 0.3: download and verify Olist dataset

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
