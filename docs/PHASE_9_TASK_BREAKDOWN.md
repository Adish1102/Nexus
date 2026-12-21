# NEXUS — Phase 9 Task Breakdown: Neo4j knowledge graph

> Permanent Phase 9 tracker (execution rule: create and maintain this file).
> Status rows are updated here after every completed task, alongside
> `docs/PROJECT_STATUS.md`.
> Created 2026-12-21 after the Task 9.1 read-only audit was approved; no code
> or data was modified to create it.

## Approved decisions (Task 9.1 review, user-confirmed 2026-12-21)

| # | Decision |
|---|---|
| Q1 | Neo4j runtime: **Docker container** — honors ADR-004's reserved purpose ("Docker reserved for Neo4j/full-stack deploy"); a compose file is added to the repo for reproducibility and the daemon is started at execution time. **Fallback** if the daemon will not start: native server on the installed OpenJDK 25 (Temurin). Recorded as **ADR-046** (Task 9.2). |
| Q2 | Dependency: **`uv add neo4j` approved** at the ADR-007 phase-sized gate (official Python driver; PyPI observed reachable, HTTP 200, before asking). No further dependency may be added without a fresh approval. |
| Q3 | Graph source and scope: **`staging.*` layer, full Olist domain** — the complete cleaned domain (customers, orders, order_items, order_payments, order_reviews, products, sellers, category_translation, geolocation_zip), because `analytics.*` has dims/facts but **no reviews** and `raw.*` bypasses the Phase-2 cleaning the rest of the platform relies on. |
| Q4 | Integration depth: **full stack including a frontend page** — `nexus.graph` module + build/query CLI + read-only API endpoints (viewer+) + a React `/graph` explorer page, following the 7.9–7.11 / 8.7 pattern (lazy route, RBAC states, node cross-checks, no-hardcoded-anchors guards). |

Audit facts the plan rests on (observed 2026-12-21, read-only):
Docker **29.7.2** installed with a `desktop-linux` context but the **daemon is
not running** (Docker Desktop binary present, startable); **OpenJDK 25**
(Temurin) available as the native fallback; PyPI reachable (`neo4j` metadata
HTTP 200); **`neo4j` absent** from `pyproject.toml`/`uv.lock` (deferred at
ADR-007, `PROJECT_STATUS` line 113); `.env.example` **already declares**
`NEXUS_NEO4J_URI`/`NEXUS_NEO4J_USER`/`NEXUS_NEO4J_PASSWORD` (Phase-0
preparation); `sql/ddl.sql` defines **27 relations across 5 schemas** —
`staging.*` holds the complete cleaned domain (9 tables incl.
`order_reviews`); `src/nexus/graph/` exists as a **0-byte placeholder**
(1 file); available already: `httpx`, `SQLAlchemy`, `sqlparse`,
`scikit-learn`; not installed: `neo4j`. Proposed test posture (flagged for
objection at 9.1, none raised): unit tests exercise the graph layer through
its protocol with fakes; integration tests **skip cleanly when Neo4j is
unreachable**, so the suite never hard-depends on the Docker daemon
(PostgreSQL stays the only always-live dependency).

## Status

| Task | Status | Completed On |
|---|---|---|
| 9.1 Phase 9 architecture and repository audit | Completed 2026-12-21 | Read-only audit (zero code/data modifications); plan approved with Q1–Q4 (Docker container with native-Java fallback, `uv add neo4j` approved at the ADR-007 gate, `staging.*` full-domain source, full stack incl. frontend `/graph` page); blockers identified — Docker daemon not running, driver not installed, no Phase-9 breakdown doc; Phase 8 verified complete (suite **937**, Gate A 0/0, ADR table 45); Phase-9 tracker created |
| 9.2 Neo4j runtime and connectivity | Completed 2026-12-21 | `uv add neo4j` per Q2 — **`neo4j==6.4.1` + `pytz==2026.6`**; `docker-compose.yml` (**`neo4j:5.26.35`** pinned 5.x LTS, heaps bounded, `neo4j_data` volume, in-container healthcheck, auth default agreeing with `.env.example`); Docker daemon started → container **healthy** on 7474/7687; `nexus.graph.config` (`SecretStr` password) + `nexus.graph.connection` (verified cached driver, `ping()`, fail-loud `GraphConnectionError` without secrets, `close_driver()`), facade 7 exports; tests **12 passed** (10 unit fakes + 2 live integration — first run observed **2 skipped** with daemon down, then 0 skipped after `compose up`); live probe observed **`Neo4j Kernel`** name → assertion corrected; **ADR-046 appended** (table 46), README pointer → 046, Quick Start + `.env.example` updated; full suite **949 passed, 730.55s**; chain **CHAIN DONE ×2**, **Gate A 0/0 ×2**; freshness guard observed catching ADR-append + chain drift (rebuild ×3); coverage re-observed **1,246/49/96%**; deferred-deps line corrected (`langgraph` stale); git HEAD `05fe9b2`, 54 uncommitted (26 modified + 28 new) |
| 9.3 Graph model and build | Completed 2026-12-21 | `staging.*` → Neo4j full domain: `model.py` (9 labels × 9 rels, natural-key `#` ids, `n.id` indexes, `CLEAR_BATCH_SIZE` 50,000) + `build.py` (read-only cursor reads, `$rows`-only Cypher, `_normalize` Decimal/datetime, dim-target skip-counting, batched wipe, CLI) + `python -m nexus.graph` entry; facade 7 → **10 exports**. **Observed incident**: single-transaction wipe **OOMed the 1G heap** (Bolt dead, container "healthy") → restart (graph intact 569,223/774,529) → **batched wipe**; follow-up `Result.summary`→`consume()` fix, and that failed run's committed 50k batch exactly explains the `cleared 519,223` tally. Tests **10 unit + 1 integration** (SELECT-only guard; counts vs warehouse JOINs): targeted ruff clean, unit **20 passed**, integration **1 passed (89.83s)**, CLI **exit 0/86.3s** → **569,223 nodes / 774,529 rels**, skips **13/278/7**. Full suite **960 passed, 732.89s** (949+11), coverage **1,246/49/96%** unchanged; **chain CHAIN DONE**, **Gate A 0/0**; **ADR-047 appended** (table 47), README pointer/count (960), status docs → next 9.4; git HEAD `05fe9b2`, 60 uncommitted (27 modified + 33 new) |
| 9.4 Graph query layer | Not started | |
| 9.5 Graph API endpoints | Not started | |
| 9.6 Frontend `/graph` explorer page | Not started | |
| 9.7 Phase 9 tests, guards and closure | Not started | |

## Dependencies

```
9.2 runtime + driver (Docker + uv add neo4j)
 └─> 9.3 graph model + build (staging → Neo4j)
      └─> 9.4 query layer (read-only Cypher)
           └─> 9.5 API endpoints ─> 9.6 frontend /graph ─> 9.7 closure
```

## Execution rules (Phase 9 protocol)

1. One task at a time; every task ends with the 12-section report and stops
   for user confirmation (Rule 10).
2. Read-only inspection precedes any change; never rebuild a completed
   module (Rules 1–3).
3. The `neo4j` driver is **already user-approved** (9.1 Q2, ADR-007 gate);
   any further dependency needs a fresh explicit approval.
4. Never fabricate metrics or graph output (Rule 11): every count quoted in
   a report or doc comes from in-session query output against the real
   graph, and the graph's provenance (which warehouse layer, which build)
   travels with every disclosure.
5. Preserve backward compatibility (Rule 12): existing endpoints, artefacts
   and the 937-test baseline stay green; additions are additive.
6. Per-task verification cycle for **implementation tasks (9.2–9.7)**:
   targeted tests + ruff → full suite → post-suite regeneration chain
   (8 CLIs + `powerbi/build_pbip.py` + dashboard export) → Gate A →
   targeted re-verification → status docs → index rebuild → final
   re-verification → report. Read-only audit tasks (9.1) run the doc
   guards, freshness guard and ruff instead — zero code changes cannot
   regress the suite, which is cited as last observed.
7. The warehouse is **read-only for Phase 9**: the graph builds from
   `staging.*` through the existing read-only connection discipline; graph
   code never writes to PostgreSQL.
8. Neo4j itself is **read-only for the API surface**: queries are bounded
   and read-only; only the build CLI may write nodes/relationships, and it
   does so idempotently.
9. Integration tests skip cleanly when Neo4j is unreachable (an observed
   skip, never a fabricated pass); unit tests never need the daemon.
