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
| 9.4 Graph query layer | Completed 2026-12-22 | `queries.py` read-only layer with **4 guardrails**: (1) shape — non-empty, single statement (no `;`), head `MATCH`/`OPTIONAL MATCH`; (2) deny-list of 25 write/admin keywords as bare word tokens **after** string-literal/backtick/comment stripping (observed: `'SET x'` literal + `// CREATE` comment accepted, unclosed literal fails closed); (3) labels/rel types/direction/depth/limit validated against the pinned `model.py` tuples + module bounds **before** any Cypher (canonical tuple member interpolated; ids/limits only as `$parameters`); (4) server-side `READ_ACCESS` session (observed: raw `CREATE` → `ClientError` **with the static guard bypassed** — layers independent) + `begin_transaction(timeout)` (neo4j 6.4.1 `Session.run(**kwargs)` merges into **query parameters** — no auto-commit timeout; from driver source) + client row cap with `consume()`. **No statement rewriting** (appending `LIMIT` would truncate aggregates). `_jsonable` JSON-safe boundary (Node/Relationship/Path/Decimal/datetime; `json.dumps` asserted live). Helpers `get_node`/`neighbours` (out/in/both + rel filter)/`shortest_path` (bounded `*1..6`)/`graph_stats`; CLI `python -m nexus.graph query` (`__main__` dispatch, no-arg build unchanged, Rule 12); facade 10 → **21 exports**. **Observed**: stats == warehouse exactly (**569,223 nodes / 774,529 rels**, per-label/type), path `Customer-PLACED->Order-CONTAINS->Item-FOR_PRODUCT->Product` length 3 with pinned endpoints, CLI **exit 0** (4 category rows) / **exit 1** `forbidden keyword in query: CREATE`. **Defect found by the integration test**: `shortestPath` over a common node → server `DatabaseError` (`forbid_shortestpath_common_nodes`) → **same-node short-circuit to `None` before the round-trip** (code fix, server config untouched). Tests **56 unit + 8 integration** (first integration run **7 passed/1 failed** → fix → **8 passed, 3.09s**); targeted ruff clean + **87 passed (82.53s)**; full suite **1024 passed, 1102.63s** (960 + 64), coverage **1,246/49/96%** unchanged; **chain CHAIN DONE** (business numbers byte-stable; JS sha `148c1fa9af9d5c34` → `d47444a154712212`), **Gate A 0/0**, post-chain re-verification **observed freshness guard catching `docs/phase6_evaluation.md` drift** (2 failed/121 passed) → rebuild; **ADR-048 appended** (table 48), README pointer/count (**1024**) + Quick Start build/query lines, status docs → next 9.5; version-control bullet **found stale at Task 9.1 (49) and corrected**; **user commit observed mid-task: `bd18dc7` "third changes" (60 files, +11,446/−3,515) on top of `05fe9b2`**; git HEAD `bd18dc7`, 21 uncommitted (18 modified + 3 new) |
| 9.5 Graph API endpoints | Completed 2026-12-22 | Five read-only GETs `/api/v1/graph/{stats,nodes,nodes/{id},nodes/{id}/neighbours,path}` — **viewer+** (401 never 403), no caller Cypher (fixed statements through the 9.4 guarded layer). `routes/graph.py` + `schemas_graph.py` (extra=forbid) + `services/graph.py`: service raises `HTTPException` directly (decisions/store precedent) — 400 = guard (allowed list in body), 404 = missing node/centre/path (never empty 200), 503 = connection/execution with **generic bodies** (asserted `bolt`/`7687`/`ClientError` never leak), uncaught → 500 fail-loud. Bounds split: numeric → FastAPI **422**, semantic → real guards **400** (fire pre-driver). **Zip coercion** (string→int only on explicit `label=Zip`); **centre-first adjacency** (2 queries → honest 404); **`%23`** for `#` composite ids (observed round-trip); additive **`queries.list_nodes`** (label required — per-label `n.id` index) → facade 21 → **22**; **no POST /graph/query** (Cypher stays CLI-side). OpenAPI 20 → **25 paths**, `graph` tag, `LOOKUP_PATHS` → **6**, `_ERROR_RESPONSES` += 5, 2 count pins updated (`test_e2e_server`, `test_frontend`), `docs/API.md` += 5 rows + graph paragraph. **Observed live (13 integration)**: stats == graph == warehouse, browse ⊆ warehouse + ordered, node vs warehouse row, `%23` round-trip, Zip ints E2E, adjacency == INNER JOIN with centre, path length 3 pinned (PLACED/CONTAINS/FOR_PRODUCT), same-node 404, guards 400, bounds 422, JWT fail-closed + viewer/analyst/admin 200. **First run 12/1** — guessed `staging.categories` absent → observed `staging.category_translation` from `build.py`, fixed test SQL (Rule 11). Targeted **45 passed** + pins **17 passed**; **suite run 1: 1053+5/1058 (1328.63s)** (2 pins + 3 freshness, explained) → fixed + rebuilt → **run 2: 1058 passed, 0 failed, 1228.64s**; coverage **1,359/49/96%** (new modules **100%**); **chain CHAIN DONE** (JS sha → `496726ec0edae6a8`), **Gate A 0/0**; **ADR-049 appended** (table 49), README count (**1058**)/pointer (049), status docs → next 9.6; git HEAD `bd18dc7` |
| 9.6 Frontend `/graph` explorer page | Completed 2026-12-30 | Read-only graph UI (Q4): `frontend/src/lib/graph.ts` (pure helpers `encodeId`/`primaryLabel`/`titleOf`/`propRows`/`sortedCounts`/`sortedKeys` + bounds `DEFAULT_LIMIT` 100, `LIMIT_OPTIONS` [25,100,250,500], `MAX_DEPTH` 6, **parity-pinned vs `nexus.graph.queries`**) + `GraphPage.tsx` (stats / browse / node detail + adjacency / path finder over the five ADR-049 GETs, `describe()` for 400/401/404/422/503, honesty footer "never sends Cypher"); pickers **derived from `/graph/stats` keys at runtime** (no label list in source — Rule-11 guard asserts `NODE_LABELS`/`REL_TYPES` literals absent; anchors `569223`/`774529` present); lazy `/graph` route + nav (`App.tsx`), `.filters input` CSS. **Observed defect + fix**: the 50,000-node wipe deterministically exceeded Neo4j's default **716.80 MiB** transaction pool (`MemoryPoolOutOfMemoryError`, half-wiped 469,223/568,086) → compose `NEO4J_dbms_memory_transaction_total_max: 1536m` → rebuild **569,223/774,529**, skips 13/278/7; Docker daemon down at start → started → healthy. Tests: `test_frontend.py` 43 → **52** (+9), e2e `BUNDLE_ENDPOINTS` 12 → **16** + dedicated live graph e2e (honest skip when down). `npm run build` ✓ (GraphPage 10.62 kB, entry 184.82 kB, 16 endpoint strings); targeted ruff clean + **52 passed**; bundle e2e first run skipped on down daemon → after Docker up **2 passed, 0 skipped**; **suite 1068 passed, 0 failed, 504.15s**; coverage run **1068 passed, 535.28s** — `nexus.api` **1,359/49/96%** (README 1,246 corrected) + TOTAL **5,951/461/92%**; **chain ×3 CHAIN DONE** (business numbers byte-stable), **Gate A 0/0 ×2**; **ADR-050 appended** (table 50), README count (**1068**)/pointer (050)/`/graph` paragraph/~185 kB, status docs → next 9.7; git HEAD `bd18dc7` |
| 9.7 Phase 9 tests, guards and closure | Completed 2026-12-30 | **Minimal closure + nav guard** (scope confirmed with the user; no new ADR — mirrors 8.8): **7 stale items fixed** (README phase list 9 → complete / 10 → *(next)* · status paragraph 0–9 complete · e2e paragraph five → **six** nav routes + 20 → **25**-path OpenAPI · `decision_engine_architecture.md` outstanding bullet · PROJECT_STATUS header/Current Phase/Completed-Phases row 9 (**Complete**, 2026-12-30)/Outstanding Work (**post-Phase 9**)/phases bullet) + **guard gap closed**: e2e nav loop 5 → **6** routes (+`/graph`; docstring "all four" → "all six"). Targeted ruff clean + **27 passed**; **suite run 1: 1066 + 2 failed / 1068, 511.52s** (index freshness catching this task's own doc edits — as designed) → **chain CHAIN DONE** (business numbers byte-stable 5,351.67/99,591.97 BRL, 317, 38,486, 2,076) → index 19/353/538,491 B → **Gate A 0/0** → targeted **106 passed (124.28s)** → **suite run 2: 1068 passed, 0 failed, 798.49s**; **Phase 9 recorded Complete (2026-12-30)**, next Phase 10; git HEAD `bd18dc7` |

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
