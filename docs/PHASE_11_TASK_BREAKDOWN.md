# NEXUS — Phase 11 Task Breakdown: Documentation and final demonstration

> Permanent Phase 11 tracker (execution rule: create and maintain this file).
> Status rows are updated here after every completed task, alongside
> `docs/PROJECT_STATUS.md`.
> Created 2027-01-01 after the Phase-11 read-only audit and the one-time
> scope question were approved; no code or data was modified to create it.

## Approved decisions (Phase 11 scope, user-confirmed 2027-01-01)

| # | Decision |
|---|---|
| Q1 | Shape: **3 tasks, one at a time** — 11.1 documentation closure → 11.2 final demonstration → 11.3 tests/guards/closure, each ending in the 12-section report and a stop for confirmation (Rule 10). |
| Q2 | 11.1 = **Full documentation closure**: fix the stale items found by the audit (README Quick Start's "will be expanded in later phases" line + a deeper stale-claim sweep across the 25 doc files), add a **docs index** listing every document by purpose, and a **guard** pinning the index to the files that actually exist (no silently-deleted or unlisted docs). |
| Q3 | 11.2 = **Observed live demo doc**: run the whole stack live in-session (health probes, SPA routes incl. `/graph`, a real `/ask` + text-to-SQL call, recommendations, graph stats, Power BI Gate A) and record the exact commands **and their observed outputs** in `docs/demo.md`, pinned by guards. **No fabricated outputs** — every line in the doc comes from an actual run. |

## Observed audit facts (read-only, 2027-01-01)

- **25 doc files**: 23 in `docs/` + root `README.md` + `powerbi/README.md`.
- **22 relative markdown links across those files — all resolve** (link check
  run with a corrected script after the first version silently skipped README
  because `Split-Path` returned an empty string for a bare relative path).
- **Stale item found:** `README.md` Quick Start says *"Detailed setup
  instructions will be expanded in later phases."* — stale now that all
  phases up to 10 are complete; Quick Start also never grew the API/SPA/
  Power BI steps the later phases delivered.
- **No demo/walkthrough document exists** anywhere in the repo (closest:
  `docs/interview_technical_explanation.md`, an interview brief).
- **RAG corpus**: `models/retrieval_index.json` = **21 files / 388 chunks /
  590,817 bytes** (`docs/*.md` minus the two volatile generated reports).
- **Live stack healthy at audit time**: `nexus-api` and `nexus-neo4j` both
  `Up 3 hours (healthy)` — an observed live run is immediately possible.
- **Test posture entering the phase**: **1085 passed** (Task 10.5), 53 unit
  files + 32 integration files, 269 integration test functions, e2e covers
  6 SPA routes over the real server.
- Carried disclosures: **Gate B** (TabularEditor) and **Gate C** (Power BI
  Desktop) need a human session; the GitHub Actions workflow has never
  executed here (no runner).

## Tasks

| Task | Status | Completed On |
|---|---|---|
| 11.1 Documentation closure (stale fixes + docs index + guard) | Completed 2027-01-01 | **Scope Q1-Q3 confirmed with the user first** (one-time plan approval: 3 tasks docs → demo → closure · full documentation closure · observed live demo doc). **Phase opening:** tracker `docs/PHASE_11_TASK_BREAKDOWN.md` created (Q1-Q3 table, observed audit facts, 3 rows, dependency graph, 9 execution rules); status docs opened Phase 11; index **22/392/596,794 B** + **40 passed**. **Read-only sweep:** 25 doc files · 22 relative links all resolve (first script silently skipped README — `Split-Path` on a bare relative path returns `""`; corrected) · 609 backtick paths → **3 real findings + 11 false positives** (powerbi-relative CSVs, scaffold-relative `frontend/src/*`, dated baselines). **Fixes:** README Quick Start stale *"will be expanded in later phases"* → real commands (`nexus.api`, compose starts both services) + index pointer · **new README `## Documentation` index** (all 24 `docs/*.md` by purpose + `powerbi/README.md` + root README) · ADR-012 `src/analytics/eda.py` → `src/nexus/analytics/eda.py` (never existed, unpinned) · interview brief 576 → **1,085 (Task 10.5)** with baseline kept · arch doc 564 → current + baseline. **Guard `tests/unit/test_docs_index.py` (3 tests):** index ↔ tree pinned both ways. **Guard interaction:** existing `test_readme_links_and_paths_resolve` rejected the new `#documentation` anchor → plain text rather than weakening a guard. **Verification (observed):** targeted ruff clean + **49 passed** → chain **CHAIN DONE** (business numbers byte-stable 5,351.67/99,591.97 BRL, 317, 38,486, 2,076, 77,808; PBIP 62/2,076) + index → **full suite with coverage: 1088 passed, 0 failed, 0 skipped, 1820.49s** (1085 + 3), **TOTAL 1359/49/96%** (README claim re-verified) → post-suite chain **CHAIN DONE** → **Gate A 0/0** → targeted (expected `phase6_evaluation.md` staleness) → rebuild → **58 passed**; README 1085 → **1088**; git HEAD `bd18dc7`, **51** entries (30 M + 21 new) |
| 11.2 Final demonstration (observed live demo doc) | Completed 2027-01-01 | **Q3 executed as approved:** the whole stack run live in-session, every output copied verbatim into **`docs/demo.md`** (7 sections: preconditions · health probes · all six SPA routes · recommendations · graph stats · ask pipeline both routes · Gate A + not-demonstrated honesty). **Observed live 2027-01-01:** `compose ps` both healthy · `/health` `200 {"status":"ok","artefact_present":true}` · `/health/ready` 200 both checks ok · SPA `/` (browser `Accept: text/html` → `id="root"`; API clients get the JSON info root — by design) + `/dashboard` `/customers` `/decisions` `/ask` `/graph` all 200 · `GET /api/v1/recommendations?limit=2` **total=2,076** · `GET /api/v1/graph/stats` 9 labels/9 types (Customer 99,441 · Item 112,650 · Order 99,441 · …) · **ask → `route=retrieval`** (real hit `chunk_id 327` `docs/demand_forecasting.md` + offline answer) · **ask SELECT → `route=sql`** through all four guardrails: `rows [["SP",40296],["RJ",12381],["MG",11252]]`, `row_count 3`, `provider: offline` (`.env` LLM values observed **empty** → ADR-040) · Gate A **succeeded 0/0**. **Guard `tests/unit/test_demo_doc.py` (5 tests):** quoted `/health` body == live TestClient · demo's 6-route table == e2e nav-route tuple parsed from `test_e2e_server.py` (reused, not duplicated) · the demo's SELECT still passes `validate_sql` · offline-honesty pins (verbatim answer, "empty strings", ADR-040, `provider":"offline"`) · not-demonstrated pins (Gate B/C, CI never executed here, date). README index += `docs/demo.md` (11.1's guard required it). **Verification (observed):** targeted ruff clean + **46 passed** → index **23/403/611,291 B** → chain **CHAIN DONE** + rebuild → **full suite: 1093 passed, 0 failed, 0 skipped, 1269.45s** (1088 + 5) → post-suite chain **CHAIN DONE** → **Gate A 0/0** → targeted (expected `phase6_evaluation.md` staleness) → rebuild → **57 passed**; README 1088 → **1093**; git HEAD `bd18dc7`, **55** entries (32 M + 23 new) |
| 11.3 Phase 11 tests, guards and closure | Not started | |

## Dependency graph

```
11.1 docs closure ──> 11.2 demo doc ──> 11.3 closure
   (index+guard)        (runs live stack;        (records Phase 11
                          needs docs stable)       + final sweep)
```

## Execution rules (Phase 10 rules carry over)

1. One task at a time; stop after each 12-section report for user
   confirmation (Rule 10). Inspect before changing (Rule 1); never rebuild
   completed modules; reuse existing functions/tests/connections (Rules 4–5).
2. Read-only audit before any edit; no scope creep beyond Q1–Q3.
3. **No fabricated numbers, outputs or business results** — every figure in a
   doc must come from an in-session command output (Rule 11); the demo doc
   records exactly what the commands printed.
4. Freshness re-verified after **any** `docs/*.md` edit (index rebuild +
   `verify_freshness`), because the corpus is `docs/*.md`.
5. Doc guards must assert doc-vs-code, not duplicate prose: a guard that
   re-states the doc proves nothing.
6. Full-suite runs need a **chain first** (the campaign↔`rfm_segments.json`
   alternation is characterised in the Task-10.4 log); expected index
   staleness after a chain is fixed by `uv run python -m nexus.ai.build_index`.
7. No new dependency without a fresh ADR-007 approval (`evidently`/`aws`
   stay deferred); no new ADR unless Q1–Q3 forces one.
8. Backward compatible (Rule 12): additive docs/guards only; existing
   README/PROJECT_STATUS parity guards must keep passing (update both count
   claims together).
9. Warehouse stays read-only; Neo4j read-only for the API surface; the
   `decisions/*.json` tracking question and Gates B/C remain open user items.
