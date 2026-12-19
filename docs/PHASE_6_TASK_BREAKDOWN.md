# NEXUS — Phase 6 Task Breakdown: Prescriptive Analytics / Decision Engine

> Permanent Phase 6 tracker (execution rule: create and maintain this file).
> Status rows are updated here after every completed task, alongside
> `docs/PROJECT_STATUS.md`.
> Created 2026-12-15 during the pre-Task-6.1 read-only inspection; no code or
> data was modified to create it.

## Status

| Task | Status | Completed On |
|---|---|---|
| 6.1 Prescriptive analytics requirements and decision framework | Completed 2026-12-15 | `docs/decision_framework.md` + guard `tests/unit/test_decision_framework.py` (6 tests); suite **364 passed** |
| 6.2 Customer retention decision engine | Completed 2026-12-15 | `src/nexus/prescriptive/retention.py` → `decisions/retention_recommendations.json`; 18 unit + 6 integration tests; suite **388 passed**; ADR-031 |
| 6.3 Retention strategy evaluation and prioritization | Completed 2026-12-16 | `src/nexus/prescriptive/strategy_evaluation.py` → `decisions/retention_strategy_evaluation.json` (15,129 bytes, sha `6663FC91…EEC6A`); 6.2 refactored to expose `compute_decisions` (artefact byte-stability proven); 11 unit + 8 integration tests; suite **407 passed**; ADR-032 |
| 6.4 Inventory and demand-based decision engine | Completed 2026-12-16 | `src/nexus/prescriptive/inventory.py` → `decisions/inventory_recommendations.json` (192,336 bytes, sha `2535B185…F7E8`); declared lead-time proxy (delivery durations p50 11.18 / p90 24.55 d, n=77,873, canonical-sorted for byte-determinism), empirical-p90 stockout flag, zero-inputs documented via runtime `information_schema` probe; 16 unit + 10 integration tests; suite **433 passed** (641.70s); ADR-033 |
| 6.5 Marketing and customer campaign decision engine | Completed 2026-12-16 | `src/nexus/prescriptive/campaign.py` → `decisions/campaign_recommendations.json` (19,726 bytes, sha `99D18F20…56B4F0`); 3 objectives with pre-snapshot-only eligibility, A/B module fixture-validated with runtime no-experiment probe, Wilson CIs + association test anchored to Phase-4 evidence; 14 unit + 9 integration tests; suite **456 passed** (599.47s); ADR-034 |
| 6.6 Unified recommendation engine | Completed 2026-12-16 | `src/nexus/prescriptive/unified.py` → `decisions/unified_recommendations.json` (5,682,767 bytes, sha `4F2A49EF…CAC0D29`): merges the three P1–P3 artefacts into **one P4 schema** (type, target, priority, metrics, reasoning, assumptions, uncertainty, limitations — explanations carried **verbatim**, no re-scoring) → 2,076 records (2,000 retention + 73 inventory + 3 campaign), 2,073 ranked + 3 unranked population strategies; within-engine rank + percentile kept with declared cross-domain caveat, deterministic global order; dedupe/contradiction/banned-language checks all **0 violations**; 24 unit + 10 integration tests; suite **490 passed** (615.53s); ADR-035. Post-suite regeneration refreshed campaign/retention/evaluation/unified shas (business numbers byte-stable) |
| 6.7 Decision engine API and database integration | Completed 2026-12-16 | `src/nexus/api/` (app.py + schemas.py + `__main__.py`) → read-only FastAPI app over `decisions/unified_recommendations.json`: `GET /health`, `GET /api/v1/summary` (provenance + integrity + rules), `GET /api/v1/recommendations` (enum/bound-validated filters + pagination), `GET /api/v1/recommendations/{id}`; optional `NEXUS_API_TOKEN` bearer auth (user decision), **0 new DB tables** (artefacts stay canonical, ADR-036); 25 unit + 9 integration tests; suite **524 passed** (771.39s); ADR-036 |
| 6.8 Decision center and business dashboard integration | Completed 2026-12-16 | **User decisions:** (1) static HTML Decision Center in `dashboards/` (no React — Phase 7 keeps that decision); (2) Power BI slice = generated CSVs from the unified artefact (0 new DB tables, consistent with ADR-036). Metric-class taxonomy lives once in `unified.py` (`METRIC_CLASSES` 15 metrics, `EXCLUDED_NUMERIC` 2, `classify_metrics` fail-fast on unclassified numeric leaves, `priority_band` high ≥ 0.75 / medium ≥ 0.25 / low < 0.25 / unranked = null) and both exporters consume it. `dashboards/decision_center.{html,js}` + generated `dashboards/recommendations_data.js` (5,606,954 B, script-tag data → works over `file://`, no server/CORS): 5 filters (engine/action/segment/product/priority), class legend, detail panel with verbatim reasoning/assumptions/uncertainty/limitations, %.6g formatting, honesty footer. `powerbi/build_pbip.py` exports `data/recommendations.csv` (2,076 rows × 18 cols, 723,099 B) + `data/recommendation_metrics.csv` (10,380 rows × 5 cols, 1,712,735 B) read by 2 new CSV-partition tables + new `decision_center` page (4 cards + 3 bars + table + 5 dropdown slicers) → **8 tables / 20 measures / 5 pages / 37 visuals**. Observed: classes 2,155 actual / 4,000 model prediction / 4,225 estimated outcome; bands 520 high / 1,036 medium / 517 low / 3 unranked; engines 2,000/73/3. **Gate A `succeeded` (0 errors, 0 warnings)** — also fixed the pre-existing Gate-A failure (Phase-3 Desktop save had stripped `$schema` from `nexus.pbip`/`definition.pbir`; regenerating restores it — documented in `powerbi/README.md`). 17 new tests (9 dashboard-export incl. node cross-check of the JS filter/format logic against Python, 4 pbip structural/CSV, 4 unified taxonomy/band) → suite **541 passed** (524 + 17; real run 2026-12-16, 307.24s); decisions + API + dashboard integration re-run **99 passed** (39.53s); post-suite regeneration of all five `decisions/*.json` in dependency order (business numbers byte-stable; inventory sha unchanged `2535B185…F7E8`, unified refreshed to `B4D66E98…A7A9`) + both exports rebuilt + Gate A re-run clean. New **ADR-037**. Disclosures: Gate B (TabularEditor) unavailable in this environment; Gate C (Desktop smoke) pending a human Power BI Desktop session; **no relationship** between the two new tables (unvalidatable TMDL without Gate B — the class-composition bar reads its own table unfiltered); generated M uses absolute CSV paths (re-run the generator after moving the repo). Debug: slicer role must be `Values`, not `Selector` (Gate A `PBIR_ROLE_UNKNOWN` ×10 — found by running Gate A); slicer height must be ≥ 76 px with the default header (28 + 32 + 8 + 8); node writes UTF-8 but Python `text=True` decoded cp1252 on this box → explicit `encoding="utf-8"` in the cross-check subprocess |
| 6.9 Testing, validation, and evaluation | Completed 2026-12-18 | **User decisions at 6.9:** (1) evaluation delivered as a **generated doc + guard tests** (not hand-written); (2) `filter_recommendations` hardened with fail-fast validation (API already validated; no caller affected). **`tests/unit/test_phase6_validation.py` (13 tests)** — independent recomputation of every headline formula against the committed artefacts (never calls the function it checks): percentile `1-(rank-1)/n` verified on all **2,073** ranked records, hand percentile anchors, b/c ratios (hand anchor 93,005.32/1,858.00 = 50.0567), contact-list totals hand-summed (2,000 counts; cost 5,351.67 / benefit 99,591.97 at display tolerance), S7 ratio recomputed ((19/2,000)/(101/13,425) = **1.26275**), S8 coverage denominators cross-checked across three artefacts, closed-form **Wilson intervals** for all 3 campaign objectives; plus missing/edge/invalid/conflicting: empty stream passes all integrity checks, conflicting-duplicate kind (`conflicting duplicate:` vs `duplicate:`), corrupt JSON → `JSONDecodeError`, NaN literal → refused `ValueError`, filter fail-fast (`limit < 1`, percentile outside 0–1 raise `ValueError`; unknown values → `[]` declared). **PBIP byte-determinism test** (in-place rebuild, 63-file tree) — caught the documented absolute-path trade-off (different out dirs bake different `File.Contents`) → determinism asserted for a fixed location with the path behavior pinned. **`src/nexus/prescriptive/phase6_evaluation.py`** → `docs/phase6_evaluation.md` (10,181 B, deterministic): S1–S9 status table with evidence **recomputed from the five artefacts** (S1–S6 + S9 **Met**, S7 **measured — association-level** ratio 1.26275 with the no-treatment-groups caveat, S8 **measured** coverage 13,425/13,425 · 73/73 · 3/3), usefulness tables (strategy b/c, sensitivity 5/10/20%, ranking criteria top-2,000, inventory summary, campaign Wilson CIs), honesty block (5/5 + 3/3 effect fields structurally null, `causal_evidence_available: False`, `experiment_data_available: False`), consolidated methodological + process limitations; `docs/decision_framework.md` §5 gains a pointer to it. **9 doc-rot guards** (`test_phase6_evaluation.py`): sections, S1–S9 ↔ framework §5, every cited test name exists, cited paths/ADRs resolve, headline numbers re-derived from artefacts, byte-determinism, freshness (committed == fresh render), banned-phrase scan, no timestamps. ruff clean; targeted **153 passed** (129.00s); full suite **564 passed** (541 + 23; real run 2026-12-18, 495.96s); post-suite regeneration of all five `decisions/*.json` (business numbers byte-stable; inventory sha unchanged `2535B185…F7E8`, unified `3070E59C…AD09`) + evaluation doc + PBIP + dashboard export rebuilt; **Gate A succeeded (0 errors, 0 warnings)**; decisions + API + dashboard + framework guards re-run **153 passed**. **No new ADR** (reuses the 5.3/5.6 generated-doc + guard pattern; the hardening is fail-fast consistency with `percentile_from_rank`). Debug: determinism test failed across different out dirs (absolute CSV paths — by design, pinned instead); the guard's path regex swallowed the fenced ```powershell block → strip fences + skip whitespace tokens; the CLI's printed "62 files" is the generator's internal write counter (excludes the 2 CSVs) vs 63 files on disk |
| 6.10 Phase 6 documentation and completion | Completed 2026-12-18 | **User decisions at 6.10:** (1) two docs — architecture + separate interview brief; (2) worked examples **hand-written with guard test** (not generated); (3) **targeted** README update. **`docs/decision_engine_architecture.md`** (22,152 B, hand-written): purpose/scope, data-flow diagram + module map (9 modules with CLIs → outputs), exposure layer (API endpoints, static Decision Center, Power BI, gates), business rules for P1–P4 (eligibility/cost-gate/discount/contact-cap; reorder-point/flags/ranking; pre-snapshot eligibility/structural nulls; unified schema/ranking/dedupe/6 contradiction rules), formulas (composite priority 100×(0.5·pct(value)+0.3·pct(risk)+0.2·segment), percentile 1−(rank−1)/n, safety stock z·√(L̄σ_d²+d̄²σ_L²) with z=1.644854, closed-form Wilson z=1.959963984540054, b/c + 5/10/20% sensitivity), declared-assumptions table (10 parameters with kind), evaluation methods (S1–S9 + generated status + independent arithmetic tests + doc-rot guards + determinism + gates), **3 worked examples copied verbatim from the committed artefacts** (retention rank-1 customer `7b0eaf68…` priority 91.8562 / risk 0.996819 / 2,340.08 BRL at risk / discount cost 117.00 vs benefit 234.01; inventory `cine_photo` 30 u/90d, LT demand 4.44947 + SS 6.51967 = ROP 10.9691, empirical p90 11.0 > plan; campaign `first_to_second_purchase` 285/75,435 = 0.377809% Wilson [0.336484%, 0.424187%], 46,260.62 BRL, incremental_impact null) + their unified-stream ranks, verification/regeneration commands, limitations/outstanding work. **`docs/interview_technical_explanation.md`** (4,864 B): 60-second answer, architecture in 4 layers, defendable-numbers table, 4 trade-offs, honest limitations. **README targeted update:** phase list 0–6 **complete** / 7 *(next)*, new "Decision Engine (Phase 6)" section (artefacts/API/dashboard/Power BI quick-start + 8-command regeneration chain + 4 doc links), Project Status paragraph with **576 passing tests** + ADR-001…037 + deliverable links. **`tests/unit/test_decision_engine_docs.py` (12 tests, ADR-010 pattern):** sections (10 + 5), every `python -m` resolves with `__main__` guard (package → `__main__.py` — `nexus.api` initially failed the origin check), cited paths/globs/brace-globs exist (`decision_center.{html,js}`), cited ADRs exist, engine-CLI coverage (8 modules), headline numbers re-derived from the 5 artefacts + 2 Phase-4 evidence JSONs (counts, money `%,.2f`, `%.6g` floats, b/c `%.2f`, Wilson percent `%.6g`, AUC `%.3f`, |Spearman| `%.4f`, global ranks with rank-drift assertion), 3 worked examples byte-verbatim (blockquote-stripped + whitespace-normalised), banned-phrase scan, no clock times, README phase-status/link guards. ruff clean (`src tests`); full suite **576 passed** (564 + 12; real run 2026-12-18, 611.61s); post-suite regeneration of all five `decisions/*.json` (business numbers byte-stable; inventory sha unchanged `2535B185…F7E8`, unified `C8EE6BFA…5997`) + evaluation doc (10,181 B) + PBIP + dashboard export rebuilt; **Gate A succeeded (0 errors, 0 warnings)**. **No new ADR** (documentation-only task, no decision change). Debug: strategy `benefit_cost_ratio` is **null** for `no_action` (formatting crashed → None-guard; doc only cites the 4 non-null ratios); markdown line-wrap broke an exact-substring number check → numbers asserted against whitespace-normalised text |

## Dependencies (identified during inspection, 2026-12-15)

```
6.1 (framework, KPI/inputs/constraints/success criteria)
 ├──> 6.2 (retention engine)  ──> 6.3 (strategy evaluation)
 │         │
 │         └──────────────┐
 ├──> 6.4 (inventory)     ├──> 6.6 (unified engine) ──> 6.7 (API) ──> 6.8 (dashboards)
 └──> 6.5 (marketing) ────┘                                   │
        (6.2 supplies segments/targets)                       └──> 6.9 (tests/eval) ──> 6.10 (docs)
```

- **6.1 is the gate**: no engine starts until the decision framework is approved.
- **6.3 needs 6.2** (it ranks the interventions 6.2 defines).
- **6.6 needs 6.2 + 6.4 + 6.5** (it merges their outputs; the recommendation
  data structure it defines is also what 6.7 exposes and 6.9 validates).
- **6.7 needs 6.6**; **6.8 needs 6.6 + 6.7 outputs** (user decision: its two
  exports read the unified artefact directly — a static HTML page over a
  generated script-tag file, and CSV partitions for Power BI — so no API or
  React dependency; Phase 7 may still add the React page on top of 6.7's API).
- **6.9 runs continuously** per task (each task ships its own tests) and does
  the final cross-engine evaluation; **6.10 is last**.

### Known constraint: Phase-7 overlap (decided at Task 6.7)

- `src/nexus/api/` is an **empty Phase-0 placeholder** (only `__init__.py`,
  commit `20ce346`) — no backend exists yet; Phase 7 owns "FastAPI backend and
  React frontend".
- **Decision (user-confirmed 2026-12-16 at Task 6.7): option (a)** — build a
  **minimal FastAPI app inside `nexus.api`** that Phase 7 later extends (no new
  dependency: `fastapi`, `uvicorn`, `pydantic` already in `pyproject.toml`);
  security posture = optional `NEXUS_API_TOKEN` bearer auth (unset = open local
  dev). Same question remains open for 6.8's React page.

## Inspection-derived constraints (observed, do not violate)

1. **No causal or experimental data exists.** Every Phase 1–4 document states
   "association, not causal effect"; there are no treatment/control groups, no
   campaign logs, no A/B assignments anywhere in the 9 Olist CSVs or the
   warehouse. Tasks 6.3/6.5 must therefore label every benefit estimate as an
   **assumption-based projection**, never an observed or causal uplift, and
   Task 6.5's A/B tooling can only be *analysis-ready* (validated on
   synthetic/fixture data) until a real experiment exists.
2. **No inventory data exists.** The 9 CSVs contain sales, products (incl.
   weight/dimensions), sellers, orders and shipping timestamps — but **no stock
   levels, no supplier lead times, no holding/stockout costs**. Task 6.4 may
   compute reorder points/safety stock only where lead-time and demand
   assumptions are explicitly stated and defensible (e.g., observed
   purchase→delivery durations as a lead-time proxy); missing inputs must be
   documented, never invented (ADR-011: dropped/counted, never imputed).
3. **Forecast output is a single aggregate series** (total daily orders,
   480 days, 2017-05-01 → 2018-08-23, mean 189.70/day — observed in
   `models/forecast_metrics.json`): per-product demand forecasts do not exist;
   6.4 reuses it only at the level it actually supports.
4. **Model outputs available for reuse** (read-only evidence, sha-guarded):
   `churn_model.joblib` (P(will_reorder) + F1 threshold), `clv_model.joblib`
   (propensity + Platt + value model), `rfm_model.joblib` (KMeans k=2),
   `forecast_model.joblib`, and their metrics JSONs. No per-customer scores are
   persisted — engines score with the saved bundles using the documented
   feature-builder contract (ADR-028/ADR-030; `models/*` is gitignored, so
   registry-pinned bytes via `models:/nexus-*@champion` are the reproducible
   path).
5. **Existing decision-support KPIs** to build on: 7 analytics views
   (revenue trends, retention cohorts, category performance, seller scorecard,
   delivery KPIs by state, monthly CSAT) + Power BI semantic model (6 tables,
   4 pages) + Phase-4 statistical tests (all association-only).
6. **Reserved homes**: `src/nexus/prescriptive/` (empty placeholder, commit
   `20ce346`) is the package for all Phase-6 engines; `src/nexus/api/` for the
   API; `ops.etl_runs` audit table is the precedent for any
   recommendation-persistence table (new tables only where necessary, task 6.7).
7. **Suite baseline entering Phase 6: 358 passed** (observed 2026-12-15);
   integration tests require live PostgreSQL (else skip); generated documents
   are deterministic (no timestamps, `allow_nan=False`, `%.6g` display,
   sha256-guarded evidence — Rules 11/14).

## Tasks

### Task 6.1 — Prescriptive Analytics Requirements and Decision Framework

- Inspect existing business KPIs, analytical outputs, ML models, and database schema.
- Identify which existing outputs can support business decisions.
- Define the business problems the decision engine will address.
- Define decision inputs, constraints, expected outputs, assumptions, and limitations.
- Establish measurable success criteria.
- Document the decision framework.

### Task 6.2 — Customer Retention Decision Engine

- Use existing customer churn predictions and customer segmentation.
- Calculate customer-level retention risk.
- Estimate customer value and revenue at risk using defensible historical data.
- Prioritize customers for retention interventions.
- Design intervention strategies based on customer segments.
- Account for campaign costs and avoid recommending discounts solely because churn probability is high.
- Provide explanations for every recommendation.

### Task 6.3 — Retention Strategy Evaluation and Prioritization

- Compare possible retention interventions.
- Define eligibility rules and intervention costs.
- Estimate expected benefits using clearly stated assumptions.
- Distinguish predicted retention probability from incremental treatment effect.
- Avoid claiming causal impact without valid experimental or causal evidence.
- Rank recommendations using business-relevant criteria.

### Task 6.4 — Inventory and Demand-Based Decision Engine

- Inspect available sales, product, seller, and delivery data.
- Reuse existing demand forecasting outputs where appropriate.
- Define inventory-related business metrics.
- Calculate reorder points and safety stock only when lead-time and demand assumptions are supported.
- Identify stockout and excess-inventory risks.
- Generate explainable inventory recommendations.
- Clearly document missing inventory data and assumptions.

### Task 6.5 — Marketing and Customer Campaign Decision Engine

- Identify customer segments suitable for marketing interventions.
- Define campaign objectives and evaluation metrics.
- Use statistical evidence and existing customer analytics.
- Support A/B testing analysis with treatment/control comparisons.
- Calculate conversion, revenue, and incremental impact where the data supports it.
- Do not claim causal effects from observational comparisons alone.

### Task 6.6 — Unified Recommendation Engine

- Combine retention, inventory, and marketing recommendations.
- Establish a consistent recommendation data structure.
- Include recommendation type, target entity, priority, supporting metrics, reasoning, assumptions, uncertainty, and limitations.
- Implement transparent ranking and filtering.
- Prevent duplicate or contradictory recommendations.

### Task 6.7 — Decision Engine API and Database Integration

- Inspect the existing backend architecture before implementation.
- Integrate the decision engine using the existing project conventions.
- Add appropriate database models or tables only where necessary.
- Expose recommendations through well-designed API endpoints.
- Validate requests and responses.
- Implement error handling, logging, and appropriate security.

### Task 6.8 — Decision Center and Business Dashboard Integration

- Integrate recommendations into the existing frontend and Power BI reports where appropriate.
- Show priority, business impact, supporting evidence, and recommended action.
- Allow filtering by recommendation type, customer segment, product, and priority where supported.
- Clearly distinguish actual metrics, model predictions, and estimated outcomes.

### Task 6.9 — Testing, Validation, and Evaluation

- Write unit and integration tests.
- Validate calculations against independently computed examples.
- Test missing data, edge cases, invalid inputs, and conflicting recommendations.
- Check that recommendations are reproducible.
- Evaluate usefulness against defined business criteria.
- Document limitations and unresolved issues.

### Task 6.10 — Phase 6 Documentation and Completion

- Document the decision engine architecture.
- Document business rules, formulas, assumptions, and evaluation methods.
- Provide example recommendations using actual project data.
- Update README and project status documentation.
- Record completed tasks and outstanding work.
- Prepare a concise technical explanation suitable for interviews.

## Execution rules (carried from the Phase-6 brief)

1. Read-only repository inspection first; inspect Phase 0–5 outputs before designing.
2. No duplicate functionality; no code/data changes during initial inspection.
3. Present breakdown + dependencies, then wait for approval before Task 6.1.
4. Exactly one task at a time, established 12-section response format per task.
5. Complete implementation details, exact commands, expected outputs, validation steps.
6. Stop after each task and wait for confirmation.
7. Never fabricate model performance, financial benefits, business metrics, or experimental results.
8. Update this file as tasks are completed.
