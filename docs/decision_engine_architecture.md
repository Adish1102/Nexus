# NEXUS — Decision Engine Architecture

> Task 6.10 — the operator's and interviewer's view of the Phase-6 prescriptive
> system: how it is wired, the business rules and formulas it applies, the
> declared assumptions behind every number, how it is evaluated, and worked
> examples taken verbatim from the committed `decisions/*.json` artefacts.
> Companion documents: `docs/decision_framework.md` (contract + success
> criteria), `docs/phase6_evaluation.md` (generated observed status of S1–S9),
> `docs/interview_technical_explanation.md` (short version).
> Doc-rot guard: `tests/unit/test_decision_engine_docs.py` re-derives every
> headline number from the artefacts and proves the quoted examples are
> byte-verbatim (ADR-010 pattern).

## 1. Purpose and scope

NEXUS answers *"What should the business do next?"* for an e-commerce
marketplace snapshot (Olist, 2016–2018). The decision engine turns read-only
Phase 0–5 evidence — saved model bundles, KPI views, observed sales — into a
prioritised, fully explained recommendation stream that a human decision-maker
consumes through an API, a static Decision Center page, and Power BI.

In scope: retention, inventory, campaign, unified merge, API, dashboards,
evaluation. Out of scope (by contract, `docs/decision_framework.md` §1): any
causal-impact claim, any number not derivable from observed data, any
modification of Phase 0–5 evidence.

## 2. Architecture at a glance

### 2.1 Data flow

```
[ Evidence layer — read-only ]        [ Declared parameters ]
 4 model bundles + metrics JSONs       costs, budgets, caps, z-levels,
 27-table warehouse (facts/dims)        recovery rate, service level, weights
        │                                      │
        ▼                                      ▼
[ Scoring ]  churn risk · calibrated P(reorder) · value · RFM segment ·
             observed 60-day revenue at risk · category demand/lead time
             (existing models are loaded, never refit)
        │
        ▼
[ Recommendation generation ]  eligibility rules → candidate actions
        │                      per business problem P1–P3 (see §3)
        ▼
[ Ranking & filtering ]  deterministic score composition (§4);
        │                dedupe + contradiction rules (§3.4)
        ▼
[ Exposure ]  decisions/*.json → FastAPI (6.7) → static Decision Center (6.8)
                           └────→ generated CSVs → Power BI (6.8)
```

Cross-cutting rules enforced by schema and tests (defined in
`docs/decision_framework.md` §4): evidence read-only (sha256 before/after
every run), every record carries reasoning + assumptions + uncertainty +
limitations, cost-aware decisions, honesty gate (no causal-impact language
without experimental evidence), determinism (same inputs ⇒ byte-identical
outputs; no timestamps; `allow_nan=False`; display rounding `%.6g`).

### 2.2 Module map

| Module | Role | CLI | Output |
|---|---|---|---|
| `src/nexus/prescriptive/retention.py` | P1: score 77,808 customers, apply rule table + cost gate, rank, cap the contact list | `uv run python -m nexus.prescriptive.retention` | `decisions/retention_recommendations.json` |
| `src/nexus/prescriptive/strategy_evaluation.py` | P1 evaluation: strategy comparison, ranking-criteria comparison, 5/10/20% sensitivity, population outcomes | `uv run python -m nexus.prescriptive.strategy_evaluation` | `decisions/retention_strategy_evaluation.json` |
| `src/nexus/prescriptive/inventory.py` | P2: per-category reorder point, safety stock, stockout/excess flags | `uv run python -m nexus.prescriptive.inventory` | `decisions/inventory_recommendations.json` |
| `src/nexus/prescriptive/campaign.py` | P3: segment→objective mapping, observed baselines with Wilson CIs, A/B analysis module | `uv run python -m nexus.prescriptive.campaign` | `decisions/campaign_recommendations.json` |
| `src/nexus/prescriptive/unified.py` | P4: merge P1–P3 into one schema, rank, dedupe, contradiction checks, filtering API | `uv run python -m nexus.prescriptive.unified` | `decisions/unified_recommendations.json` |
| `src/nexus/prescriptive/phase6_evaluation.py` | Recompute S1–S9 status + usefulness from the five artefacts | `uv run python -m nexus.prescriptive.phase6_evaluation` | `docs/phase6_evaluation.md` |
| `src/nexus/prescriptive/dashboard_export.py` | Flatten the unified artefact for the static page | `uv run python -m nexus.prescriptive.dashboard_export` | `dashboards/recommendations_data.js` |
| `src/nexus/api/` (`app.py`, `schemas.py`, `__main__.py`) | Read-only FastAPI over the unified artefact | `uv run python -m nexus.api` | HTTP endpoints (§2.3) |
| `powerbi/build_pbip.py` | Deterministic PBIP generator + CSV export of the unified artefact | `uv run python powerbi/build_pbip.py` | `powerbi/**`, `powerbi/data/*.csv` |

Engines run in dependency order (retention → strategy_evaluation → inventory →
campaign → unified → phase6_evaluation → build_pbip → dashboard_export);
`unified.py` reads the three P1–P3 artefacts strictly via its strict loader,
records their sha256, and re-verifies them after the write.

### 2.3 Exposure layer

- **API** (`src/nexus/api/app.py`): `GET /health` (liveness + artefact
  presence), `GET /api/v1/summary` (provenance, integrity, declared rules),
  `GET /api/v1/recommendations` (filters: source engine, type, entity type,
  `min_priority_percentile` 0–1, `limit` 1–1000, `offset`; reuses
  `unified.filter_recommendations`), `GET /api/v1/recommendations/{id}`
  (404 with actionable message). Optional `NEXUS_API_TOKEN` bearer auth with
  constant-time compare; read-only; localhost bind; 0 new DB tables.
- **Static Decision Center** (`dashboards/decision_center.{html,js}` +
  generated `recommendations_data.js`): works over `file://` (script-tag data,
  no server/CORS); 5 filters (engine, action, segment, product, priority),
  metric-class legend, detail panel with the four explanation fields verbatim.
- **Power BI** (`powerbi/`): `decision_center` page over 2 generated CSV
  partitions (2,076 wide rows + 10,380 long evidence rows); whole project
  generated by `build_pbip.py` — 8 tables / 20 measures / 5 pages / 37
  visuals. Validation gates: Gate A (PBIR schema) runnable here; Gate B
  (TabularEditor TMDL) and Gate C (Desktop smoke) pending — see §9.

## 3. Business rules

### 3.1 Retention (P1 — which customers, which intervention, in what order)

| Rule | Definition (as stored in the artefact) |
|---|---|
| Eligibility | observed revenue > 0 in (snapshot − 60d, snapshot] → 13,425 of 77,808 scored customers (64,383 excluded for no recent revenue) |
| Cost gate | paid intervention only if `recovery_rate × revenue_at_risk >= cost` (declared recovery rate 10%) — 45 eligible customers fail the gate → `no_action` |
| Discount rule | segment 1 only + value floor 100 BRL + cost gate; **churn probability never selects a discount** |
| Intervention costs | declared parameters: service recovery 25 BRL, loyalty recognition 5 BRL, automated re-engagement 1 BRL, discount = 10% of AOV |
| Ranking | composite priority (§4.1), ties by customer id |
| Contact cap | top 2,000 by priority (13,380 are actioned by the rules; 11,380 fall beyond the budget) |

Observed outcome of the rules: intervention counts across all eligible —
automated_reengagement 12,972, discount_10pct 242, loyalty_recognition 157,
no_action 45, service_recovery 9 (sums to 13,425); the2,000-contact list costs
**5,351.67 BRL** with a declared expected benefit of **99,591.97 BRL**
(assumption-declared projection, not a measured effect).

### 3.2 Inventory (P2 — what/when to reorder at category level)

| Rule | Definition |
|---|---|
| Reorder point | expected lead-time demand + safety stock (§4.3) |
| Stockout risk | empirical p90 of rolling round(L̄)-day demand totals exceeds the plan — the parametric plan is checked against real tails |
| Excess risk | expected lead-time demand < 1.0 unit, or zero window sales (independent rules — both may fire) |
| No recent demand | zero observed sales in the window → `no_replenishment` (counted, never dropped) |
| Ranking | stockout_risk first, then lead-time demand desc, then category asc |

Declared inputs: demand = observed category units in the 90-day window
(2018-03-03 exclusive → 2018-06-01 inclusive); lead time = **declared weak
proxy** from observed purchase→delivery durations (n = 77,873 delivered
orders, mean 13.4967 d, sd 10.0125 d, p50 11.18 d, p90 24.55 d); service
level 95% (z = 1.64485). Missing inventory inputs (stock levels, supplier
lead times, holding/stockout/order costs, per-category forecasts) are probed
absent at runtime and embedded in the artefact — never imputed.

### 3.3 Campaign (P3 — which segments suit which objective)

| Rule | Definition |
|---|---|
| Scope | population strategies (segment → objective), not contact lists — per-customer decisions stay in P1 |
| Eligibility | **pre-snapshot observables only** (RFM segment id, recency) so a group is never defined by its own outcome; outcomes measured in the future window (snapshot, label_end] |
| Baselines | observed conversion rate + Wilson 95% CI per objective — the comparison point a future experiment would beat |
| Incremental impact | structurally `null` with a reason: no control group or assignment mechanism exists (ADR-034) |
| A/B module | conversion (Wilson, Yates-corrected χ²) and revenue (Welch) analysis is fixture-validated and analysis-ready; `experiment_data_available: false` from a runtime probe |

Three objectives: `first_to_second_purchase` (segment 0, n = 75,435),
`grow_repeat_value` (segment 1, n = 2,373), `reactivate_dormant`
(recency > 180 d declared, n = 38,486).

### 3.4 Unified merge (P4 — one stream for the decision-maker)

- **One schema** on every record: `recommendation_id`, `source_engine`,
  `recommendation_type`, `target_entity`, `priority`, `supporting_metrics`,
  `reasoning`, `assumptions`, `uncertainty`, `limitations` — explanations
  carried **verbatim** from the source engines (test-enforced byte-equality;
  the merge adds no claims).
- **Ranking:** within-engine rank + percentile with its declared basis;
  global order = ranked first (percentile desc → source_engine asc →
  recommendation_id asc), campaign objectives unranked (`percentile: null`
  + reason) and sorted last. Percentile means *within-engine ordering
  strength only* — never a cross-domain value comparison.
- **Dedupe:** exactly one record per (entity_type, entity_id).
- **Contradiction rules:** engine scope (retention→customer,
  inventory→product_category, campaign→campaign_objective); discount only in
  segment 1; paid intervention only if expected benefit ≥ cost;
  `no_replenishment` ⇔ no-recent-demand flag; stockout_risk ⇒
  `reorder_point_plan`; campaign type == objective id.
- **Honesty gate:** banned causal-impact phrases scanned at build time.

Observed integrity block: 0 schema violations, 0 duplicates, 0 contradictions,
0 banned-language violations (2,076 records = 2,000 retention + 73 inventory +
3 campaign; 2,073 ranked + 3 unranked).

## 4. Formulas

### 4.1 Composite priority (retention)

```
priority = 100 × (0.5 × pct(revenue_at_risk) + 0.3 × pct(churn_risk)
                  + 0.2 × segment_weight)
pct(x)   = 1 − (rank(x) − 1) / n          # tie-safe rank percentile, within the scored population
ties     → customer_id ascending
```

Weights (0.5 value / 0.3 risk / 0.2 segment) are declared parameters
(ADR-031), fixed and unit-tested at Task 6.2, reused verbatim by the unified
ranker. Value sizing uses **observed** 60-day revenue at risk only; the CLV
value prediction is emitted but never sizes recommendations (its MAE CI spans
0 — `docs/customer_lifetime_value.md`).

### 4.2 Percentile (unified ranking)

Same `1 − (rank − 1)/n` over each engine's own ranked records (n = 2,000
retention, 73 inventory), carried with `source_basis`; verified independently
on all 2,073 ranked records by `tests/unit/test_phase6_validation.py`.
Priority bands: high ≥ 0.75, medium ≥ 0.25, low < 0.25, unranked → null.

### 4.3 Reorder point and safety stock (inventory)

```
safety_stock = z × sqrt(L̄ × σ_d² + d̄² × σ_L²)        z = norm.ppf(0.95) = 1.644854
reorder_point = d̄ × L̄ + safety_stock
```

where `d̄`/`σ_d` = observed daily demand mean/sd in the 90-day window,
`L̄`/`σ_L` = declared lead-time proxy mean/sd. `z` is computed from
`scipy.stats.norm.ppf(service_level)`, not typed.

### 4.4 Wilson interval (campaign baselines)

```
CI = (p̂ + z²/2n ± z × sqrt(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n),  z = 1.959963984540054
```

Closed-form Wilson score at 95% for every objective's observed conversion
rate; recomputed independently in `tests/unit/test_phase6_validation.py`.

### 4.5 Benefit/cost and sensitivity (retention evaluation)

```
declared benefit = recovery_rate × revenue_at_risk      b/c = declared benefit / cost
```

Sensitivity re-runs the identical rule table at recovery rates 5% / 10% /
20%; the base-rate row must reproduce the engine's own totals (test-enforced).
Observed b/c at10%: automated_reengagement 50.06, loyalty_recognition 6.40,
discount_10pct 1.85, service_recovery 1.58 (`docs/phase6_evaluation.md` §2.1).

## 5. Assumptions (declared, never silent)

Every parameter below is written into the artefacts and quoted in each
record's `assumptions` field; global assumptions live in
`docs/decision_framework.md` §3/§6.

| Parameter | Value | Kind |
|---|---|---|
| Recovery rate (benefit) | 10% of at-risk revenue | planning assumption, no experimental evidence |
| Contact cap | 2,000 | declared budget rule |
| Intervention costs | 25 / 5 / 1 BRL; discount 10% of AOV, floor 100 BRL | declared parameters, not vendor quotes |
| Value/risk/segment weights | 0.5 / 0.3 / 0.2 | declared composition (ADR-031) |
| Demand window (inventory) | 90 days instant window | observed history stands in for the future |
| Service level | 95% (z = 1.644854) | declared — no cost data exists to derive it |
| Lead time | observed delivery durations, labelled **weak proxy** | customer shipping ≠ supplier replenishment |
| Recency (dormant) | > 180 days from last pre-snapshot order | declared threshold |
| Outcome window | (snapshot, label_end] = 60 days | ADR-023 temporal contract |

## 6. Evaluation methods

- **Success criteria S1–S9** (`docs/decision_framework.md` §5, prospective
  targets): calculation correctness, determinism, evidence integrity,
  explanation coverage, honesty, conflict-freedom, ranking usefulness,
  coverage, reproducibility. Observed status, **recomputed from the committed
  artefacts at every render**: `docs/phase6_evaluation.md` (generated by
  `uv run python -m nexus.prescriptive.phase6_evaluation`) — Met S1–S6 and
  S9; S7 measured at association level (contact-list vs eligible-base reorder
  rate ratio 1.26275 — no treatment groups exist); S8 measured coverage
  13,425/13,425 eligible customers, 73/73 categories, 3/3 objectives
  (denominators stated separately, never pooled).
- **Independent arithmetic tests** (`tests/unit/test_phase6_validation.py`):
  percentile recomputed on all 2,073 ranked records, hand-computed b/c and S7
  anchors, hand-summed contact-list totals, closed-form Wilson for all three
  objectives — the tests never call the function they check.
- **Doc-rot guards** (ADR-010): `test_decision_framework.py`,
  `test_phase6_evaluation.py`, `test_workflow_docs.py`, and
  `test_decision_engine_docs.py` (this document + the interview brief) fail
  the suite if a cited path, ADR, module or number stops matching reality.
- **Determinism:** every engine rerun is byte-identical (sha256 asserted);
  regenerated artefacts are refreshed after every full-suite run because the
  suite retrains the models (ULP-level provenance drift; business numbers
  byte-stable).
- **Gates:** Power BI Gate A (PBIR schema) — succeeded, 0 errors, 0 warnings;
  Gates B/C pending (§9).

## 7. Worked examples (actual project data)

All three examples are copied **verbatim** from the committed artefacts —
`tests/unit/test_decision_engine_docs.py` asserts byte-equality against
`decisions/*.json`, so these quotes cannot drift from reality.

### 7.1 Retention — rank-1 contact (`decisions/retention_recommendations.json`)

| Field | Value |
|---|---|
| customer_id | `7b0eaf68a16e4808e5388c67345033c9` (rank 1, priority 91.8562) |
| segment | 1 — Recent · High-value · Repeat-heavy |
| churn risk | 0.996819 (calibrated P(reorder) 0.00318073) |
| revenue at risk | 2,340.08 BRL (observed 60-day history) |
| intervention | `discount_10pct` — cost 117.00 BRL vs declared benefit 234.01 BRL (cost gate passed) |

> Observed 60-day revenue at risk 2340.08 BRL (historical total 2340.08 BRL,
> AOV 1170.04 BRL); calibrated P(reorder)=0.0032 -> churn risk 0.9968; RFM
> segment 1 'Recent · High-value · Repeat-heavy'; discount_10pct at declared
> cost 117.00 BRL vs declared expected benefit 234.01 BRL (10% of at-risk
> revenue) - cost gate passed; contact rank 1 within the 2000-contact cap.

(verbatim `reasoning`; the same record carries four `assumptions`, one
`uncertainty` statement and four `limitations` — shown in full by the
Decision Center detail panel).

### 7.2 Inventory — stockout-risk category (`decisions/inventory_recommendations.json`)

| Field | Value |
|---|---|
| category | `cine_photo` (priority rank 1) |
| observed demand | 30 units / 90d over 25 active days (mean 0.32967/day, sd 0.597308) |
| lead-time proxy | mean 13.4967 d, sd 10.0125 d, p90 24.55 d (n = 77,873) |
| plan | lead-time demand 4.44947 + safety stock 6.51967 = reorder point 10.9691 units (ceil 11) |
| flag | `stockout_risk: true` — empirical p90 11.0 exceeds the plan 10.97 |

> Observed demand 30 units over 25 active days (mean 0.3297/day, sd 0.5973);
> declared lead-time proxy 13.4967 d (sd 10.0125 d, p90 24.5500 d, n=77873
> delivered orders); at declared service level 95% (z=1.644854): lead-time
> demand 4.45 + safety stock 6.52 = reorder point 10.97 units. stockout risk:
> empirical p90 lead-time demand 11.00 exceeds the plan 10.97 — the normal
> approximation under-covers observed tails.

(verbatim `reasoning`). Engine totals: 73 categories, 4 stockout risk,
11 excess risk, 1 zero-sales (`security_and_services`, counted not dropped),
total safety stock 4,385.23 u, total reorder point 7,870.35 u.

### 7.3 Campaign — objective baseline (`decisions/campaign_recommendations.json`)

| Field | Value |
|---|---|
| objective | `first_to_second_purchase` — target segment 0 (pre-snapshot RFM) |
| list size | 75,435 customers |
| observed baseline | 285 conversions in the 60-day future window = 0.377809% (Wilson 95% CI [0.336484%, 0.424187%]) |
| observed revenue | 46,260.62 BRL (0.6133 BRL/customer) |
| incremental impact | `null` — "no control group or assignment mechanism exists — incremental impact is structurally unobservable in this dataset (ADR-034)" |

> Target rule: segment_id == 0 (RFM k-means on features <= snapshot) -> list
> of 75435 scored customers; observed baseline (no campaign recorded): 285
> converted in the 60-day future window = 0.377809% (Wilson 95% CI [0.336484%,
> 0.424187%]), observed window revenue 46260.62 BRL (0.6133 BRL/customer).
> Eligibility uses pre-snapshot observables only; outcomes are measured after
> the snapshot, so the group is never defined by its own outcome.
> incremental_impact = null: no control group exists — a future randomized
> experiment would use these baselines as the comparison.

(verbatim `reasoning`).

### 7.4 The same records in the unified stream (`decisions/unified_recommendations.json`)

`retention:customer:7b0eaf68…` → `global_rank` 2, percentile 1.0;
`inventory:category:cine_photo` → `global_rank` 1, percentile 1.0;
`campaign:objective:first_to_second_purchase` → `global_rank` 2074,
percentile `null` (population strategy, sorts after all ranked records).
Each unified record repeats the engine's four explanation fields verbatim.

## 8. Verification and regeneration

```powershell
# regenerate everything in dependency order (after a full-suite run)
uv run python -m nexus.prescriptive.retention
uv run python -m nexus.prescriptive.strategy_evaluation
uv run python -m nexus.prescriptive.inventory
uv run python -m nexus.prescriptive.campaign
uv run python -m nexus.prescriptive.unified
uv run python -m nexus.prescriptive.phase6_evaluation
uv run python powerbi/build_pbip.py
uv run python -m nexus.prescriptive.dashboard_export

# guards + validation
uv run pytest tests/unit/test_decision_engine_docs.py tests/unit/test_decision_framework.py tests/unit/test_phase6_validation.py tests/unit/test_phase6_evaluation.py -q
uv run ruff check src/nexus/prescriptive src/nexus/api tests/unit/test_decision_engine_docs.py

# API smoke
uv run python -m nexus.api --host 127.0.0.1 --port 8000     # GET /health, /api/v1/summary
```

The full suite (1,085 tests as of Task 10.5; 564 at Task 6.9) retrains the
models, so always run
the regeneration chain above afterwards; business numbers are byte-stable
across this cycle (proven by the guards).

## 9. Limitations and outstanding work

- **No causal data:** no experiment, treatment or campaign log exists in the
  dataset — all benefits are assumption-declared projections; S7/S8-style
  evidence is association-level only (`docs/phase6_evaluation.md` §5).
- **Weak-signal models are used as ranks:** churn AUC 0.539–0.556; the
  combined CLV score does not rank (Spearman −0.0063) — engines emit ordered
  lists, never verdicts.
- **No inventory data:** reorder plans are grounded in observed sales and a
  declared lead-time proxy, not warehouse state.
- **Snapshot world:** one marketplace, 2016–2018 — recommendations describe
  that population, not today's business.
- **Outstanding:** Gate B (TabularEditor) and Gate C (Power BI Desktop smoke
  of the Decision Center page) pending a human session; Phase 9 complete; Phase 10 complete; Phase 11 in progress; repo state
  tracked in `docs/PROJECT_STATUS.md`.
