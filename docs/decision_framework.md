# NEXUS — Prescriptive Requirements & Decision Framework

> Task 6.1 — the contract every Phase-6 engine is built and tested against.
> Claims about *existing* performance cite observed values from the evidence
> JSONs (read-only, sha256-guarded); success criteria below are **prospective
> targets**, not claimed results. `tests/unit/test_decision_framework.py`
> fails the suite if a cited path, ADR, measure or evidence key disappears
> (ADR-010 doc-rot pattern).

## 1. Purpose and scope

NEXUS answers "What should the business do next?" This document defines:

- which **existing** Phase 0–5 outputs can support decisions (§2),
- the **business problems** the decision engine will address, with inputs,
  constraints, outputs, assumptions and limitations (§3),
- the **framework** all engines share (§4),
- **measurable success criteria** (§5), and
- global **assumptions and limitations** (§6).

Scope: retention (6.2/6.3), inventory (6.4), marketing (6.5), unified
recommendations (6.6), API (6.7), dashboards (6.8), validation (6.9),
documentation (6.10). Out of scope: any causal uplift claim, any number not
derivable from observed data, any modification of Phase 0–5 evidence.

## 2. Existing outputs that can support decisions

### 2.1 KPI layer (observed)

| Source | Measures/outputs | Decision support |
|---|---|---|
| 7 analytics views (`sql/analytics/*.sql` → `analytics.v_*`) | revenue trends, retention cohorts, category performance, seller scorecard, delivery KPIs by state, monthly CSAT | baseline context, cohort health, category/seller prioritisation |
| Power BI semantic model (16 measures across 6 tables) | Total Revenue, Total Orders, Average Order Value, Revenue to Date, Average CSAT, Scored Orders, Delivered Orders, Late Orders, Late Rate %, Avg Delivery Days, Median Delivery Days, Cohort Customers, Category Count, Top Category Share %, Seller Count, Avg Seller Rating | executive monitoring of the same KPIs |
| Phase-4 statistics (`docs/statistical_analysis.md`) | association tests (lateness↔CSAT, state rate differences, repeat-customer survival) | **association only** — never a treatment-effect input |

### 2.2 ML layer (observed values, evidence JSONs)

| Model | Observed performance | Decision use |
|---|---|---|
| Churn → `will_reorder` (`churn_metrics.json`) | cohorts train 26,666 / val 17,295 / test 33,847 (rates 0.334% / 0.330% / 0.505%); best `logistic_regression` val AP 0.0156, ROC AUC 0.556, test AP 0.0086, AUC 0.539, operating threshold 0.791 | **ranking** for contact prioritisation — discrimination is weak by construction (<1% base rate), so outputs are ordered lists, never "will churn" verdicts |
| CLV hurdle (`clv_metrics.json`) | population 77,808, reorderers 317 (0.407%), window revenue 52,079.18 BRL; value model `lightgbm_value` val MAE 105.68 (n=57) vs 111.35 mean-baseline, test MAE 104.15 (n=171) vs 107.40, paired improvement CI [−3.50, +10.37] **spans 0**; combined score Spearman −0.0063, top-decile lift 1.06 | value-at-risk sizing with an honest caveat: the value model beats baseline only non-significantly and the combined score does not rank test customers (reported, not hidden) |
| RFM segments (`rfm_segments.json`) | k=2: segment 0 "Recent – Low-value" n=75,435 (96.95%, median recency 178 d, monetary 104.42 BRL, revenue 12,030,228.22 BRL); segment 1 "Recent – High-value – Repeat-heavy" n=2,373 (3.05%, recency 161 d, freq 2, monetary 221.93 BRL, revenue 728,444.95 BRL) | treatment differentiation (who gets a high-touch vs low-touch intervention) |
| Demand forecast (`forecast_metrics.json`) | single daily series 2017-05-01→2018-08-23 (480 days, mean 189.70/day); best `ridge` val MAE 26.68, MASE 0.730; test MAE 27.82, MASE 0.761 (scale 36.55, seasonal period 7) | aggregate demand planning signal — **not** per-product (§6) |

Model artefacts are loaded read-only via the documented bundle contract
(`docs/training_inference_workflow.md` §4); byte-reproducible pins live in the
registry (`models:/nexus-*@champion`, ADR-030).

### 2.3 Data layer (observed)

27 tables across `raw` (9) / `staging` (9) / `analytics` (8) + `ops.etl_runs`
(`sql/ddl.sql`): facts `fact_order_items` (112,650), `fact_orders` (99,441),
`fact_payments`; dims `dim_customer/product/seller/date/zip`. Available for
decisions: sales history, product attributes (incl. weight/dimensions), seller
and delivery timestamps, payments, reviews. **Absent:** stock levels, supplier
lead times, holding/stockout costs, campaign logs, treatment assignments,
customer contactability (§3 P2/P3, §6).

## 3. Business problems for the decision engine

### P1 — Retention prioritisation (Tasks 6.2, 6.3)

| Aspect | Definition |
|---|---|
| Decision | Which customers to contact this cycle, with which intervention, in what order, under a cost budget |
| Inputs | churn P(will_reorder) (ranked), CLV components (propensity, calibrated value), RFM segment, observed historical value/revenue at risk, eligibility flags |
| Constraints | declared campaign budget/cost table; contact-capacity limit; **never** recommend a discount solely because churn probability is high (cost must buy expected value); no causal uplift claim |
| Expected outputs | ranked customer records: target, priority, intervention, expected benefit (assumption-declared), cost, explanation, uncertainty, limitations |
| Assumptions | historical value≈ future value at risk (snapshot caveat); model rank order is informative despite weak AUC (validated on held-out labels as *association*, 6.9); intervention costs are declared parameters, not observed facts |
| Limitations | no treatment-effect estimates exist; combined CLV score does not rank (Spearman −0.0063) — value sizing uses components, not the combined score |

### P2 — Inventory & reorder (Task 6.4)

| Aspect | Definition |
|---|---|
| Decision | What/when to reorder at category level; flag stockout vs excess risk |
| Inputs | historical sales (`fact_order_items`), observed purchase→delivery durations as **declared lead-time proxy**, aggregate forecast demand (ridge, MASE 0.761 test), product attributes |
| Constraints | compute reorder point/safety stock **only** where lead-time and demand assumptions are stated; missing inventory inputs are documented, never imputed (ADR-011) |
| Expected outputs | per category: demand/lead-time assumptions used, reorder point, safety stock, risk flags, explanation |
| Assumptions | demand stationarity over the planning window; delivery-duration proxy ≈ supplier lead time (**weak — labelled as proxy**); no per-product forecast exists |
| Limitations | no stock levels, no costs, no supplier data → outputs are *planning illustrations grounded in observed sales*, not a warehouse system |

### P3 — Marketing campaign decisioning (Task 6.5)

| Aspect | Definition |
|---|---|
| Decision | Which segments suit which campaign objective; how a campaign would be evaluated |
| Inputs | RFM segments, churn/CLV evidence, statistical associations (association-only), campaign objective + metric definitions |
| Constraints | **no causal effect from observational comparisons**; A/B tooling is analysis-ready only (fixture-validated) until a real experiment exists |
| Expected outputs | segment→objective mapping with eligibility rules; campaign evaluation metric definitions; treatment/control analysis module (conversion, revenue, incremental impact) that runs on real assignment data *when available* |
| Assumptions | segment differences are descriptive, not predictive of campaign response |
| Limitations | zero experiment data in the 9 CSVs or warehouse — observed 2026-12-15; incremental-impact numbers cannot be produced today |

### P4 — Unified decision centre (Tasks 6.6–6.8)

| Aspect | Definition |
|---|---|
| Decision | Present one consistent, prioritised, filterable recommendation stream to a human decision-maker |
| Inputs | outputs of P1–P3 |
| Constraints | one recommendation schema (type, target, priority, metrics, reasoning, assumptions, uncertainty, limitations); deterministic ranking; dedupe/contradiction prevention |
| Expected outputs | merged recommendation set + API (6.7) + dashboard views (6.8) with actuals/predictions/estimates visually distinguished |
| Assumptions | human remains the decider; engines advise with evidence attached |
| Limitations | exposure layer depends on Phase-7 frontend for the React page (decision flagged at 6.7) |

## 4. Decision framework (shared by all engines)

```
[ Evidence layer, read-only ]        [ Declared parameters ]
 KPIs · model bundles · facts          costs, budgets, caps, z-levels
        │                                      │
        ▼                                      ▼
[ Scoring ]  risk / value / demand scores (existing models — no refitting)
        │
        ▼
[ Recommendation generation ]  eligibility rules → candidate actions
        │                                      (per problem P1–P3)
        ▼
[ Ranking & filtering ]  transparent, deterministic score composition;
        │                dedupe + contradiction rules (6.6)
        ▼
[ Exposure ]  JSON artefacts → API (6.7) → dashboards (6.8)
```

Cross-cutting rules (enforced by schema and tests):

1. **Evidence read-only** — engines consume; they never rewrite Phase 0–5
   artefacts (sha256 before/after, Rule 14).
2. **Every recommendation carries** reasoning, assumptions, uncertainty and
   limitations fields — missing any field is a test failure, not a warning.
3. **Cost-aware** — benefit estimates are assumption-declared projections;
   priority combines value at risk, risk rank and cost (composition formula
   fixed and unit-tested at 6.2, reused verbatim by 6.6).
4. **Honesty gate** — outputs may not contain causal-impact language without
   experimental evidence (text-scan test); predicted probability ≠ incremental
   effect, stated wherever both appear (6.3).
5. **Determinism** — same inputs ⇒ byte-identical outputs; no timestamps in
   generated documents; `allow_nan=False`; display rounding `%.6g`.

## 5. Measurable success criteria (prospective targets)

| # | Criterion | How measured |
|---|---|---|
| S1 | Calculation correctness | every formula validated against independently hand-computed examples in tests (6.9) |
| S2 | Determinism | generated artefacts byte-identical across reruns (sha256 equality asserted) |
| S3 | Evidence integrity | evidence JSONs sha256-identical before/after every engine run |
| S4 | Explanation coverage | 100% of emitted recommendations contain reasoning + assumptions + uncertainty + limitations (schema-enforced) |
| S5 | Honesty | zero causal-impact claims in outputs without experimental evidence (text-scan test) |
| S6 | Conflict-freedom | zero duplicate/contradictory recommendations in merged output (6.6 rules, tested) |
| S7 | Ranking usefulness | top-N retention list's observed churn concentration on held-out labels vs population base rate — reported as **association-level validation**, measured at 6.9 |
| S8 | Coverage | share of eligible targets receiving ≥1 recommendation (reported with denominator, counted not imputed) |
| S9 | Reproducibility | full engine rerun reproduces prior artefacts exactly; registry-pinned bundle bytes resolve |

> Observed status of every criterion (recomputed from the committed
> artefacts at Task 6.9): [`docs/phase6_evaluation.md`](phase6_evaluation.md),
> regenerated by `uv run python -m nexus.prescriptive.phase6_evaluation`.

## 6. Global assumptions and limitations

- **Snapshot world:** one marketplace, 2016–2018, extraction cut 2018-08-23;
  every recommendation describes that population, not today's business.
- **No causal data:** no experiment, treatment or campaign log exists in the
  9 CSVs or 27 tables (observed 2026-12-15) — all benefits are
  assumption-declared projections; association ≠ uplift.
- **No inventory data:** no stock, cost or supplier tables (§2.3) — Task 6.4
  relies on declared proxies and documents every missing input.
- **Aggregate forecast only:** the demand model is a single series (480 days);
  per-product forecasts do not exist.
- **Weak-signal models are used as ranks:** churn AUC 0.539–0.556 and the
  non-discriminating combined CLV score bound what any engine may claim.
- **Mutable working copies:** `models/*.joblib` are gitignored and retrained by
  the suite; engines must accept registry pins for byte-reproducibility.

## 7. Governance and references

- Decision records: `docs/ARCHITECTURE_DECISIONS.md` (ADR-011 missing-data
  policy, ADR-023 temporal contract, ADR-024–027 model contracts, ADR-028
  explainability, ADR-029/030 tracking & registry).
- Evidence inputs (read-only): `models/churn_metrics.json`,
  `models/clv_metrics.json`, `models/forecast_metrics.json`,
  `models/rfm_segments.json`, `sql/ddl.sql`, `sql/analytics/*.sql`,
  `powerbi/nexus.SemanticModel/definition/tables/*.tmdl`.
- Task tracking: `docs/PHASE_6_TASK_BREAKDOWN.md` (status updated per task).
