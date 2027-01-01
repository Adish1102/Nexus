# NEXUS — Technical Explanation (Interview Brief)

> Task 6.10 — a concise, one-page explanation of the decision engine suitable
> for interviews or a design walkthrough. Every number is observed from the
> committed artefacts and re-derived by
> `tests/unit/test_decision_engine_docs.py`; companion deep-dives:
> `docs/decision_engine_architecture.md` (full architecture),
> `docs/decision_framework.md` (contract), `docs/phase6_evaluation.md`
> (generated S1–S9 status).

## The 60-second answer

I built a **prescriptive decision engine** for an e-commerce marketplace that
turns read-only ML and analytics evidence into a prioritised, fully explained
recommendation stream. It answers three business problems — which customers to
contact this cycle and with what, what to reorder at category level, and which
segments suit which campaign objective — then merges them into one ranked,
filterable stream served through a FastAPI backend, a static Decision Center
page, and a Power BI page. Three design rules shape everything: **every
recommendation carries its reasoning, assumptions, uncertainty and
limitations** (schema-enforced — a missing field fails the test suite), **no
causal claims without an experiment** (the dataset has none, so benefits are
labelled assumption-declared projections and incremental-impact fields are
structurally null with a reason), and **determinism** (same inputs ⇒
byte-identical artefacts, no timestamps, sha256 guards on all evidence).

## Architecture in four layers

1. **Evidence (read-only):** four saved model bundles + metrics JSONs and a
   27-table warehouse; engines consume evidence and never rewrite it (sha256
   before/after every run). Models are loaded, never refit.
2. **Scoring → generation → ranking:** churn risk, calibrated P(reorder),
   observed 60-day revenue at risk, category demand/lead time feed eligibility
   rules and a deterministic composite rank (0.5·value + 0.3·risk +
   0.2·segment, tie-break by id); dedupe and six contradiction rules clean the
   merged stream.
3. **Artefacts:** five committed JSONs under `decisions/` (2,076 unified
   records = 2,000 retention + 73 inventory + 3 campaign; integrity block
   0 schema / 0 duplicate / 0 contradiction / 0 banned-language violations).
4. **Exposure:** FastAPI (`/health`, `/api/v1/summary`,
   `/api/v1/recommendations` with validated filters), a `file://`-safe static
   Decision Center, and a generated Power BI page — all reading the same
   canonical artefact; 0 new DB tables.

## Numbers I can defend (all recomputed by tests)

| Claim | Observed value |
|---|---|
| Population → eligible → contacted | 77,808 scored → 13,425 eligible → 2,000-contact list |
| Declared cost vs declared benefit | 5,351.67 BRL vs 99,591.97 BRL at the 10% recovery assumption |
| Inventory plan | 73 categories: 4 stockout risk, 11 excess, 1 zero-sales; safety stock 4,385.23 u |
| Campaign baselines | e.g. segment-0 objective: 285/75,435 = 0.377809%, Wilson 95% CI [0.336484%, 0.424187%] |
| Unified stream | 2,076 records, 2,073 ranked + 3 unranked population strategies |
| Validation | S1–S6 + S9 met; S7 association-level only (ratio 1.26275); S8 coverage 13,425/13,425 · 73/73 · 3/3 |
| Test suite | 1,085 tests passing (Task 10.5; was 576 at the Task 6.10 baseline), ruff clean, Power BI Gate A 0 errors / 0 warnings |

## Trade-offs I would discuss

- **Ranking is within-engine only.** A customer intervention and a category
  plan are not economically comparable, so percentiles are never compared
  across domains — the caveat is stored on every record rather than hidden.
- **Weak models are used as ranks, not verdicts.** Churn AUC is 0.539–0.556
  on a <1% base rate; the honest use is an ordered contact list validated as
  *association-level* concentration on held-out labels (S7), never a
  treatment-effect claim.
- **Declared parameters over fake precision.** Intervention costs, recovery
  rate, service level and lead time (a delivery-duration proxy) are declared
  assumptions embedded in the output — the alternative (imputing missing
  inventory/campaign data) was rejected by policy.
- **Determinism as a test.** Byte-identical regeneration + doc-rot guard
  tests mean documentation and numbers cannot silently drift; a full-suite
  retrain only moves provenance hashes, and business numbers are asserted
  stable.

## Honest limitations (expected follow-up questions)

No experiment/treatment/campaign data exists (incremental impact is
structurally null, not estimated); no stock, cost or supplier data (inventory
plans are grounded in observed sales + a weak lead-time proxy); one
marketplace snapshot (2016–2018); the combined CLV score does not rank
customers (Spearman −0.0063), so value sizing uses observed revenue only.
Power BI Gates B/C await a human Desktop session — disclosed, not glossed.
