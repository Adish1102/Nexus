# NEXUS Data Quality Report — Olist Raw Dataset

> **Measured:** 2026-12-10 by `src/nexus/ingestion/quality_profile.py` against `data/raw/`.
> **All numbers are observed.** Cleaning decisions in Phase 2 must cite this report.

## 1. Missing timestamps by `order_status` — missingness is STRUCTURAL

| Column | Total missing | Breakdown by status (observed) |
|---|---|---|
| `order_purchase_timestamp` | 0 | — |
| `order_estimated_delivery_date` | 0 | — |
| `order_approved_at` | 160 | canceled 141 · created 5 · **delivered 14** |
| `order_delivered_carrier_date` | 1,783 | unavailable 609 · canceled 550 · invoiced 314 · processing 301 · approved 2 · created 5 · **delivered 2** (0 shipped — shipped orders all have carrier dates) |
| `order_delivered_customer_date` | 2,965 | shipped 1,107 · canceled 619 · unavailable 609 · invoiced 314 · processing 301 · created 5 · approved 2 · **delivered 8** |

**Interpretation (cleaning rule inputs):**
- Nulls for non-delivered statuses (canceled, unavailable, invoiced, processing, created, approved) are **structural** → keep null, add boolean flags (`is_delivered`, `has_tracking`). Do **not** impute.
- **Edge cases to flag, not ignore:** 14 delivered orders missing `order_approved_at`; 8 delivered orders missing `order_delivered_customer_date`; 2 delivered orders missing carrier date. These are true inconsistencies → exclude from latency metrics, count in a data-quality KPI.
- `order_delivered_customer_date` missing for the 1,107 shipped orders is expected (in transit).

## 2. Category coverage vs translation table

| Fact | Observed |
|---|---|
| Products | 32,951 |
| Null `product_category_name` | 610 |
| Distinct non-null categories | 73 |
| Rows with matched translation | 32,328 |
| **Unmatched categories** | **2**: `pc_gamer`, `portateis_cozinha_e_preparadores_de_alimentos` |

**Cleaning rule:** left-join translation; unmapped → `other_unmapped` bucket (never drop); null → `unknown`. Only 2 categories need a manual English mapping decision in Phase 2.

## 3. Date-logic violations (invariant: purchase ≤ approved ≤ carrier ≤ delivered)

| Check | Observed count (of 96,476 delivered) |
|---|---|
| delivered before purchase | **0** ✓ |
| approved before purchase | **0** ✓ |
| delivered before approved | **61** |
| carrier before approved | **1,359** |
| delivered after estimated (**late delivery**) | **7,827** (8.11% of delivered) |

**Interpretation:**
- purchase/approval chronology is clean; the weak link is approval-vs-shipping: 1,359 orders shipped before payment approval timestamp (likely approval recorded late, or clock differences) → exclude these from "approval → carrier" latency, keep for delivery KPIs.
- 61 delivered-before-approved: extreme edge → quarantine in a `dq_flag` column.
- 7,827 late deliveries is a **business fact**, not a data error → core Operational Intelligence KPI (Phase 3).

## 4. Money reconciliation — items + freight vs payments

| Fact | Observed |
|---|---|
| Orders compared (both sides present) | 98,665 |
| Exact match (< 0.005 BRL) | 98,089 (**99.42%**) |
| Within 1 BRL | 98,416 (99.75%) |
| Mean absolute diff | 0.0332 BRL |
| Max absolute diff | 182.81 BRL |

**Interpretation:** the two money sources agree for ~99.4% of orders. Residual differences = discounts/vouchers/partial refunds (payments include vouchers; item sums don't). **Rule:** revenue KPIs use `items.price + freight`; cash KPIs use `payments.payment_value`; never blend in one SUM. Max-diff orders → sample review in Phase 1.3 EDA.

## 5. IQR outlier scan (flag — do not delete)

| Column | n | Missing | Outliers | % | p50 | p99 | max |
|---|---|---|---|---|---|---|---|
| `items.price` | 112,650 | 0 | 8,427 | 7.48% | 74.99 | 890.00 | 6,735.00 |
| `items.freight_value` | 112,650 | 0 | 12,134 | 10.77% | 16.26 | 84.52 | 409.68 |
| `payments.payment_value` | 103,886 | 0 | 7,981 | 7.68% | 100.00 | 1,039.92 | 13,664.08 |
| `payments.payment_installments` | 103,886 | 0 | 6,313 | 6.08% | 1.00 | 10.00 | 24 |
| `products.product_weight_g` | 32,949 | 2 | 4,551 | 13.81% | 700.00 | 22,538.00 | 40,425.00 |

**Interpretation:** high-value tail is real (luxury items, freight-heavy states). Rules:
- Models: robust scaling / tree models (no automatic deletion).
- Dashboards: show p99-capped visuals but keep true values in tables.
- `payment_installments` max 24: plausible; installments=0 rows (if any) to be checked in Phase 1.3.
- `product_weight_g`: 40kg max plausible for furniture; 2 missing weights → `unknown` bucket for freight models.

## 6. Previously documented issues (Task 1.1) — still open

- Geolocation: 261,831 exact duplicate rows → Phase 2: dedupe + ZIP centroid aggregation.
- Reviews: `review_id` not unique (814 dup rows) → Phase 2 dedup rule (latest per order).
- 775 orders without items; 1 order without payments → LEFT JOIN policy.

## Cleaning decision summary (inputs to Phase 2 ETL)

| Issue | Decision (proposed) | Evidence |
|---|---|---|
| Structural nulls in delivery timestamps | Keep + flag booleans | §1 status breakdown |
| 14+8+2 delivered-but-missing critical dates | Exclude from latency KPIs, count in DQ dashboard | §1 |
| 2 untranslated categories | Map to `other_unmapped` | §2 |
| 1,359 carrier-before-approved | Exclude from approval→carrier latency only | §3 |
| 7,827 late deliveries | Business KPI, not cleaning | §3 |
| Money sources | Separate KPI families, never blend SUMs | §4 |
| IQR outliers | Flag/keep; robust treatment in ML | §5 |
| Geolocation dupes + fan-out | Dedupe → ZIP centroid before join | §6 |

## Regenerate

```bash
uv run python -m nexus.ingestion.quality_profile
```
