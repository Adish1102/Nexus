# NEXUS Data Dictionary — Brazilian E-Commerce Public Dataset (Olist)

> **Source:** https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
> **Verified:** 2026-12-10 against actual CSVs in `data/raw/` via `nexus.ingestion.dataset_check` and `nexus.ingestion.profile_dataset`.
> **All numbers below are observed, not assumed.**
>
> **Historical limitation:** data covers **2016-09-04 → 2018-10-17** (purchase timestamps). All analysis is retrospective; no claim about current business state can be made from this dataset.

## Entity Relationships (proven by FK checks — 0 orphans unless noted)

```mermaid
erDiagram
    customers ||--o{ orders : "customer_id (per-order)"
    orders ||--o{ order_items : "order_id"
    orders ||--o{ order_payments : "order_id"
    orders ||--o{ order_reviews : "order_id"
    order_items }o--|| products : "product_id"
    order_items }o--|| sellers : "seller_id"
    products }o--|| product_category_name_translation : "product_category_name"
```

---

## 1. `olist_customers_dataset.csv` — 99,441 rows × 5 cols

| Property | Observed |
|---|---|
| **Grain** | One row per **order-scoped customer record** (`customer_id`) |
| **PK** | `customer_id` — UNIQUE (99,441 distinct, 0 nulls) |
| **Alt key** | `customer_unique_id` — **NOT unique** (96,096 distinct) → 2,997 real customers have placed >1 order; max 17 orders by one customer |
| **FKs** | none |

| Column | Type (observed) | Description |
|---|---|---|
| `customer_id` | string | Surrogate key, **regenerated for every order** — not a person identifier |
| `customer_unique_id` | string | Stable person identifier — **use this for repeat-purchase analysis** |
| `customer_zip_code_prefix` | int | ZIP prefix (5-digit) |
| `customer_city` | string | City name (free text, Portuguese) |
| `customer_state` | string | UF state code (2 chars) |

**CRITICAL (Section 4 rule):** `customer_id` ≠ person. Joining orders on `customer_id` never multiplies rows, but measuring "repeat customers" with `customer_id` is **wrong by construction**. Repeat behavior = `customer_unique_id`.

---

## 2. `olist_orders_dataset.csv` — 99,441 rows × 8 cols

| Property | Observed |
|---|---|
| **Grain** | One row per order |
| **PK** | `order_id` — UNIQUE (99,441 distinct, 0 nulls) |
| **FK** | `customer_id` → customers.customer_id — **0 orphans** |

| Column | Observed facts |
|---|---|
| `order_status` | delivered 96,478 · shipped 1,107 · canceled 625 · unavailable 609 · invoiced 314 · processing 301 · created 5 · approved 2 |
| `order_purchase_timestamp` | 0 missing · range 2016-09-04 → 2018-10-17 (**analysis anchor date**) |
| `order_approved_at` | 160 missing (orders canceled before approval) |
| `order_delivered_carrier_date` | 1,783 missing (not yet shipped / canceled) |
| `order_delivered_customer_date` | 2,965 missing (not delivered — includes the 1,234 non-delivered statuses + in-transit) |
| `order_estimated_delivery_date` | 0 missing |

**Join note:** 775 orders have **no items** (cancelled/unavailable); 1 order has no payments. LEFT JOIN from orders is required — INNER JOIN silently drops them.

---

## 3. `olist_order_items_dataset.csv` — 112,650 rows × 7 cols

| Property | Observed |
|---|---|
| **Grain** | One row per **line item** (product × seller within an order) |
| **PK** | (`order_id`, `order_item_id`) — UNIQUE (112,650 distinct) |
| **FKs** | `order_id` → orders (0 orphans, 98,666 distinct orders) · `product_id` → products (0 orphans, all 32,951) · `seller_id` → sellers (0 orphans, all 3,095) |

| Column | Observed facts |
|---|---|
| `order_item_id` | 1..n sequence within order |
| `shipping_limit_date` | seller's shipping deadline |
| `price` | item unit price — min 0.85, max 6,735.00 (BRL) |
| `freight_value` | shipping cost — min 0 observed |

**Join note:** this is the **fan-out table**. Joining orders→items→payments without aggregation multiplies rows. Revenue = SUM(items.price), never COUNT(*).

---

## 4. `olist_order_payments_dataset.csv` — 103,886 rows × 5 cols

| Property | Observed |
|---|---|
| **Grain** | One row per **payment transaction** within an order |
| **PK** | (`order_id`, `payment_sequential`) — UNIQUE (103,886 distinct) |
| **FK** | `order_id` → orders — 0 orphans (99,440 distinct of 99,441 orders; **1 order has no payment record**) |

| Column | Observed facts |
|---|---|
| `payment_type` | voucher / credit_card / boleto / debit_card |
| `payment_installments` | installment count |
| `payment_value` | transaction amount — min 0.0, max 13,664.08 (BRL) |

**Join note:** summing `payment_value` over a join with items **double counts**. Choose ONE money source per metric: revenue → items.price; cash received → payments.payment_value.

---

## 5. `olist_order_reviews_dataset.csv` — 99,224 rows × 7 cols

| Property | Observed |
|---|---|
| **Grain** | One row per review **submission** (not guaranteed 1:1 with orders) |
| **PK** | `review_id` — **NOT unique** (98,410 distinct of 99,224 → 814 duplicate review_ids) |
| **Alt** | `order_id` — **NOT unique** (98,673 distinct → some orders have multiple reviews) |
| **FK** | `order_id` → orders — 0 orphans, 0 nulls |
| **Missing** | 145,903 cells total — `review_comment_title` / `review_comment_message` are sparsely filled (expected) |

| Column | Observed facts |
|---|---|
| `review_score` | 1: 11,424 · 2: 3,151 · 3: 8,179 · 4: 19,142 · 5: 57,328 |

**Join caution:** reviews→orders is **not 1:1**. Aggregating orders joined to reviews without dedup skews per-order metrics. Decide: latest review per order, or review-grain analysis.

---

## 6. `olist_products_dataset.csv` — 32,951 rows × 9 cols

| Property | Observed |
|---|---|
| **Grain** | One row per product |
| **PK** | `product_id` — UNIQUE (32,951 distinct) |
| **Missing** | 2,448 cells (`product_category_name` + dimension/weight fields) |

| Column | Notes |
|---|---|
| `product_category_name` | Portuguese category; **no FK orphan check run** — translation table covers 71 categories; unmatched values to be profiled in Task 1.2 |
| `product_name_lenght` / `product_description_lenght` | **Observed column names contain the typo `lenght`** — preserved as-is (never rename raw columns silently) |
| `product_weight_g`, `product_length_cm`, `product_height_cm`, `product_width_cm` | Physical dims — needed for freight/delivery analysis; have nulls |

---

## 7. `olist_sellers_dataset.csv` — 3,095 rows × 4 cols

| Property | Observed |
|---|---|
| **Grain** | One row per seller |
| **PK** | `seller_id` — UNIQUE (3,095 distinct, 0 missing anywhere) |
| **FKs** | none (parents of order_items) |

---

## 8. `olist_geolocation_dataset.csv` — 1,000,163 rows × 5 cols

| Property | Observed |
|---|---|
| **Grain** | **Ambiguous** — one row per observed coordinate record, NOT per ZIP |
| **PK** | (`geolocation_zip_code_prefix`, `geolocation_lat`, `geolocation_lng`) — **NOT unique** (720,154 distinct) |
| **Alt** | `geolocation_zip_code_prefix` — 19,015 distinct (1,000,163 rows) |
| **Quality** | 261,831 **exact duplicate rows**; even the 3-column composite has 280,009 duplicates |

**Join rule (critical):** joining orders/customers to this table on ZIP **fans out rows ~50×**. Required transform (Phase 2): dedupe → aggregate ZIP → single centroid (mean lat/lng) per ZIP **before** any join.

---

## 9. `product_category_name_translation.csv` — 71 rows × 2 cols

| Property | Observed |
|---|---|
| **Grain** | One row per category (Portuguese → English) |
| **PK** | `product_category_name` — UNIQUE (71 distinct) |
| **FKs** | none (child of products via category name) |

---

## Global Join-Safety Rules (derived from observed facts)

1. **Fan-out tables:** `order_items` (112,650 > 99,441 orders) and `order_payments` (103,886) and `order_reviews` (99,224, non-unique order_id) and `geolocation` (1M rows / 19K ZIPs). Joining two of them on `order_id` in one query **multiplies rows** — aggregate each to order grain first (CTEs), then join.
2. **Money has two sources:** items.price vs payments.payment_value — never mix in one SUM.
3. **Person analysis** uses `customer_unique_id`; **order analysis** uses `customer_id`/`order_id`.
4. **LEFT JOIN from orders** (775 orders lack items; 1 lacks payment).
5. **Geolocation must be pre-aggregated to ZIP centroids** before any spatial join.
6. **Raw column names are immutable** (`product_name_lenght` typo included) — rename only in staging views.

## Regenerate This Evidence

```bash
uv run python -m nexus.ingestion.dataset_check    # rows/cols/dups/missing
uv run python -m nexus.ingestion.profile_dataset  # PK uniqueness + FK orphans
```
