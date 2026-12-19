-- =====================================================================
-- NEXUS Enterprise Decision Intelligence Platform
-- PostgreSQL DDL — three layers: raw -> staging -> analytics
-- Task 2.1 (Phase 2). Idempotent RESET script: drops and recreates
-- all three schemas. Apply only when resetting the warehouse; the ETL
-- (Task 2.2) is separately rerunnable without this script.
--
-- Verified grains come from docs/data_dictionary.md (Phase 1.1).
-- Apply:  psql -U nexus_admin -h localhost -d nexus -f sql/ddl.sql
-- =====================================================================

-- ---------- LAYER 0: reset (destructive by design) ----------
DROP SCHEMA IF EXISTS analytics CASCADE;
DROP SCHEMA IF EXISTS staging CASCADE;
DROP SCHEMA IF EXISTS raw CASCADE;
DROP SCHEMA IF EXISTS ops CASCADE;

CREATE SCHEMA raw;       -- immutable typed landing zone (CSV fidelity)
CREATE SCHEMA staging;   -- cleaned / standardized relational tables
CREATE SCHEMA analytics; -- star schema for BI, ML, API, Text-to-SQL
CREATE SCHEMA ops;       -- operational metadata (ETL logs, monitoring)

COMMENT ON SCHEMA raw IS 'Exact CSV fidelity; loaded from data/raw; never edited by hand';
COMMENT ON SCHEMA staging IS 'Cleaned data per docs/data_quality_report.md decisions';
COMMENT ON SCHEMA analytics IS 'Kimball star schema: conformed dims + 3 facts';
COMMENT ON SCHEMA ops IS 'Operational metadata: ETL run logs and monitoring; never truncated by the ETL';

-- ETL audit log — one row per pipeline run (Task 2.3)
CREATE TABLE ops.etl_runs (
    run_id      bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    started_at  timestamptz NOT NULL DEFAULT now(),
    finished_at timestamptz,
    status      text NOT NULL CHECK (status IN ('running', 'success', 'failed')),
    layers      text[] NOT NULL,
    counts      jsonb,
    error       text
);
CREATE INDEX idx_etl_runs_status ON ops.etl_runs (status, started_at DESC);

-- =====================================================================
-- API IDENTITY — Task 7.6 / ADR-038. Deliberately NOT dropped by the
-- LAYER 0 reset above: API users are operational identity, not warehouse
-- data, so re-applying this script preserves them (both statements are
-- idempotent). Provision users only via the CLI:
--   uv run python -m nexus.api.user_admin create-user <name> --role admin
-- No grant to nexus_readonly: password hashes must stay unreadable to the
-- Phase-8 analyst account (it has no USAGE on this schema either).
-- =====================================================================
CREATE SCHEMA IF NOT EXISTS auth;
COMMENT ON SCHEMA auth IS 'API identity: users and roles for nexus.api (ADR-038); never granted to nexus_readonly';

CREATE TABLE IF NOT EXISTS auth.users (
    username      text PRIMARY KEY
                  CHECK (username ~ '^[a-z0-9][a-z0-9_.-]{2,63}$'),
    role          text NOT NULL CHECK (role IN ('admin', 'analyst', 'viewer')),
    password_hash text NOT NULL,
    created_at    timestamptz NOT NULL DEFAULT now()
);
COMMENT ON COLUMN auth.users.password_hash IS 'stdlib scrypt (nexus.api.core.auth.hash_password); never logged, never served over HTTP';

-- =====================================================================
-- RAW LAYER — exact CSV columns (typos preserved), typed, no cleaning
-- =====================================================================

CREATE TABLE raw.olist_customers (
    customer_id              text PRIMARY KEY,
    customer_unique_id       text NOT NULL,          -- real person key
    customer_zip_code_prefix integer,
    customer_city            text,
    customer_state           text
);

CREATE TABLE raw.olist_orders (
    order_id                     text PRIMARY KEY,
    customer_id                  text NOT NULL,
    order_status                 text NOT NULL,
    order_purchase_timestamp     timestamp,
    order_approved_at            timestamp,
    order_delivered_carrier_date timestamp,
    order_delivered_customer_date timestamp,
    order_estimated_delivery_date timestamp
);

CREATE TABLE raw.olist_order_items (
    order_id            text NOT NULL,
    order_item_id       integer NOT NULL,
    product_id          text NOT NULL,
    seller_id           text NOT NULL,
    shipping_limit_date timestamp,
    price               numeric(10, 2),
    freight_value       numeric(10, 2),
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE raw.olist_order_payments (
    order_id              text NOT NULL,
    payment_sequential    integer NOT NULL,
    payment_type          text,
    payment_installments  integer,
    payment_value         numeric(10, 2),
    PRIMARY KEY (order_id, payment_sequential)
);

-- No PK: review_id observed NOT unique (data dictionary §5)
CREATE TABLE raw.olist_order_reviews (
    review_id               text NOT NULL,
    order_id                text NOT NULL,
    review_score            integer,
    review_comment_title    text,
    review_comment_message  text,
    review_creation_date    timestamp,
    review_answer_timestamp timestamp
);
CREATE INDEX idx_raw_reviews_order ON raw.olist_order_reviews (order_id);

CREATE TABLE raw.olist_products (
    product_id                 text PRIMARY KEY,
    product_category_name      text,
    product_name_lenght        integer,   -- source typo preserved (raw contract)
    product_description_lenght integer,
    product_photos_qty         integer,
    product_weight_g           double precision,
    product_length_cm          double precision,
    product_height_cm          double precision,
    product_width_cm           double precision
);

CREATE TABLE raw.olist_sellers (
    seller_id              text PRIMARY KEY,
    seller_zip_code_prefix integer,
    seller_city            text,
    seller_state           text
);

-- No PK: 261,831 exact duplicate rows observed (data dictionary §8)
CREATE TABLE raw.olist_geolocation (
    geolocation_zip_code_prefix integer NOT NULL,
    geolocation_lat             double precision,
    geolocation_lng             double precision,
    geolocation_city            text,
    geolocation_state           text
);
CREATE INDEX idx_raw_geo_zip ON raw.olist_geolocation (geolocation_zip_code_prefix);

CREATE TABLE raw.product_category_name_translation (
    product_category_name          text PRIMARY KEY,
    product_category_name_english  text
);

-- =====================================================================
-- STAGING LAYER — cleaned per docs/data_quality_report.md
-- Structural nulls KEPT (ADR-011); flags added instead of imputation.
-- =====================================================================

CREATE TABLE staging.customers (
    customer_id              text PRIMARY KEY,
    customer_unique_id       text NOT NULL,
    customer_zip_code_prefix integer,
    customer_city            text,   -- normalized: lower/trim in ETL
    customer_state           text
);

CREATE TABLE staging.orders (
    order_id                     text PRIMARY KEY,
    customer_id                  text NOT NULL,
    order_status                 text NOT NULL,
    order_purchase_timestamp     timestamp NOT NULL,
    order_approved_at            timestamp,          -- 160 structural nulls kept
    order_delivered_carrier_date timestamp,          -- structural nulls kept
    order_delivered_customer_date timestamp,         -- structural nulls kept
    order_estimated_delivery_date timestamp NOT NULL,
    -- derived flags (quality report §1, §3)
    is_delivered                 boolean NOT NULL DEFAULT false,
    has_tracking                 boolean NOT NULL DEFAULT false,
    delivery_days                numeric(8, 2),     -- NULL when not delivered
    late_flag                    boolean,            -- NULL when not delivered
    -- data-quality flags (never silently fixed)
    dq_missing_approval          boolean NOT NULL DEFAULT false,
    dq_missing_delivery_date     boolean NOT NULL DEFAULT false
);

CREATE TABLE staging.order_items (
    order_id            text NOT NULL,
    order_item_id       integer NOT NULL,
    product_id          text NOT NULL,
    seller_id           text NOT NULL,
    shipping_limit_date timestamp,
    price               numeric(10, 2) NOT NULL,
    freight_value       numeric(10, 2) NOT NULL,
    PRIMARY KEY (order_id, order_item_id)
);

CREATE TABLE staging.order_payments (
    order_id              text NOT NULL,
    payment_sequential    integer NOT NULL,
    payment_type          text NOT NULL,
    payment_installments  integer,
    payment_value         numeric(10, 2) NOT NULL,
    PRIMARY KEY (order_id, payment_sequential)
);

-- DEDUPED: one row per order = latest review by review_answer_timestamp
-- (ADR-013; raw keeps all 99,224 submissions)
CREATE TABLE staging.order_reviews (
    order_id                text PRIMARY KEY,
    review_id               text,
    review_score            integer CHECK (review_score BETWEEN 1 AND 5),
    review_comment_title    text,
    review_comment_message  text,
    review_creation_date    timestamp,
    review_answer_timestamp timestamp
);

CREATE TABLE staging.products (
    product_id            text PRIMARY KEY,
    product_category_name text,                    -- NULL kept (610 observed)
    product_name_lenght   integer,                 -- source typo kept in staging
    product_description_lenght integer,
    product_photos_qty    integer,
    product_weight_g      double precision,
    product_length_cm     double precision,
    product_height_cm     double precision,
    product_width_cm      double precision
);

CREATE TABLE staging.sellers (
    seller_id              text PRIMARY KEY,
    seller_zip_code_prefix integer,
    seller_city            text,
    seller_state           text
);

CREATE TABLE staging.category_translation (
    product_category_name         text PRIMARY KEY,
    product_category_name_english text NOT NULL
);

-- ZIP centroids: dedupe + aggregate BEFORE any join (quality report §6)
CREATE TABLE staging.geolocation_zip (
    zip_code_prefix integer PRIMARY KEY,
    centroid_lat    double precision NOT NULL,
    centroid_lng    double precision NOT NULL,
    city            text,                          -- most frequent observed
    state           text,
    n_raw_rows      integer NOT NULL               -- provenance for audits
);

-- =====================================================================
-- ANALYTICS STAR SCHEMA (Kimball)
-- 4 conformed dimensions + 3 facts (3 distinct grains)
-- =====================================================================

CREATE TABLE analytics.dim_date (
    date_key      integer PRIMARY KEY,             -- yyyymmdd
    full_date     date NOT NULL UNIQUE,
    year          smallint NOT NULL,
    quarter       smallint NOT NULL,
    month         smallint NOT NULL,
    month_name    text NOT NULL,
    week_of_year  smallint NOT NULL,
    day_of_week   smallint NOT NULL,               -- 1=Mon .. 7=Sun
    day_name      text NOT NULL,
    is_weekend    boolean NOT NULL
);

CREATE TABLE analytics.dim_customer (
    customer_key           integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    customer_unique_id     text NOT NULL UNIQUE,   -- person, not order-scoped id
    customer_zip_code_prefix integer,
    customer_city          text,                   -- attributes from latest order
    customer_state         text
);

CREATE TABLE analytics.dim_product (
    product_key        integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    product_id         text NOT NULL UNIQUE,
    category_name_pt   text,
    category_name_en   text,                       -- ETL: other_unmapped/unknown buckets
    product_weight_g   double precision,
    product_length_cm  double precision,
    product_height_cm  double precision,
    product_width_cm   double precision,
    product_photos_qty integer,
    name_length        integer,                    -- corrected spelling in analytics only
    description_length integer
);

CREATE TABLE analytics.dim_seller (
    seller_key            integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    seller_id             text NOT NULL UNIQUE,
    seller_zip_code_prefix integer,
    seller_city           text,
    seller_state          text
);

CREATE TABLE analytics.dim_zip (
    zip_code_prefix integer PRIMARY KEY,
    centroid_lat    double precision NOT NULL,
    centroid_lng    double precision NOT NULL,
    city            text,
    state           text
);

-- ---------- FACT 1: order line grain (112,650 rows) ----------
CREATE TABLE analytics.fact_order_items (
    order_item_key    integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id          text NOT NULL,               -- degenerate dimension
    order_item_id     integer NOT NULL,
    customer_key      integer NOT NULL REFERENCES analytics.dim_customer (customer_key),
    product_key       integer NOT NULL REFERENCES analytics.dim_product (product_key),
    seller_key        integer NOT NULL REFERENCES analytics.dim_seller (seller_key),
    purchase_date_key integer NOT NULL REFERENCES analytics.dim_date (date_key),
    price             numeric(10, 2) NOT NULL,
    freight_value     numeric(10, 2) NOT NULL,
    shipping_limit_date timestamp,
    UNIQUE (order_id, order_item_id)
);

-- ---------- FACT 2: order grain (99,441 rows) ----------
CREATE TABLE analytics.fact_orders (
    order_id            text PRIMARY KEY,          -- degenerate dimension
    customer_key        integer NOT NULL REFERENCES analytics.dim_customer (customer_key),
    purchase_date_key   integer NOT NULL REFERENCES analytics.dim_date (date_key),
    delivery_date_key   integer REFERENCES analytics.dim_date (date_key),   -- NULL: not delivered
    estimated_date_key  integer REFERENCES analytics.dim_date (date_key),
    order_status        text NOT NULL,
    n_items             integer NOT NULL,          -- 0 for 775 item-less orders
    n_payments          integer NOT NULL,
    revenue             numeric(12, 2) NOT NULL,   -- SUM(items.price + freight)
    payment_total       numeric(12, 2),            -- SUM(payments); NULL: 1 observed order
    review_score        integer CHECK (review_score BETWEEN 1 AND 5),
    order_purchase_timestamp      timestamp NOT NULL,
    order_approved_at             timestamp,
    order_delivered_carrier_date  timestamp,
    order_delivered_customer_date timestamp,
    order_estimated_delivery_date timestamp NOT NULL,
    delivery_days       numeric(8, 2),
    late_flag           boolean,                   -- NULL when not delivered
    dq_missing_approval boolean NOT NULL DEFAULT false,
    dq_missing_delivery_date boolean NOT NULL DEFAULT false
);

-- ---------- FACT 3: payment transaction grain (103,886 rows) ----------
CREATE TABLE analytics.fact_payments (
    payment_key          integer GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    order_id             text NOT NULL,
    payment_sequential   integer NOT NULL,
    customer_key         integer NOT NULL REFERENCES analytics.dim_customer (customer_key),
    purchase_date_key    integer NOT NULL REFERENCES analytics.dim_date (date_key),
    payment_type         text NOT NULL,
    payment_installments integer,
    payment_value        numeric(10, 2) NOT NULL,
    UNIQUE (order_id, payment_sequential)
);

-- =====================================================================
-- INDEXES — FK joins + common filter/grain columns
-- =====================================================================

CREATE INDEX idx_foi_customer ON analytics.fact_order_items (customer_key);
CREATE INDEX idx_foi_product  ON analytics.fact_order_items (product_key);
CREATE INDEX idx_foi_seller   ON analytics.fact_order_items (seller_key);
CREATE INDEX idx_foi_date     ON analytics.fact_order_items (purchase_date_key);

CREATE INDEX idx_fo_customer  ON analytics.fact_orders (customer_key);
CREATE INDEX idx_fo_date      ON analytics.fact_orders (purchase_date_key);
CREATE INDEX idx_fo_status    ON analytics.fact_orders (order_status);
CREATE INDEX idx_fo_late      ON analytics.fact_orders (late_flag);

CREATE INDEX idx_fp_customer  ON analytics.fact_payments (customer_key);
CREATE INDEX idx_fp_date      ON analytics.fact_payments (purchase_date_key);
CREATE INDEX idx_fp_type      ON analytics.fact_payments (payment_type);

-- =====================================================================
-- READ-ONLY GRANTS — Phase 8 Text-to-SQL runs as nexus_readonly only
-- =====================================================================

GRANT CONNECT ON DATABASE nexus TO nexus_readonly;
GRANT USAGE ON SCHEMA raw, staging, analytics, ops TO nexus_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA raw TO nexus_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA staging TO nexus_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA analytics TO nexus_readonly;
GRANT SELECT ON ALL TABLES IN SCHEMA ops TO nexus_readonly;

-- =====================================================================
-- EXPECTED ROW COUNTS (post-ETL; verified by tests/data_validation)
--   raw.olist_customers              99,441
--   raw.olist_orders                 99,441
--   raw.olist_order_items           112,650
--   raw.olist_order_payments        103,886
--   raw.olist_order_reviews          99,224
--   raw.olist_products               32,951
--   raw.olist_sellers                 3,095
--   raw.olist_geolocation         1,000,163
--   raw.product_category_name_translation  71
--   staging.order_reviews            98,673  (deduped: distinct orders w/ reviews)
--   staging.geolocation_zip          19,015  (observed distinct ZIPs)
--   analytics.fact_order_items      112,650
--   analytics.fact_orders            99,441
--   analytics.fact_payments         103,886
-- =====================================================================
