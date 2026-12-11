"""raw -> staging transforms (SQL), per docs/data_quality_report.md rules.

Cleaning decisions encoded here (all cited in the report's decision table):
  - structural nulls KEPT (ADR-011), flags added instead of imputation
  - reviews deduped to latest per order (ADR-013)
  - geolocation deduped + aggregated to ZIP centroids before any join
  - city names normalized (lower/trim); raw stays untouched
"""

from __future__ import annotations

import logging

from sqlalchemy import Engine, text

logger = logging.getLogger("nexus.etl.staging")

EXPECTED_STAGING_ROWS: dict[str, int] = {
    "customers": 99_441,
    "orders": 99_441,
    "order_items": 112_650,
    "order_payments": 103_886,
    "order_reviews": 98_673,          # distinct orders with reviews (observed)
    "products": 32_951,
    "sellers": 3_095,
    "category_translation": 71,
    "geolocation_zip": 19_015,        # observed distinct ZIPs
}

STAGING_SQL: dict[str, str] = {
    "customers": """
        INSERT INTO staging.customers (
            customer_id, customer_unique_id, customer_zip_code_prefix,
            customer_city, customer_state)
        SELECT customer_id, customer_unique_id, customer_zip_code_prefix,
               lower(trim(customer_city)), customer_state
        FROM raw.olist_customers
    """,
    "orders": """
        INSERT INTO staging.orders (
            order_id, customer_id, order_status,
            order_purchase_timestamp, order_approved_at,
            order_delivered_carrier_date, order_delivered_customer_date,
            order_estimated_delivery_date,
            is_delivered, has_tracking, delivery_days, late_flag,
            dq_missing_approval, dq_missing_delivery_date)
        SELECT
            order_id, customer_id, order_status,
            order_purchase_timestamp, order_approved_at,
            order_delivered_carrier_date, order_delivered_customer_date,
            order_estimated_delivery_date,
            order_status = 'delivered',
            order_delivered_carrier_date IS NOT NULL,
            ROUND(EXTRACT(EPOCH FROM (
                order_delivered_customer_date - order_purchase_timestamp
            )) / 86400, 2),
            CASE
                WHEN order_delivered_customer_date IS NOT NULL
                THEN order_delivered_customer_date > order_estimated_delivery_date
            END,
            order_approved_at IS NULL,
            order_status = 'delivered'
                AND order_delivered_customer_date IS NULL
        FROM raw.olist_orders
    """,
    "order_items": """
        INSERT INTO staging.order_items (
            order_id, order_item_id, product_id, seller_id,
            shipping_limit_date, price, freight_value)
        SELECT order_id, order_item_id, product_id, seller_id,
               shipping_limit_date, price, freight_value
        FROM raw.olist_order_items
    """,
    "order_payments": """
        INSERT INTO staging.order_payments (
            order_id, payment_sequential, payment_type,
            payment_installments, payment_value)
        SELECT order_id, payment_sequential, payment_type,
               payment_installments, payment_value
        FROM raw.olist_order_payments
    """,
    # ADR-013: latest review per order; raw keeps all 99,224 submissions
    "order_reviews": """
        INSERT INTO staging.order_reviews (
            order_id, review_id, review_score, review_comment_title,
            review_comment_message, review_creation_date, review_answer_timestamp)
        SELECT DISTINCT ON (order_id)
            order_id, review_id, review_score, review_comment_title,
            review_comment_message, review_creation_date, review_answer_timestamp
        FROM raw.olist_order_reviews
        ORDER BY order_id,
                 review_answer_timestamp DESC NULLS LAST,
                 review_id
    """,
    "products": """
        INSERT INTO staging.products (
            product_id, product_category_name, product_name_lenght,
            product_description_lenght, product_photos_qty, product_weight_g,
            product_length_cm, product_height_cm, product_width_cm)
        SELECT product_id, product_category_name, product_name_lenght,
               product_description_lenght, product_photos_qty, product_weight_g,
               product_length_cm, product_height_cm, product_width_cm
        FROM raw.olist_products
    """,
    "sellers": """
        INSERT INTO staging.sellers (
            seller_id, seller_zip_code_prefix, seller_city, seller_state)
        SELECT seller_id, seller_zip_code_prefix,
               lower(trim(seller_city)), seller_state
        FROM raw.olist_sellers
    """,
    "category_translation": """
        INSERT INTO staging.category_translation (
            product_category_name, product_category_name_english)
        SELECT product_category_name, product_category_name_english
        FROM raw.product_category_name_translation
    """,
    # Quality report §6: dedupe + centroid aggregation BEFORE any join
    "geolocation_zip": """
        INSERT INTO staging.geolocation_zip (
            zip_code_prefix, centroid_lat, centroid_lng,
            city, state, n_raw_rows)
        SELECT
            geolocation_zip_code_prefix,
            AVG(geolocation_lat),
            AVG(geolocation_lng),
            MODE() WITHIN GROUP (ORDER BY geolocation_city),
            MODE() WITHIN GROUP (ORDER BY geolocation_state),
            COUNT(*)
        FROM raw.olist_geolocation
        GROUP BY geolocation_zip_code_prefix
    """,
}


def load_staging(engine: Engine) -> dict[str, int]:
    """Truncate staging, run every transform, assert observed row counts."""
    tables = ", ".join(f"staging.{t}" for t in STAGING_SQL)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables}"))

    counts: dict[str, int] = {}
    for table, sql in STAGING_SQL.items():
        with engine.begin() as conn:
            result = conn.execute(text(sql))
            inserted = result.rowcount
        with engine.connect() as conn:
            n = int(conn.execute(text(f"SELECT count(*) FROM staging.{table}")).scalar())
        expected = EXPECTED_STAGING_ROWS[table]
        if n != expected:
            raise RuntimeError(
                f"staging.{table}: {n:,} rows, expected {expected:,} "
                f"(insert rowcount was {inserted})"
            )
        counts[table] = n
        logger.info("staging.%s: %s rows (expected %s) OK", table, f"{n:,}", f"{expected:,}")
    return counts
