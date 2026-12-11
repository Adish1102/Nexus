"""staging -> analytics star-schema load (dims first, then facts).

Load order respects FKs. Date keys built via generate_series over a range
covering every observed date (purchase 2016-09-04 .. estimated 2018-11-12),
padded to month boundaries: 2016-09-01 .. 2018-12-31.
"""

from __future__ import annotations

import logging

from sqlalchemy import Engine, text

logger = logging.getLogger("nexus.etl.analytics")

EXPECTED_ANALYTICS_ROWS: dict[str, int] = {
    "dim_date": 852,            # 2016-09-01 .. 2018-12-31 inclusive
    "dim_customer": 96_096,     # observed distinct customer_unique_id
    "dim_product": 32_951,
    "dim_seller": 3_095,
    "dim_zip": 19_015,
    "fact_order_items": 112_650,
    "fact_orders": 99_441,
    "fact_payments": 103_886,
}

ANALYTICS_SQL: dict[str, str] = {
    "dim_date": """
        INSERT INTO analytics.dim_date (
            date_key, full_date, year, quarter, month, month_name,
            week_of_year, day_of_week, day_name, is_weekend)
        SELECT
            to_char(s.ts, 'YYYYMMDD')::int,
            s.ts::date,
            EXTRACT(YEAR FROM s.ts)::smallint,
            EXTRACT(QUARTER FROM s.ts)::smallint,
            EXTRACT(MONTH FROM s.ts)::smallint,
            trim(to_char(s.ts, 'Month')),
            EXTRACT(WEEK FROM s.ts)::smallint,
            ((EXTRACT(DOW FROM s.ts)::int + 6) % 7) + 1,
            trim(to_char(s.ts, 'Day')),
            EXTRACT(DOW FROM s.ts) IN (0, 6)
        FROM generate_series(
            DATE '2016-09-01', DATE '2018-12-31', INTERVAL '1 day'
        ) AS s(ts)
    """,
    # person grain; attributes from the customer's most recent order
    "dim_customer": """
        INSERT INTO analytics.dim_customer (
            customer_unique_id, customer_zip_code_prefix,
            customer_city, customer_state)
        SELECT DISTINCT ON (c.customer_unique_id)
            c.customer_unique_id, c.customer_zip_code_prefix,
            c.customer_city, c.customer_state
        FROM staging.customers c
        JOIN staging.orders o ON o.customer_id = c.customer_id
        ORDER BY c.customer_unique_id,
                 o.order_purchase_timestamp DESC,
                 c.customer_id
    """,
    # unmapped categories -> other_unmapped; NULL -> unknown (quality report §2)
    "dim_product": """
        INSERT INTO analytics.dim_product (
            product_id, category_name_pt, category_name_en,
            product_weight_g, product_length_cm, product_height_cm,
            product_width_cm, product_photos_qty,
            name_length, description_length)
        SELECT
            p.product_id,
            p.product_category_name,
            COALESCE(
                t.product_category_name_english,
                CASE
                    WHEN p.product_category_name IS NULL THEN 'unknown'
                    ELSE 'other_unmapped'
                END
            ),
            p.product_weight_g, p.product_length_cm, p.product_height_cm,
            p.product_width_cm, p.product_photos_qty,
            p.product_name_lenght, p.product_description_lenght
        FROM staging.products p
        LEFT JOIN staging.category_translation t
            ON t.product_category_name = p.product_category_name
    """,
    "dim_seller": """
        INSERT INTO analytics.dim_seller (
            seller_id, seller_zip_code_prefix, seller_city, seller_state)
        SELECT seller_id, seller_zip_code_prefix, seller_city, seller_state
        FROM staging.sellers
    """,
    "dim_zip": """
        INSERT INTO analytics.dim_zip (
            zip_code_prefix, centroid_lat, centroid_lng, city, state)
        SELECT zip_code_prefix, centroid_lat, centroid_lng, city, state
        FROM staging.geolocation_zip
    """,
    # FACT: line grain — 112,650 rows (all FKs observed with 0 orphans)
    "fact_order_items": """
        INSERT INTO analytics.fact_order_items (
            order_id, order_item_id, customer_key, product_key, seller_key,
            purchase_date_key, price, freight_value, shipping_limit_date)
        SELECT
            i.order_id, i.order_item_id,
            dc.customer_key, dp.product_key, ds.seller_key,
            dd.date_key, i.price, i.freight_value, i.shipping_limit_date
        FROM staging.order_items i
        JOIN staging.orders o ON o.order_id = i.order_id
        JOIN staging.customers c ON c.customer_id = o.customer_id
        JOIN analytics.dim_customer dc
            ON dc.customer_unique_id = c.customer_unique_id
        JOIN analytics.dim_product dp ON dp.product_id = i.product_id
        JOIN analytics.dim_seller ds ON ds.seller_id = i.seller_id
        JOIN analytics.dim_date dd
            ON dd.full_date = o.order_purchase_timestamp::date
    """,
    # FACT: order grain — includes 775 item-less orders (n_items = 0)
    "fact_orders": """
        INSERT INTO analytics.fact_orders (
            order_id, customer_key, purchase_date_key, delivery_date_key,
            estimated_date_key, order_status, n_items, n_payments,
            revenue, payment_total, review_score,
            order_purchase_timestamp, order_approved_at,
            order_delivered_carrier_date, order_delivered_customer_date,
            order_estimated_delivery_date,
            delivery_days, late_flag,
            dq_missing_approval, dq_missing_delivery_date)
        SELECT
            o.order_id,
            dc.customer_key,
            dp.date_key,
            dl.date_key,
            de.date_key,
            o.order_status,
            COALESCE(it.n_items, 0),
            COALESCE(pay.n_payments, 0),
            COALESCE(it.revenue, 0),
            pay.payment_total,
            r.review_score,
            o.order_purchase_timestamp,
            o.order_approved_at,
            o.order_delivered_carrier_date,
            o.order_delivered_customer_date,
            o.order_estimated_delivery_date,
            o.delivery_days,
            o.late_flag,
            o.dq_missing_approval,
            o.dq_missing_delivery_date
        FROM staging.orders o
        JOIN staging.customers c ON c.customer_id = o.customer_id
        JOIN analytics.dim_customer dc
            ON dc.customer_unique_id = c.customer_unique_id
        JOIN analytics.dim_date dp
            ON dp.full_date = o.order_purchase_timestamp::date
        LEFT JOIN analytics.dim_date dl
            ON dl.full_date = o.order_delivered_customer_date::date
        JOIN analytics.dim_date de
            ON de.full_date = o.order_estimated_delivery_date::date
        LEFT JOIN (
            SELECT order_id, count(*) AS n_items,
                   sum(price + freight_value) AS revenue
            FROM staging.order_items
            GROUP BY order_id
        ) it ON it.order_id = o.order_id
        LEFT JOIN (
            SELECT order_id, count(*) AS n_payments,
                   sum(payment_value) AS payment_total
            FROM staging.order_payments
            GROUP BY order_id
        ) pay ON pay.order_id = o.order_id
        LEFT JOIN staging.order_reviews r ON r.order_id = o.order_id
    """,
    # FACT: payment transaction grain — 103,886 rows
    "fact_payments": """
        INSERT INTO analytics.fact_payments (
            order_id, payment_sequential, customer_key, purchase_date_key,
            payment_type, payment_installments, payment_value)
        SELECT
            p.order_id, p.payment_sequential,
            dc.customer_key, dd.date_key,
            p.payment_type, p.payment_installments, p.payment_value
        FROM staging.order_payments p
        JOIN staging.orders o ON o.order_id = p.order_id
        JOIN staging.customers c ON c.customer_id = o.customer_id
        JOIN analytics.dim_customer dc
            ON dc.customer_unique_id = c.customer_unique_id
        JOIN analytics.dim_date dd
            ON dd.full_date = o.order_purchase_timestamp::date
    """,
}


def load_analytics(engine: Engine) -> dict[str, int]:
    """Truncate analytics, load dims then facts, assert observed counts."""
    tables = ", ".join(f"analytics.{t}" for t in ANALYTICS_SQL)
    with engine.begin() as conn:
        conn.execute(text(f"TRUNCATE {tables} CASCADE"))

    counts: dict[str, int] = {}
    for table, sql in ANALYTICS_SQL.items():
        with engine.begin() as conn:
            conn.execute(text(sql))
        with engine.connect() as conn:
            n = int(conn.execute(text(f"SELECT count(*) FROM analytics.{table}")).scalar())
        expected = EXPECTED_ANALYTICS_ROWS[table]
        if n != expected:
            raise RuntimeError(
                f"analytics.{table}: {n:,} rows, expected {expected:,}"
            )
        counts[table] = n
        logger.info(
            "analytics.%s: %s rows (expected %s) OK", table, f"{n:,}", f"{expected:,}"
        )
    return counts
