-- ============================================================================
-- 02 CUSTOMER RETENTION COHORTS
-- Question: How many customers come back after their first purchase?
-- Business meaning: cohort = month of first order (person grain via
--   customer_key -> customer_unique_id). months_since = calendar months
--   elapsed since cohort month. retention_pct = distinct customers active
--   in month k / cohort size. Month 0 MUST be 100% (invariant).
-- Grain: one row per (cohort_month, months_since).
-- Caveat: dataset ends 2018-10 -> recent cohorts have structurally
--   truncated later months; compare cohorts only at equal maturity.
-- ============================================================================

WITH first_orders AS (
    SELECT customer_key, min(purchase_date_key) AS first_dk
    FROM analytics.fact_orders
    GROUP BY customer_key
),
cohort_size AS (
    SELECT date_trunc('month', d.full_date)::date AS cohort_month,
           count(*) AS cohort_size
    FROM first_orders f
    JOIN analytics.dim_date d ON d.date_key = f.first_dk
    GROUP BY 1
),
activity AS (
    SELECT date_trunc('month', fd.full_date)::date AS cohort_month,
           (EXTRACT(YEAR FROM ad.full_date)::int
            - EXTRACT(YEAR FROM fd.full_date)::int) * 12
           + (EXTRACT(MONTH FROM ad.full_date)::int
              - EXTRACT(MONTH FROM fd.full_date)::int) AS months_since,
           fo.customer_key
    FROM analytics.fact_orders fo
    JOIN first_orders f ON f.customer_key = fo.customer_key
    JOIN analytics.dim_date fd ON fd.date_key = f.first_dk
    JOIN analytics.dim_date ad ON ad.date_key = fo.purchase_date_key
),
retention AS (
    SELECT cohort_month, months_since,
           count(DISTINCT customer_key) AS active_customers
    FROM activity
    GROUP BY 1, 2
)
SELECT c.cohort_month,
       c.cohort_size,
       r.months_since,
       r.active_customers,
       round(100.0 * r.active_customers / c.cohort_size, 2) AS retention_pct
FROM cohort_size c
JOIN retention r USING (cohort_month)
ORDER BY c.cohort_month, r.months_since;
