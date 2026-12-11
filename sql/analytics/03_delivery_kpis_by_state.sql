-- ============================================================================
-- 03 DELIVERY KPIs BY CUSTOMER STATE
-- Question: Where do late deliveries concentrate?
-- Business meaning: operational hotspots -- late rate, average/median/p90
--   delivery days per customer state, plus a ROLLUP national total row
--   (customer_state = 'ALL'). Late = delivered after estimated date
--   (observed national late rate: 8.11% of 96,476 delivered orders).
-- Grain: one row per customer state + one ROLLUP total row.
-- Scope: delivered orders with a delivery date only (delivery_days NOT NULL).
-- ============================================================================

WITH delivered AS (
    SELECT dc.customer_state,
           fo.delivery_days,
           fo.late_flag
    FROM analytics.fact_orders fo
    JOIN analytics.dim_customer dc ON dc.customer_key = fo.customer_key
    WHERE fo.delivery_days IS NOT NULL
)
SELECT coalesce(customer_state, 'ALL') AS customer_state,
       count(*) AS delivered_orders,
       count(*) FILTER (WHERE late_flag) AS late_orders,
       round(100.0 * count(*) FILTER (WHERE late_flag) / count(*), 2)
           AS late_pct,
       round(avg(delivery_days), 2) AS avg_days,
       round(
           percentile_cont(0.5) WITHIN GROUP (ORDER BY delivery_days)::numeric,
           2
       ) AS median_days,
       round(
           percentile_cont(0.9) WITHIN GROUP (ORDER BY delivery_days)::numeric,
           2
       ) AS p90_days
FROM delivered
GROUP BY ROLLUP (customer_state)
ORDER BY late_pct DESC NULLS LAST;
