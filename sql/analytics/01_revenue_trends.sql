-- ============================================================================
-- 01 REVENUE TRENDS
-- Question: What happened to revenue month over month, and how fast is it
--           changing?
-- Business meaning: continuous monthly revenue, order volume and average
--   order value (AOV) with month-over-month growth and cumulative revenue.
--   Zero-filled from dim_date so the 2016-11 gap (0 orders) is visible --
--   edge months (2016-09 start, 2018-09/10 tail) are partial/censored.
-- Grain: one row per calendar month (2016-09 .. 2018-12).
-- Money: fact_orders.revenue = SUM(items.price + freight) -- revenue view.
-- ============================================================================

WITH months AS (
    SELECT DISTINCT date_trunc('month', full_date)::date AS month
    FROM analytics.dim_date
),
monthly AS (
    SELECT date_trunc('month', dd.full_date)::date AS month,
           count(fo.order_id) AS n_orders,
           sum(fo.revenue) AS revenue
    FROM analytics.fact_orders fo
    JOIN analytics.dim_date dd ON dd.date_key = fo.purchase_date_key
    GROUP BY 1
)
SELECT m.month,
       coalesce(x.n_orders, 0) AS n_orders,
       round(coalesce(x.revenue, 0), 2) AS revenue,
       round(coalesce(x.revenue, 0) / NULLIF(x.n_orders, 0), 2) AS aov,
       round(
           100.0 * (
               coalesce(x.revenue, 0)
               / NULLIF(lag(coalesce(x.revenue, 0)) OVER (ORDER BY m.month), 0)
               - 1
           ), 2
       ) AS mom_growth_pct,
       round(
           sum(coalesce(x.revenue, 0)) OVER (ORDER BY m.month), 2
       ) AS cumulative_revenue
FROM months m
LEFT JOIN monthly x USING (month)
ORDER BY m.month;
