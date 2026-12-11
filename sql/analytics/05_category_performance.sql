-- ============================================================================
-- 05 CATEGORY PERFORMANCE (Pareto)
-- Question: Which product categories generate the most revenue, and how
--           concentrated is revenue among them?
-- Business meaning: category revenue (price+freight), item/order volume,
--   share of total, cumulative share in rank order (Pareto curve), rank.
--   Unmapped Portuguese categories -> 'other_unmapped'; NULL -> 'unknown'
--   (never dropped -- quality report rule).
-- Grain: one row per product category (English).
-- ============================================================================

WITH cat AS (
    SELECT dp.category_name_en AS category,
           sum(fi.price + fi.freight_value) AS revenue,
           count(*) AS n_items,
           count(DISTINCT fi.order_id) AS n_orders
    FROM analytics.fact_order_items fi
    JOIN analytics.dim_product dp ON dp.product_key = fi.product_key
    GROUP BY 1
)
SELECT category,
       round(revenue, 2) AS revenue,
       n_items,
       n_orders,
       round(100.0 * revenue / sum(revenue) OVER (), 2) AS pct_of_total,
       round(
           100.0 * sum(revenue) OVER (ORDER BY revenue DESC)
           / sum(revenue) OVER (), 2
       ) AS cumulative_pct,
       rank() OVER (ORDER BY revenue DESC) AS revenue_rank
FROM cat
ORDER BY revenue DESC;
