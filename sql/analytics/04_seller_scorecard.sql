-- ============================================================================
-- 04 SELLER SCORECARD
-- Question: Which sellers drive revenue, and how do they rate?
-- Business meaning: per-seller order/item volume, revenue (price+freight),
--   average review score of their orders, revenue rank and quintile tier
--   (1 = top 20%). Review attribution: each (seller, order) pair counted
--   ONCE -- items are deduped first so multi-item orders do not double
--   weight a review.
-- Grain: one row per seller (all 3,095 sellers have >= 1 item observed).
-- Association note: avg_review_score reflects order experience overall,
--   not the seller's causal contribution to satisfaction.
-- ============================================================================

WITH seller_stats AS (
    SELECT fi.seller_key,
           count(DISTINCT fi.order_id) AS n_orders,
           count(*) AS n_items,
           sum(fi.price + fi.freight_value) AS revenue
    FROM analytics.fact_order_items fi
    GROUP BY fi.seller_key
),
seller_review AS (
    SELECT seller_key, avg(review_score) AS avg_review_score
    FROM (
        SELECT DISTINCT fi.seller_key, fi.order_id, fo.review_score
        FROM analytics.fact_order_items fi
        JOIN analytics.fact_orders fo ON fo.order_id = fi.order_id
        WHERE fo.review_score IS NOT NULL
    ) deduped
    GROUP BY seller_key
)
SELECT ds.seller_id,
       ds.seller_state,
       s.n_orders,
       s.n_items,
       round(s.revenue, 2) AS revenue,
       round(r.avg_review_score, 2) AS avg_review_score,
       rank() OVER (ORDER BY s.revenue DESC) AS revenue_rank,
       ntile(5) OVER (ORDER BY s.revenue DESC) AS revenue_quintile
FROM seller_stats s
JOIN analytics.dim_seller ds ON ds.seller_key = s.seller_key
LEFT JOIN seller_review r ON r.seller_key = s.seller_key
ORDER BY s.revenue DESC;
