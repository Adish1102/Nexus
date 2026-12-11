-- ============================================================================
-- 06 MONTHLY CSAT (CUSTOMER SATISFACTION)
-- Question: Is satisfaction improving or degrading over time?
-- Business meaning: monthly average review score (1-5) and detractor share
--   (scores 1-2) for orders placed in that month. Reviews are the latest
--   per order (ADR-013). Months with no scored orders are absent --
--   inner view of fact_orders where review_score IS NOT NULL.
-- Grain: one year-month.
-- Caveat: review scores are voluntary -> response bias possible; treat as
--   directional, not a census of all customers.
-- ============================================================================

SELECT dd.year,
       dd.month,
       count(*) AS n_scored_orders,
       round(avg(fo.review_score), 3) AS avg_score,
       round(
           100.0 * count(*) FILTER (WHERE fo.review_score <= 2) / count(*), 2
       ) AS detractor_pct,
       round(
           100.0 * count(*) FILTER (WHERE fo.review_score = 5) / count(*), 2
       ) AS promoter_pct
FROM analytics.fact_orders fo
JOIN analytics.dim_date dd ON dd.date_key = fo.purchase_date_key
WHERE fo.review_score IS NOT NULL
GROUP BY dd.year, dd.month
ORDER BY dd.year, dd.month;
