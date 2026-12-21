-- sql/retention_queries.sql
-- SQLite segmentation queries for Synthetic / Sample Prototype customer retention analysis.

-- 1. Segmentation by Tenure Band
SELECT
    'tenure_band' AS segment_type,
    CASE
        WHEN tenure_months <= 6 THEN '01. 0-6 months'
        WHEN tenure_months <= 12 THEN '02. 7-12 months'
        WHEN tenure_months <= 24 THEN '03. 13-24 months'
        ELSE '04. 25+ months'
    END AS segment_name,
    COUNT(*) AS customer_count,
    SUM(churned) AS churned_count,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(orders), 2) AS avg_orders,
    ROUND(AVG(spend), 2) AS avg_spend_usd,
    ROUND(SUM(spend), 2) AS total_spend_usd
FROM transactions
GROUP BY segment_name
ORDER BY segment_name;

-- 2. Segmentation by Value & Engagement (Churn vs. Upsell Candidates)
SELECT
    'engagement_tier' AS segment_type,
    CASE
        WHEN churned = 0 AND orders >= 10 AND spend >= 1000 THEN 'High-Value Loyal'
        WHEN churned = 0 AND tenure_months >= 12 AND orders BETWEEN 4 AND 9 THEN 'Upsell Candidate'
        WHEN orders <= 3 AND tenure_months <= 12 THEN 'At-Risk Early Stage'
        ELSE 'Core Active / Standard'
    END AS segment_name,
    COUNT(*) AS customer_count,
    SUM(churned) AS churned_count,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(orders), 2) AS avg_orders,
    ROUND(AVG(spend), 2) AS avg_spend_usd,
    ROUND(SUM(spend), 2) AS total_spend_usd
FROM transactions
GROUP BY segment_name
ORDER BY churn_rate_pct DESC;

-- 3. Segmentation by Order Frequency Tier
SELECT
    'order_frequency' AS segment_type,
    CASE
        WHEN orders <= 2 THEN '01. 1-2 orders'
        WHEN orders <= 6 THEN '02. 3-6 orders'
        WHEN orders <= 12 THEN '03. 7-12 orders'
        ELSE '04. 13+ orders'
    END AS segment_name,
    COUNT(*) AS customer_count,
    SUM(churned) AS churned_count,
    ROUND(100.0 * AVG(churned), 2) AS churn_rate_pct,
    ROUND(AVG(orders), 2) AS avg_orders,
    ROUND(AVG(spend), 2) AS avg_spend_usd,
    ROUND(SUM(spend), 2) AS total_spend_usd
FROM transactions
GROUP BY segment_name
ORDER BY segment_name;
