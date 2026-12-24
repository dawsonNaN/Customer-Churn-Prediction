SELECT COUNT(*) FILTER ( WHERE g.customer_id IS NULL)
 AS missing_from_gold, COUNT(*) FILTER ( WHERE g.customer_id IS NOT NULL
    AND g.churn IS DISTINCT FROM s.churn
    ) AS changed_churn_labels
FROM silver.telco_clean AS s
LEFT JOIN gold.customer_churn AS g
    ON s.customer_id = g.customer_id;



SELECT COALESCE(tenure_group, 'All customers') AS tenure_group,
COUNT(*) AS customers,
COUNT(*) FILTER (WHERE churn) AS churned_customers,
ROUND(100.0 * COUNT(*) FILTER (WHERE churn) / NULLIF(COUNT(churn), 0), 2) 
AS churn_rate_pct
FROM gold.customer_churn
GROUP BY ROLLUP(tenure_group)
ORDER BY GROUPING(tenure_group), tenure_group;