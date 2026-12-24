SELECT 'Telco' AS dataset,
COUNT(*) AS total_rows,
COUNT(DISTINCT customer_id) AS unique_ids,
COUNT(*) - COUNT(customer_id) AS missing_ids
FROM silver.telco_clean

UNION ALL

SELECT 'Support Tickets' AS dataset,
COUNT(*) AS total_rows,
COUNT(DISTINCT ticket_id) AS unique_ids,
COUNT(*) - COUNT(ticket_id) AS missing_ids
FROM silver.support_tickets_clean;




SELECT COUNT(*) AS expected_fixes, COUNT(*) FILTER (WHERE s.total_charges = 0.00) AS correct_fixes
FROM bronze.telco_raw AS b
LEFT JOIN silver.telco_clean AS s
    ON TRIM(b.customerID) = s.customer_id
WHERE TRY_CAST(b.tenure AS INTEGER) = 0
AND NULLIF(TRIM(b.TotalCharges), '') IS NULL;



SELECT
    ticket_status,
    COUNT(*) AS tickets,
    COUNT(*) - COUNT(first_response_at) AS missing_first_response,
    COUNT(*) - COUNT(resolution_at) AS missing_resolution_time,
    COUNT(*) - COUNT(satisfaction_rating) AS missing_rating
FROM silver.support_tickets_clean
GROUP BY ticket_status
ORDER BY ticket_status;



SELECT COUNT(*) FILTER (
    WHERE resolution_at < first_response_at
    ) AS resolved_before_response,
    COUNT(*) FILTER (
    WHERE satisfaction_rating NOT BETWEEN 1 AND 5
    ) AS ratings_out_of_range
FROM silver.support_tickets_clean;