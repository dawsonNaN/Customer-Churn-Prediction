-- Inspect table structure

DESCRIBE bronze.telco_raw;

DESCRIBE bronze.support_tickets_raw;

-- Validate row counts

SELECT 'Telco' AS dataset, COUNT(*) AS total_rows
FROM bronze.telco_raw

UNION ALL

SELECT 'Support Tickets' AS dataset, COUNT(*) AS total_rows
FROM bronze.support_tickets_raw;


-- Check primary key uniqueness

SELECT COUNT(*) AS total_rows, 
COUNT(DISTINCT customerID) AS unique_customers
FROM bronze.telco_raw;

-- Check duplicate customer IDs

SELECT customerID, COUNT(*) AS occurrences
FROM bronze.telco_raw
GROUP BY customerID
HAVING COUNT(*) > 1;


-- Check ticket ID uniqueness

SELECT COUNT(*) AS total_rows,
COUNT(DISTINCT "Ticket ID") AS unique_tickets
FROM bronze.support_tickets_raw;


-- Check duplicate ticket IDs

SELECT "Ticket ID", COUNT(*) AS occurrences
FROM bronze.support_tickets_raw
GROUP BY "Ticket ID"
HAVING COUNT(*) > 1;

SELECT COUNT(*) AS missing_customer_ids
FROM bronze.telco_raw
WHERE customerID IS NULL
   OR TRIM(customerID) = '';

SELECT COUNT(*) AS missing_ticket_ids
FROM bronze.support_tickets_raw
WHERE "Ticket ID" IS NULL
   OR TRIM("Ticket ID") = '';


-- Check missing TotalCharges
SELECT COUNT(*) - COUNT(TotalCharges) AS null_count,
    SUM(CASE WHEN TRIM(TotalCharges) = '' THEN 1
        ELSE 0
        END) AS blank_count
FROM bronze.telco_raw;


-- Check missing values in support tickets

SELECT
    COUNT(*) - COUNT(NULLIF(TRIM("First Response Time"), ''))
        AS missing_first_response,

    COUNT(*) - COUNT(NULLIF(TRIM("Time to Resolution"), ''))
        AS missing_resolution_time,

    COUNT(*) - COUNT(NULLIF(TRIM("Resolution"), ''))
        AS missing_resolution,

    COUNT(*) - COUNT(NULLIF(TRIM("Customer Satisfaction Rating"), ''))
        AS missing_satisfaction

FROM bronze.support_tickets_raw;



-- Investigate missing TotalCharges

SELECT tenure, COUNT(*) AS missing_count
FROM bronze.telco_raw
WHERE NULLIF(TRIM(TotalCharges), '') IS NULL
GROUP BY tenure;



-- Analyze missing values by ticket status

SELECT "Ticket Status",
    COUNT(*) AS total_tickets,
    COUNT(*) - COUNT(NULLIF(TRIM("First Response Time"), ''))
        AS missing_first_response,
    COUNT(*) - COUNT(NULLIF(TRIM("Time to Resolution"), ''))
        AS missing_resolution_time,
    COUNT(*) - COUNT(NULLIF(TRIM("Resolution"), ''))
        AS missing_resolution,
    COUNT(*) - COUNT(NULLIF(TRIM("Customer Satisfaction Rating"), ''))
        AS missing_satisfaction
FROM bronze.support_tickets_raw
GROUP BY "Ticket Status"
ORDER BY "Ticket Status";



-- Validate business rules

SELECT COUNT(*) AS invalid_rows
FROM bronze.telco_raw
WHERE TRY_CAST(tenure AS INTEGER) IS NULL
   OR TRY_CAST(tenure AS INTEGER) < 0
   OR TRY_CAST(MonthlyCharges AS DOUBLE) IS NULL
   OR TRY_CAST(MonthlyCharges AS DOUBLE) < 0
   OR Churn IS NULL
   OR TRIM(Churn) NOT IN ('Yes', 'No');