CREATE SCHEMA IF NOT EXISTS gold;

CREATE OR REPLACE TABLE gold.customer_churn AS
SELECT
    t.*,
    CASE
        WHEN tenure BETWEEN 0 AND 12 THEN '01: 0-12 months'
        WHEN tenure BETWEEN 13 AND 24 THEN '02: 13-24 months'
        WHEN tenure BETWEEN 25 AND 48 THEN '03: 25-48 months'
        WHEN tenure >= 49 THEN '04: 49+ months'
        ELSE '99: Unknown'
    END AS tenure_group
FROM silver.telco_clean AS t;