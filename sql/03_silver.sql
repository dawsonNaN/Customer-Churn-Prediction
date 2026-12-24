CREATE SCHEMA IF NOT EXISTS silver;

CREATE OR REPLACE TABLE silver.telco_clean AS
SELECT
    -- Customer information
    NULLIF(TRIM(customerID), '') AS customer_id,
    NULLIF(TRIM(gender), '') AS gender,
    TRY_CAST(SeniorCitizen AS INTEGER) AS senior_citizen,
    NULLIF(TRIM(Partner), '') AS partner,
    NULLIF(TRIM(Dependents), '') AS dependents,
    TRY_CAST(tenure AS INTEGER) AS tenure,

    -- Subscribed services
    NULLIF(TRIM(PhoneService), '') AS phone_service,
    NULLIF(TRIM(MultipleLines), '') AS multiple_lines,
    NULLIF(TRIM(InternetService), '') AS internet_service,
    NULLIF(TRIM(OnlineSecurity), '') AS online_security,
    NULLIF(TRIM(OnlineBackup), '') AS online_backup,
    NULLIF(TRIM(DeviceProtection), '') AS device_protection,
    NULLIF(TRIM(TechSupport), '') AS tech_support,
    NULLIF(TRIM(StreamingTV), '') AS streaming_tv,
    NULLIF(TRIM(StreamingMovies), '') AS streaming_movies,

    -- Contract and billing
    NULLIF(TRIM(Contract), '') AS contract,
    NULLIF(TRIM(PaperlessBilling), '') AS paperless_billing,
    NULLIF(TRIM(PaymentMethod), '') AS payment_method,
    TRY_CAST(MonthlyCharges AS DECIMAL(10,2)) AS monthly_charges,

    -- Assume zero accumulated charges for a new customer with a blank bill
    CASE
        WHEN NULLIF(TRIM(TotalCharges), '') IS NULL
             AND TRY_CAST(tenure AS INTEGER) = 0
        THEN 0.00
        ELSE TRY_CAST(TotalCharges AS DECIMAL(10,2))
    END AS total_charges,

    -- Prediction target
    CASE TRIM(Churn)
        WHEN 'Yes' THEN TRUE
        WHEN 'No'  THEN FALSE
        ELSE NULL
    END AS churn
FROM bronze.telco_raw;



-- ========================================
-- Support Tickets Silver Layer
-- ========================================

CREATE OR REPLACE TABLE silver.support_tickets_clean AS

SELECT
    -- Ticket information
    NULLIF(TRIM("Ticket ID"), '') AS ticket_id,

    -- Customer information
    TRY_CAST("Customer Age" AS INTEGER) AS customer_age,
    NULLIF(TRIM("Customer Gender"), '') AS customer_gender,

    -- Product information
    NULLIF(TRIM("Product Purchased"), '') AS product_purchased,
    TRY_CAST("Date of Purchase" AS DATE) AS purchase_date,

    -- Ticket details
    NULLIF(TRIM("Ticket Type"), '') AS ticket_type,
    NULLIF(TRIM("Ticket Subject"), '') AS ticket_subject,
    NULLIF(TRIM("Ticket Description"), '') AS ticket_description,
    NULLIF(TRIM("Ticket Status"), '') AS ticket_status,
    NULLIF(TRIM("Resolution"), '') AS resolution,
    NULLIF(TRIM("Ticket Priority"), '') AS ticket_priority,
    NULLIF(TRIM("Ticket Channel"), '') AS ticket_channel,

    -- Support timestamps
    TRY_CAST(
        NULLIF(TRIM("First Response Time"), '')
        AS TIMESTAMP
    ) AS first_response_at,

    TRY_CAST(
        NULLIF(TRIM("Time to Resolution"), '')
        AS TIMESTAMP
    ) AS resolution_at,

    -- Customer satisfaction
    TRY_CAST(
        NULLIF(TRIM("Customer Satisfaction Rating"), '')
        AS INTEGER
    ) AS satisfaction_rating

FROM bronze.support_tickets_raw;