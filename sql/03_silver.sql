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