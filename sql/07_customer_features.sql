-- Return one row per customer. Keep the ID and label for checks only.
-- This SELECT does not change the Gold table.
SELECT
    customer_id,
    gender,
    senior_citizen,
    partner,
    dependents,
    tenure,
    phone_service,
    multiple_lines,
    internet_service,
    online_security,   
    online_backup,
    device_protection,
    tech_support,
    streaming_tv,
    streaming_movies,
    contract,
    paperless_billing,
    payment_method,
    monthly_charges,
    total_charges,

    -- A month-to-month contract during the first 12 months of service.
    CASE WHEN tenure BETWEEN 0 AND 12 AND contract = 'Month-to-month'
         THEN 1 ELSE 0 END AS first_year_monthly_contract,

    -- The billing method indicates whether payments are automatic.
    CASE WHEN payment_method IN ('Bank transfer (automatic)', 'Credit card (automatic)')
         THEN 1 ELSE 0 END AS is_autopay,

    -- Count subscriptions to six optional services, regardless of usage.
    (CASE WHEN online_security = 'Yes' THEN 1 ELSE 0 END
     + CASE WHEN online_backup = 'Yes' THEN 1 ELSE 0 END
     + CASE WHEN device_protection = 'Yes' THEN 1 ELSE 0 END
     + CASE WHEN tech_support = 'Yes' THEN 1 ELSE 0 END
     + CASE WHEN streaming_tv = 'Yes' THEN 1 ELSE 0 END
     + CASE WHEN streaming_movies = 'Yes' THEN 1 ELSE 0 END) AS internet_addon_count,

    -- Customers without internet are outside the fiber group.
    CASE WHEN internet_service = 'Fiber optic' AND tech_support = 'No'
         THEN 1 ELSE 0 END AS fiber_without_support,

    churn
FROM gold.customer_churn
ORDER BY customer_id;
