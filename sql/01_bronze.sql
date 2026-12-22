CREATE SCHEMA IF NOT EXISTS bronze;

CREATE OR REPLACE TABLE bronze.telco_raw AS
SELECT * FROM telco_csv;

CREATE OR REPLACE TABLE bronze.support_tickets_raw AS
SELECT * FROM tickets_csv;