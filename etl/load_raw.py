from pathlib import Path

import pandas as pd
import duckdb

ROOT = Path(__file__).resolve().parents[1]

RAW = ROOT / "raw"

DB = ROOT / "data" / "churn.duckdb"

SQL = ROOT / "sql" / "01_bronze.sql"

telco = pd.read_csv( RAW / "WA_Fn-UseC_-Telco-Customer-Churn.csv", dtype=str, keep_default_na=False)

tickets = pd.read_csv(RAW / "customer_support_tickets.csv", dtype=str,keep_default_na=False )

# Check the shape of the dataframes
print(telco.shape)
print(tickets.shape)


# Connect to DuckDB 
with duckdb.connect(
    str(DB),
    config={"storage_compatibility_version": "v1.5.0"}
) as con:
    con.register("telco_csv", telco)
    con.register("tickets_csv", tickets)

    sql_text = SQL.read_text(encoding="utf-8-sig")
    con.execute(sql_text)

with duckdb.connect(str(DB), read_only=True) as con:

    n_telco = con.execute(
        "SELECT COUNT(*) FROM bronze.telco_raw"
    ).fetchone()[0]

    n_tickets = con.execute(
        "SELECT COUNT(*) FROM bronze.support_tickets_raw"
    ).fetchone()[0]

print("Telco:", len(telco), "->", n_telco)
print("Support:", len(tickets), "->", n_tickets)

# Validate Bronze layer row counts

if len(telco) == 0 or len(telco) != n_telco:
    raise ValueError("Telco Bronze row count mismatch")

if len(tickets) == 0 or len(tickets) != n_tickets:
    raise ValueError("Support Tickets Bronze row count mismatch")

print("PASS: Bronze row counts match raw data.")