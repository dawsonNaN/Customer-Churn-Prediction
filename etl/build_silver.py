from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]

DB = ROOT / "data" / "churn.duckdb"
SQL = ROOT / "sql" / "03_silver.sql"

# Execute Silver layer transformation
with duckdb.connect(str(DB)) as con:

    sql_text = SQL.read_text(encoding="utf-8-sig")
    con.execute(sql_text)

    # Validate Telco table
    n_telco = con.execute(
        "SELECT COUNT(*) FROM silver.telco_clean"
    ).fetchone()[0]

    # Validate Support Tickets table
    n_tickets = con.execute(
        "SELECT COUNT(*) FROM silver.support_tickets_clean"
    ).fetchone()[0]

    # Get Bronze row counts
    bronze_telco = con.execute(
        "SELECT COUNT(*) FROM bronze.telco_raw"
    ).fetchone()[0]

    bronze_tickets = con.execute(
        "SELECT COUNT(*) FROM bronze.support_tickets_raw"
    ).fetchone()[0]

    # Check unique customer IDs
    unique_customers = con.execute(
        "SELECT COUNT(DISTINCT customer_id) FROM silver.telco_clean"
    ).fetchone()[0]

    # Check unique ticket IDs
    unique_tickets = con.execute(
        "SELECT COUNT(DISTINCT ticket_id) FROM silver.support_tickets_clean"
    ).fetchone()[0]

print(f"Telco Silver: {n_telco} rows")
print(f"Support Tickets Silver: {n_tickets} rows")
# Validate Silver row counts

if n_telco == 0 or n_telco != bronze_telco:
    raise ValueError("Telco Silver row count mismatch")

if n_tickets == 0 or n_tickets != bronze_tickets:
    raise ValueError("Support Tickets Silver row count mismatch")

# Validate Silver ID integrity

if n_telco != unique_customers:
    raise ValueError("Duplicate or missing customer IDs")

if n_tickets != unique_tickets:
    raise ValueError("Duplicate or missing ticket IDs")

print("PASS: Silver row counts match Bronze.")
print("PASS: Customer and ticket IDs are unique and complete.")