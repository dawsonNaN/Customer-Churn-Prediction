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

print(f"Telco Silver: {n_telco} rows")
print(f"Support Tickets Silver: {n_tickets} rows")