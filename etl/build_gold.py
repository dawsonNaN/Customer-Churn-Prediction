from pathlib import Path
import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "churn.duckdb"
SQL = ROOT / "sql" / "05_gold.sql"

with duckdb.connect(str(DB)) as con:
    con.execute(SQL.read_text(encoding="utf-8-sig"))

    rows, customers, unknown = con.execute("""
        SELECT
            COUNT(*),
            COUNT(DISTINCT customer_id),
            COUNT(*) FILTER (WHERE tenure_group = '99: Unknown')
        FROM gold.customer_churn
    """).fetchone()

print(f"Gold rows: {rows}")
print(f"Unique customers: {customers}")
print(f"Unknown tenure group: {unknown}")

if rows == 0 or rows != customers:
    raise ValueError(f"Gold customer ID check failed: "
        f"rows={rows}, unique_customers={customers}")

print("PASS: Gold has one row per customer.")