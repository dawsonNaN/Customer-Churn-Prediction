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
        # Validate customer consistency between Silver and Gold
    missing_customers, extra_customers, changed_labels = con.execute("""
        SELECT
            COUNT(*) FILTER (
                WHERE g.customer_id IS NULL
            ) AS missing_customers,

            COUNT(*) FILTER (
                WHERE s.customer_id IS NULL
            ) AS extra_customers,

            COUNT(*) FILTER (
                WHERE s.customer_id IS NOT NULL
                AND g.customer_id IS NOT NULL
                AND s.churn IS DISTINCT FROM g.churn
            ) AS changed_labels

        FROM silver.telco_clean AS s

        FULL OUTER JOIN gold.customer_churn AS g
            ON s.customer_id = g.customer_id
    """).fetchone()

    # Check missing prediction targets
    missing_churn = con.execute("""
        SELECT COUNT(*)
        FROM gold.customer_churn
        WHERE churn IS NULL
    """).fetchone()[0]

print(f"Gold rows: {rows}")
print(f"Unique customers: {customers}")
print(f"Unknown tenure group: {unknown}")

if rows == 0 or rows != customers:
    raise ValueError(f"Gold customer ID check failed: "
        f"rows={rows}, unique_customers={customers}")

print("PASS: Gold has one row per customer.")

# Validate customer consistency

if missing_customers != 0:
    raise ValueError(f"Missing customers: {missing_customers}")

if extra_customers != 0:
    raise ValueError(f"Unexpected customers: {extra_customers}")

if changed_labels != 0:
    raise ValueError(f"Changed churn labels: {changed_labels}")

if missing_churn != 0:
    raise ValueError(f"Missing churn labels: {missing_churn}")

if unknown != 0:
    raise ValueError(f"Unknown tenure groups: {unknown}")

print("PASS: Gold customers match Silver.")
print("PASS: Churn labels are complete and unchanged.")
print("PASS: All customers have valid tenure groups.")