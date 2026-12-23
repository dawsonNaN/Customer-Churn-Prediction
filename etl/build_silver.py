from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "churn.duckdb"
SQL = ROOT / "sql" / "03_silver.sql"

with duckdb.connect(str(DB)) as con:
    con.execute(SQL.read_text(encoding="utf-8-sig"))

    row_count = con.execute(
        "SELECT COUNT(*) FROM silver.telco_clean"
    ).fetchone()[0]

print(f"silver.telco_clean: {row_count} rows")