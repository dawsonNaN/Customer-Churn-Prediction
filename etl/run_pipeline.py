from pathlib import Path
import subprocess
import sys

ETL_DIR = Path(__file__).resolve().parent

steps = [
    ("Bronze", "load_raw.py"),
    ("Silver", "build_silver.py"),
    ("Gold", "build_gold.py"),
]

for layer, filename in steps:
    print(f"\nBuilding {layer}...", flush=True)

    subprocess.run(
        [sys.executable, str(ETL_DIR / filename)],
        check=True,
    )

print("\nBronze, Silver and Gold builds completed.")