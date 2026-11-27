"""Generate business synthesis report artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.analysis.business_synthesis import run_business_synthesis

REPORTS_DIR = PROJECT_ROOT / "reports"


def main():
    import duckdb

    conn = duckdb.connect(str(PROJECT_ROOT / "warehouse.duckdb"), read_only=True)
    try:
        df = conn.execute("SELECT * FROM fact_retail_transactions").df()
    finally:
        conn.close()

    result = run_business_synthesis(df=df)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    json_path = REPORTS_DIR / "business_synthesis_report.json"
    md_path = REPORTS_DIR / "business_synthesis_report.md"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False, allow_nan=False, default=str)

    # Minimal markdown
    lines = ["# Business Synthesis Report", "", "See JSON for full details."]
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print("Generated:", json_path, md_path)


if __name__ == "__main__":
    main()
