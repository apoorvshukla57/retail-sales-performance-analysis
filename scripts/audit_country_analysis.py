"""Independent country-analysis audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.country_analysis import country_summary

WAREHOUSE_PATH = PROJECT_ROOT / "warehouse.duckdb"
REPORTS_DIR = PROJECT_ROOT / "reports"

RTOL = 1e-9
ATOL = 1e-6


def _is_close(a, b):
    try:
        return np.isclose(float(a), float(b), rtol=RTOL, atol=ATOL)
    except (ValueError, TypeError):
        return a == b


def load_data():
    conn = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        df = conn.execute("SELECT * FROM fact_retail_transactions").df()
        view = conn.execute("SELECT * FROM vw_country_sales_performance").df()
    finally:
        conn.close()
    return df, view


def main():
    report = {"audit_status": "completed"}
    failed = []
    checks = {}
    try:
        df, view = load_data()
        report["dataset_rows"] = len(df)
        report["warehouse_view_rows"] = len(view)

        py = country_summary(df)

        # Country population
        py_countries = set(py["country"])
        db_countries = set(view["country"])
        missing_in_py = sorted(db_countries - py_countries)
        missing_in_db = sorted(py_countries - db_countries)
        unknown_py = "Unknown" in py_countries
        unknown_db = "Unknown" in db_countries
        unknown_ok = unknown_py == unknown_db
        pop_ok = (len(missing_in_py) == 0 and len(missing_in_db) == 0 and unknown_ok)
        checks["country_population"] = pop_ok
        if not pop_ok:
            failed.append("country_population")
        report["country_population"] = {
            "python_count": len(py_countries),
            "duckdb_count": len(db_countries),
            "missing_in_python": missing_in_py,
            "missing_in_duckdb": missing_in_db,
            "unknown_present_python": "Unknown" in py_countries,
            "unknown_present_duckdb": "Unknown" in db_countries,
        }

        # Metric reconciliation
        merged = py.merge(view, on="country", how="outer", suffixes=("_py", "_db"))
        mismatches = []
        metrics = [
            ("standard_revenue", "standard_sales_revenue", True),
            ("standard_orders", "standard_sales_order_count", False),
            ("standard_units", "standard_sales_units", False),
            ("standard_aov", "average_order_value", True),
            ("merchandise_revenue", "merchandise_sales_revenue", True),
            ("merchandise_orders", "merchandise_sales_order_count", False),
            ("merchandise_units", "merchandise_sales_units", False),
            ("merchandise_aov", "merchandise_average_order_value", True),
        ]
        for py_col, db_col, is_float in metrics:
            pyc = f"{py_col}_py" if f"{py_col}_py" in merged.columns else py_col
            dbc = f"{db_col}_db" if f"{db_col}_db" in merged.columns else db_col
            # handle naming: py has standard_revenue, view has standard_sales_revenue
            if py_col not in merged.columns and f"{py_col}_py" not in merged.columns:
                continue
            for _, row in merged.iterrows():
                pv = row.get(f"{py_col}_py", row.get(py_col, 0))
                dv = row.get(f"{db_col}_db", row.get(db_col, 0))
                if pd.isna(pv):
                    pv = 0.0
                if pd.isna(dv):
                    dv = 0.0
                if is_float:
                    ok = _is_close(pv, dv)
                else:
                    ok = int(pv) == int(dv)
                if not ok:
                    mismatches.append({
                        "country": row["country"],
                        "metric": py_col,
                        "python": pv,
                        "duckdb": dv,
                    })
        metric_ok = len(mismatches) == 0
        checks["country_metrics"] = metric_ok
        if not metric_ok:
            failed.append("country_metrics")
        report["metric_reconciliation"] = {
            "mismatches": mismatches[:50],
            "total_mismatches": len(mismatches),
        }

        # Aggregate reconciliation
        agg_ok = (
            _is_close(py["standard_revenue"].sum(), view["standard_sales_revenue"].sum())
            and _is_close(py["standard_units"].sum(), view["standard_sales_units"].sum())
            and _is_close(py["merchandise_revenue"].sum(), view["merchandise_sales_revenue"].sum())
            and _is_close(py["merchandise_units"].sum(), view["merchandise_sales_units"].sum())
        )
        checks["aggregate_reconciliation"] = agg_ok
        if not agg_ok:
            failed.append("aggregate_reconciliation")

        # Concentration
        from src.analysis.country_analysis import country_revenue_concentration
        conc = country_revenue_concentration(df, top_n=5)
        conc_ok = isinstance(conc, pd.DataFrame) and "cumulative_revenue_share_pct" in conc.columns
        checks["concentration"] = conc_ok
        if not conc_ok:
            failed.append("concentration")

        # Diagnostics
        from src.analysis.country_analysis import country_transaction_diagnostics
        diag = country_transaction_diagnostics(df)
        diag_ok = isinstance(diag, pd.DataFrame) and len(diag) > 0
        checks["diagnostics"] = diag_ok
        if not diag_ok:
            failed.append("diagnostics")

        # Comparison decomposition
        from src.analysis.country_analysis import compare_country_performance, decompose_country_revenue_change
        comp = compare_country_performance(df)
        dec = decompose_country_revenue_change(comp)
        decomp_ok = bool(dec.get("verified", False))
        checks["decomposition"] = decomp_ok
        if not decomp_ok:
            failed.append("decomposition")

        report["validation_checks"] = checks
        report["failed_checks"] = failed
        report["overall_validation_status"] = len(failed) == 0

        out = REPORTS_DIR / "country_analysis_audit_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        # read-back
        with out.open("r", encoding="utf-8") as f:
            rb = json.load(f)
        assert rb["overall_validation_status"] == report["overall_validation_status"]

        print("Audit complete. Failed:", failed)
    except Exception as e:
        report["audit_status"] = "error"
        report["error"] = str(e)
        out = REPORTS_DIR / "country_analysis_audit_report.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)
        print("Error:", e)
        raise


if __name__ == "__main__":
    main()
