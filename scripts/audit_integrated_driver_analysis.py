"""Integrated business-driver analysis audit."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.integrated_driver_analysis import (
    integrated_revenue_reconciliation,
    integrated_revenue_decomposition,
    integrated_product_analysis,
    integrated_customer_analysis,
    integrated_country_analysis,
    generate_findings,
)

REPORTS_DIR = PROJECT_ROOT / "reports"
OUTPUT = REPORTS_DIR / "integrated_driver_analysis_audit_report.json"


def main():
    import duckdb

    conn = duckdb.connect(str(PROJECT_ROOT / "warehouse.duckdb"), read_only=True)
    try:
        df = conn.execute("SELECT * FROM fact_retail_transactions").df()
    finally:
        conn.close()

    report = {"audit_status": "completed"}
    failed = []
    checks = {}

    rev_recon = integrated_revenue_reconciliation(df)
    rev_decomp = integrated_revenue_decomposition(df)
    prod = integrated_product_analysis(df)
    cust = integrated_customer_analysis(df)
    country = integrated_country_analysis(df)
    findings = generate_findings(df)

    # Revenue reconciliation identity
    prev = rev_recon["previous_period"]
    curr = rev_recon["current_period"]
    id_ok = abs(prev["identified_customer_revenue"] + prev["missing_customer_revenue"] - prev["total_standard_sales_revenue"]) < 1e-6
    id_ok = id_ok and abs(curr["identified_customer_revenue"] + curr["missing_customer_revenue"] - curr["total_standard_sales_revenue"]) < 1e-6
    checks["revenue_reconciliation_identity"] = id_ok
    if not id_ok:
        failed.append("revenue_reconciliation_identity")

    # Shapley decomposition
    shapley_ok = abs(rev_decomp["order_volume_contribution"] + rev_decomp["units_per_order_contribution"] + rev_decomp["asp_contribution"] - rev_decomp["revenue_change"]) < 1e-6
    checks["shapley_decomposition"] = shapley_ok
    if not shapley_ok:
        failed.append("shapley_decomposition")

    # Product
    prod_ok = abs(prod["quantity_contribution"] + prod["asp_contribution"] + prod["assortment_contribution"] - prod["merchandise_revenue_change"]) < 1e-6
    checks["product_decomposition"] = prod_ok
    if not prod_ok:
        failed.append("product_decomposition")

    # Customer
    cust_ok = cust["customer_transition_reconciliation_verified"]
    checks["customer_transition"] = cust_ok
    if not cust_ok:
        failed.append("customer_transition")

    # Country outputs present
    country_ok = all(k in country for k in ["country_comparison", "country_decomposition", "country_concentration", "country_diagnostics"])
    checks["country_outputs_present"] = country_ok
    if not country_ok:
        failed.append("country_outputs_present")

    # Country decomposition
    cdec = country["country_decomposition"]
    cdec_ok = bool(cdec.get("verified", False))
    checks["country_decomposition"] = cdec_ok
    if not cdec_ok:
        failed.append("country_decomposition")

    # Findings count
    findings_ok = len(findings) == 12
    checks["findings_count"] = findings_ok
    if not findings_ok:
        failed.append("findings_count")

    # No double counting: country revenue change not in Shapley
    no_double = "country" not in rev_decomp
    checks["no_double_counting"] = no_double
    if not no_double:
        failed.append("no_double_counting")

    report["validation_checks"] = checks
    report["failed_checks"] = failed
    report["overall_validation_status"] = len(failed) == 0

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    # read-back
    with OUTPUT.open("r", encoding="utf-8") as f:
        rb = json.load(f)
    assert rb["overall_validation_status"] == report["overall_validation_status"]

    print("Audit complete. Failed:", failed)


if __name__ == "__main__":
    main()
