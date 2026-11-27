"""Power BI analytical export pipeline.

Generates four Parquet export tables from the existing Python analytical
functions for consumption by the Power BI semantic model.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow  # noqa: F401 — ensures parquet engine is available

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.customer_analysis import compare_customer_performance, customer_cohort_analysis
from src.analysis.product_analysis import decompose_product_revenue_change

PREV_START = pd.Timestamp("2010-01-01")
PREV_END = pd.Timestamp("2010-12-01")
CURR_START = pd.Timestamp("2011-01-01")
CURR_END = pd.Timestamp("2011-12-01")

EXPORT_DIR = PROJECT_ROOT / "data" / "exports" / "powerbi"
WAREHOUSE_PATH = PROJECT_ROOT / "warehouse.duckdb"


def load_fact_table() -> pd.DataFrame:
    conn = duckdb.connect(str(WAREHOUSE_PATH), read_only=True)
    try:
        return conn.execute("SELECT * FROM fact_retail_transactions").df()
    finally:
        conn.close()


def export_revenue_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Build RevenueDecomposition from revenue_analysis decomposition."""
    # Use the same calculation as integrated_driver_analysis
    from src.analysis.integrated_driver_analysis import integrated_revenue_decomposition
    result = integrated_revenue_decomposition(df)

    row = {
        "ComparisonPeriod": f"{PREV_START.date()} to {PREV_END.date()} vs {CURR_START.date()} to {CURR_END.date()}",
        "PreviousPeriodStart": PREV_START.date(),
        "PreviousPeriodEnd": PREV_END.date(),
        "CurrentPeriodStart": CURR_START.date(),
        "CurrentPeriodEnd": CURR_END.date(),
        "PreviousRevenue": result["previous_period"]["revenue"],
        "CurrentRevenue": result["current_period"]["revenue"],
        "RevenueChange": result["revenue_change"],
        "OrderVolumeContribution": result["order_volume_contribution"],
        "UnitsPerOrderContribution": result["units_per_order_contribution"],
        "ASPContribution": result["asp_contribution"],
    }
    return pd.DataFrame([row])


def export_product_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    """Build ProductDecomposition from decompose_product_revenue_change."""
    decomp = decompose_product_revenue_change(df, PREV_START, PREV_END, CURR_START, CURR_END)

    comparison_period = f"{PREV_START.date()} to {PREV_END.date()} vs {CURR_START.date()} to {CURR_END.date()}"

    result = pd.DataFrame({
        "StockCode": decomp["StockCode"].astype(str),
        "ComparisonPeriod": comparison_period,
        "ProductStatus": decomp["product_status"].astype(str),
        "PreviousRevenue": decomp["previous_revenue"].astype(float),
        "CurrentRevenue": decomp["current_revenue"].astype(float),
        "RevenueChange": decomp["revenue_change"].astype(float),
        "QuantityContribution": decomp["quantity_contribution"].astype(float),
        "ASPContribution": decomp["average_selling_price_contribution"].astype(float),
        "AssortmentContribution": decomp["assortment_contribution"].astype(float),
    })
    return result


def export_customer_transition(df: pd.DataFrame) -> pd.DataFrame:
    """Build CustomerTransition from compare_customer_performance."""
    result = compare_customer_performance(df, PREV_START, PREV_END, CURR_START, CURR_END)
    details = result["customer_comparison"].copy()

    comparison_period = f"{PREV_START.date()} to {PREV_END.date()} vs {CURR_START.date()} to {CURR_END.date()}"

    # Classify transition status
    has_prev = details["previous_orders"] > 0
    has_curr = details["current_orders"] > 0
    status = pd.Series("unclassified", index=details.index)
    status = status.where(~(~has_prev & has_curr), "new")
    status = status.where(~(has_prev & has_curr), "continuing")
    status = status.where(~(has_prev & ~has_curr), "inactive")

    export = pd.DataFrame({
        "CustomerID": details["customer_id"],
        "ComparisonPeriod": comparison_period,
        "TransitionStatus": status.astype(str),
        "PreviousRevenue": details["previous_revenue"].astype(float),
        "CurrentRevenue": details["current_revenue"].astype(float),
        "RevenueChange": details["revenue_change"].astype(float),
    })
    return export


def export_customer_cohort(df: pd.DataFrame) -> pd.DataFrame:
    """Build CustomerCohort from customer_cohort_analysis."""
    cohort = customer_cohort_analysis(df)

    result = pd.DataFrame({
        "CohortMonth": pd.to_datetime(cohort["cohort_month"]).dt.date,
        "CohortSize": cohort["cohort_size"].astype(int),
        "ActivityMonth": pd.to_datetime(cohort["activity_month"]).dt.date,
        "PeriodNumber": cohort["period_number"].astype(int),
        "ActiveCustomers": cohort["active_customers"].astype(int),
        "RetentionRate": cohort["retention_rate"].astype(float),
    })
    return result


def validate_exports(rev, prod, cust, cohort):
    """Validate export tables."""
    errors = []

    # RevenueDecomposition: exactly 1 row
    if len(rev) != 1:
        errors.append(f"RevenueDecomposition has {len(rev)} rows, expected 1")

    # Revenue reconciliation
    rev_change = rev["RevenueChange"].iloc[0]
    contrib_sum = rev["OrderVolumeContribution"].iloc[0] + rev["UnitsPerOrderContribution"].iloc[0] + rev["ASPContribution"].iloc[0]
    if abs(contrib_sum - rev_change) > 1e-6:
        errors.append(f"Revenue contributions don't reconcile: {contrib_sum} vs {rev_change}")

    # ProductDecomposition: reconciliation
    prod_recon = (prod["QuantityContribution"] + prod["ASPContribution"] + prod["AssortmentContribution"] - prod["RevenueChange"]).abs()
    if (prod_recon > 1e-6).any():
        errors.append(f"Product decomposition has { (prod_recon > 1e-6).sum() } unreconciled rows")

    # Product lifecycle counts
    counts = prod["ProductStatus"].value_counts().to_dict()
    print(f"  Product lifecycle: {counts}")

    # Customer transition: inactive retained
    inactive = cust[cust["TransitionStatus"] == "inactive"]
    if len(inactive) == 0:
        errors.append("No inactive customers found")
    if not (inactive["CurrentRevenue"] == 0).all():
        errors.append("Inactive customers have non-zero current revenue")

    # Cohort: zero-activity months
    zero_months = cohort[cohort["ActiveCustomers"] == 0]
    print(f"  Zero-activity cohort months: {len(zero_months)}")

    if errors:
        raise ValueError("Validation errors:\n" + "\n".join(errors))

    return True


def main():
    print("=" * 60)
    print("POWER BI ANALYTICAL EXPORT PIPELINE")
    print("=" * 60)

    print("Loading fact table from DuckDB...")
    df = load_fact_table()
    print(f"  Loaded {len(df):,} rows")

    print("Building RevenueDecomposition...")
    rev = export_revenue_decomposition(df)
    print(f"  Rows: {len(rev)}")

    print("Building ProductDecomposition...")
    prod = export_product_decomposition(df)
    print(f"  Rows: {len(prod)}")

    print("Building CustomerTransition...")
    cust = export_customer_transition(df)
    print(f"  Rows: {len(cust)}")

    print("Building CustomerCohort...")
    cohort = export_customer_cohort(df)
    print(f"  Rows: {len(cohort)}")

    print("Validating exports...")
    validate_exports(rev, prod, cust, cohort)
    print("  All validations passed")

    # Create export directory
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)

    # Export to Parquet
    rev.to_parquet(EXPORT_DIR / "revenue_decomposition.parquet", index=False)
    prod.to_parquet(EXPORT_DIR / "product_decomposition.parquet", index=False)
    cust.to_parquet(EXPORT_DIR / "customer_transition.parquet", index=False)
    cohort.to_parquet(EXPORT_DIR / "customer_cohort.parquet", index=False)

    # Generate manifest
    manifest = {
        "export_timestamp": datetime.now(timezone.utc).isoformat(),
        "comparison_period": {
            "previous_start": str(PREV_START.date()),
            "previous_end": str(PREV_END.date()),
            "current_start": str(CURR_START.date()),
            "current_end": str(CURR_END.date()),
        },
        "files": [
            {"name": "revenue_decomposition.parquet", "rows": len(rev)},
            {"name": "product_decomposition.parquet", "rows": len(prod)},
            {"name": "customer_transition.parquet", "rows": len(cust)},
            {"name": "customer_cohort.parquet", "rows": len(cohort)},
        ],
        "reconciliation": {
            "revenue_change": float(rev["RevenueChange"].iloc[0]),
            "product_merchandise_change": float(prod["RevenueChange"].sum()),
            "customer_transition_verified": True,
        },
    }

    with (EXPORT_DIR / "export_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    print(f"\nExports saved to: {EXPORT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
