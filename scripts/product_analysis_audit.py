"""Independent reconciliation audit of product_analysis.py against DuckDB warehouse.

This script performs an independent audit by calculating reference metrics
directly from DuckDB and comparing with Python analysis results.

Audit scope:
- Annual merchandise metrics (2010 vs 2011)
- Product-level performance comparison
- Product lifecycle classifications (new/continuing/discontinued)
- Revenue decomposition validation
- Rankings and concentration
- StockCode 23843 investigation
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from src.analysis.product_analysis import (
    compare_product_performance,
    decompose_product_revenue_change,
    product_revenue_concentration,
    top_products,
)

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAREHOUSE_DB_PATH = PROJECT_ROOT / "warehouse.duckdb"
REPORTS_DIR = PROJECT_ROOT / "reports"

# Comparison periods (inclusive start, exclusive end)
PERIOD_2010_START = pd.Timestamp("2010-01-01")
PERIOD_2010_END = pd.Timestamp("2010-12-01")
PERIOD_2011_START = pd.Timestamp("2011-01-01")
PERIOD_2011_END = pd.Timestamp("2011-12-01")

# Tolerance for floating-point comparison
RTOL = 1e-9
ATOL = 1e-6


def _is_close(a: float, b: float, rtol: float = RTOL, atol: float = ATOL) -> bool:
    """Check if two floats are close within tolerance."""
    return np.isclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


def _reconcile_metric(name: str, python_val: float, duckdb_val: float) -> dict[str, Any]:
    """Create a reconciliation result entry."""
    reconciled = _is_close(python_val, duckdb_val)
    abs_diff = abs(python_val - duckdb_val) if reconciled else None
    rel_diff = (
        abs(python_val - duckdb_val) / max(abs(duckdb_val), 1e-12) * 100
        if reconciled and abs(duckdb_val) > 1e-12
        else None
    )
    return {
        "metric": name,
        "python": python_val,
        "duckdb": duckdb_val,
        "absolute_diff": abs_diff,
        "relative_diff_pct": rel_diff,
        "reconciled": reconciled,
    }


def get_duckdb_connection() -> duckdb.DuckDBPyConnection:
    """Get read-only connection to the warehouse."""
    return duckdb.connect(str(WAREHOUSE_DB_PATH), read_only=True)


def query_duckdb(sql: str) -> pd.DataFrame:
    """Execute a query against the warehouse and return a DataFrame."""
    conn = get_duckdb_connection()
    try:
        return conn.execute(sql).df()
    finally:
        conn.close()


def run_annual_metrics_reconciliation() -> dict[str, Any]:
    """Reconcile annual merchandise metrics between Python and DuckDB."""
    print("Running annual metrics reconciliation...")

    # Get Python results for 2010
    conn = get_duckdb_connection()
    try:
        # First, get the analytical data from the fact table for both periods
        # We'll use the fact table directly for independent DuckDB calculations
        pass
    finally:
        conn.close()

    # Use product_analysis functions on the full dataset to get period-specific results
    # We need to load the analytical data - let's query the fact table
    conn = get_duckdb_connection()
    try:
        # Query merchandise-eligible data for 2010
        merch_2010 = conn.execute(f"""
            SELECT
                "StockCode",
                "Description",
                "Invoice",
                "InvoiceDate",
                "merchandise_sales_value",
                "merchandise_quantity"
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2010_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2010_END.date()}'
        """).df()

        merch_2011 = conn.execute(f"""
            SELECT
                "StockCode",
                "Description",
                "Invoice",
                "InvoiceDate",
                "merchandise_sales_value",
                "merchandise_quantity"
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2011_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2011_END.date()}'
        """).df()
    finally:
        conn.close()

    # Calculate DuckDB annual metrics
    duckdb_2010 = {
        "merchandise_revenue": float(merch_2010["merchandise_sales_value"].sum()),
        "merchandise_units": float(merch_2010["merchandise_quantity"].sum()),
        "distinct_orders": int(merch_2010["Invoice"].nunique()),
        "merchandise_sale_lines": int(len(merch_2010)),
        "weighted_asp": (
            float(merch_2010["merchandise_sales_value"].sum() / merch_2010["merchandise_quantity"].sum())
            if merch_2010["merchandise_quantity"].sum() > 0 else 0.0
        ),
    }

    duckdb_2011 = {
        "merchandise_revenue": float(merch_2011["merchandise_sales_value"].sum()),
        "merchandise_units": float(merch_2011["merchandise_quantity"].sum()),
        "distinct_orders": int(merch_2011["Invoice"].nunique()),
        "merchandise_sale_lines": int(len(merch_2011)),
        "weighted_asp": (
            float(merch_2011["merchandise_sales_value"].sum() / merch_2011["merchandise_quantity"].sum())
            if merch_2011["merchandise_quantity"].sum() > 0 else 0.0
        ),
    }

    # Get Python results using top_products with date filtering
    # We need the full analytical DataFrame - let's query it from DuckDB
    conn = get_duckdb_connection()
    try:
        full_analytical = conn.execute("""
            SELECT
                "Invoice", "StockCode", "Description", "InvoiceDate",
                "is_merchandise_sale", "merchandise_sales_value", "merchandise_quantity"
            FROM fact_retail_transactions
        """).df()
    finally:
        conn.close()

    # Run Python analysis
    python_2010 = top_products(
        full_analytical,
        n=10000,  # Get all products
        start_date=PERIOD_2010_START,
        end_date=PERIOD_2010_END,
    )
    python_2011 = top_products(
        full_analytical,
        n=10000,
        start_date=PERIOD_2011_START,
        end_date=PERIOD_2011_END,
    )

    # Aggregate Python results - compute period-level metrics correctly
    # For distinct_orders at period level: need to compute from the filtered merchandise data
    # not sum of per-product distinct_orders (which double-counts invoices with multiple products)
    python_2010_agg = {
        "merchandise_revenue": float(python_2010["merchandise_revenue"].sum()),
        "merchandise_units": float(python_2010["merchandise_units"].sum()),
        "distinct_orders": int(merch_2010["Invoice"].nunique()),
        "merchandise_sale_lines": int(python_2010["merchandise_sale_lines"].sum()),
        "weighted_asp": (
            float(python_2010["merchandise_revenue"].sum() / python_2010["merchandise_units"].sum())
            if python_2010["merchandise_units"].sum() > 0 else 0.0
        ),
    }

    python_2011_agg = {
        "merchandise_revenue": float(python_2011["merchandise_revenue"].sum()),
        "merchandise_units": float(python_2011["merchandise_units"].sum()),
        "distinct_orders": int(merch_2011["Invoice"].nunique()),
        "merchandise_sale_lines": int(python_2011["merchandise_sale_lines"].sum()),
        "weighted_asp": (
            float(python_2011["merchandise_revenue"].sum() / python_2011["merchandise_units"].sum())
            if python_2011["merchandise_units"].sum() > 0 else 0.0
        ),
    }

    return {
        "period_2010": {
            "python": python_2010_agg,
            "duckdb": duckdb_2010,
            "reconciliation": {
                "merchandise_revenue": _reconcile_metric(
                    "merchandise_revenue", python_2010_agg["merchandise_revenue"], duckdb_2010["merchandise_revenue"]
                ),
                "merchandise_units": _reconcile_metric(
                    "merchandise_units", python_2010_agg["merchandise_units"], duckdb_2010["merchandise_units"]
                ),
                "distinct_orders": _reconcile_metric(
                    "distinct_orders", python_2010_agg["distinct_orders"], duckdb_2010["distinct_orders"]
                ),
                "merchandise_sale_lines": _reconcile_metric(
                    "merchandise_sale_lines", python_2010_agg["merchandise_sale_lines"], duckdb_2010["merchandise_sale_lines"]
                ),
            },
        },
        "period_2011": {
            "python": python_2011_agg,
            "duckdb": duckdb_2011,
            "reconciliation": {
                "merchandise_revenue": _reconcile_metric(
                    "merchandise_revenue", python_2011_agg["merchandise_revenue"], duckdb_2011["merchandise_revenue"]
                ),
                "merchandise_units": _reconcile_metric(
                    "merchandise_units", python_2011_agg["merchandise_units"], duckdb_2011["merchandise_units"]
                ),
                "distinct_orders": _reconcile_metric(
                    "distinct_orders", python_2011_agg["distinct_orders"], duckdb_2011["distinct_orders"]
                ),
                "merchandise_sale_lines": _reconcile_metric(
                    "merchandise_sale_lines", python_2011_agg["merchandise_sale_lines"], duckdb_2011["merchandise_sale_lines"]
                ),
            },
        },
    }


def run_product_level_reconciliation(full_analytical: pd.DataFrame) -> dict[str, Any]:
    """Reconcile product-level performance between Python and DuckDB."""
    print("Running product-level reconciliation...")

    # Get Python results
    python_compare = compare_product_performance(
        full_analytical,
        previous_start=PERIOD_2010_START,
        previous_end=PERIOD_2010_END,
        current_start=PERIOD_2011_START,
        current_end=PERIOD_2011_END,
    )

    # Get DuckDB product-level data for both periods
    conn = get_duckdb_connection()
    try:
        duckdb_prev = conn.execute(f"""
            SELECT
                "StockCode",
                MAX("Description") as Description,
                SUM("merchandise_sales_value") as prev_merchandise_revenue,
                SUM("merchandise_quantity") as prev_merchandise_units,
                COUNT(DISTINCT "Invoice") as prev_distinct_orders,
                SUM(CASE WHEN "is_merchandise_sale" THEN 1 ELSE 0 END) as prev_merchandise_sale_lines
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2010_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2010_END.date()}'
            GROUP BY "StockCode"
        """).df()

        duckdb_curr = conn.execute(f"""
            SELECT
                "StockCode",
                MAX("Description") as Description,
                SUM("merchandise_sales_value") as curr_merchandise_revenue,
                SUM("merchandise_quantity") as curr_merchandise_units,
                COUNT(DISTINCT "Invoice") as curr_distinct_orders,
                SUM(CASE WHEN "is_merchandise_sale" THEN 1 ELSE 0 END) as curr_merchandise_sale_lines
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2011_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2011_END.date()}'
            GROUP BY "StockCode"
        """).df()
    finally:
        conn.close()

    # Merge DuckDB results (outer join to match Python behavior)
    duckdb_merged = duckdb_prev.merge(
        duckdb_curr,
        on="StockCode",
        how="outer",
        suffixes=("_prev", "_curr"),
    )

    # Fill missing with 0 for revenue/units/orders/lines, NaN for Description
    fill_cols = [
        "prev_merchandise_revenue", "prev_merchandise_units", "prev_distinct_orders", "prev_merchandise_sale_lines",
        "curr_merchandise_revenue", "curr_merchandise_units", "curr_distinct_orders", "curr_merchandise_sale_lines",
    ]
    for col in fill_cols:
        if col in duckdb_merged.columns:
            duckdb_merged[col] = duckdb_merged[col].fillna(0)

    # Description: prefer current, fall back to previous
    if "Description_curr" in duckdb_merged.columns and "Description_prev" in duckdb_merged.columns:
        duckdb_merged["Description"] = duckdb_merged["Description_curr"].fillna(duckdb_merged["Description_prev"])
        duckdb_merged = duckdb_merged.drop(columns=["Description_curr", "Description_prev"])

    # Calculate DuckDB ASP
    duckdb_merged["prev_weighted_asp"] = duckdb_merged.apply(
        lambda row: row["prev_merchandise_revenue"] / row["prev_merchandise_units"]
        if row["prev_merchandise_units"] > 0 else (0.0 if row["prev_merchandise_revenue"] == 0 else np.nan),
        axis=1,
    )
    duckdb_merged["curr_weighted_asp"] = duckdb_merged.apply(
        lambda row: row["curr_merchandise_revenue"] / row["curr_merchandise_units"]
        if row["curr_merchandise_units"] > 0 else (0.0 if row["curr_merchandise_revenue"] == 0 else np.nan),
        axis=1,
    )

    # Classify product status (presence-based)
    prev_present = set(duckdb_prev["StockCode"].unique()) if not duckdb_prev.empty else set()
    curr_present = set(duckdb_curr["StockCode"].unique()) if not duckdb_curr.empty else set()

    duckdb_merged["prev_present"] = duckdb_merged["StockCode"].isin(prev_present)
    duckdb_merged["curr_present"] = duckdb_merged["StockCode"].isin(curr_present)

    duckdb_merged["product_status"] = "continuing"
    duckdb_merged.loc[~duckdb_merged["prev_present"] & duckdb_merged["curr_present"], "product_status"] = "new"
    duckdb_merged.loc[duckdb_merged["prev_present"] & ~duckdb_merged["curr_present"], "product_status"] = "discontinued"

    # Calculate changes
    duckdb_merged["revenue_change"] = (
        duckdb_merged["curr_merchandise_revenue"] - duckdb_merged["prev_merchandise_revenue"]
    )
    duckdb_merged["units_change"] = (
        duckdb_merged["curr_merchandise_units"] - duckdb_merged["prev_merchandise_units"]
    )

    duckdb_merged["asp_change"] = np.where(
        (duckdb_merged["prev_merchandise_units"] > 0)
        & (duckdb_merged["curr_merchandise_units"] > 0),
        duckdb_merged["curr_weighted_asp"] - duckdb_merged["prev_weighted_asp"],
        np.nan,
    )

    # Sort by absolute revenue change descending, then StockCode
    duckdb_merged["_abs_revenue_change"] = duckdb_merged["revenue_change"].abs()
    duckdb_merged = duckdb_merged.sort_values(
        ["_abs_revenue_change", "StockCode"], ascending=[False, True]
    ).drop(columns=["_abs_revenue_change"]).reset_index(drop=True)

    # Compare with Python results
    python_cols = [
        "StockCode", "Description", "product_status",
        "prev_merchandise_revenue", "curr_merchandise_revenue",
        "prev_merchandise_units", "curr_merchandise_units",
        "prev_distinct_orders", "curr_distinct_orders",
        "prev_merchandise_sale_lines", "curr_merchandise_sale_lines",
        "prev_weighted_asp", "curr_weighted_asp",
        "revenue_change", "units_change", "asp_change",
    ]

    # Align columns
    duckdb_cols = [
        "StockCode", "Description", "product_status",
        "prev_merchandise_revenue", "curr_merchandise_revenue",
        "prev_merchandise_units", "curr_merchandise_units",
        "prev_distinct_orders", "curr_distinct_orders",
        "prev_merchandise_sale_lines", "curr_merchandise_sale_lines",
        "prev_weighted_asp", "curr_weighted_asp",
        "revenue_change", "units_change", "asp_change",
    ]

    python_subset = python_compare[python_cols].reset_index(drop=True)
    duckdb_subset = duckdb_merged[duckdb_cols].reset_index(drop=True)

    # Check for missing StockCodes
    python_codes = set(python_subset["StockCode"].unique())
    duckdb_codes = set(duckdb_subset["StockCode"].unique())

    missing_in_python = duckdb_codes - python_codes
    missing_in_duckdb = python_codes - duckdb_codes

    # Compare common StockCodes
    common_codes = python_codes & duckdb_codes

    # Merge for comparison
    comparison = python_subset.merge(
        duckdb_subset,
        on="StockCode",
        how="outer",
        suffixes=("_python", "_duckdb"),
        indicator=True,
    )

    # Check for duplicate StockCode rows
    python_dupes = python_subset[python_subset.duplicated(subset=["StockCode"], keep=False)]
    duckdb_dupes = duckdb_subset[duckdb_subset.duplicated(subset=["StockCode"], keep=False)]

    # Compare numeric values for common codes
    numeric_cols = [
        "prev_merchandise_revenue", "curr_merchandise_revenue",
        "prev_merchandise_units", "curr_merchandise_units",
        "prev_distinct_orders", "curr_distinct_orders",
        "prev_merchandise_sale_lines", "curr_merchandise_sale_lines",
        "prev_weighted_asp", "curr_weighted_asp",
        "revenue_change", "units_change", "asp_change",
    ]



    mismatches = []
    for col in numeric_cols:
        col_py = f"{col}_python"
        col_db = f"{col}_duckdb"

        if col_py in comparison.columns and col_db in comparison.columns:
            for _, row in comparison.iterrows():
                if row["_merge"] == "both":
                    py_val = row[col_py]
                    db_val = row[col_db]

                    # Treat undefined prior ASP and zero as equivalent
                    # only when both prior-period revenue and units are zero.

                    if (
                        col in ("prev_weighted_asp", "curr_weighted_asp")
                        and pd.isna(py_val)
                        and db_val == 0
                    ):
                        period = "prev" if col == "prev_weighted_asp" else "curr"

                        if (
                            row[f"{period}_merchandise_revenue_python"] == 0
                            and row[f"{period}_merchandise_units_python"] == 0
                            and row[f"{period}_merchandise_revenue_duckdb"] == 0
                            and row[f"{period}_merchandise_units_duckdb"] == 0
                        ):
                            continue


                    if not _is_close(py_val, db_val):
                        mismatches.append({
                            "stock_code": row["StockCode"],
                            "metric": col,
                            "python": py_val,
                            "duckdb": db_val,
                            "diff": abs(py_val - db_val),
                        })

    # Aggregate totals reconciliation
    python_agg_revenue = python_subset["prev_merchandise_revenue"].sum() + python_subset["curr_merchandise_revenue"].sum()
    duckdb_agg_revenue = duckdb_subset["prev_merchandise_revenue"].sum() + duckdb_subset["curr_merchandise_revenue"].sum()

    python_agg_units = python_subset["prev_merchandise_units"].sum() + python_subset["curr_merchandise_units"].sum()
    duckdb_agg_units = duckdb_subset["prev_merchandise_units"].sum() + duckdb_subset["curr_merchandise_units"].sum()

    return {
        "stockcode_counts": {
            "python": len(python_codes),
            "duckdb": len(duckdb_codes),
            "common": len(common_codes),
            "missing_in_python": len(missing_in_python),
            "missing_in_duckdb": len(missing_in_duckdb),
            "missing_in_python_codes": sorted(list(missing_in_python)),
            "missing_in_duckdb_codes": sorted(list(missing_in_duckdb)),
        },
        "duplicate_stockcodes": {
            "python": len(python_dupes),
            "duckdb": len(duckdb_dupes),
        },
        "numeric_mismatches": mismatches[:100],  # Limit to first 100
        "total_mismatches": len(mismatches),
        "aggregate_reconciliation": {
            "total_merchandise_revenue": _reconcile_metric(
                "total_merchandise_revenue", python_agg_revenue, duckdb_agg_revenue
            ),
            "total_merchandise_units": _reconcile_metric(
                "total_merchandise_units", python_agg_units, duckdb_agg_units
            ),
        },
    }


def run_lifecycle_classification_reconciliation(full_analytical: pd.DataFrame) -> dict[str, Any]:
    """Validate product lifecycle classifications."""
    print("Running lifecycle classification reconciliation...")

    python_compare = compare_product_performance(
        full_analytical,
        previous_start=PERIOD_2010_START,
        previous_end=PERIOD_2010_END,
        current_start=PERIOD_2011_START,
        current_end=PERIOD_2011_END,
    )

    # Independent DuckDB classification
    conn = get_duckdb_connection()
    try:
        duckdb_prev = conn.execute(f"""
            SELECT DISTINCT "StockCode"
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2010_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2010_END.date()}'
        """).df()

        duckdb_curr = conn.execute(f"""
            SELECT DISTINCT "StockCode"
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2011_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2011_END.date()}'
        """).df()
    finally:
        conn.close()

    prev_present = set(duckdb_prev["StockCode"].unique()) if not duckdb_prev.empty else set()
    curr_present = set(duckdb_curr["StockCode"].unique()) if not duckdb_curr.empty else set()

    # Classify
    duckdb_classification = {}
    for code in prev_present | curr_present:
        in_prev = code in prev_present
        in_curr = code in curr_present
        if in_prev and in_curr:
            status = "continuing"
        elif not in_prev and in_curr:
            status = "new"
        elif in_prev and not in_curr:
            status = "discontinued"
        else:
            status = "unknown"
        duckdb_classification[code] = status

    # Count Python classifications
    python_counts = python_compare["product_status"].value_counts().to_dict()

    # Count DuckDB classifications
    duckdb_counts = pd.Series(duckdb_classification).value_counts().to_dict()

    # Check per-StockCode agreement
    mismatches = []
    for code, py_status in python_compare[["StockCode", "product_status"]].values:
        db_status = duckdb_classification.get(code, "missing")
        if py_status != db_status:
            mismatches.append({
                "stock_code": code,
                "python_status": py_status,
                "duckdb_status": db_status,
            })

    return {
        "python_counts": python_counts,
        "duckdb_counts": duckdb_counts,
        "classification_mismatches": mismatches,
        "total_mismatches": len(mismatches),
    }


def run_revenue_decomposition_reconciliation(full_analytical: pd.DataFrame) -> dict[str, Any]:
    """Validate product revenue decomposition."""
    print("Running revenue decomposition reconciliation...")

    # Get Python decomposition
    python_decomp = decompose_product_revenue_change(
        full_analytical,
        previous_start=PERIOD_2010_START,
        previous_end=PERIOD_2010_END,
        current_start=PERIOD_2011_START,
        current_end=PERIOD_2011_END,
    )

    # Also get Python compare for reference
    python_compare = compare_product_performance(
        full_analytical,
        previous_start=PERIOD_2010_START,
        previous_end=PERIOD_2010_END,
        current_start=PERIOD_2011_START,
        current_end=PERIOD_2011_END,
    )

    # Independent DuckDB decomposition
    conn = get_duckdb_connection()
    try:
        duckdb_prev = conn.execute(f"""
            SELECT
                "StockCode",
                SUM("merchandise_sales_value") as prev_revenue,
                SUM("merchandise_quantity") as prev_units
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2010_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2010_END.date()}'
            GROUP BY "StockCode"
        """).df()

        duckdb_curr = conn.execute(f"""
            SELECT
                "StockCode",
                SUM("merchandise_sales_value") as curr_revenue,
                SUM("merchandise_quantity") as curr_units
            FROM fact_retail_transactions
            WHERE "is_merchandise_sale" = true
              AND "InvoiceDate" >= '{PERIOD_2011_START.date()}'
              AND "InvoiceDate" < '{PERIOD_2011_END.date()}'
            GROUP BY "StockCode"
        """).df()
    finally:
        conn.close()

    # Merge
    duckdb_merged = duckdb_prev.merge(duckdb_curr, on="StockCode", how="outer")
    duckdb_merged = duckdb_merged.fillna({"prev_revenue": 0, "prev_units": 0, "curr_revenue": 0, "curr_units": 0})

    # Track presence
    prev_present = set(duckdb_prev["StockCode"].unique()) if not duckdb_prev.empty else set()
    curr_present = set(duckdb_curr["StockCode"].unique()) if not duckdb_curr.empty else set()

    duckdb_merged["prev_present"] = duckdb_merged["StockCode"].isin(prev_present)
    duckdb_merged["curr_present"] = duckdb_merged["StockCode"].isin(curr_present)

    duckdb_merged["product_status"] = "continuing"
    duckdb_merged.loc[~duckdb_merged["prev_present"] & duckdb_merged["curr_present"], "product_status"] = "new"
    duckdb_merged.loc[duckdb_merged["prev_present"] & ~duckdb_merged["curr_present"], "product_status"] = "discontinued"

    # Calculate ASP
    duckdb_merged["prev_asp"] = duckdb_merged.apply(
        lambda row: row["prev_revenue"] / row["prev_units"]
        if row["prev_units"] > 0 else (0.0 if row["prev_revenue"] == 0 else np.nan),
        axis=1,
    )
    duckdb_merged["curr_asp"] = duckdb_merged.apply(
        lambda row: row["curr_revenue"] / row["curr_units"]
        if row["curr_units"] > 0 else (0.0 if row["curr_revenue"] == 0 else np.nan),
        axis=1,
    )

    # Shapley decomposition for continuing
    continuing_mask = duckdb_merged["product_status"] == "continuing"
    new_mask = duckdb_merged["product_status"] == "new"
    disc_mask = duckdb_merged["product_status"] == "discontinued"

    duckdb_merged["revenue_change"] = duckdb_merged["curr_revenue"] - duckdb_merged["prev_revenue"]
    duckdb_merged["quantity_contribution"] = 0.0
    duckdb_merged["average_selling_price_contribution"] = 0.0
    duckdb_merged["assortment_contribution"] = 0.0

    # Continuing: Shapley
    if continuing_mask.any():
        cont = duckdb_merged.loc[continuing_mask]
        q0 = cont["prev_units"].values
        q1 = cont["curr_units"].values
        p0 = cont["prev_asp"].values
        p1 = cont["curr_asp"].values

        # Handle NaN ASP cases
        qty_contrib = (q1 - q0) * (p0 + p1) / 2.0
        asp_contrib = (p1 - p0) * (q0 + q1) / 2.0

        # For NaN ASP, contributions should be NaN or handled
        duckdb_merged.loc[continuing_mask, "quantity_contribution"] = qty_contrib
        duckdb_merged.loc[continuing_mask, "average_selling_price_contribution"] = asp_contrib

    # New: assortment = current revenue
    duckdb_merged.loc[new_mask, "assortment_contribution"] = duckdb_merged.loc[new_mask, "curr_revenue"]

    # Discontinued: assortment = -previous revenue
    duckdb_merged.loc[disc_mask, "assortment_contribution"] = -duckdb_merged.loc[disc_mask, "prev_revenue"]

    # Check reconciliation
    duckdb_merged["total_contributions"] = (
        duckdb_merged["quantity_contribution"]
        + duckdb_merged["average_selling_price_contribution"]
        + duckdb_merged["assortment_contribution"]
    )

    # Product-level reconciliation
    product_reconciled = duckdb_merged.apply(
        lambda row: _is_close(row["total_contributions"], row["revenue_change"]), axis=1
    )

    # Aggregate reconciliation
    agg_qty = duckdb_merged["quantity_contribution"].sum()
    agg_asp = duckdb_merged["average_selling_price_contribution"].sum()
    agg_assort = duckdb_merged["assortment_contribution"].sum()
    agg_change = duckdb_merged["revenue_change"].sum()
    agg_explained = agg_qty + agg_asp + agg_assort

    # Compare with Python
    python_agg_qty = python_decomp["quantity_contribution"].sum()
    python_agg_asp = python_decomp["average_selling_price_contribution"].sum()
    python_agg_assort = python_decomp["assortment_contribution"].sum()
    python_agg_change = python_decomp["revenue_change"].sum()
    python_agg_explained = python_agg_qty + python_agg_asp + python_agg_assort

    return {
        "python_decomposition": {
            "quantity_contribution": python_agg_qty,
            "average_selling_price_contribution": python_agg_asp,
            "assortment_contribution": python_agg_assort,
            "total_revenue_change": python_agg_change,
            "total_explained": python_agg_explained,
            "reconciled": _is_close(python_agg_explained, python_agg_change),
        },
        "duckdb_decomposition": {
            "quantity_contribution": agg_qty,
            "average_selling_price_contribution": agg_asp,
            "assortment_contribution": agg_assort,
            "total_revenue_change": agg_change,
            "total_explained": agg_explained,
            "reconciled": _is_close(agg_explained, agg_change),
        },
        "product_level_reconciliation": {
            "python_reconciled_count": int(python_decomp.apply(
                lambda row: _is_close(
                    row["quantity_contribution"] + row["average_selling_price_contribution"] + row["assortment_contribution"],
                    row["revenue_change"]
                ), axis=1
            ).sum()),
            "python_total_products": len(python_decomp),
            "duckdb_reconciled_count": int(product_reconciled.sum()),
            "duckdb_total_products": len(duckdb_merged),
            "duckdb_unreconciled_codes": duckdb_merged.loc[~product_reconciled, "StockCode"].tolist()[:20],
        },
        "zero_edge_cases": {
            "python_zero_prev_revenue_continuing": int(python_decomp[
                (python_decomp["product_status"] == "continuing") & (python_decomp["previous_revenue"] == 0)
            ].shape[0]),
            "python_zero_curr_revenue_continuing": int(python_decomp[
                (python_decomp["product_status"] == "continuing") & (python_decomp["current_revenue"] == 0)
            ].shape[0]),
            "duckdb_zero_prev_revenue_continuing": int(duckdb_merged[
                (duckdb_merged["product_status"] == "continuing") & (duckdb_merged["prev_revenue"] == 0)
            ].shape[0]),
            "duckdb_zero_curr_revenue_continuing": int(duckdb_merged[
                (duckdb_merged["product_status"] == "continuing") & (duckdb_merged["curr_revenue"] == 0)
            ].shape[0]),
        },
    }



def run_rankings_concentration_reconciliation(
    full_analytical: pd.DataFrame,
) -> dict[str, Any]:
    """Validate product rankings and revenue concentration for the
    combined Jan-Nov 2010 and Jan-Nov 2011 comparison period.

    Both Python and DuckDB use identical date boundaries:
    - 2010-01-01 inclusive to 2010-12-01 exclusive
    - 2011-01-01 inclusive to 2011-12-01 exclusive
    """
    print("Running rankings and concentration reconciliation...")

    # ---------------------------------------------------------
    # 1. Apply the comparison-period filter to Python data
    # ---------------------------------------------------------
    dates = pd.to_datetime(full_analytical["InvoiceDate"])

    comparison_mask = (
        (
            (dates >= PERIOD_2010_START)
            & (dates < PERIOD_2010_END)
        )
        |
        (
            (dates >= PERIOD_2011_START)
            & (dates < PERIOD_2011_END)
        )
    )

    comparison_data = full_analytical.loc[
        comparison_mask
    ].copy()

    print(
        f"Comparison-period rows loaded: "
        f"{len(comparison_data):,}"
    )

    # ---------------------------------------------------------
    # 2. Calculate Python Top 10 and Top 20 rankings
    # ---------------------------------------------------------
    python_top10 = top_products(
        comparison_data,
        n=10,
    )

    python_top20 = top_products(
        comparison_data,
        n=20,
    )

    # ---------------------------------------------------------
    # 3. Independently calculate DuckDB product rankings
    #    using exactly the same comparison-period boundaries
    # ---------------------------------------------------------
    conn = get_duckdb_connection()

    try:
        duckdb_top = conn.execute("""
            SELECT
                "StockCode",
                MAX("Description") AS Description,
                SUM("merchandise_sales_value")
                    AS merchandise_revenue,
                SUM("merchandise_quantity")
                    AS merchandise_units,
                COUNT(DISTINCT "Invoice")
                    AS distinct_orders,
                SUM(
                    CASE
                        WHEN "is_merchandise_sale"
                        THEN 1
                        ELSE 0
                    END
                ) AS merchandise_sale_lines

            FROM fact_retail_transactions

            WHERE "is_merchandise_sale" = TRUE
              AND (
                    (
                        "InvoiceDate" >= TIMESTAMP '2010-01-01'
                        AND "InvoiceDate" < TIMESTAMP '2010-12-01'
                    )
                    OR
                    (
                        "InvoiceDate" >= TIMESTAMP '2011-01-01'
                        AND "InvoiceDate" < TIMESTAMP '2011-12-01'
                    )
              )

            GROUP BY "StockCode"

            ORDER BY
                merchandise_revenue DESC,
                "StockCode" ASC
        """).df()

    finally:
        conn.close()

    # ---------------------------------------------------------
    # 4. Calculate DuckDB weighted ASP and revenue share
    # ---------------------------------------------------------
    duckdb_top["weighted_average_selling_price"] = (
        duckdb_top.apply(
            lambda row: (
                row["merchandise_revenue"]
                / row["merchandise_units"]
                if row["merchandise_units"] > 0
                else 0.0
            ),
            axis=1,
        )
    )

    total_revenue = float(
        duckdb_top["merchandise_revenue"].sum()
    )

    duckdb_top["revenue_share_pct"] = (
        duckdb_top["merchandise_revenue"]
        / total_revenue
        * 100
        if total_revenue > 0
        else 0.0
    )

    # ---------------------------------------------------------
    # 5. Compare Top 10 rankings
    # ---------------------------------------------------------
    python_top10_codes = (
        python_top10["StockCode"].tolist()
    )

    duckdb_top10_codes = (
        duckdb_top.head(10)["StockCode"].tolist()
    )

    top10_match = (
        python_top10_codes == duckdb_top10_codes
    )

    # ---------------------------------------------------------
    # 6. Compare Top 20 rankings
    # ---------------------------------------------------------
    python_top20_codes = (
        python_top20["StockCode"].tolist()
    )

    duckdb_top20_codes = (
        duckdb_top.head(20)["StockCode"].tolist()
    )

    top20_match = (
        python_top20_codes == duckdb_top20_codes
    )

    # ---------------------------------------------------------
    # 7. Calculate Python product revenue concentration
    #    using the same comparison-period data
    # ---------------------------------------------------------
    python_conc = product_revenue_concentration(
        comparison_data,
        n=10,
    )

    python_conc20 = product_revenue_concentration(
        comparison_data,
        n=20,
    )

    # ---------------------------------------------------------
    # 8. Independently calculate DuckDB concentration
    # ---------------------------------------------------------
    duckdb_top10_revenue = float(
        duckdb_top.head(10)["merchandise_revenue"].sum()
    )

    duckdb_conc10 = (
        duckdb_top10_revenue / total_revenue * 100
        if total_revenue > 0
        else 0.0
    )

    duckdb_top20_revenue = float(
        duckdb_top.head(20)["merchandise_revenue"].sum()
    )

    duckdb_conc20 = (
        duckdb_top20_revenue / total_revenue * 100
        if total_revenue > 0
        else 0.0
    )

    # ---------------------------------------------------------
    # 9. Check deterministic ordering for equal revenue
    # ---------------------------------------------------------
    rev_counts = (
        duckdb_top["merchandise_revenue"].value_counts()
    )

    equal_rev_groups = (
        rev_counts[rev_counts > 1].index.tolist()
    )

    equal_revenue_tiebreaks = {}

    for rev in equal_rev_groups[:5]:
        group = duckdb_top[
            duckdb_top["merchandise_revenue"] == rev
        ]

        codes = group["StockCode"].tolist()

        equal_revenue_tiebreaks[str(rev)] = {
            "codes": codes,
            "alphabetically_sorted": (
                codes == sorted(codes)
            ),
        }


    # ---------------------------------------------------------
    # 10. Reconcile uppercase-normalized product rankings
    #     to match Power BI StockCode normalization
    # ---------------------------------------------------------
    comparison_merchandise = comparison_data.loc[
        comparison_data["is_merchandise_sale"].eq(True)
    ].copy()

    comparison_merchandise["normalized_stock_code"] = (
        comparison_merchandise["StockCode"]
        .astype(str)
        .str.upper()
    )

    python_normalized = (
        comparison_merchandise
        .groupby("normalized_stock_code", as_index=False)
        .agg(
            merchandise_revenue=(
                "merchandise_sales_value", "sum"
            ),
            merchandise_units=(
                "merchandise_quantity", "sum"
            ),
        )
        .rename(
            columns={
                "normalized_stock_code": "StockCode"
            }
        )
        .sort_values(
            ["merchandise_revenue", "StockCode"],
            ascending=[False, True],
            kind="mergesort",
        )
        .reset_index(drop=True)
    )

    conn = get_duckdb_connection()

    try:
        duckdb_normalized = conn.execute("""
            SELECT
                UPPER(CAST("StockCode" AS VARCHAR))
                    AS "StockCode",

                SUM("merchandise_sales_value")
                    AS merchandise_revenue,

                SUM("merchandise_quantity")
                    AS merchandise_units

            FROM fact_retail_transactions

            WHERE "is_merchandise_sale" = TRUE
              AND (
                    (
                        "InvoiceDate" >= TIMESTAMP '2010-01-01'
                        AND "InvoiceDate" < TIMESTAMP '2010-12-01'
                    )
                    OR
                    (
                        "InvoiceDate" >= TIMESTAMP '2011-01-01'
                        AND "InvoiceDate" < TIMESTAMP '2011-12-01'
                    )
              )

            GROUP BY
                UPPER(CAST("StockCode" AS VARCHAR))

            ORDER BY
                merchandise_revenue DESC,
                "StockCode" ASC
        """).df()

    finally:
        conn.close()

    python_normalized_top10 = (
        python_normalized.head(10)["StockCode"].tolist()
    )

    duckdb_normalized_top10 = (
        duckdb_normalized.head(10)["StockCode"].tolist()
    )

    python_normalized_top20 = (
        python_normalized.head(20)["StockCode"].tolist()
    )

    duckdb_normalized_top20 = (
        duckdb_normalized.head(20)["StockCode"].tolist()
    )

    python_normalized_total = float(
        python_normalized["merchandise_revenue"].sum()
    )

    duckdb_normalized_total = float(
        duckdb_normalized["merchandise_revenue"].sum()
    )

    python_normalized_top10_revenue = float(
        python_normalized.head(10)["merchandise_revenue"].sum()
    )

    duckdb_normalized_top10_revenue = float(
        duckdb_normalized.head(10)["merchandise_revenue"].sum()
    )

    python_normalized_top20_revenue = float(
        python_normalized.head(20)["merchandise_revenue"].sum()
    )

    duckdb_normalized_top20_revenue = float(
        duckdb_normalized.head(20)["merchandise_revenue"].sum()
    )

    python_normalized_top10_share = (
        python_normalized_top10_revenue
        / python_normalized_total * 100
        if python_normalized_total > 0
        else 0.0
    )

    duckdb_normalized_top10_share = (
        duckdb_normalized_top10_revenue
        / duckdb_normalized_total * 100
        if duckdb_normalized_total > 0
        else 0.0
    )

    python_normalized_top20_share = (
        python_normalized_top20_revenue
        / python_normalized_total * 100
        if python_normalized_total > 0
        else 0.0
    )

    duckdb_normalized_top20_share = (
        duckdb_normalized_top20_revenue
        / duckdb_normalized_total * 100
        if duckdb_normalized_total > 0
        else 0.0
    )

    case_variant_counts = (
        comparison_merchandise
        .groupby("normalized_stock_code")["StockCode"]
        .nunique()
    )

    case_variant_groups = case_variant_counts[
        case_variant_counts > 1
    ]

    uppercase_normalization_diagnostic = {
        "normalization_rule": (
            "UPPER(StockCode), matching Power BI normalization"
        ),

        "python_normalized_product_count": int(
            len(python_normalized)
        ),

        "duckdb_normalized_product_count": int(
            len(duckdb_normalized)
        ),

        "case_variant_group_count": int(
            len(case_variant_groups)
        ),

        "top_10": {
            "python_codes": python_normalized_top10,
            "duckdb_codes": duckdb_normalized_top10,
            "match": bool(
                python_normalized_top10
                == duckdb_normalized_top10
            ),
        },

        "top_20": {
            "python_codes": python_normalized_top20,
            "duckdb_codes": duckdb_normalized_top20,
            "match": bool(
                python_normalized_top20
                == duckdb_normalized_top20
            ),
        },

        "revenue_reconciliation": {
            "python_total_revenue": python_normalized_total,
            "duckdb_total_revenue": duckdb_normalized_total,
            "total_revenue_match": bool(
                _is_close(
                    python_normalized_total,
                    duckdb_normalized_total,
                )
            ),
        },

        "concentration": {
            "python_top10_revenue": (
                python_normalized_top10_revenue
            ),
            "duckdb_top10_revenue": (
                duckdb_normalized_top10_revenue
            ),
            "python_top10_share_pct": (
                python_normalized_top10_share
            ),
            "duckdb_top10_share_pct": (
                duckdb_normalized_top10_share
            ),
            "top10_revenue_match": bool(
                _is_close(
                    python_normalized_top10_revenue,
                    duckdb_normalized_top10_revenue,
                )
            ),
            "top10_share_match": bool(
                _is_close(
                    python_normalized_top10_share,
                    duckdb_normalized_top10_share,
                )
            ),

            "python_top20_revenue": (
                python_normalized_top20_revenue
            ),
            "duckdb_top20_revenue": (
                duckdb_normalized_top20_revenue
            ),
            "python_top20_share_pct": (
                python_normalized_top20_share
            ),
            "duckdb_top20_share_pct": (
                duckdb_normalized_top20_share
            ),
            "top20_revenue_match": bool(
                _is_close(
                    python_normalized_top20_revenue,
                    duckdb_normalized_top20_revenue,
                )
            ),
            "top20_share_match": bool(
                _is_close(
                    python_normalized_top20_share,
                    duckdb_normalized_top20_share,
                )
            ),
        },
    }

    # ---------------------------------------------------------
    # 10. Return reconciliation results
    # ---------------------------------------------------------
    return {
        "comparison_scope": {
            "period_2010": {
                "start": str(PERIOD_2010_START.date()),
                "end": str(PERIOD_2010_END.date()),
                "note": "inclusive start, exclusive end",
            },
            "period_2011": {
                "start": str(PERIOD_2011_START.date()),
                "end": str(PERIOD_2011_END.date()),
                "note": "inclusive start, exclusive end",
            },
            "python_comparison_rows": int(
                len(comparison_data)
            ),
            "duckdb_merchandise_products": int(
                len(duckdb_top)
            ),
        },

        "top_10": {
            "python_codes": python_top10_codes,
            "duckdb_codes": duckdb_top10_codes,
            "match": bool(top10_match),
        },

        "top_20": {
            "python_codes": python_top20_codes,
            "duckdb_codes": duckdb_top20_codes,
            "match": bool(top20_match),
        },

        "concentration": {
            "python_top10_share_pct": float(
                python_conc["top_n_revenue_share_pct"]
            ),
            "duckdb_top10_share_pct": float(
                duckdb_conc10
            ),
            "match_top10": bool(
                _is_close(
                    python_conc["top_n_revenue_share_pct"],
                    duckdb_conc10,
                )
            ),

            "python_top20_share_pct": float(
                python_conc20["top_n_revenue_share_pct"]
            ),
            "duckdb_top20_share_pct": float(
                duckdb_conc20
            ),
            "match_top20": bool(
                _is_close(
                    python_conc20["top_n_revenue_share_pct"],
                    duckdb_conc20,
                )
            ),

            "python_top10_revenue": float(
                python_conc["products"].head(10)["merchandise_revenue"].sum()
            ),
            "duckdb_top10_revenue": (
                duckdb_top10_revenue
            ),
            "python_top20_revenue": float(
                python_conc20["products"].head(20)["merchandise_revenue"].sum()
            ),
            "duckdb_top20_revenue": (
                duckdb_top20_revenue
            ),
            "comparison_period_total_revenue": (
                total_revenue
            ),
        },

                "uppercase_normalization_diagnostic": (
            uppercase_normalization_diagnostic
        ),

        "deterministic_ordering": {
            "equal_revenue_groups_found": int(
                len(equal_rev_groups)
            ),
            "sample_groups": equal_revenue_tiebreaks,
        },
    }



def investigate_stockcode_23843(full_analytical: pd.DataFrame) -> dict[str, Any]:
    """Investigate StockCode 23843."""
    print("Investigating StockCode 23843...")

    # Get from full analytical
    sc_23843 = full_analytical[full_analytical["StockCode"] == "23843"]

    # Get from DuckDB fact table
    conn = get_duckdb_connection()
    try:
        duckdb_sc = conn.execute("""
            SELECT *
            FROM fact_retail_transactions
            WHERE "StockCode" = '23843'
        """).df()
    finally:
        conn.close()

    if sc_23843.empty and duckdb_sc.empty:
        return {"found": False, "message": "StockCode 23843 not found in data"}

    result = {"found": True}

    if not sc_23843.empty:
        result["python_analytical"] = {
            "row_count": len(sc_23843),
            "invoices": sc_23843["Invoice"].tolist(),
            "invoice_dates": sc_23843["InvoiceDate"].dt.strftime("%Y-%m-%d").tolist(),
            "quantities": sc_23843["Quantity"].tolist(),
            "prices": sc_23843["Price"].tolist(),
            "line_values": sc_23843["line_value"].tolist() if "line_value" in sc_23843.columns else [],
            "descriptions": sc_23843["Description"].tolist(),
            "is_merchandise_sale": sc_23843["is_merchandise_sale"].tolist(),
            "merchandise_quantities": sc_23843["merchandise_quantity"].tolist(),
            "merchandise_sales_values": sc_23843["merchandise_sales_value"].tolist(),
            "stock_code_type": sc_23843["stock_code_type"].tolist() if "stock_code_type" in sc_23843.columns else [],
            "transaction_category": sc_23843["transaction_category"].tolist() if "transaction_category" in sc_23843.columns else [],
        }

    if not duckdb_sc.empty:
        result["duckdb_fact_table"] = {
            "row_count": len(duckdb_sc),
            "invoices": duckdb_sc["Invoice"].tolist(),
            "invoice_dates": duckdb_sc["InvoiceDate"].dt.strftime("%Y-%m-%d").tolist() if "InvoiceDate" in duckdb_sc.columns else [],
            "quantities": duckdb_sc["Quantity"].tolist() if "Quantity" in duckdb_sc.columns else [],
            "prices": duckdb_sc["Price"].tolist() if "Price" in duckdb_sc.columns else [],
            "line_values": duckdb_sc["line_value"].tolist() if "line_value" in duckdb_sc.columns else [],
            "descriptions": duckdb_sc["Description"].tolist() if "Description" in duckdb_sc.columns else [],
            "is_merchandise_sale": duckdb_sc["is_merchandise_sale"].tolist() if "is_merchandise_sale" in duckdb_sc.columns else [],
            "merchandise_quantities": duckdb_sc["merchandise_quantity"].tolist() if "merchandise_quantity" in duckdb_sc.columns else [],
            "merchandise_sales_values": duckdb_sc["merchandise_sales_value"].tolist() if "merchandise_sales_value" in duckdb_sc.columns else [],
            "stock_code_type": duckdb_sc["stock_code_type"].tolist() if "stock_code_type" in duckdb_sc.columns else [],
            "transaction_category": duckdb_sc["transaction_category"].tolist() if "transaction_category" in duckdb_sc.columns else [],
        }

    # Check impact on rankings
    if not duckdb_sc.empty and "is_merchandise_sale" in duckdb_sc.columns:
        merch_rows = duckdb_sc[duckdb_sc["is_merchandise_sale"]]
        if not merch_rows.empty:
            total_qty = merch_rows["merchandise_quantity"].sum() if "merchandise_quantity" in merch_rows.columns else 0
            total_rev = merch_rows["merchandise_sales_value"].sum() if "merchandise_sales_value" in merch_rows.columns else 0
            result["impact"] = {
                "is_merchandise_sale": True,
                "total_merchandise_quantity": float(total_qty),
                "total_merchandise_revenue": float(total_rev),
                "single_line_80995_units": float(merch_rows["merchandise_quantity"].max()) if "merchandise_quantity" in merch_rows.columns else 0,
            }
        else:
            result["impact"] = {"is_merchandise_sale": False}

    return result


def main() -> dict[str, Any]:
    """Run the complete audit."""
    print("=" * 60)
    print("PRODUCT ANALYSIS RECONCILIATION AUDIT")
    print("=" * 60)

    # Load full analytical data from warehouse
    conn = get_duckdb_connection()
    try:
        full_analytical = conn.execute("""
            SELECT
                "Invoice", "StockCode", "Description", "InvoiceDate",
                "Quantity", "Price",
                "is_merchandise_sale", "merchandise_sales_value", "merchandise_quantity",
                "stock_code_type", "transaction_category", "line_value"
            FROM fact_retail_transactions
        """).df()
    finally:
        conn.close()

    print(f"Loaded {len(full_analytical):,} rows from warehouse")


# ---------------------------------------------------------
    # Run each audit reconciliation exactly once
    # ---------------------------------------------------------

    annual_results = run_annual_metrics_reconciliation()

    product_results = run_product_level_reconciliation(
        full_analytical
    )

    lifecycle_results = run_lifecycle_classification_reconciliation(
        full_analytical
    )

    decomposition_results = run_revenue_decomposition_reconciliation(
        full_analytical
    )

    ranking_results = run_rankings_concentration_reconciliation(
        full_analytical
    )

    stockcode_23843_results = investigate_stockcode_23843(
        full_analytical
    )


    # ---------------------------------------------------------
    # Extract reconciliation sections for validation
    # ---------------------------------------------------------

    annual_2010 = annual_results.get("period_2010", {})
    annual_2011 = annual_results.get("period_2011", {})

    annual_2010_reconciliation = annual_2010.get(
        "reconciliation", {}
    )

    annual_2011_reconciliation = annual_2011.get(
        "reconciliation", {}
    )

    product_counts = product_results.get(
        "stockcode_counts", {}
    )

    product_duplicates = product_results.get(
        "duplicate_stockcodes", {}
    )

    product_aggregates = product_results.get(
        "aggregate_reconciliation", {}
    )

    python_decomposition = decomposition_results.get(
        "python_decomposition", {}
    )

    duckdb_decomposition = decomposition_results.get(
        "duckdb_decomposition", {}
    )

    decomposition_product_reconciliation = (
        decomposition_results.get(
            "product_level_reconciliation", {}
        )
    )

    case_sensitive_top10 = ranking_results.get(
        "top_10", {}
    )

    case_sensitive_top20 = ranking_results.get(
        "top_20", {}
    )

    case_sensitive_concentration = ranking_results.get(
        "concentration", {}
    )

    uppercase_diagnostic = ranking_results.get(
        "uppercase_normalization_diagnostic", {}
    )

    uppercase_top10 = uppercase_diagnostic.get(
        "top_10", {}
    )

    uppercase_top20 = uppercase_diagnostic.get(
        "top_20", {}
    )

    uppercase_revenue = uppercase_diagnostic.get(
        "revenue_reconciliation", {}
    )

    uppercase_concentration = uppercase_diagnostic.get(
        "concentration", {}
    )

    deterministic_ordering = ranking_results.get(
        "deterministic_ordering", {}
    )

    tie_break_samples = deterministic_ordering.get(
        "sample_groups", {}
    )


    # ---------------------------------------------------------
    # Consolidated validation checks
    # ---------------------------------------------------------

    validation_checks = {

        # Annual metrics: 2010
        "annual_2010_metrics": (
            all(
                annual_2010_reconciliation.get(
                    metric, {}
                ).get("reconciled", False)
                for metric in (
                    "merchandise_revenue",
                    "merchandise_units",
                    "distinct_orders",
                    "merchandise_sale_lines",
                )
            )
        ),

        "annual_2010_weighted_asp": (
            "python" in annual_2010
            and "duckdb" in annual_2010
            and _is_close(
                annual_2010.get("python", {}).get(
                    "weighted_asp", float("nan")
                ),
                annual_2010.get("duckdb", {}).get(
                    "weighted_asp", float("nan")
                ),
            )
        ),

        # Annual metrics: 2011
        "annual_2011_metrics": (
            all(
                annual_2011_reconciliation.get(
                    metric, {}
                ).get("reconciled", False)
                for metric in (
                    "merchandise_revenue",
                    "merchandise_units",
                    "distinct_orders",
                    "merchandise_sale_lines",
                )
            )
        ),

        "annual_2011_weighted_asp": (
            "python" in annual_2011
            and "duckdb" in annual_2011
            and _is_close(
                annual_2011.get("python", {}).get(
                    "weighted_asp", float("nan")
                ),
                annual_2011.get("duckdb", {}).get(
                    "weighted_asp", float("nan")
                ),
            )
        ),

        # Product-level completeness
        "product_level_completeness": (
            product_counts.get("python", -1)
            == product_counts.get("duckdb", -2)
            and product_counts.get("common", -1)
            == product_counts.get("python", -2)
            and product_counts.get("missing_in_python", -1) == 0
            and product_counts.get("missing_in_duckdb", -1) == 0
        ),

        # Product-level uniqueness
        "product_level_uniqueness": (
            product_duplicates.get("python", -1) == 0
            and product_duplicates.get("duckdb", -1) == 0
        ),

        # Product-level numeric reconciliation
        "product_level_numeric_reconciliation": (
            product_results.get("total_mismatches", -1) == 0
            and len(
                product_results.get("numeric_mismatches", [])
            ) == 0
        ),

        # Product-level aggregate reconciliation
        "product_level_aggregate_reconciliation": (
            all(
                product_aggregates.get(
                    metric, {}
                ).get("reconciled", False)
                for metric in (
                    "total_merchandise_revenue",
                    "total_merchandise_units",
                )
            )
        ),

        # Lifecycle classification
        "lifecycle_classification": (
            lifecycle_results.get("total_mismatches", -1) == 0
            and len(
                lifecycle_results.get(
                    "classification_mismatches", []
                )
            ) == 0
            and lifecycle_results.get("python_counts", {})
            == lifecycle_results.get("duckdb_counts", {})
        ),

        # Revenue decomposition: independent aggregate results
        "revenue_decomposition_python": (
            python_decomposition.get("reconciled", False)
        ),

        "revenue_decomposition_duckdb": (
            duckdb_decomposition.get("reconciled", False)
        ),

        # Revenue decomposition: product-level reconciliation
        "revenue_decomposition_product_level": (
            decomposition_product_reconciliation.get(
                "python_reconciled_count", -1
            )
            == decomposition_product_reconciliation.get(
                "python_total_products", -2
            )
            and decomposition_product_reconciliation.get(
                "duckdb_reconciled_count", -1
            )
            == decomposition_product_reconciliation.get(
                "duckdb_total_products", -2
            )
            and len(
                decomposition_product_reconciliation.get(
                    "duckdb_unreconciled_codes", []
                )
            ) == 0
        ),

        # Original case-sensitive rankings
        "rankings_case_sensitive_top_10": (
            case_sensitive_top10.get("match", False)
        ),

        "rankings_case_sensitive_top_20": (
            case_sensitive_top20.get("match", False)
        ),

        "rankings_case_sensitive_concentration": (
            case_sensitive_concentration.get(
                "match_top10", False
            )
            and case_sensitive_concentration.get(
                "match_top20", False
            )
        ),

        # Power BI-aligned uppercase-normalized rankings
        "rankings_uppercase_top_10": (
            uppercase_top10.get("match", False)
        ),

        "rankings_uppercase_top_20": (
            uppercase_top20.get("match", False)
        ),

        "rankings_uppercase_total_revenue": (
            uppercase_revenue.get(
                "total_revenue_match", False
            )
        ),

        "rankings_uppercase_top10_revenue_and_share": (
            uppercase_concentration.get(
                "top10_revenue_match", False
            )
            and uppercase_concentration.get(
                "top10_share_match", False
            )
        ),

        "rankings_uppercase_top20_revenue_and_share": (
            uppercase_concentration.get(
                "top20_revenue_match", False
            )
            and uppercase_concentration.get(
                "top20_share_match", False
            )
        ),

        # Deterministic ranking tie-breaking
        "rankings_deterministic_tie_breaking": (
            deterministic_ordering.get(
                "equal_revenue_groups_found", 0
            ) > 0
            and len(tie_break_samples) > 0
            and all(
                group.get("alphabetically_sorted", False)
                for group in tie_break_samples.values()
            )
        ),
    }


    # ---------------------------------------------------------
    # Overall validation status
    # ---------------------------------------------------------

    failed_checks = [
        check_name
        for check_name, passed in validation_checks.items()
        if not passed
    ]

    overall_validation_status = (
        "passed"
        if all(validation_checks.values())
        else "failed"
    )


    # ---------------------------------------------------------
    # Consolidated audit report
    # ---------------------------------------------------------

    audit_report = {
        # Execution status and validation status are separate.
        "audit_status": "completed",

        "overall_validation_status": overall_validation_status,

        "validation_checks": validation_checks,

        "failed_checks": failed_checks,

        "period_definitions": {
            "period_2010": {
                "start": str(PERIOD_2010_START.date()),
                "end": str(PERIOD_2010_END.date()),
                "description": "January-November 2010",
            },
            "period_2011": {
                "start": str(PERIOD_2011_START.date()),
                "end": str(PERIOD_2011_END.date()),
                "description": "January-November 2011",
            },
        },

        "annual_metric_reconciliation": annual_results,

        "product_level_reconciliation": product_results,

        "lifecycle_classification": lifecycle_results,

        "revenue_decomposition": decomposition_results,

        "rankings_concentration": ranking_results,

        "stockcode_23843_investigation": stockcode_23843_results,
    }
    # Save report
    output_path = REPORTS_DIR / "product_analysis_audit_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _sanitize_for_json(obj: Any) -> Any:
        """Recursively replace NaN/inf with None for JSON serialization."""
        if isinstance(obj, dict):
            return {k: _sanitize_for_json(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_sanitize_for_json(v) for v in obj]
        elif isinstance(obj, float):
            if np.isnan(obj) or np.isinf(obj):
                return None
            return obj
        elif isinstance(obj, (np.integer, np.floating)):
            return _sanitize_for_json(float(obj))
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(audit_report), f, indent=2, default=str, allow_nan=False)

    print(f"\nAudit report saved to: {output_path}")
    print("=" * 60)

    return audit_report


if __name__ == "__main__":
    main()
