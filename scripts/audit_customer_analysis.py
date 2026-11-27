"""Independent customer-analysis audit script.

Loads the actual prepared analytical data using existing project conventions,
connects to the existing DuckDB warehouse, runs customer-analysis functions,
independently calculates expected results using separate DuckDB/pandas logic,
compares actual and expected results, and generates a structured JSON report.
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.analysis.customer_analysis import (
    customer_cohort_analysis,
    customer_purchase_trends,
    customer_revenue_concentration,
    customer_summary,
    repeat_customer_analysis,
    top_customers,
    compare_customer_performance,
)
from src.analysis.product_analysis import top_products
WAREHOUSE_DB_PATH = PROJECT_ROOT / "warehouse.duckdb"
FACT_TABLE_NAME = "fact_retail_transactions"

def get_duckdb_connection():
    return duckdb.connect(str(WAREHOUSE_DB_PATH), read_only=True)

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

REPORTS_DIR = PROJECT_ROOT / "reports"
WAREHOUSE_PATH = PROJECT_ROOT / "warehouse.duckdb"

# Period definitions for customer comparison
PREV_START = pd.Timestamp("2010-01-01")
PREV_END = pd.Timestamp("2010-12-01")
CURR_START = pd.Timestamp("2011-01-01")
CURR_END = pd.Timestamp("2011-12-01")

RTOL = 1e-9
ATOL = 1e-6


def _sanitize_for_json(obj):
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
    elif isinstance(obj, pd.Timestamp):
        return str(obj)
    elif isinstance(obj, pd.Period):
        return str(obj)
    else:
        return obj


def _is_close(a, b):
    if isinstance(a, float) and np.isnan(a):
        a = 0.0
    if isinstance(b, float) and np.isnan(b):
        b = 0.0
    try:
        return np.isclose(float(a), float(b), rtol=RTOL, atol=ATOL)
    except (ValueError, TypeError):
        return a == b


def _reconcile_metric(name, python_val, duckdb_val):
    reconciled = _is_close(python_val, duckdb_val)
    return {
        "metric": name,
        "python": python_val,
        "duckdb": duckdb_val,
        "absolute_diff": abs(float(python_val) - float(duckdb_val)) if reconciled else None,
        "relative_diff_pct": (
            abs(float(python_val) - float(duckdb_val)) / max(abs(float(duckdb_val)), 1e-12) * 100
            if reconciled and abs(float(duckdb_val)) > 1e-12
            else None
        ),
        "reconciled": reconciled,
    }


def load_analytical_data():
    """Load full analytical data from DuckDB warehouse."""
    conn = get_duckdb_connection()
    try:
        df = conn.execute(f"SELECT * FROM {FACT_TABLE_NAME}").df()
    finally:
        conn.close()
    return df


def run_customer_population_audit(df):
    """Phase 3: Customer population and metric reconciliation."""
    total_rows = len(df)
    standard_mask = df["is_standard_sale"] == True
    standard_rows = int(standard_mask.sum())
    identified_mask = standard_mask & df["Customer ID"].notna()
    identified_rows = int(identified_mask.sum())
    missing_customer_rows = standard_rows - identified_rows
    distinct_customers = int(df.loc[identified_mask, "Customer ID"].nunique())
    distinct_invoices = int(df.loc[identified_mask, "Invoice"].nunique())
    identified_revenue = float(df.loc[identified_mask, "standard_sales_value"].sum())
    identified_units = float(df.loc[identified_mask, "Quantity"].sum())

    # Python customer summary
    py_summary = customer_summary(df)

    # DuckDB customer view
    conn = get_duckdb_connection()
    try:
        duckdb_view = conn.execute("SELECT * FROM vw_customer_sales_performance").df()
    finally:
        conn.close()

    # Reconcile customer-level
    mismatches = []
    common_ids = set(py_summary["customer_id"]).intersection(set(duckdb_view["customer_id"]))
    missing_in_py = set(duckdb_view["customer_id"]) - set(py_summary["customer_id"])
    missing_in_duckdb = set(py_summary["customer_id"]) - set(duckdb_view["customer_id"])

    for _, py_row in py_summary.iterrows():
        cid = py_row["customer_id"]
        db_row = duckdb_view[duckdb_view["customer_id"] == cid]
        if db_row.empty:
            continue
        db_row = db_row.iloc[0]
        for metric in ["standard_sales_revenue", "standard_sales_order_count", "standard_sales_units",
                       "average_order_value", "units_per_order", "average_selling_price"]:
            py_val = py_row[metric]
            db_val = db_row[metric]
            if not _is_close(py_val, db_val):
                mismatches.append({
                    "customer_id": str(cid),
                    "metric": metric,
                    "python": py_val,
                    "duckdb": db_val,
                })

    return {
        "source_row_counts": {
            "total_rows": total_rows,
            "eligible_standard_sale_rows": standard_rows,
            "identified_customer_rows": identified_rows,
            "missing_customer_rows": missing_customer_rows,
            "distinct_identified_customers": distinct_customers,
            "distinct_identified_invoices": distinct_invoices,
        },
        "identified_customer_metrics": {
            "revenue": identified_revenue,
            "units": identified_units,
        },
        "python_summary": {
            "customer_count": len(py_summary),
            "total_revenue": float(py_summary["standard_sales_revenue"].sum()) if not py_summary.empty else 0.0,
            "total_units": float(py_summary["standard_sales_units"].sum()) if not py_summary.empty else 0.0,
        },
        "duckdb_view": {
            "customer_count": len(duckdb_view),
            "total_revenue": float(duckdb_view["standard_sales_revenue"].sum()) if not duckdb_view.empty else 0.0,
            "total_units": float(duckdb_view["standard_sales_units"].sum()) if not duckdb_view.empty else 0.0,
        },
        "customer_level_reconciliation": {
            "common_customers": len(common_ids),
            "missing_in_python": len(missing_in_py),
            "missing_in_duckdb": len(missing_in_duckdb),
            "numeric_mismatches": mismatches,
            "total_mismatches": len(mismatches),
        },
    }


def run_monthly_audit(df):
    """Phase 4: Monthly customer analysis audit."""
    py_trends = customer_purchase_trends(df)

    conn = get_duckdb_connection()
    try:
        duckdb_monthly = conn.execute("SELECT * FROM vw_monthly_customer_sales_performance").df()
    finally:
        conn.close()

    # Compare aggregate monthly metrics
    py_monthly_agg = py_trends.groupby("sales_period", as_index=False).agg(
        revenue=("standard_sales_revenue", "sum"),
        order_count=("standard_sales_order_count", "sum"),
        units=("standard_sales_units", "sum"),
        customer_count=("customer_id", "nunique"),
    )

    duckdb_monthly["sales_month"] = pd.to_datetime(duckdb_monthly["sales_month"])
    duckdb_monthly_agg = duckdb_monthly.groupby("sales_month", as_index=False).agg(
        revenue=("standard_sales_revenue", "sum"),
        order_count=("standard_sales_order_count", "sum"),
        units=("standard_sales_units", "sum"),
        customer_count=("customer_id", "nunique"),
    )

    mismatches = []
    all_months = sorted(set(py_monthly_agg["sales_period"]).union(set(duckdb_monthly_agg["sales_month"])))
    for month in all_months:
        py_row = py_monthly_agg[py_monthly_agg["sales_period"] == month]
        db_row = duckdb_monthly_agg[duckdb_monthly_agg["sales_month"] == month]
        for metric in ["revenue", "order_count", "units", "customer_count"]:
            py_val = float(py_row[metric].iloc[0]) if not py_row.empty else 0.0
            db_val = float(db_row[metric].iloc[0]) if not db_row.empty else 0.0
            if not _is_close(py_val, db_val):
                mismatches.append({
                    "month": str(month),
                    "metric": metric,
                    "python": py_val,
                    "duckdb": db_val,
                })

    return {
        "python_months": len(py_monthly_agg),
        "duckdb_months": len(duckdb_monthly_agg),
        "mismatches": mismatches,
        "total_mismatches": len(mismatches),
    }


def run_ranking_concentration_audit(df):
    """Phase 5: Customer ranking and concentration audit."""
    py_top10 = top_customers(df, top_n=10)
    py_top20 = top_customers(df, top_n=20)
    py_conc = customer_revenue_concentration(df)

    # Independent DuckDB ranking
    conn = get_duckdb_connection()
    try:
        duckdb_ranked = conn.execute("""
            SELECT customer_id, standard_sales_revenue
            FROM vw_customer_sales_performance
            ORDER BY standard_sales_revenue DESC, customer_id ASC
            LIMIT 20
        """).df()

        # Independent DuckDB concentration calculations
        duckdb_summary = conn.execute("""
            SELECT customer_id, standard_sales_revenue
            FROM vw_customer_sales_performance
            ORDER BY standard_sales_revenue DESC, customer_id ASC
        """).df()
    finally:
        conn.close()

    top10_match = list(py_top10["customer_id"]) == list(duckdb_ranked["customer_id"].head(10))
    top20_match = list(py_top20["customer_id"]) == list(duckdb_ranked["customer_id"].head(20))

    # Independent concentration reconciliation
    mismatches = []
    total_customers = len(duckdb_summary)
    total_revenue = float(duckdb_summary["standard_sales_revenue"].sum()) if not duckdb_summary.empty else 0.0

    # Top N concentration
    for n in [5, 10, 20, 50, 100]:
        db_subset = duckdb_summary.head(n)
        db_count = len(db_subset)
        db_rev = float(db_subset["standard_sales_revenue"].sum()) if not db_subset.empty else 0.0
        db_share = (db_rev / total_revenue * 100.0) if total_revenue > 0 else 0.0

        py_key = f"top_{n}"
        if py_key in py_conc.get("top_n_concentration", {}):
            py_entry = py_conc["top_n_concentration"][py_key]
            if py_entry["customer_count"] != db_count:
                mismatches.append({"metric": f"top_{n}_customer_count", "python": py_entry["customer_count"], "duckdb": db_count})
            if not _is_close(py_entry["revenue"], db_rev):
                mismatches.append({"metric": f"top_{n}_revenue", "python": py_entry["revenue"], "duckdb": db_rev})
            if not _is_close(py_entry["revenue_share"], db_share):
                mismatches.append({"metric": f"top_{n}_revenue_share", "python": py_entry["revenue_share"], "duckdb": db_share})

    # Percentile concentration
    for pct in [1, 5, 10, 20]:
        n_cutoff = max(1, int(np.ceil(total_customers * (pct / 100.0))))
        db_subset_rev = float(duckdb_summary.head(n_cutoff)["standard_sales_revenue"].sum()) if not duckdb_summary.empty else 0.0
        db_pct_share = (db_subset_rev / total_revenue * 100.0) if total_revenue > 0 else 0.0

        py_key = f"top_{pct}_pct_share"
        if py_key in py_conc.get("top_percentile_concentration", {}):
            py_val = py_conc["top_percentile_concentration"][py_key]
            if not _is_close(py_val, db_pct_share):
                mismatches.append({"metric": py_key, "python": py_val, "duckdb": db_pct_share})

    # Total customers and revenue
    if py_conc.get("total_identified_customers") != total_customers:
        mismatches.append({"metric": "total_identified_customers", "python": py_conc["total_identified_customers"], "duckdb": total_customers})
    if not _is_close(py_conc.get("total_identified_revenue", 0.0), total_revenue):
        mismatches.append({"metric": "total_identified_revenue", "python": py_conc["total_identified_revenue"], "duckdb": total_revenue})

    return {
        "top_10_match": bool(top10_match),
        "top_20_match": bool(top20_match),
        "python_top10_codes": [str(c) for c in py_top10["customer_id"].tolist()],
        "duckdb_top10_codes": [str(c) for c in duckdb_ranked["customer_id"].head(10).tolist()],
        "concentration": _sanitize_for_json(py_conc),
        "concentration_mismatches": mismatches,
        "total_mismatches": len(mismatches) + (0 if top10_match else 1) + (0 if top20_match else 1),
    }


def run_repeat_customer_audit(df):
    """Phase 6: Repeat purchasing audit."""
    py_repeat = repeat_customer_analysis(df)

    # Independent DuckDB calculation
    conn = get_duckdb_connection()
    try:
        duckdb_repeat = conn.execute("""
            SELECT
                "Customer ID" AS customer_id,
                COUNT(DISTINCT "Invoice") AS orders,
                SUM("standard_sales_value") AS revenue
            FROM fact_retail_transactions
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
            GROUP BY "Customer ID"
        """).df()
    finally:
        conn.close()

    total_customers = len(duckdb_repeat)
    repeat_customers = int((duckdb_repeat["orders"] >= 2).sum())
    one_time_customers = total_customers - repeat_customers
    total_revenue = float(duckdb_repeat["revenue"].sum())
    repeat_revenue = float(duckdb_repeat.loc[duckdb_repeat["orders"] >= 2, "revenue"].sum())
    one_time_revenue = total_revenue - repeat_revenue

    duckdb_result = {
        "total_customers": total_customers,
        "one_time_customers": one_time_customers,
        "repeat_customers": repeat_customers,
        "repeat_customer_rate": float(repeat_customers / total_customers * 100.0) if total_customers > 0 else 0.0,
        "total_revenue": total_revenue,
        "one_time_customer_revenue": one_time_revenue,
        "repeat_customer_revenue": repeat_revenue,
    }

    mismatches = []
    for key in ["total_customers", "one_time_customers", "repeat_customers"]:
        if py_repeat[key] != duckdb_result[key]:
            mismatches.append({"metric": key, "python": py_repeat[key], "duckdb": duckdb_result[key]})
    for key in ["total_revenue", "one_time_customer_revenue", "repeat_customer_revenue", "repeat_customer_rate"]:
        if not _is_close(py_repeat[key], duckdb_result[key]):
            mismatches.append({"metric": key, "python": py_repeat[key], "duckdb": duckdb_result[key]})

    return {
        "python": _sanitize_for_json(py_repeat),
        "duckdb": _sanitize_for_json(duckdb_result),
        "mismatches": mismatches,
        "total_mismatches": len(mismatches),
    }


def run_cohort_audit(df):
    """Phase 7: Cohort analysis audit with cell-level reconciliation."""
    py_cohorts = customer_cohort_analysis(df)

    # Independent DuckDB calculation
    conn = get_duckdb_connection()
    try:
        # First eligible standard-sale month per identified customer
        duckdb_first = conn.execute("""
            SELECT "Customer ID" AS customer_id,
                   MIN(date_trunc('month', "InvoiceDate"))::DATE AS cohort_month
            FROM fact_retail_transactions
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
            GROUP BY "Customer ID"
        """).df()

        # Final eligible standard-sale month (ALL standard sales, including missing Customer ID)
        final_month = conn.execute("""
            SELECT MAX(date_trunc('month', "InvoiceDate"))::DATE AS final_month
            FROM fact_retail_transactions
            WHERE "is_standard_sale" = true
        """).fetchone()[0]
    finally:
        conn.close()

    # Cohort sizes from DuckDB
    duckdb_cohort_sizes = duckdb_first.groupby("cohort_month")["customer_id"].nunique()

    # Monthly active customers from DuckDB
    conn = get_duckdb_connection()
    try:
        duckdb_activity = conn.execute("""
            SELECT "Customer ID" AS customer_id,
                   date_trunc('month', "InvoiceDate")::DATE AS activity_month
            FROM fact_retail_transactions
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
        """).df()
    finally:
        conn.close()

    duckdb_activity = duckdb_activity.merge(duckdb_first, on="customer_id", how="inner")

    duckdb_actual = duckdb_activity.groupby(["cohort_month", "activity_month"], as_index=False).agg(
        active_customers=("customer_id", "nunique")
    )

    # Build complete grid
    duckdb_grid_rows = []
    for c_month, c_size in duckdb_cohort_sizes.items():
        month_range = pd.date_range(start=pd.Timestamp(c_month), end=pd.Timestamp(final_month), freq="MS")
        for idx, act_month in enumerate(month_range):
            duckdb_grid_rows.append({
                "cohort_month": pd.Timestamp(c_month),
                "cohort_size": int(c_size),
                "activity_month": act_month,
                "period_number": idx,
            })

    duckdb_grid = pd.DataFrame(duckdb_grid_rows)
    if not duckdb_grid.empty:
        duckdb_grid = duckdb_grid.merge(
            duckdb_actual,
            on=["cohort_month", "activity_month"],
            how="left",
        )
        duckdb_grid["active_customers"] = duckdb_grid["active_customers"].fillna(0).astype(int)
        duckdb_grid["retention_rate"] = (
            duckdb_grid["active_customers"] / duckdb_grid["cohort_size"] * 100.0
        ).where(duckdb_grid["cohort_size"] > 0, 0.0)

    # Compare cell by cell
    mismatches = []
    py = py_cohorts.copy()
    py["cohort_month"] = pd.to_datetime(py["cohort_month"])
    py["activity_month"] = pd.to_datetime(py["activity_month"])

    if not duckdb_grid.empty:
        dg = duckdb_grid.copy()
        dg["cohort_month"] = pd.to_datetime(dg["cohort_month"])
        dg["activity_month"] = pd.to_datetime(dg["activity_month"])

        merged = py.merge(
            dg,
            on=["cohort_month", "activity_month"],
            how="outer",
            suffixes=("_py", "_db"),
            indicator=True,
        )

        for _, row in merged.iterrows():
            if row["_merge"] != "both":
                mismatches.append({
                    "cohort_month": str(row["cohort_month"]),
                    "activity_month": str(row["activity_month"]),
                    "issue": "missing_in_one_side",
                })
                continue
            if int(row["cohort_size_py"]) != int(row["cohort_size_db"]):
                mismatches.append({
                    "cohort_month": str(row["cohort_month"]),
                    "activity_month": str(row["activity_month"]),
                    "metric": "cohort_size",
                    "python": int(row["cohort_size_py"]),
                    "duckdb": int(row["cohort_size_db"]),
                })
            if int(row["active_customers_py"]) != int(row["active_customers_db"]):
                mismatches.append({
                    "cohort_month": str(row["cohort_month"]),
                    "activity_month": str(row["activity_month"]),
                    "metric": "active_customers",
                    "python": int(row["active_customers_py"]),
                    "duckdb": int(row["active_customers_db"]),
                })
            if not _is_close(row["retention_rate_py"], row["retention_rate_db"]):
                mismatches.append({
                    "cohort_month": str(row["cohort_month"]),
                    "activity_month": str(row["activity_month"]),
                    "metric": "retention_rate",
                    "python": float(row["retention_rate_py"]),
                    "duckdb": float(row["retention_rate_db"]),
                })

    # Structural checks
    period_zero = py_cohorts[py_cohorts["period_number"] == 0]
    zero_retention_ok = all(
        _is_close(r, 100.0) for r in period_zero["retention_rate"].tolist()
    ) if not period_zero.empty else True

    final_month_py = pd.to_datetime(df.loc[df["is_standard_sale"] == True, "InvoiceDate"]).dt.to_period("M").max().to_timestamp()
    beyond_final = py_cohorts[pd.to_datetime(py_cohorts["activity_month"]) > final_month_py]
    no_beyond_final = len(beyond_final) == 0

    return {
        "python_cohort_count": int(py_cohorts["cohort_month"].nunique()) if not py_cohorts.empty else 0,
        "python_total_rows": len(py_cohorts),
        "duckdb_total_rows": len(duckdb_grid) if not duckdb_grid.empty else 0,
        "period_zero_retention_100pct": bool(zero_retention_ok),
        "no_periods_beyond_final_month": bool(no_beyond_final),
        "cohort_cell_mismatches": mismatches,
        "total_mismatches": len(mismatches),
    }


def run_comparison_audit(df):
    """Phase 8: Customer comparison audit."""
    py_result = compare_customer_performance(
        df, PREV_START, PREV_END, CURR_START, CURR_END
    )

    # Independent DuckDB calculation
    conn = get_duckdb_connection()
    try:
        prev_data = conn.execute(f"""
            SELECT "Customer ID" AS customer_id,
                   SUM("standard_sales_value") AS revenue,
                   COUNT(DISTINCT "Invoice") AS orders,
                   SUM("Quantity") AS units
            FROM {FACT_TABLE_NAME}
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
              AND "InvoiceDate" >= '{PREV_START.date()}' AND "InvoiceDate" < '{PREV_END.date()}'
            GROUP BY "Customer ID"
        """).df()

        curr_data = conn.execute(f"""
            SELECT "Customer ID" AS customer_id,
                   SUM("standard_sales_value") AS revenue,
                   COUNT(DISTINCT "Invoice") AS orders,
                   SUM("Quantity") AS units
            FROM {FACT_TABLE_NAME}
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
              AND "InvoiceDate" >= '{CURR_START.date()}' AND "InvoiceDate" < '{CURR_END.date()}'
            GROUP BY "Customer ID"
        """).df()

        # Period-level distinct invoice counts (global nunique, NOT sum of per-customer)
        prev_period_orders = conn.execute(f"""
            SELECT COUNT(DISTINCT "Invoice")
            FROM {FACT_TABLE_NAME}
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
              AND "InvoiceDate" >= '{PREV_START.date()}' AND "InvoiceDate" < '{PREV_END.date()}'
        """).fetchone()[0]

        curr_period_orders = conn.execute(f"""
            SELECT COUNT(DISTINCT "Invoice")
            FROM {FACT_TABLE_NAME}
            WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
              AND "InvoiceDate" >= '{CURR_START.date()}' AND "InvoiceDate" < '{CURR_END.date()}'
        """).fetchone()[0]
    finally:
        conn.close()

    prev_ids = set(prev_data["customer_id"])
    curr_ids = set(curr_data["customer_id"])
    new_count = len(curr_ids - prev_ids)
    continuing_count = len(prev_ids & curr_ids)
    inactive_count = len(prev_ids - curr_ids)

    mismatches = []
    if py_result["transition_counts"]["new"] != new_count:
        mismatches.append({"metric": "new_customers", "python": py_result["transition_counts"]["new"], "duckdb": new_count})
    if py_result["transition_counts"]["continuing"] != continuing_count:
        mismatches.append({"metric": "continuing_customers", "python": py_result["transition_counts"]["continuing"], "duckdb": continuing_count})
    if py_result["transition_counts"]["inactive"] != inactive_count:
        mismatches.append({"metric": "inactive_customers", "python": py_result["transition_counts"]["inactive"], "duckdb": inactive_count})

    # Period-level reconciliation
    prev_revenue = float(prev_data["revenue"].sum()) if not prev_data.empty else 0.0
    curr_revenue = float(curr_data["revenue"].sum()) if not curr_data.empty else 0.0
    prev_units = float(prev_data["units"].sum()) if not prev_data.empty else 0.0
    curr_units = float(curr_data["units"].sum()) if not curr_data.empty else 0.0

    if not _is_close(py_result["previous_period"]["revenue"], prev_revenue):
        mismatches.append({"metric": "previous_revenue", "python": py_result["previous_period"]["revenue"], "duckdb": prev_revenue})
    if not _is_close(py_result["current_period"]["revenue"], curr_revenue):
        mismatches.append({"metric": "current_revenue", "python": py_result["current_period"]["revenue"], "duckdb": curr_revenue})
    if py_result["previous_period"]["orders"] != int(prev_period_orders):
        mismatches.append({"metric": "previous_orders", "python": py_result["previous_period"]["orders"], "duckdb": int(prev_period_orders)})
    if py_result["current_period"]["orders"] != int(curr_period_orders):
        mismatches.append({"metric": "current_orders", "python": py_result["current_period"]["orders"], "duckdb": int(curr_period_orders)})
    if not _is_close(py_result["previous_period"]["units"], prev_units):
        mismatches.append({"metric": "previous_units", "python": py_result["previous_period"]["units"], "duckdb": prev_units})
    if not _is_close(py_result["current_period"]["units"], curr_units):
        mismatches.append({"metric": "current_units", "python": py_result["current_period"]["units"], "duckdb": curr_units})

    # Transition-group revenue reconciliation
    py_tr = py_result["transition_revenue"]
    # New customers: current revenue
    new_duckdb_rev = float(curr_data[curr_data["customer_id"].isin(curr_ids - prev_ids)]["revenue"].sum()) if not curr_data.empty else 0.0
    if not _is_close(py_tr["new"], new_duckdb_rev):
        mismatches.append({"metric": "new_customer_revenue", "python": py_tr["new"], "duckdb": new_duckdb_rev})

    # Continuing: previous and current revenue
    cont_ids = prev_ids & curr_ids
    cont_prev_rev = float(prev_data[prev_data["customer_id"].isin(cont_ids)]["revenue"].sum()) if not prev_data.empty else 0.0
    cont_curr_rev = float(curr_data[curr_data["customer_id"].isin(cont_ids)]["revenue"].sum()) if not curr_data.empty else 0.0
    if not _is_close(py_tr["continuing_previous"], cont_prev_rev):
        mismatches.append({"metric": "continuing_previous_revenue", "python": py_tr["continuing_previous"], "duckdb": cont_prev_rev})
    if not _is_close(py_tr["continuing_current"], cont_curr_rev):
        mismatches.append({"metric": "continuing_current_revenue", "python": py_tr["continuing_current"], "duckdb": cont_curr_rev})

    # Inactive: previous revenue
    inact_ids = prev_ids - curr_ids
    inact_prev_rev = float(prev_data[prev_data["customer_id"].isin(inact_ids)]["revenue"].sum()) if not prev_data.empty else 0.0
    if not _is_close(py_tr["inactive"], inact_prev_rev):
        mismatches.append({"metric": "inactive_previous_revenue", "python": py_tr["inactive"], "duckdb": inact_prev_rev})

    return {
        "python_transition_counts": py_result["transition_counts"],
        "duckdb_transition_counts": {
            "new": new_count,
            "continuing": continuing_count,
            "inactive": inactive_count,
        },
        "mismatches": mismatches,
        "total_mismatches": len(mismatches),
    }


def run_recency_audit(df):
    """Phase 9: Recency audit."""
    standard_all = df[df["is_standard_sale"] == True]

    # Latest date across ALL standard sales (including missing Customer ID)
    latest_date = pd.to_datetime(standard_all["InvoiceDate"]).max()

    # Independent DuckDB verification of latest date
    conn = get_duckdb_connection()
    try:
        duckdb_latest = conn.execute(f"""
            SELECT MAX("InvoiceDate")
            FROM {FACT_TABLE_NAME}
            WHERE "is_standard_sale" = true
        """).fetchone()[0]
    finally:
        conn.close()

    duckdb_latest = pd.to_datetime(duckdb_latest)

    py_summary = customer_summary(df)

    # Verify recency calculation
    mismatches = []
    # Check reference date independently
    if latest_date != duckdb_latest:
        mismatches.append({
            "metric": "latest_standard_sale_date",
            "python": str(latest_date),
            "duckdb": str(duckdb_latest),
        })

    for _, row in py_summary.iterrows():
        expected_recency = (latest_date - pd.to_datetime(row["last_purchase_date"])).days
        if row["recency_days"] != expected_recency:
            mismatches.append({
                "customer_id": str(row["customer_id"]),
                "python_recency": int(row["recency_days"]),
                "expected_recency": int(expected_recency),
            })

    return {
        "latest_standard_sale_date": str(latest_date),
        "duckdb_latest_standard_sale_date": str(duckdb_latest),
        "reference_date_match": bool(latest_date == duckdb_latest),
        "includes_missing_customer_ids": True,
        "recency_mismatches": mismatches,
        "total_mismatches": len(mismatches),
    }


def main():
    """Run the full customer analysis audit."""
    print("=" * 60)
    print("CUSTOMER ANALYSIS RECONCILIATION AUDIT")
    print("=" * 60)

    print("Loading analytical data from warehouse...")
    df = load_analytical_data()
    print(f"Loaded {len(df):,} rows from warehouse")

    audit_report = {
        "audit_status": "completed",
        "execution_timestamp": datetime.now(timezone.utc).isoformat(),
        "period_definitions": {
            "comparison_previous": {
                "start": str(PREV_START.date()),
                "end": str(PREV_END.date()),
                "note": "inclusive start, exclusive end",
            },
            "comparison_current": {
                "start": str(CURR_START.date()),
                "end": str(CURR_END.date()),
                "note": "inclusive start, exclusive end",
            },
        },
    }

    print("Running customer population audit...")
    audit_report["customer_population"] = run_customer_population_audit(df)

    print("Running monthly audit...")
    audit_report["monthly_audit"] = run_monthly_audit(df)

    print("Running ranking and concentration audit...")
    audit_report["ranking_concentration"] = run_ranking_concentration_audit(df)

    print("Running repeat customer audit...")
    audit_report["repeat_customer_audit"] = run_repeat_customer_audit(df)

    print("Running cohort audit...")
    audit_report["cohort_audit"] = run_cohort_audit(df)

    print("Running comparison audit...")
    audit_report["comparison_audit"] = run_comparison_audit(df)

    print("Running recency audit...")
    audit_report["recency_audit"] = run_recency_audit(df)

    # Overall validation status
    failed_checks = []
    validation_checks = {}

    # Customer population
    cp_mm = audit_report["customer_population"]["customer_level_reconciliation"]["total_mismatches"]
    validation_checks["customer_population"] = cp_mm == 0
    if cp_mm != 0:
        failed_checks.append("customer_population")

    # Monthly audit
    ma_mm = audit_report["monthly_audit"]["total_mismatches"]
    validation_checks["monthly_audit"] = ma_mm == 0
    if ma_mm != 0:
        failed_checks.append("monthly_audit")

    # Ranking and concentration
    rc = audit_report["ranking_concentration"]
    rc_ok = rc["top_10_match"] and rc["top_20_match"] and rc.get("total_mismatches", 0) == 0
    validation_checks["ranking_concentration"] = rc_ok
    if not rc_ok:
        failed_checks.append("ranking_concentration")

    # Repeat customer audit
    rca_mm = audit_report["repeat_customer_audit"]["total_mismatches"]
    validation_checks["repeat_customer_audit"] = rca_mm == 0
    if rca_mm != 0:
        failed_checks.append("repeat_customer_audit")

    # Cohort audit
    ca = audit_report["cohort_audit"]
    ca_ok = ca["total_mismatches"] == 0 and ca["period_zero_retention_100pct"] and ca["no_periods_beyond_final_month"]
    validation_checks["cohort_audit"] = ca_ok
    if not ca_ok:
        failed_checks.append("cohort_audit")

    # Comparison audit
    comp_mm = audit_report["comparison_audit"]["total_mismatches"]
    validation_checks["comparison_audit"] = comp_mm == 0
    if comp_mm != 0:
        failed_checks.append("comparison_audit")

    # Recency audit
    rec_mm = audit_report["recency_audit"]["total_mismatches"]
    validation_checks["recency_audit"] = rec_mm == 0
    if rec_mm != 0:
        failed_checks.append("recency_audit")

    overall_status = len(failed_checks) == 0

    audit_report["overall_reconciliation_status"] = overall_status
    audit_report["failed_checks"] = failed_checks
    audit_report["validation_checks"] = validation_checks

    # Save report
    output_path = REPORTS_DIR / "customer_analysis_audit_report.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as f:
        json.dump(_sanitize_for_json(audit_report), f, indent=2, default=str, allow_nan=False)

    print(f"\nAudit report saved to: {output_path}")
    print("=" * 60)
    if overall_status:
        print("VALIDATION RESULT: ALL CHECKS PASSED")
    else:
        print(f"VALIDATION RESULT: {len(failed_checks)} FAILED CHECK(S): {', '.join(failed_checks)}")
    print("=" * 60)

    return audit_report



if __name__ == "__main__":
    main()
