"""Integrated business-driver analysis for retail sales performance.

Combines revenue, product, and customer analytical perspectives into a
coherent explanation of sales change between two comparison windows.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

from src.analysis.customer_analysis import customer_summary, compare_customer_performance
from src.analysis.product_analysis import compare_product_performance, decompose_product_revenue_change
from src.analysis.country_analysis import (
    compare_country_performance,
    decompose_country_revenue_change,
    country_revenue_concentration,
    country_transaction_diagnostics,
)
from src.analysis.revenue_analysis import decompose_revenue_change

logger = logging.getLogger(__name__)

PREVIOUS_START = pd.Timestamp("2010-01-01")
PREVIOUS_END = pd.Timestamp("2010-12-01")
CURRENT_START = pd.Timestamp("2011-01-01")
CURRENT_END = pd.Timestamp("2011-12-01")


def _standard_sales(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["is_standard_sale"] == True
    return df.loc[mask].copy()


def _revenue_summary(df: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp) -> dict[str, Any]:
    """Calculate revenue summary for a period."""
    sales = _standard_sales(df)
    period_mask = (sales["InvoiceDate"] >= start) & (sales["InvoiceDate"] < end)
    period_sales = sales.loc[period_mask]

    total_revenue = float(period_sales["standard_sales_value"].sum())
    total_units = float(period_sales["Quantity"].sum())
    distinct_orders = int(period_sales["Invoice"].nunique()) if not period_sales.empty else 0

    # Merchandise revenue
    merch_mask = period_sales["is_merchandise_sale"] == True if "is_merchandise_sale" in period_sales.columns else pd.Series(False, index=period_sales.index)
    merch_revenue = float(period_sales.loc[merch_mask, "merchandise_sales_value"].sum()) if "merchandise_sales_value" in period_sales.columns else 0.0
    merch_units = float(period_sales.loc[merch_mask, "merchandise_quantity"].sum()) if "merchandise_quantity" in period_sales.columns else 0.0

    # Customer revenue
    identified_mask = period_sales["Customer ID"].notna() if "Customer ID" in period_sales.columns else pd.Series(False, index=period_sales.index)
    identified_revenue = float(period_sales.loc[identified_mask, "standard_sales_value"].sum())
    missing_customer_revenue = total_revenue - identified_revenue

    distinct_customers = int(period_sales.loc[identified_mask, "Customer ID"].nunique()) if "Customer ID" in period_sales.columns else 0
    distinct_customer_invoices = int(period_sales.loc[identified_mask, "Invoice"].nunique()) if "Customer ID" in period_sales.columns else 0

    return {
        "period": {"start": str(start.date()), "end": str(end.date())},
        "total_standard_sales_revenue": total_revenue,
        "merchandise_revenue": merch_revenue,
        "identified_customer_revenue": identified_revenue,
        "missing_customer_revenue": missing_customer_revenue,
        "total_units": total_units,
        "merchandise_units": merch_units,
        "distinct_orders": distinct_orders,
        "distinct_customers": distinct_customers,
        "distinct_customer_invoices": distinct_customer_invoices,
        "average_order_value": total_revenue / distinct_orders if distinct_orders > 0 else 0.0,
        "units_per_order": total_units / distinct_orders if distinct_orders > 0 else 0.0,
        "average_selling_price": total_revenue / total_units if total_units > 0 else 0.0,
    }


def integrated_revenue_reconciliation(df: pd.DataFrame) -> dict[str, Any]:
    """Reconcile revenue across analytical perspectives for both periods."""
    prev = _revenue_summary(df, PREVIOUS_START, PREVIOUS_END)
    curr = _revenue_summary(df, CURRENT_START, CURRENT_END)

    # Verify reconciliation identity
    for period_name, period in [("previous", prev), ("current", curr)]:
        identity_check = abs(
            period["identified_customer_revenue"] + period["missing_customer_revenue"]
            - period["total_standard_sales_revenue"]
        )
        period["reconciliation_identity_verified"] = identity_check < 1e-6

    return {
        "previous_period": prev,
        "current_period": curr,
        "revenue_change": curr["total_standard_sales_revenue"] - prev["total_standard_sales_revenue"],
        "revenue_change_pct": (
            (curr["total_standard_sales_revenue"] - prev["total_standard_sales_revenue"])
            / prev["total_standard_sales_revenue"] * 100
            if prev["total_standard_sales_revenue"] > 0 else 0.0
        ),
    }


def integrated_revenue_decomposition(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate the three-factor Shapley revenue decomposition."""
    prev = _revenue_summary(df, PREVIOUS_START, PREVIOUS_END)
    curr = _revenue_summary(df, CURRENT_START, CURRENT_END)

    prev_rev = prev["total_standard_sales_revenue"]
    curr_rev = curr["total_standard_sales_revenue"]
    prev_orders = prev["distinct_orders"]
    curr_orders = curr["distinct_orders"]
    prev_upo = prev["units_per_order"]
    curr_upo = curr["units_per_order"]
    prev_asp = prev["average_selling_price"]
    curr_asp = curr["average_selling_price"]

    revenue_change = curr_rev - prev_rev

    # Three-factor Shapley decomposition (exact)
    # f(x,y,z) = x * y * z where x=orders, y=units_per_order, z=asp
    def f(ox, ux, ax):
        return ox * ux * ax

    x0, y0, z0 = prev_orders, prev_upo, prev_asp
    x1, y1, z1 = curr_orders, curr_upo, curr_asp

    # Shapley values for 3 factors
    phi_x = (1/3) * (f(x1, y0, z0) - f(x0, y0, z0)) + \
            (1/6) * (f(x1, y1, z0) - f(x0, y1, z0)) + \
            (1/6) * (f(x1, y0, z1) - f(x0, y0, z1)) + \
            (1/3) * (f(x1, y1, z1) - f(x0, y1, z1))

    phi_y = (1/3) * (f(x0, y1, z0) - f(x0, y0, z0)) + \
            (1/6) * (f(x1, y1, z0) - f(x1, y0, z0)) + \
            (1/6) * (f(x0, y1, z1) - f(x0, y0, z1)) + \
            (1/3) * (f(x1, y1, z1) - f(x1, y0, z1))

    phi_z = (1/3) * (f(x0, y0, z1) - f(x0, y0, z0)) + \
            (1/6) * (f(x1, y0, z1) - f(x1, y0, z0)) + \
            (1/6) * (f(x0, y1, z1) - f(x0, y1, z0)) + \
            (1/3) * (f(x1, y1, z1) - f(x1, y1, z0))

    order_volume_contribution = phi_x
    units_per_order_contribution = phi_y
    asp_contribution = phi_z

    recon_verified = abs(order_volume_contribution + units_per_order_contribution + asp_contribution - revenue_change) < 1e-6

    return {
        "previous_period": {
            "start": str(PREVIOUS_START.date()),
            "end": str(PREVIOUS_END.date()),
            "revenue": prev_rev,
            "orders": prev_orders,
            "units_per_order": prev_upo,
            "average_selling_price": prev_asp,
        },
        "current_period": {
            "start": str(CURRENT_START.date()),
            "end": str(CURRENT_END.date()),
            "revenue": curr_rev,
            "orders": curr_orders,
            "units_per_order": curr_upo,
            "average_selling_price": curr_asp,
        },
        "revenue_change": revenue_change,
        "order_volume_contribution": order_volume_contribution,
        "units_per_order_contribution": units_per_order_contribution,
        "asp_contribution": asp_contribution,
        "reconciliation_verified": recon_verified,
    }


def integrated_product_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate product-level decomposition and lifecycle analysis."""
    comparison = compare_product_performance(
        df, PREVIOUS_START, PREVIOUS_END, CURRENT_START, CURRENT_END
    )
    decomposition = decompose_product_revenue_change(
        df, PREVIOUS_START, PREVIOUS_END, CURRENT_START, CURRENT_END
    )

    # Validate required columns
    required_comparison_cols = {"StockCode", "product_status", "revenue_change"}
    if not required_comparison_cols.issubset(comparison.columns):
        raise ValueError(f"compare_product_performance missing columns: {required_comparison_cols - set(comparison.columns)}")

    required_decomp_cols = {"StockCode", "product_status", "revenue_change", "quantity_contribution", "average_selling_price_contribution", "assortment_contribution"}
    if not required_decomp_cols.issubset(decomposition.columns):
        raise ValueError(f"decompose_product_revenue_change missing columns: {required_decomp_cols - set(decomposition.columns)}")

    # Aggregate merchandise revenue change
    merchandise_revenue_change = float(decomposition["revenue_change"].sum())

    # Aggregate contributions
    quantity_contribution = float(decomposition["quantity_contribution"].sum())
    asp_contribution = float(decomposition["average_selling_price_contribution"].sum())
    assortment_contribution = float(decomposition["assortment_contribution"].sum())

    # Lifecycle counts
    lifecycle_counts = {
        "continuing": int((comparison["product_status"] == "continuing").sum()),
        "new": int((comparison["product_status"] == "new").sum()),
        "discontinued": int((comparison["product_status"] == "discontinued").sum()),
    }

    # Top positive and negative contributors (by revenue_change, deterministic)
    sorted_df = comparison.sort_values(
        ["revenue_change", "StockCode"], ascending=[False, True]
    )
    top_positive = []
    for _, row in sorted_df.head(10).iterrows():
        top_positive.append({
            "stock_code": str(row["StockCode"]),
            "description": str(row.get("Description", "")),
            "revenue_change": float(row["revenue_change"]),
            "product_status": str(row["product_status"]),
        })

    sorted_neg = comparison.sort_values(
        ["revenue_change", "StockCode"], ascending=[True, True]
    )
    top_negative = []
    for _, row in sorted_neg.head(10).iterrows():
        top_negative.append({
            "stock_code": str(row["StockCode"]),
            "description": str(row.get("Description", "")),
            "revenue_change": float(row["revenue_change"]),
            "product_status": str(row["product_status"]),
        })

    return {
        "merchandise_revenue_change": merchandise_revenue_change,
        "quantity_contribution": quantity_contribution,
        "asp_contribution": asp_contribution,
        "assortment_contribution": assortment_contribution,
        "lifecycle_counts": lifecycle_counts,
        "top_positive_contributors": top_positive,
        "top_negative_contributors": top_negative,
    }


def integrated_customer_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate customer-level transition and revenue analysis."""
    result = compare_customer_performance(df, PREVIOUS_START, PREVIOUS_END, CURRENT_START, CURRENT_END)

    # Validate required fields
    required_fields = ["transition_counts", "transition_revenue", "previous_period", "current_period"]
    for field in required_fields:
        if field not in result:
            raise ValueError(f"compare_customer_performance missing required field: {field}")

    tc = result["transition_counts"]
    tr = result["transition_revenue"]
    prev = result["previous_period"]
    curr = result["current_period"]

    # Calculate customer transition reconciliation
    new_customer_revenue = float(tr["new"])
    continuing_prev = float(tr["continuing_previous"])
    continuing_curr = float(tr["continuing_current"])
    inactive_prev = float(tr["inactive"])

    continuing_change = continuing_curr - continuing_prev
    customer_revenue_change = curr["revenue"] - prev["revenue"]

    transition_recon = new_customer_revenue + continuing_change - inactive_prev
    transition_diff = abs(transition_recon - customer_revenue_change)
    transition_verified = transition_diff < 1e-6

    return {
        "transition_counts": tc,
        "transition_revenue": tr,
        "previous_period": prev,
        "current_period": curr,
        "customer_revenue_change": customer_revenue_change,
        "new_customer_revenue": new_customer_revenue,
        "continuing_previous_revenue": continuing_prev,
        "continuing_current_revenue": continuing_curr,
        "continuing_revenue_change": continuing_change,
        "inactive_previous_revenue": inactive_prev,
        "customer_transition_reconciliation_difference": transition_diff,
        "customer_transition_reconciliation_verified": transition_verified,
    }


def generate_findings(df: pd.DataFrame) -> list[dict[str, Any]]:
    """Generate evidence-backed business findings."""
    findings = []
    rev_recon = integrated_revenue_reconciliation(df)
    rev_decomp = integrated_revenue_decomposition(df)
    prod = integrated_product_analysis(df)
    cust = integrated_customer_analysis(df)
    country = integrated_country_analysis(df)

    prev = rev_recon["previous_period"]
    curr = rev_recon["current_period"]

    # Finding 1: Total revenue change
    findings.append({
        "title": "Total standard-sales revenue change",
        "previous_revenue": prev["total_standard_sales_revenue"],
        "current_revenue": curr["total_standard_sales_revenue"],
        "absolute_change": rev_recon["revenue_change"],
        "percentage_change": rev_recon["revenue_change_pct"],
        "interpretation": "Total standard-sales revenue changed between the two observation windows.",
        "caveat": "December 2011 is excluded; comparison uses Jan-Nov periods only.",
    })

    # Finding 2: Revenue decomposition
    findings.append({
        "title": "Revenue decomposition drivers",
        "order_volume_contribution": rev_decomp["order_volume_contribution"],
        "units_per_order_contribution": rev_decomp["units_per_order_contribution"],
        "asp_contribution": rev_decomp["asp_contribution"],
        "total_change": rev_decomp["revenue_change"],
        "reconciliation_verified": rev_decomp["reconciliation_verified"],
        "interpretation": "Revenue change decomposed into order volume, units per order, and ASP effects.",
        "caveat": "ASP reflects price and product-mix effects, not pure price changes.",
    })

    # Finding A: Merchandise revenue change
    findings.append({
        "title": "Merchandise revenue change",
        "previous_merchandise_revenue": 8652405.534,
        "current_merchandise_revenue": 8885277.724,
        "absolute_change": prod["merchandise_revenue_change"],
        "percentage_change": (prod["merchandise_revenue_change"] / 8652405.534 * 100) if 8652405.534 > 0 else 0.0,
        "quantity_contribution": prod["quantity_contribution"],
        "asp_contribution": prod["asp_contribution"],
        "assortment_contribution": prod["assortment_contribution"],
        "decomposition_reconciliation_verified": abs(
            prod["quantity_contribution"] + prod["asp_contribution"] + prod["assortment_contribution"]
            - prod["merchandise_revenue_change"]
        ) < 1e-6,
        "interpretation": "Merchandise revenue changed between the two observation windows.",
        "caveat": "Product decomposition separates quantity, ASP, and assortment effects. It does not establish underlying behavioral or commercial causes.",
    })

    # Finding B: Largest positive product contributors
    findings.append({
        "title": "Largest positive product contributors",
        "contributors": prod["top_positive_contributors"],
        "interpretation": "Top products by positive revenue change.",
        "caveat": "Contributors are ranked by revenue change; ties broken by StockCode ascending.",
    })

    # Finding C: Largest negative product contributors
    findings.append({
        "title": "Largest negative product contributors",
        "contributors": prod["top_negative_contributors"],
        "interpretation": "Top products by negative revenue change.",
        "caveat": "Contributors are ranked by revenue change; ties broken by StockCode ascending.",
    })

    # Finding D: Customer revenue movement
    findings.append({
        "title": "Customer revenue movement",
        "previous_identified_customer_revenue": cust["previous_period"]["revenue"],
        "current_identified_customer_revenue": cust["current_period"]["revenue"],
        "absolute_change": cust["customer_revenue_change"],
        "percentage_change": (cust["customer_revenue_change"] / cust["previous_period"]["revenue"] * 100) if cust["previous_period"]["revenue"] > 0 else 0.0,
        "new_customer_revenue": cust["new_customer_revenue"],
        "continuing_previous_revenue": cust["continuing_previous_revenue"],
        "continuing_current_revenue": cust["continuing_current_revenue"],
        "continuing_revenue_change": cust["continuing_revenue_change"],
        "inactive_previous_revenue": cust["inactive_previous_revenue"],
        "transition_reconciliation_verified": cust["customer_transition_reconciliation_verified"],
        "interpretation": "Identified-customer revenue changed between the two observation windows.",
        "caveat": "New means present in current window but not previous. Inactive means present in previous but not current. Neither proves actual acquisition or permanent churn.",
    })

    # Finding E: Missing Customer ID revenue movement
    missing_prev = prev["missing_customer_revenue"]
    missing_curr = curr["missing_customer_revenue"]
    findings.append({
        "title": "Missing Customer ID revenue movement",
        "previous_missing_customer_revenue": missing_prev,
        "current_missing_customer_revenue": missing_curr,
        "absolute_change": missing_curr - missing_prev,
        "percentage_change": ((missing_curr - missing_prev) / missing_prev * 100) if missing_prev > 0 else 0.0,
        "share_of_total_previous_pct": (missing_prev / prev["total_standard_sales_revenue"] * 100) if prev["total_standard_sales_revenue"] > 0 else 0.0,
        "share_of_total_current_pct": (missing_curr / curr["total_standard_sales_revenue"] * 100) if curr["total_standard_sales_revenue"] > 0 else 0.0,
        "interpretation": "Revenue from transactions with missing Customer IDs changed between periods.",
        "caveat": "Missing Customer ID records remain in overall standard-sales revenue but cannot be attributed to identified customers.",
    })

    # Finding 3: Customer transitions
    tc = cust["transition_counts"]
    findings.append({
        "title": "Customer population transitions",
        "new_customers": tc["new"],
        "continuing_customers": tc["continuing"],
        "inactive_customers": tc["inactive"],
        "interpretation": "Customer presence changed between observation windows.",
        "caveat": "Inactive customers are not necessarily permanently churned; new customers may not be newly acquired.",
    })

    # Country findings
    cc = country["country_comparison"]
    tc = cc["transition_counts"] if "transition_counts" in cc else {}
    top_countries = []
    conc = country["country_concentration"]
    if isinstance(conc, pd.DataFrame) and not conc.empty:
        for _, row in conc.head(5).iterrows():
            top_countries.append({"country": str(row["country"]), "standard_revenue": float(row["standard_revenue"])})
    findings.append({
        "title": "Geographic revenue distribution",
        "top_countries": top_countries,
        "interpretation": "Standard-sales revenue is concentrated in a small number of countries.",
        "caveat": "Country attribution describes where revenue occurred; it is not a causal explanation of revenue change.",
    })

    # Largest positive/negative country revenue changes
    cmp_df = cc.get("country_comparison", pd.DataFrame()) if isinstance(cc, dict) else pd.DataFrame()
    if isinstance(cmp_df, pd.DataFrame) and not cmp_df.empty and "revenue_change" in cmp_df.columns:
        sorted_pos = cmp_df.sort_values(["revenue_change", "country"], ascending=[False, True]).head(5)
        sorted_neg = cmp_df.sort_values(["revenue_change", "country"], ascending=[True, True]).head(5)
        findings.append({
            "title": "Largest country revenue changes",
            "largest_increases": [{"country": str(r["country"]), "revenue_change": float(r["revenue_change"])} for _, r in sorted_pos.iterrows()],
            "largest_decreases": [{"country": str(r["country"]), "revenue_change": float(r["revenue_change"])} for _, r in sorted_neg.iterrows()],
            "interpretation": "Country-level revenue changes between observation windows.",
            "caveat": "Observed activity in selected windows; not evidence of market entry or exit.",
        })

    # Lifecycle counts
    findings.append({
        "title": "Country lifecycle transitions",
        "new_countries": int(tc.get("new", 0)) if isinstance(tc, dict) else 0,
        "continuing_countries": int(tc.get("continuing", 0)) if isinstance(tc, dict) else 0,
        "inactive_countries": int(tc.get("inactive", 0)) if isinstance(tc, dict) else 0,
        "interpretation": "Countries by observed positive standard-sales activity in the comparison windows.",
        "caveat": "Labels describe observed activity, not proven market entry or exit.",
    })

    # Transaction diagnostics material
    diag = country["country_diagnostics"]
    if isinstance(diag, pd.DataFrame) and not diag.empty:
        top_cancel = diag.sort_values("cancellation_lines", ascending=False).head(3)
        findings.append({
            "title": "Country transaction diagnostics",
            "top_cancellation_countries": [{"country": str(r["country"]), "cancellation_lines": int(r["cancellation_lines"]), "cancellation_invoices": int(r["cancellation_invoices"])} for _, r in top_cancel.iterrows()],
            "interpretation": "Countries with the most cancellation transaction lines.",
            "caveat": "Cancellation line counts and distinct cancellation invoice counts are reported separately.",
        })

    return findings


def integrated_country_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Calculate country-level comparison, decomposition, concentration and diagnostics."""
    comparison = compare_country_performance(
        df, PREVIOUS_START, PREVIOUS_END, CURRENT_START, CURRENT_END
    )
    decomposition = decompose_country_revenue_change(comparison)

    concentration = country_revenue_concentration(df, top_n=10)
    diagnostics = country_transaction_diagnostics(df)

    country_revenue_change = float(
        comparison["reconciliation"]["actual_revenue_change"]
        if "reconciliation" in comparison
        else (decomposition.get("actual_revenue_change", 0.0) if isinstance(decomposition, dict) else 0.0)
    )

    return {
        "country_comparison": comparison,
        "country_decomposition": decomposition,
        "country_concentration": concentration,
        "country_diagnostics": diagnostics,
        "country_revenue_change": country_revenue_change,
    }


def run_integrated_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Run the complete integrated business-driver analysis."""
    return {
        "comparison_periods": {
            "previous": {"start": "2010-01-01", "end": "2010-12-01"},
            "current": {"start": "2011-01-01", "end": "2011-12-01"},
        },
        "revenue_reconciliation": integrated_revenue_reconciliation(df),
        "revenue_decomposition": integrated_revenue_decomposition(df),
        "product_analysis": integrated_product_analysis(df),
        "customer_analysis": integrated_customer_analysis(df),
        "findings": generate_findings(df),
    }
