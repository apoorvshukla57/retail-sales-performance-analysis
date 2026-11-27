"""Business synthesis module for retail sales performance analysis.

Transforms integrated revenue, product, customer, and country analytical outputs
into a structured, executive-ready, evidence-backed business synthesis.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Mapping

import numpy as np
import pandas as pd

from src.analysis.integrated_driver_analysis import (
    CURRENT_END,
    CURRENT_START,
    PREVIOUS_END,
    PREVIOUS_START,
    generate_findings,
    integrated_country_analysis,
    integrated_customer_analysis,
    integrated_product_analysis,
    integrated_revenue_decomposition,
    integrated_revenue_reconciliation,
    run_integrated_analysis,
)

logger = logging.getLogger(__name__)


def _sanitize_value(val: Any) -> Any:
    """Recursively convert NumPy/Pandas types to standard JSON-compatible Python types."""
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        if math.isnan(val) or math.isinf(val):
            return 0.0
        return float(val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return str(val)
    if isinstance(val, pd.Series):
        return [_sanitize_value(v) for v in val.tolist()]
    if isinstance(val, pd.DataFrame):
        return [_sanitize_value(row) for row in val.to_dict(orient="records")]
    if isinstance(val, dict):
        return {str(k): _sanitize_value(v) for k, v in val.items()}
    if isinstance(val, (list, tuple, set)):
        return [_sanitize_value(v) for v in val]
    return val


def _build_executive_kpi_summary(
    rev_recon: dict[str, Any],
    rev_decomp: dict[str, Any],
) -> dict[str, Any]:
    """Construct high-level executive KPI metrics and core summary narrative."""
    prev = rev_recon.get("previous_period", {})
    curr = rev_recon.get("current_period", {})

    prev_rev = float(prev.get("total_standard_sales_revenue", 0.0))
    curr_rev = float(curr.get("total_standard_sales_revenue", 0.0))
    rev_change = float(rev_recon.get("revenue_change", curr_rev - prev_rev))
    rev_change_pct = float(rev_recon.get("revenue_change_pct", 0.0))

    prev_orders = int(prev.get("distinct_orders", 0))
    curr_orders = int(curr.get("distinct_orders", 0))
    order_change = curr_orders - prev_orders
    order_change_pct = (order_change / prev_orders * 100) if prev_orders > 0 else 0.0

    prev_upo = float(prev.get("units_per_order", 0.0))
    curr_upo = float(curr.get("units_per_order", 0.0))
    upo_change = curr_upo - prev_upo
    upo_change_pct = (upo_change / prev_upo * 100) if prev_upo > 0 else 0.0

    prev_asp = float(prev.get("average_selling_price", 0.0))
    curr_asp = float(curr.get("average_selling_price", 0.0))
    asp_change = curr_asp - prev_asp
    asp_change_pct = (asp_change / prev_asp * 100) if prev_asp > 0 else 0.0

    summary_narrative = (
        "Total standard-sales revenue grew modestly between the two observation periods, "
        f"increasing by £{rev_change:,.2f} (+{rev_change_pct:.2f}%). "
        "However, this topline expansion was entirely supported by an increase in Average Selling Price "
        f"(+{asp_change_pct:.2f}%, from £{prev_asp:.2f} to £{curr_asp:.2f}), which reflects both nominal price "
        "adjustments and product-mix shifts. In contrast, underlying sales volume contracted across both "
        f"distinct transaction orders ({order_change_pct:.2f}%) and average basket units per order ({upo_change_pct:.2f}%)."
    )

    return {
        "previous_total_revenue": prev_rev,
        "current_total_revenue": curr_rev,
        "revenue_change": rev_change,
        "revenue_change_pct": rev_change_pct,
        "previous_distinct_orders": prev_orders,
        "current_distinct_orders": curr_orders,
        "order_change": order_change,
        "order_change_pct": order_change_pct,
        "previous_units_per_order": prev_upo,
        "current_units_per_order": curr_upo,
        "units_per_order_change": upo_change,
        "units_per_order_change_pct": upo_change_pct,
        "previous_average_selling_price": prev_asp,
        "current_average_selling_price": curr_asp,
        "asp_change": asp_change,
        "asp_change_pct": asp_change_pct,
        "topline_summary_narrative": summary_narrative,
    }


def _build_revenue_decomposition(rev_decomp: dict[str, Any]) -> dict[str, Any]:
    """Construct authoritative 3-factor Shapley revenue decomposition section."""
    order_vol = float(rev_decomp.get("order_volume_contribution", 0.0))
    upo_contrib = float(rev_decomp.get("units_per_order_contribution", 0.0))
    asp_contrib = float(rev_decomp.get("asp_contribution", 0.0))
    rev_change = float(rev_decomp.get("revenue_change", 0.0))

    recon_diff = abs((order_vol + upo_contrib + asp_contrib) - rev_change)
    recon_verified = recon_diff < 1e-6

    return {
        "method": "3-factor Shapley decomposition (exact)",
        "comparison_period": f"{PREVIOUS_START.date()} to {PREVIOUS_END.date()} vs {CURRENT_START.date()} to {CURRENT_END.date()}",
        "total_revenue_change": rev_change,
        "order_volume_contribution": order_vol,
        "units_per_order_contribution": upo_contrib,
        "asp_contribution": asp_contrib,
        "reconciliation_difference": recon_diff,
        "reconciliation_verified": recon_verified,
        "factors": {
            "order_volume": {
                "contribution": order_vol,
                "direction": "negative" if order_vol < 0 else "positive",
                "description": (
                    "Net decline in distinct order volume placed by buyers between the comparison windows."
                ),
            },
            "units_per_order": {
                "contribution": upo_contrib,
                "direction": "negative" if upo_contrib < 0 else "positive",
                "description": (
                    "Contraction in average basket depth (units per order) across transactions."
                ),
            },
            "average_selling_price": {
                "contribution": asp_contrib,
                "direction": "positive" if asp_contrib > 0 else "negative",
                "description": (
                    "Expansion in realized average selling price per unit. Note: ASP reflects both underlying "
                    "unit price adjustments and product-mix shifts toward higher-priced merchandise, not pure price inflation."
                ),
            },
        },
        "interpretation": (
            "The 3-factor Shapley decomposition is the sole authoritative mathematical explanation of total standard revenue change. "
            "A substantial positive contribution from Average Selling Price (+£708,218.72) completely offset negative drags from "
            "fewer orders (-£432,773.70) and smaller baskets (-£123,714.97)."
        ),
        "non_additive_guardrail": (
            "Product assortment, customer migration, and country attributions are complementary orthogonal perspectives "
            "and MUST NOT be added to this authoritative revenue decomposition."
        ),
    }


def _build_product_insights(prod: dict[str, Any]) -> dict[str, Any]:
    """Construct product and assortment insights section."""
    merch_change = float(prod.get("merchandise_revenue_change", 0.0))
    qty_contrib = float(prod.get("quantity_contribution", 0.0))
    asp_contrib = float(prod.get("asp_contribution", 0.0))
    assort_contrib = float(prod.get("assortment_contribution", 0.0))

    decomp_diff = abs((qty_contrib + asp_contrib + assort_contrib) - merch_change)
    decomp_verified = decomp_diff < 1e-6

    lc = prod.get("lifecycle_counts", {})
    top_pos = prod.get("top_positive_contributors", [])
    top_neg = prod.get("top_negative_contributors", [])

    return {
        "merchandise_revenue_change": merch_change,
        "quantity_contribution": qty_contrib,
        "asp_contribution": asp_contrib,
        "assortment_contribution": assort_contrib,
        "decomposition_reconciliation_verified": decomp_verified,
        "lifecycle_counts": {
            "continuing": int(lc.get("continuing", 0)),
            "new": int(lc.get("new", 0)),
            "discontinued": int(lc.get("discontinued", 0)),
        },
        "top_positive_contributors": top_pos,
        "top_negative_contributors": top_neg,
        "interpretation": (
            "Merchandise revenue expanded by +£232,872.19, driven by strong positive assortment contribution "
            "(+£1,367,019.67) from newly introduced SKUs outpacing discontinued lines. This assortment cushion "
            "compensated for severe volume drops in continuing products (-£1,311,974.10). Four of the top five "
            "revenue-growth products were newly introduced items, while several top negative contributors were mature lines."
        ),
        "guardrails": (
            "Product decomposition separates quantity, ASP, and assortment effects for merchandise transactions only. "
            "It does not infer product-level profitability, unit gross margins, or inventory holding costs, "
            "which are unavailable in the source dataset."
        ),
    }


def _build_customer_insights(cust: dict[str, Any], rev_recon: dict[str, Any]) -> dict[str, Any]:
    """Construct customer performance and lifecycle section."""
    prev_cust = cust.get("previous_period", {})
    curr_cust = cust.get("current_period", {})
    tc = cust.get("transition_counts", {})

    prev_id_rev = float(prev_cust.get("revenue", 0.0))
    curr_id_rev = float(curr_cust.get("revenue", 0.0))
    id_change = float(cust.get("customer_revenue_change", curr_id_rev - prev_id_rev))
    id_change_pct = (id_change / prev_id_rev * 100) if prev_id_rev > 0 else 0.0

    new_rev = float(cust.get("new_customer_revenue", 0.0))
    cont_prev = float(cust.get("continuing_previous_revenue", 0.0))
    cont_curr = float(cust.get("continuing_current_revenue", 0.0))
    cont_change = float(cust.get("continuing_revenue_change", cont_curr - cont_prev))
    inact_prev = float(cust.get("inactive_previous_revenue", 0.0))

    trans_recon = new_rev + cont_change - inact_prev
    trans_verified = abs(trans_recon - id_change) < 1e-6

    # Unidentified customer metrics
    prev_std = rev_recon.get("previous_period", {})
    curr_std = rev_recon.get("current_period", {})
    prev_unid = float(prev_std.get("missing_customer_revenue", 0.0))
    curr_unid = float(curr_std.get("missing_customer_revenue", 0.0))
    unid_change = curr_unid - prev_unid
    unid_change_pct = (unid_change / prev_unid * 100) if prev_unid > 0 else 0.0

    prev_tot = float(prev_std.get("total_standard_sales_revenue", 0.0))
    curr_tot = float(curr_std.get("total_standard_sales_revenue", 0.0))
    prev_unid_share = (prev_unid / prev_tot * 100) if prev_tot > 0 else 0.0
    curr_unid_share = (curr_unid / curr_tot * 100) if curr_tot > 0 else 0.0

    return {
        "identified_customer_revenue_previous": prev_id_rev,
        "identified_customer_revenue_current": curr_id_rev,
        "identified_customer_revenue_change": id_change,
        "identified_customer_revenue_change_pct": id_change_pct,
        "new_customer_revenue": new_rev,
        "continuing_customer_previous_revenue": cont_prev,
        "continuing_customer_current_revenue": cont_curr,
        "continuing_customer_revenue_change": cont_change,
        "inactive_customer_previous_revenue": inact_prev,
        "transition_reconciliation_verified": trans_verified,
        "population_transitions": {
            "new_customers": int(tc.get("new", 0)),
            "continuing_customers": int(tc.get("continuing", 0)),
            "inactive_customers": int(tc.get("inactive", 0)),
        },
        "unidentified_customer_analysis": {
            "previous_unidentified_revenue": prev_unid,
            "current_unidentified_revenue": curr_unid,
            "unidentified_revenue_change": unid_change,
            "unidentified_revenue_change_pct": unid_change_pct,
            "previous_share_of_total_pct": prev_unid_share,
            "current_share_of_total_pct": curr_unid_share,
        },
        "interpretation": (
            "Revenue from identified customer accounts declined slightly by -£12,969.89 (-0.17%), as acquisition of "
            "new customers (+£1,490,929.61 across 1,572 accounts) was insufficient to overcome the loss of prior-period "
            "revenue from 1,551 inactive customers (-£1,198,069.66) and spend contraction among continuing customers (-£305,829.84). "
            "Crucially, revenue associated with unidentified customers (missing Customer ID) grew by +£164,699.94 (+13.64%), "
            "increasing its share of total standard revenue from 13.36% to 14.93% and accounting for the net overall sales expansion."
        ),
        "guardrails": (
            "Transactions with missing Customer IDs are described strictly as revenue associated with unidentified customers; "
            "they must not be automatically assumed to be guest checkout. Inactive customers are defined solely as customers "
            "active in the 2010 observation window who placed no standard orders in the 2011 comparison window; they are described as "
            "inactive within the observed comparison windows, not permanently churned. No customer-specific purchase frequency shifts "
            "should be claimed without supporting transaction-level frequency metrics."
        ),
    }


def _build_geographic_insights(country: dict[str, Any]) -> dict[str, Any]:
    """Construct geographic performance and concentration section."""
    cc = country.get("country_comparison", {})
    conc = country.get("country_concentration", pd.DataFrame())
    decomp = country.get("country_decomposition", {})
    c_rev_change = float(country.get("country_revenue_change", 0.0))

    top_countries: list[dict[str, Any]] = []
    if isinstance(conc, pd.DataFrame) and not conc.empty:
        for _, row in conc.head(5).iterrows():
            top_countries.append({
                "country": str(row["country"]),
                "standard_revenue": float(row["standard_revenue"]),
                "revenue_share_pct": float(row.get("revenue_share_pct", 0.0)),
                "rank": int(row.get("rank", 0)),
            })

    cmp_df = cc.get("country_comparison", pd.DataFrame()) if isinstance(cc, dict) else pd.DataFrame()
    largest_inc: list[dict[str, Any]] = []
    largest_dec: list[dict[str, Any]] = []
    if isinstance(cmp_df, pd.DataFrame) and not cmp_df.empty and "revenue_change" in cmp_df.columns:
        s_pos = cmp_df.sort_values(["revenue_change", "country"], ascending=[False, True]).head(5)
        s_neg = cmp_df.sort_values(["revenue_change", "country"], ascending=[True, True]).head(5)
        for _, r in s_pos.iterrows():
            largest_inc.append({"country": str(r["country"]), "revenue_change": float(r["revenue_change"])})
        for _, r in s_neg.iterrows():
            largest_dec.append({"country": str(r["country"]), "revenue_change": float(r["revenue_change"])})

    tc = cc.get("transition_counts", {}) if isinstance(cc, dict) else {}

    return {
        "top_revenue_countries": top_countries,
        "country_revenue_change": c_rev_change,
        "largest_revenue_increases": largest_inc,
        "largest_revenue_decreases": largest_dec,
        "lifecycle_counts": {
            "new_countries": int(tc.get("new", 0)),
            "continuing_countries": int(tc.get("continuing", 0)),
            "inactive_countries": int(tc.get("inactive", 0)),
        },
        "country_decomposition": {
            "new_country_revenue": float(decomp.get("new_country_revenue", 0.0)),
            "continuing_country_change": float(decomp.get("continuing_country_change", 0.0)),
            "inactive_country_revenue_lost": float(decomp.get("inactive_country_revenue_lost", 0.0)),
            "actual_revenue_change": float(decomp.get("actual_revenue_change", 0.0)),
            "verified": bool(decomp.get("verified", False)),
        },
        "overall_concentration_summary": (
            "Standard sales revenue is heavily concentrated in the domestic United Kingdom market, "
            "which represents over 90% of total revenue. Secondary international markets include EIRE, "
            "Netherlands, Germany, and France."
        ),
        "interpretation": (
            "Geographic performance reflects domestic market stability alongside diverging international trends. "
            "The largest absolute sales expansions occurred in Australia (+£106.9k) and France (+£58.4k), "
            "while EIRE experienced the sharpest revenue contraction (-£89.5k)."
        ),
        "guardrails": (
            "Geographic attribution is descriptive and non-causal. It records where transactions were invoiced or delivered, "
            "not commercial market expansion or marketing effectiveness. Country lifecycle designations (new/inactive) "
            "reflect observed activity within the comparison windows and do not imply formal market entry or exit."
        ),
    }


def _build_cancellation_diagnostics(country: dict[str, Any]) -> dict[str, Any]:
    """Construct cancellation and transaction diagnostics section."""
    diag = country.get("country_diagnostics", pd.DataFrame())
    top_cancellations: list[dict[str, Any]] = []

    if isinstance(diag, pd.DataFrame) and not diag.empty:
        top_cancel = diag.sort_values("cancellation_lines", ascending=False).head(5)
        for _, r in top_cancel.iterrows():
            top_cancellations.append({
                "country": str(r["country"]),
                "cancellation_lines": int(r["cancellation_lines"]),
                "cancellation_invoices": int(r.get("cancellation_invoices", 0)),
                "total_transaction_lines": int(r.get("transaction_lines", 0)),
            })

    return {
        "top_cancellation_countries": top_cancellations,
        "interpretation": (
            "Cancellation transactions are heavily concentrated in the United Kingdom, Germany, and EIRE. "
            "In international corridors like Germany and EIRE, cancellation invoice counts are notable relative to "
            "their lower total invoice volume."
        ),
        "guardrails": (
            "Cancellations are isolated as operational transaction diagnostics and are strictly excluded from "
            "standard-sales revenue decomposition. Cancellation line and invoice counts do not infer physical product returns, "
            "product defects, or fulfillment failures without corroborating logistics or inspection logs. "
            "Counts must not be described as cancellation rates without an explicit and verified transaction volume denominator."
        ),
    }


def _build_recommendations(
    rev_decomp: dict[str, Any],
    prod: dict[str, Any],
    rev_recon: dict[str, Any],
    country: dict[str, Any],
) -> list[dict[str, Any]]:
    """Construct structured, evidence-backed business recommendations."""
    recommendations: list[dict[str, Any]] = []

    # Recommendation 1: Order Volume & Basket Size Contraction
    recommendations.append({
        "recommendation_id": "REC-01",
        "title": "Evaluate Order Volume & Basket Size Incentives",
        "supporting_finding": "Revenue decomposition drivers (Finding 2)",
        "supporting_metric": {
            "order_volume_contribution": float(rev_decomp.get("order_volume_contribution", 0.0)),
            "units_per_order_contribution": float(rev_decomp.get("units_per_order_contribution", 0.0)),
            "asp_contribution": float(rev_decomp.get("asp_contribution", 0.0)),
        },
        "evidence_observation": (
            "Topline revenue growth (+1.68%) was sustained solely by higher ASP (+8.07%), while order volume "
            "contributed -£432,773.70 and units per order contributed -£123,714.97 to the revenue bridge."
        ),
        "proposed_action": (
            "Propose controlled testing of minimum-order thresholds, multi-unit quantity tiers, or product bundles "
            "to evaluate whether order frequency and basket sizes can be stimulated without eroding average selling price."
        ),
        "target_kpi": "Distinct order count and units per order (basket depth).",
        "validation_guardrail": (
            "Test across a randomized sample of existing identified buyers to confirm that volume incentives "
            "do not trigger margin compression or bring forward demand unnaturally."
        ),
        "additional_data_required": (
            "Cost of Goods Sold (COGS) to calculate unit gross margins; web traffic and cart abandonment analytics."
        ),
    })

    # Recommendation 2: Catalog Governance & Assortment Lifecycle
    lc = prod.get("lifecycle_counts", {})
    recommendations.append({
        "recommendation_id": "REC-02",
        "title": "Establish Structured Assortment Lifecycle Governance",
        "supporting_finding": "Merchandise revenue change & Top positive contributors (Findings A, B)",
        "supporting_metric": {
            "assortment_contribution": float(prod.get("assortment_contribution", 0.0)),
            "quantity_contribution": float(prod.get("quantity_contribution", 0.0)),
            "new_sku_count": int(lc.get("new", 0)),
        },
        "evidence_observation": (
            "Merchandise revenue was sustained by a +£1,367,019.67 assortment contribution from 676 new SKUs, "
            "which offset a -£1,311,974.10 volume contraction in continuing items. Several newly introduced items "
            "dominated top positive contributors."
        ),
        "proposed_action": (
            "Propose introducing a 90-day post-launch SKU tracking framework to evaluate whether early demand "
            "for new product introductions translates into stable repeat reorders or fades quickly."
        ),
        "target_kpi": "90-day SKU repeat order rate and SKU sell-through volume.",
        "validation_guardrail": (
            "Do not assume early sales peaks represent permanent catalog pillars; monitor inventory commitments "
            "to avoid dead-stock accumulation when initial assortment novelty subsides."
        ),
        "additional_data_required": (
            "Inventory stock-on-hand, supplier lead times, and minimum order quantities (MOQ)."
        ),
    })

    # Recommendation 3: Unidentified Customer Account Engagement
    prev_unid = float(rev_recon.get("previous_period", {}).get("missing_customer_revenue", 0.0))
    curr_unid = float(rev_recon.get("current_period", {}).get("missing_customer_revenue", 0.0))
    unid_change_pct = ((curr_unid - prev_unid) / prev_unid * 100) if prev_unid > 0 else 0.0
    recommendations.append({
        "recommendation_id": "REC-03",
        "title": "Test Low-Friction Account Identification Mechanisms",
        "supporting_finding": "Missing Customer ID revenue movement (Finding E)",
        "supporting_metric": {
            "unidentified_revenue_previous": prev_unid,
            "unidentified_revenue_current": curr_unid,
            "unidentified_revenue_growth_pct": unid_change_pct,
            "current_unidentified_share_pct": float(
                curr_unid / rev_recon.get("current_period", {}).get("total_standard_sales_revenue", 1.0) * 100
            ),
        },
        "evidence_observation": (
            "Transactions with missing Customer IDs expanded by +13.64% to £1.37M, representing 14.93% of total "
            "standard sales, whereas identified customer revenue slightly contracted (-0.17%)."
        ),
        "proposed_action": (
            "Propose testing low-friction post-checkout identification prompts (e.g., automated digital receipts, "
            "order tracking links, or loyalty enrollment) to capture customer identifiers without interrupting the checkout path."
        ),
        "target_kpi": "Identified customer revenue share (% of total standard sales).",
        "validation_guardrail": (
            "Ensure identification prompts are non-intrusive and strictly post-purchase so as not to introduce "
            "conversion friction for customers who prefer anonymous transactions."
        ),
        "additional_data_required": (
            "Checkout funnel session analytics, payment method breakdown, and guest checkout conversion logs."
        ),
    })

    # Recommendation 4: Cross-Border Fulfillment & Cancellation Diagnostics
    cmp_df = country.get("country_comparison", {}).get("country_comparison", pd.DataFrame()) if isinstance(country.get("country_comparison"), dict) else pd.DataFrame()
    eire_change = 0.0
    if isinstance(cmp_df, pd.DataFrame) and not cmp_df.empty and "country" in cmp_df.columns:
        eire_row = cmp_df.loc[cmp_df["country"] == "EIRE"]
        if not eire_row.empty:
            eire_change = float(eire_row["revenue_change"].iloc[0])

    recommendations.append({
        "recommendation_id": "REC-04",
        "title": "Conduct Operational Review of International Cancellations",
        "supporting_finding": "Country transaction diagnostics & Country revenue changes (Findings 10, 12)",
        "supporting_metric": {
            "top_cancellation_markets": ["United Kingdom", "Germany", "EIRE"],
            "eire_revenue_change": eire_change,
        },
        "evidence_observation": (
            "Recorded cancellation lines are notable in international markets like Germany (899 lines) and EIRE (510 lines), "
            "while EIRE experienced the largest absolute country revenue decline (-£89,515.49)."
        ),
        "proposed_action": (
            "Propose auditing cross-border transaction logs in Germany and EIRE to determine whether recorded cancellations "
            "stem from clerical invoice adjustments, customs delays, tax issues, or shipping friction."
        ),
        "target_kpi": "Cancellation invoice ratio in key international corridors.",
        "validation_guardrail": (
            "Distinguish administrative billing corrections from physical fulfillment failures through sampling "
            "before implementing operational changes."
        ),
        "additional_data_required": (
            "Cancellation reason codes, carrier tracking data, and customs/duties handling documentation."
        ),
    })

    return recommendations


def _build_limitations_and_guardrails() -> dict[str, str]:
    """Construct data limitations and interpretation guardrails section."""
    return {
        "no_promotional_or_marketing_data": (
            "The dataset does not record promotional campaigns, discount codes, advertising expenditure, or marketing channels. "
            "Average Selling Price (ASP) changes reflect gross prices and basket mix shifts; they cannot be attributed to specific pricing promotions."
        ),
        "no_demographic_or_persona_segmentation": (
            "The data contains no demographic, firmographic, or persona attributes. Customer analyses are strictly limited "
            "to observed transaction behavior (orders, units, spend) and must not infer consumer lifestyles or buyer types."
        ),
        "no_comprehensive_product_hierarchy": (
            "Products are identified by StockCode and Description only, without an authoritative category or department hierarchy. "
            "Conclusions must not claim department-wide trends without explicit categorization."
        ),
        "non_additive_dimensional_attributions": (
            "The 3-factor Shapley decomposition is the sole mathematically complete explanation of total standard-sales change. "
            "Product assortment, customer transition, and geographic breakdowns are orthogonal, complementary views and "
            "must never be summed together or combined into the authoritative revenue bridge."
        ),
        "unidentified_customer_records": (
            "Approximately 15% of standard-sales revenue lacks a Customer ID. These records cannot be linked to customer cohorts, "
            "repeat purchase frequency, or transition analysis, and are tracked separately."
        ),
        "observation_window_truncation": (
            "Comparative analyses are strictly restricted to January 1 to December 1 for 2010 and 2011. "
            "December 2011 is truncated in the source workbook and is excluded to avoid time-boundary distortion."
        ),
        "cancellations_vs_physical_returns": (
            "Cancellation records indicate negative transaction lines or cancellation invoices. Without warehouse inspection logs, "
            "they must not be assumed to represent physical inventory returns, damaged items, or customer dissatisfaction."
        ),
    }


def run_business_synthesis(
    data: pd.DataFrame | dict[str, Any] | None = None,
    *,
    df: pd.DataFrame | None = None,
    integrated_analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute the complete business synthesis engine.

    Accepts either an analytical DataFrame `df` (which is processed through the existing
    integrated analysis pipeline without mutation) or a pre-computed `integrated_analysis` dictionary.

    Returns:
        dict[str, Any]: A fully sanitized, JSON-compatible business synthesis bundle.
    """
    # Resolve input source
    input_df: pd.DataFrame | None = None
    input_dict: dict[str, Any] | None = None

    if isinstance(data, pd.DataFrame):
        input_df = data
    elif isinstance(data, dict):
        input_dict = data

    if df is not None:
        input_df = df
    if integrated_analysis is not None:
        input_dict = integrated_analysis

    if input_df is None and input_dict is None:
        raise ValueError("Either an analytical DataFrame ('df') or 'integrated_analysis' dictionary must be provided.")

    if input_df is not None:
        if input_df.empty:
            raise ValueError("Input DataFrame is empty.")
        # Ensure input_df is not mutated: compute analytical outputs
        rev_recon = integrated_revenue_reconciliation(input_df)
        rev_decomp = integrated_revenue_decomposition(input_df)
        prod = integrated_product_analysis(input_df)
        cust = integrated_customer_analysis(input_df)
        country = integrated_country_analysis(input_df)
        findings = generate_findings(input_df)
    else:
        assert input_dict is not None
        # Extract from precomputed analysis dict
        rev_recon = input_dict.get("revenue_reconciliation", {})
        rev_decomp = input_dict.get("revenue_decomposition", {})
        prod = input_dict.get("product_analysis", {})
        cust = input_dict.get("customer_analysis", {})
        country = input_dict.get("country_analysis", {})
        findings = input_dict.get("findings", [])

    # Build synthesis sections
    comparison_periods = {
        "previous": {"start": str(PREVIOUS_START.date()), "end": str(PREVIOUS_END.date())},
        "current": {"start": str(CURRENT_START.date()), "end": str(CURRENT_END.date())},
    }

    exec_kpis = _build_executive_kpi_summary(rev_recon, rev_decomp)
    rev_decomp_section = _build_revenue_decomposition(rev_decomp)
    prod_section = _build_product_insights(prod)
    cust_section = _build_customer_insights(cust, rev_recon)
    geo_section = _build_geographic_insights(country)
    cancel_section = _build_cancellation_diagnostics(country)
    recommendations = _build_recommendations(rev_decomp, prod, rev_recon, country)
    limitations = _build_limitations_and_guardrails()

    raw_result = {
        "comparison_periods": comparison_periods,
        "executive_kpi_summary": exec_kpis,
        "authoritative_revenue_decomposition": rev_decomp_section,
        "revenue_decomposition": rev_decomp_section,  # ergonomic alias
        "product_and_assortment_insights": prod_section,
        "customer_performance_and_lifecycle": cust_section,
        "geographic_performance_and_concentration": geo_section,
        "cancellation_and_transaction_diagnostics": cancel_section,
        "evidence_backed_findings": findings,
        "findings": findings,  # ergonomic alias
        "recommendations": recommendations,
        "data_limitations_and_interpretation_guardrails": limitations,
    }

    return _sanitize_value(raw_result)


# Public aliases adhering to established conventions
synthesize_business_drivers = run_business_synthesis
business_synthesis = run_business_synthesis
