"""Product-level merchandise analysis for the Online Retail II analytical dataset.

This module provides evidence-based investigation of product-level merchandise
revenue changes between comparison periods. All calculations use merchandise-
specific fields from the analytical fact table.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Required columns for product analysis
REQUIRED_COLUMNS = {
    "Invoice",
    "StockCode",
    "Description",
    "InvoiceDate",
    "is_merchandise_sale",
    "merchandise_sales_value",
    "merchandise_quantity",
}

# Default comparison periods (Jan-Nov 2010 vs Jan-Nov 2011)
DEFAULT_PREVIOUS_START = pd.Timestamp("2010-01-01")
DEFAULT_PREVIOUS_END = pd.Timestamp("2010-12-01")
DEFAULT_CURRENT_START = pd.Timestamp("2011-01-01")
DEFAULT_CURRENT_END = pd.Timestamp("2011-12-01")

# Numerical tolerance for reconciliation
RECONCILIATION_RTOL = 1e-9
RECONCILIATION_ATOL = 1e-8


def _validate_product_data(df: pd.DataFrame) -> None:
    """Validate the analytical DataFrame for product analysis.

    Args:
        df: Input DataFrame from the analytical pipeline.

    Raises:
        TypeError: If input is not a DataFrame or required columns have
            incorrect dtypes.
        ValueError: If required columns are missing, contain non-finite
            values, negative merchandise values, or missing keys in
            eligible records.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        # Allow empty DataFrame but with correct schema
        missing = REQUIRED_COLUMNS.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {sorted(missing)}")
        return

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    # Validate boolean eligibility flag - must be boolean, not nullable with NA
    if not pd.api.types.is_bool_dtype(df["is_merchandise_sale"]):
        raise ValueError("'is_merchandise_sale' must have boolean dtype.")

    # Check for missing values in is_merchandise_sale (including pd.NA in nullable boolean)
    if df["is_merchandise_sale"].isna().any():
        raise ValueError("'is_merchandise_sale' contains missing values.")

    # Validate numeric merchandise fields
    for column in ("merchandise_sales_value", "merchandise_quantity"):
        if not (pd.api.types.is_numeric_dtype(df[column]) or
                isinstance(df[column].dtype, pd.Float64Dtype) or
                isinstance(df[column].dtype, pd.Int64Dtype)):
            raise ValueError(f"'{column}' must be numeric.")

    # Validate missing values in eligible merchandise records
    eligible = df.loc[df["is_merchandise_sale"]]
    for column in ("merchandise_sales_value", "merchandise_quantity"):
        if eligible[column].isna().any():
            raise ValueError(
                f"'{column}' contains missing values in eligible records."
            )

    # Validate non-finite values in eligible merchandise records
    for column in ("merchandise_sales_value", "merchandise_quantity"):
        values = eligible[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(
                f"'{column}' contains non-finite values in eligible records."
            )

    # Reject negative merchandise quantities or revenue for eligible sales
    # (Per transformation definitions, merchandise sales have positive qty and price)
    if not eligible.empty:
        if (eligible["merchandise_quantity"] < 0).any():
            raise ValueError(
                "Eligible merchandise quantities must not be negative."
            )
        # Require strictly positive merchandise_quantity for eligible records
        if (eligible["merchandise_quantity"] == 0).any():
            raise ValueError(
                "Eligible merchandise quantities must be strictly positive."
            )
        if (eligible["merchandise_sales_value"] < 0).any():
            raise ValueError(
                "Eligible merchandise sales values must not be negative."
            )

    # Reject missing StockCode or Invoice in eligible records
    if eligible["StockCode"].isna().any():
        raise ValueError("Eligible merchandise records contain missing StockCode.")
    if eligible["Invoice"].isna().any():
        raise ValueError("Eligible merchandise records contain missing Invoice.")

    # Validate InvoiceDate for eligible records
    if not pd.api.types.is_datetime64_any_dtype(df["InvoiceDate"]):
        raise ValueError("'InvoiceDate' must be datetime64 dtype.")
    if eligible["InvoiceDate"].isna().any():
        raise ValueError("Eligible merchandise records contain missing InvoiceDate.")


def _filter_merchandise(
    df: pd.DataFrame,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Filter to merchandise-eligible records with optional date bounds.

    Args:
        df: Analytical DataFrame.
        start_date: Inclusive start date for filtering (timezone-naive).
        end_date: Exclusive end date for filtering (timezone-naive).

    Returns:
        Filtered DataFrame containing only merchandise-eligible records.

    Raises:
        ValueError: If date bounds are timezone-aware but InvoiceDate is timezone-naive.
    """
    _validate_product_data(df)

    # Validate timezone compatibility with InvoiceDate
    invoice_tz = getattr(df["InvoiceDate"].dtype, "tz", None)
    for bound_name, bound_val in (("start_date", start_date), ("end_date", end_date)):
        if bound_val is not None:
            bound_tz = getattr(bound_val, "tz", None)
            if bound_tz is not None and invoice_tz is None:
                raise ValueError(
                    f"{bound_name} is timezone-aware but dataset InvoiceDate is timezone-naive. "
                    "Use timezone-naive date boundaries for this dataset."
                )
            if bound_tz is None and invoice_tz is not None:
                raise ValueError(
                    f"{bound_name} is timezone-naive but dataset InvoiceDate is timezone-aware. "
                    "Use timezone-aware date boundaries matching the dataset timezone."
                )
            if bound_tz is not None and invoice_tz is not None and bound_tz != invoice_tz:
                raise ValueError(
                    f"{bound_name} timezone ({bound_tz}) does not match "
                    f"InvoiceDate timezone ({invoice_tz})."
                )

    result = df.loc[df["is_merchandise_sale"]].copy()

    if start_date is not None:
        result = result.loc[result["InvoiceDate"] >= start_date]
    if end_date is not None:
        result = result.loc[result["InvoiceDate"] < end_date]

    return result


def _get_representative_description(group: pd.Series) -> str:
    """Get a deterministic representative description for a StockCode group.

    Uses the most frequent non-null description; ties broken alphabetically.
    Falls back to empty string if all descriptions are missing.

    Args:
        group: Series of descriptions for a single StockCode.

    Returns:
        Representative description string.
    """
    descriptions = group.dropna()
    if descriptions.empty:
        return ""

    # Get value counts, sort by count desc then alphabetically
    vc = descriptions.value_counts()
    max_count = vc.iloc[0]
    candidates = vc[vc == max_count].index.tolist()
    return sorted(candidates)[0]


def _calculate_weighted_asp(revenue: float, units: float) -> float:
    """Calculate weighted average selling price.

    Args:
        revenue: Total merchandise revenue.
        units: Total merchandise units.

    Returns:
        Weighted ASP (revenue / units). Returns 0.0 if units > 0 and revenue == 0.
        Returns NaN if units == 0.
    """
    if units == 0:
        return np.nan
    if revenue == 0:
        return 0.0
    return float(revenue / units)


def _validate_positive_integer(n: int, param_name: str = "n") -> None:
    """Validate that n is a positive integer.

    Accepts Python int and NumPy integer types. Rejects booleans, floats,
    non-integers, zero, and negative values.
    """
    # Reject booleans explicitly (bool is subclass of int in Python)
    if isinstance(n, bool):
        raise ValueError(f"'{param_name}' must be a positive integer, not boolean.")

    # Accept Python int and NumPy integer types
    if not isinstance(n, (int, np.integer)):
        raise ValueError(f"'{param_name}' must be a positive integer.")

    if n <= 0:
        raise ValueError(f"'{param_name}' must be a positive integer.")


def _validate_date_bounds(
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
    param_prefix: str = "",
) -> None:
    """Validate that start_date precedes end_date when both are provided.

    Raises:
        ValueError: If start_date >= end_date, if either date is NaT, or if
            timezone-aware and timezone-naive timestamps are compared.
    """
    # Explicitly reject pd.NaT for either boundary
    if start_date is not None and pd.isna(start_date):
        raise ValueError(f"{param_prefix}start_date cannot be NaT.")
    if end_date is not None and pd.isna(end_date):
        raise ValueError(f"{param_prefix}end_date cannot be NaT.")

    if start_date is not None and end_date is not None:
        # Check for timezone compatibility
        start_tz = getattr(start_date, "tz", None)
        end_tz = getattr(end_date, "tz", None)

        if start_tz is not None and end_tz is None:
            raise ValueError(
                f"{param_prefix}start_date is timezone-aware but end_date is timezone-naive. "
                "Both must be either timezone-aware (same tz) or timezone-naive."
            )
        if start_tz is None and end_tz is not None:
            raise ValueError(
                f"{param_prefix}end_date is timezone-aware but start_date is timezone-naive. "
                "Both must be either timezone-aware (same tz) or timezone-naive."
            )
        if start_tz is not None and end_tz is not None and start_tz != end_tz:
            raise ValueError(
                f"{param_prefix}start_date and end_date have different timezones "
                f"({start_tz} vs {end_tz}). Both must have the same timezone."
            )

        if not start_date < end_date:
            raise ValueError(
                f"{param_prefix}start_date must precede end_date."
            )


def top_products(
    df: pd.DataFrame,
    n: int = 10,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Identify top merchandise products by revenue.

    Args:
        df: Prepared analytical DataFrame.
        n: Number of top products to return (positive integer).
        start_date: Inclusive start date for period filtering.
        end_date: Exclusive end date for period filtering.

    Returns:
        DataFrame with columns:
        - StockCode
        - Description (representative)
        - merchandise_revenue
        - merchandise_units
        - distinct_orders
        - merchandise_sale_lines
        - weighted_average_selling_price
        - revenue_share_pct

        Sorted by merchandise_revenue descending. Empty DataFrame with
        correct schema if no eligible records.
    """
    _validate_positive_integer(n, "n")

    if isinstance(start_date, str):
        start_date = pd.Timestamp(start_date)
    if isinstance(end_date, str):
        end_date = pd.Timestamp(end_date)

    _validate_date_bounds(start_date, end_date)

    merchandise = _filter_merchandise(df, start_date, end_date)

    if merchandise.empty:
        return pd.DataFrame(
            columns=[
                "StockCode",
                "Description",
                "merchandise_revenue",
                "merchandise_units",
                "distinct_orders",
                "merchandise_sale_lines",
                "weighted_average_selling_price",
                "revenue_share_pct",
            ]
        )

    # Aggregate by StockCode
    agg = (
        merchandise.groupby("StockCode")
        .agg(
            merchandise_revenue=("merchandise_sales_value", "sum"),
            merchandise_units=("merchandise_quantity", "sum"),
            distinct_orders=("Invoice", "nunique"),
            merchandise_sale_lines=("Invoice", "size"),
            Description=("Description", _get_representative_description),
        )
        .reset_index()
    )

    # Calculate weighted ASP
    agg["weighted_average_selling_price"] = agg.apply(
        lambda row: _calculate_weighted_asp(
            row["merchandise_revenue"], row["merchandise_units"]
        ),
        axis=1,
    )

    # Calculate revenue share
    total_revenue = agg["merchandise_revenue"].sum()
    if total_revenue > 0:
        agg["revenue_share_pct"] = (
            agg["merchandise_revenue"] / total_revenue * 100
        )
    else:
        agg["revenue_share_pct"] = 0.0

    # Sort and select top n: revenue descending, StockCode ascending for deterministic tie-breaking
    agg = agg.sort_values(["merchandise_revenue", "StockCode"], ascending=[False, True]).head(n)

    return agg.reset_index(drop=True)


def product_sales_trends(
    df: pd.DataFrame,
    period: str = "M",
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Produce period-level merchandise performance by StockCode.

    Args:
        df: Prepared analytical DataFrame.
        period: Pandas period frequency. Supported: 'M' (monthly),
            'Q' (quarterly), 'W' (weekly), 'D' (daily).
            Note: pandas Period uses 'M'/'Q' aliases; 'ME'/'QE' are for resample.
        start_date: Inclusive start date for filtering.
        end_date: Exclusive end date for filtering.

    Returns:
        DataFrame with columns:
        - sales_period (period start timestamp)
        - StockCode
        - Description (representative)
        - merchandise_revenue
        - merchandise_units
        - distinct_orders
        - merchandise_sale_lines
        - weighted_average_selling_price

        Sorted by sales_period then StockCode. Empty DataFrame with
        correct schema if no eligible records.
    """
    # pandas Period uses 'M'/'Q' aliases (not 'ME'/'QE' which are for resample)
    # Accept both old and new style aliases for convenience
    period_map = {
        "ME": "M",   # Month end -> Period uses M
        "QE": "Q",   # Quarter end -> Period uses Q
        "M": "M",    # Month
        "Q": "Q",    # Quarter
        "W": "W",    # Week
        "D": "D",    # Day
    }
    period_normalized = period_map.get(period, period)

    if isinstance(start_date, str):
        start_date = pd.Timestamp(start_date)
    if isinstance(end_date, str):
        end_date = pd.Timestamp(end_date)

    _validate_date_bounds(start_date, end_date)

    merchandise = _filter_merchandise(df, start_date, end_date)

    if merchandise.empty:
        return pd.DataFrame(
            columns=[
                "sales_period",
                "StockCode",
                "Description",
                "merchandise_revenue",
                "merchandise_units",
                "distinct_orders",
                "merchandise_sale_lines",
                "weighted_average_selling_price",
            ]
        )

    result = merchandise.copy()
    result["sales_period"] = (
        pd.to_datetime(result["InvoiceDate"])
        .dt.to_period(period_normalized)
        .dt.to_timestamp()
    )

    grouped = (
        result.groupby(["sales_period", "StockCode"])
        .agg(
            merchandise_revenue=("merchandise_sales_value", "sum"),
            merchandise_units=("merchandise_quantity", "sum"),
            distinct_orders=("Invoice", "nunique"),
            merchandise_sale_lines=("Invoice", "size"),
            Description=("Description", _get_representative_description),
        )
        .reset_index()
    )

    grouped["weighted_average_selling_price"] = grouped.apply(
        lambda row: _calculate_weighted_asp(
            row["merchandise_revenue"], row["merchandise_units"]
        ),
        axis=1,
    )

    grouped = grouped.sort_values(["sales_period", "StockCode"])

    return grouped.reset_index(drop=True)


def compare_product_performance(
    df: pd.DataFrame,
    previous_start: pd.Timestamp | str | None = None,
    previous_end: pd.Timestamp | str | None = None,
    current_start: pd.Timestamp | str | None = None,
    current_end: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Compare product merchandise performance between two date ranges.

    Args:
        df: Prepared analytical DataFrame.
        previous_start: Inclusive start of previous period.
            Default: 2010-01-01.
        previous_end: Exclusive end of previous period.
            Default: 2010-12-01.
        current_start: Inclusive start of current period.
            Default: 2011-01-01.
        current_end: Exclusive end of current period.
            Default: 2011-12-01.

    Returns:
        DataFrame with columns for each period and derived metrics:
        - StockCode
        - Description
        - product_status ('continuing', 'new', 'discontinued')
        - prev_merchandise_revenue, curr_merchandise_revenue
        - prev_merchandise_units, curr_merchandise_units
        - prev_distinct_orders, curr_distinct_orders
        - prev_merchandise_sale_lines, curr_merchandise_sale_lines
        - prev_weighted_asp, curr_weighted_asp
        - revenue_change, revenue_growth_pct
        - units_change, units_growth_pct
        - asp_change, asp_growth_pct

        Sorted by absolute revenue_change descending.
    """
    # Set defaults
    if previous_start is None:
        previous_start = DEFAULT_PREVIOUS_START
    if previous_end is None:
        previous_end = DEFAULT_PREVIOUS_END
    if current_start is None:
        current_start = DEFAULT_CURRENT_START
    if current_end is None:
        current_end = DEFAULT_CURRENT_END

    if isinstance(previous_start, str):
        previous_start = pd.Timestamp(previous_start)
    if isinstance(previous_end, str):
        previous_end = pd.Timestamp(previous_end)
    if isinstance(current_start, str):
        current_start = pd.Timestamp(current_start)
    if isinstance(current_end, str):
        current_end = pd.Timestamp(current_end)

    _validate_date_bounds(previous_start, previous_end, "previous_")
    _validate_date_bounds(current_start, current_end, "current_")

    # Get merchandise data for both periods
    prev_merch = _filter_merchandise(df, previous_start, previous_end)
    curr_merch = _filter_merchandise(df, current_start, current_end)

    # Track presence before aggregation - a product is present if it has any eligible records
    prev_present = set(prev_merch["StockCode"].unique()) if not prev_merch.empty else set()
    curr_present = set(curr_merch["StockCode"].unique()) if not curr_merch.empty else set()

    # Aggregate previous period
    if prev_merch.empty:
        prev_agg = pd.DataFrame(
            columns=[
                "StockCode",
                "prev_merchandise_revenue",
                "prev_merchandise_units",
                "prev_distinct_orders",
                "prev_merchandise_sale_lines",
                "prev_weighted_asp",
                "Description",
            ]
        )
    else:
        prev_agg = (
            prev_merch.groupby("StockCode")
            .agg(
                prev_merchandise_revenue=("merchandise_sales_value", "sum"),
                prev_merchandise_units=("merchandise_quantity", "sum"),
                prev_distinct_orders=("Invoice", "nunique"),
                prev_merchandise_sale_lines=("Invoice", "size"),
                Description=("Description", _get_representative_description),
            )
            .reset_index()
        )
        prev_agg["prev_weighted_asp"] = prev_agg.apply(
            lambda row: _calculate_weighted_asp(
                row["prev_merchandise_revenue"], row["prev_merchandise_units"]
            ),
            axis=1,
        )

    # Aggregate current period
    if curr_merch.empty:
        curr_agg = pd.DataFrame(
            columns=[
                "StockCode",
                "curr_merchandise_revenue",
                "curr_merchandise_units",
                "curr_distinct_orders",
                "curr_merchandise_sale_lines",
                "curr_weighted_asp",
                "Description",
            ]
        )
    else:
        curr_agg = (
            curr_merch.groupby("StockCode")
            .agg(
                curr_merchandise_revenue=("merchandise_sales_value", "sum"),
                curr_merchandise_units=("merchandise_quantity", "sum"),
                curr_distinct_orders=("Invoice", "nunique"),
                curr_merchandise_sale_lines=("Invoice", "size"),
                Description=("Description", _get_representative_description),
            )
            .reset_index()
        )
        curr_agg["curr_weighted_asp"] = curr_agg.apply(
            lambda row: _calculate_weighted_asp(
                row["curr_merchandise_revenue"], row["curr_merchandise_units"]
            ),
            axis=1,
        )

    # Outer join to retain all products
    merged = prev_agg.merge(curr_agg, on="StockCode", how="outer")

    # Fill missing period values with zero for revenue/units/orders/lines
    # but NOT for ASP (leave as NaN)
    fill_zero_cols = [
        "prev_merchandise_revenue",
        "prev_merchandise_units",
        "prev_distinct_orders",
        "prev_merchandise_sale_lines",
        "curr_merchandise_revenue",
        "curr_merchandise_units",
        "curr_distinct_orders",
        "curr_merchandise_sale_lines",
    ]
    for col in fill_zero_cols:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)

    # Description: prefer current period, fall back to previous
    if "Description_y" in merged.columns and "Description_x" in merged.columns:
        merged["Description"] = merged["Description_y"].fillna(
            merged["Description_x"]
        )
        merged = merged.drop(columns=["Description_x", "Description_y"])
    elif "Description_x" in merged.columns:
        merged = merged.rename(columns={"Description_x": "Description"})
    elif "Description_y" in merged.columns:
        merged = merged.rename(columns={"Description_y": "Description"})

    # Classify product status based on presence of eligible records, not positive revenue
    merged["prev_present"] = merged["StockCode"].isin(prev_present)
    merged["curr_present"] = merged["StockCode"].isin(curr_present)

    merged["product_status"] = "continuing"
    merged.loc[~merged["prev_present"] & merged["curr_present"], "product_status"] = "new"
    merged.loc[merged["prev_present"] & ~merged["curr_present"], "product_status"] = "discontinued"

    # Drop presence columns
    merged = merged.drop(columns=["prev_present", "curr_present"])

    # Calculate changes
    merged["revenue_change"] = (
        merged["curr_merchandise_revenue"] - merged["prev_merchandise_revenue"]
    )

    # Compute growth percentages safely avoiding division by zero
    # Use pandas where to avoid evaluating division where denominator is zero
    merged["revenue_growth_pct"] = (
        merged["revenue_change"]
        .div(merged["prev_merchandise_revenue"].replace(0, np.nan))
        .mul(100)
    )

    merged["units_change"] = (
        merged["curr_merchandise_units"] - merged["prev_merchandise_units"]
    )

    merged["units_growth_pct"] = (
        merged["units_change"]
        .div(merged["prev_merchandise_units"].replace(0, np.nan))
        .mul(100)
    )

    merged["asp_change"] = (
        merged["curr_weighted_asp"] - merged["prev_weighted_asp"]
    )

    # For ASP growth, handle NaN and zero previous ASP
    prev_asp_safe = merged["prev_weighted_asp"].replace(0, np.nan)
    merged["asp_growth_pct"] = (
        merged["asp_change"]
        .div(prev_asp_safe)
        .mul(100)
    )

    # Sort by absolute revenue change descending, then by StockCode for determinism
    merged["_abs_revenue_change"] = merged["revenue_change"].abs()
    merged = merged.sort_values(
        ["_abs_revenue_change", "StockCode"], ascending=[False, True]
    ).drop(columns=["_abs_revenue_change"])

    return merged.reset_index(drop=True)


def _shapley_two_factor(
    q0: float,
    q1: float,
    p0: float,
    p1: float,
) -> tuple[float, float]:
    """Calculate exact two-factor Shapley contributions for quantity and ASP.

    Revenue identity: Revenue = Quantity * ASP

    Args:
        q0: Previous period quantity (units).
        q1: Current period quantity (units).
        p0: Previous period weighted ASP.
        p1: Current period weighted ASP.

    Returns:
        Tuple of (quantity_contribution, asp_contribution).
    """
    # For two factors, Shapley values have closed form:
    # Quantity contribution: (q1 - q0) * (p0 + p1) / 2
    # ASP contribution: (p1 - p0) * (q0 + q1) / 2
    qty_contribution = (q1 - q0) * (p0 + p1) / 2.0
    asp_contribution = (p1 - p0) * (q0 + q1) / 2.0
    return qty_contribution, asp_contribution


def decompose_product_revenue_change(
    df: pd.DataFrame,
    previous_start: pd.Timestamp | str | None = None,
    previous_end: pd.Timestamp | str | None = None,
    current_start: pd.Timestamp | str | None = None,
    current_end: pd.Timestamp | str | None = None,
) -> pd.DataFrame:
    """Build product-level merchandise revenue bridge between two periods.

    Uses exact two-factor Shapley decomposition for continuing products
    (quantity and weighted ASP). New/discontinued products get assortment
    contributions.

    Args:
        df: Prepared analytical DataFrame.
        previous_start: Inclusive start of previous period.
            Default: 2010-01-01.
        previous_end: Exclusive end of previous period.
            Default: 2010-12-01.
        current_start: Inclusive start of current period.
            Default: 2011-01-01.
        current_end: Exclusive end of current period.
            Default: 2011-12-01.

    Returns:
        DataFrame with columns:
        - StockCode
        - Description
        - product_status ('continuing', 'new', 'discontinued')
        - previous_revenue
        - current_revenue
        - revenue_change
        - quantity_contribution
        - average_selling_price_contribution
        - assortment_contribution

    Raises:
        ArithmeticError: If reconciliation fails at product or aggregate level.
    """
    # Set defaults
    if previous_start is None:
        previous_start = DEFAULT_PREVIOUS_START
    if previous_end is None:
        previous_end = DEFAULT_PREVIOUS_END
    if current_start is None:
        current_start = DEFAULT_CURRENT_START
    if current_end is None:
        current_end = DEFAULT_CURRENT_END

    if isinstance(previous_start, str):
        previous_start = pd.Timestamp(previous_start)
    if isinstance(previous_end, str):
        previous_end = pd.Timestamp(previous_end)
    if isinstance(current_start, str):
        current_start = pd.Timestamp(current_start)
    if isinstance(current_end, str):
        current_end = pd.Timestamp(current_end)

    _validate_date_bounds(previous_start, previous_end, "previous_")
    _validate_date_bounds(current_start, current_end, "current_")

    # Get merchandise data for both periods
    prev_merch = _filter_merchandise(df, previous_start, previous_end)
    curr_merch = _filter_merchandise(df, current_start, current_end)

    # Track presence before aggregation - a product is present if it has any eligible records
    prev_present = set(prev_merch["StockCode"].unique()) if not prev_merch.empty else set()
    curr_present = set(curr_merch["StockCode"].unique()) if not curr_merch.empty else set()

    # Aggregate previous period
    if prev_merch.empty:
        prev_agg = pd.DataFrame(
            columns=[
                "StockCode",
                "previous_revenue",
                "previous_units",
                "previous_asp",
                "Description",
            ]
        )
    else:
        prev_agg = (
            prev_merch.groupby("StockCode")
            .agg(
                previous_revenue=("merchandise_sales_value", "sum"),
                previous_units=("merchandise_quantity", "sum"),
                Description=("Description", _get_representative_description),
            )
            .reset_index()
        )
        prev_agg["previous_asp"] = prev_agg.apply(
            lambda row: _calculate_weighted_asp(
                row["previous_revenue"], row["previous_units"]
            ),
            axis=1,
        )

    # Aggregate current period
    if curr_merch.empty:
        curr_agg = pd.DataFrame(
            columns=[
                "StockCode",
                "current_revenue",
                "current_units",
                "current_asp",
                "Description",
            ]
        )
    else:
        curr_agg = (
            curr_merch.groupby("StockCode")
            .agg(
                current_revenue=("merchandise_sales_value", "sum"),
                current_units=("merchandise_quantity", "sum"),
                Description=("Description", _get_representative_description),
            )
            .reset_index()
        )
        curr_agg["current_asp"] = curr_agg.apply(
            lambda row: _calculate_weighted_asp(
                row["current_revenue"], row["current_units"]
            ),
            axis=1,
        )

    # Outer join
    merged = prev_agg.merge(curr_agg, on="StockCode", how="outer")

    # Fill missing revenue/units with zero
    for col in ["previous_revenue", "previous_units", "current_revenue", "current_units"]:
        if col in merged.columns:
            merged[col] = merged[col].fillna(0)

    # Description: prefer current, fall back to previous
    if "Description_y" in merged.columns and "Description_x" in merged.columns:
        merged["Description"] = merged["Description_y"].fillna(
            merged["Description_x"]
        )
        merged = merged.drop(columns=["Description_x", "Description_y"])
    elif "Description_x" in merged.columns:
        merged = merged.rename(columns={"Description_x": "Description"})
    elif "Description_y" in merged.columns:
        merged = merged.rename(columns={"Description_y": "Description"})

    # Classify product status based on presence of eligible records, not positive revenue
    merged["prev_present"] = merged["StockCode"].isin(prev_present)
    merged["curr_present"] = merged["StockCode"].isin(curr_present)

    merged["product_status"] = "continuing"
    merged.loc[~merged["prev_present"] & merged["curr_present"], "product_status"] = "new"
    merged.loc[merged["prev_present"] & ~merged["curr_present"], "product_status"] = "discontinued"

    # Drop presence columns
    merged = merged.drop(columns=["prev_present", "curr_present"])

    # Calculate revenue change
    merged["revenue_change"] = (
        merged["current_revenue"] - merged["previous_revenue"]
    )

    # Initialize contribution columns
    merged["quantity_contribution"] = 0.0
    merged["average_selling_price_contribution"] = 0.0
    merged["assortment_contribution"] = 0.0

    # Continuing products: Shapley decomposition
    continuing_mask = merged["product_status"] == "continuing"
    continuing = merged.loc[continuing_mask].copy()

    if not continuing.empty:
        qty_contrib, asp_contrib = _shapley_two_factor(
            continuing["previous_units"].to_numpy(dtype=float),
            continuing["current_units"].to_numpy(dtype=float),
            continuing["previous_asp"].to_numpy(dtype=float),
            continuing["current_asp"].to_numpy(dtype=float),
        )

        merged.loc[continuing_mask, "quantity_contribution"] = qty_contrib
        merged.loc[continuing_mask, "average_selling_price_contribution"] = asp_contrib
        merged.loc[continuing_mask, "assortment_contribution"] = 0.0

    # New products: assortment contribution = current revenue
    new_mask = merged["product_status"] == "new"
    merged.loc[new_mask, "assortment_contribution"] = merged.loc[
        new_mask, "current_revenue"
    ]

    # Discontinued products: assortment contribution = -previous revenue
    disc_mask = merged["product_status"] == "discontinued"
    merged.loc[disc_mask, "assortment_contribution"] = -merged.loc[
        disc_mask, "previous_revenue"
    ]

    # Reconciliation at product level
    total_contributions = (
        merged["quantity_contribution"]
        + merged["average_selling_price_contribution"]
        + merged["assortment_contribution"]
    )

    if not np.allclose(
        total_contributions,
        merged["revenue_change"],
        rtol=RECONCILIATION_RTOL,
        atol=RECONCILIATION_ATOL,
        equal_nan=False,
    ):
        # Find which rows fail
        mismatches = ~np.isclose(
            total_contributions,
            merged["revenue_change"],
            rtol=RECONCILIATION_RTOL,
            atol=RECONCILIATION_ATOL,
            equal_nan=False,
        )
        failing_codes = merged.loc[mismatches, "StockCode"].tolist()
        raise ArithmeticError(
            f"Product-level reconciliation failed for StockCodes: {failing_codes}. "
            "Contributions do not sum to revenue change."
        )

    # Reconciliation at aggregate level
    agg_qty_contrib = merged["quantity_contribution"].sum()
    agg_asp_contrib = merged["average_selling_price_contribution"].sum()
    agg_assort_contrib = merged["assortment_contribution"].sum()
    agg_revenue_change = merged["revenue_change"].sum()

    if not np.isclose(
        agg_qty_contrib + agg_asp_contrib + agg_assort_contrib,
        agg_revenue_change,
        rtol=RECONCILIATION_RTOL,
        atol=RECONCILIATION_ATOL,
    ):
        raise ArithmeticError(
            "Aggregate reconciliation failed. "
            f"Qty={agg_qty_contrib}, ASP={agg_asp_contrib}, "
            f"Assort={agg_assort_contrib}, Total Change={agg_revenue_change}"
        )

    # Select and order output columns
    output_cols = [
        "StockCode",
        "Description",
        "product_status",
        "previous_revenue",
        "current_revenue",
        "revenue_change",
        "quantity_contribution",
        "average_selling_price_contribution",
        "assortment_contribution",
    ]

    # Sort by absolute revenue change descending, then StockCode ascending for deterministic tie-breaking
    merged["_abs_revenue_change"] = merged["revenue_change"].abs()
    merged = merged.sort_values(
        ["_abs_revenue_change", "StockCode"], ascending=[False, True]
    ).drop(columns=["_abs_revenue_change"])

    return merged[output_cols].reset_index(drop=True)


def product_revenue_concentration(
    df: pd.DataFrame,
    n: int = 10,
    start_date: pd.Timestamp | str | None = None,
    end_date: pd.Timestamp | str | None = None,
) -> dict[str, Any]:
    """Analyze merchandise revenue concentration for a date range.

    Args:
        df: Prepared analytical DataFrame.
        n: Top-N threshold for concentration share (positive integer).
        start_date: Inclusive start date for period.
        end_date: Exclusive end date for period.

    Returns:
        Dictionary with:
        - total_merchandise_revenue (float)
        - product_count (int)
        - top_n (int)
        - top_n_revenue_share_pct (float)
        - products: DataFrame with columns:
            StockCode, Description, merchandise_revenue,
            revenue_share_pct, cumulative_revenue, cumulative_revenue_share_pct

        Handles empty or zero-revenue periods safely.
    """
    _validate_positive_integer(n, "n")
    # Normalize to native Python int for consistent return type
    n = int(n)

    if isinstance(start_date, str):
        start_date = pd.Timestamp(start_date)
    if isinstance(end_date, str):
        end_date = pd.Timestamp(end_date)

    _validate_date_bounds(start_date, end_date)

    merchandise = _filter_merchandise(df, start_date, end_date)

    if merchandise.empty:
        return {
            "total_merchandise_revenue": 0.0,
            "product_count": 0,
            "top_n": n,
            "top_n_revenue_share_pct": 0.0,
            "products": pd.DataFrame(
                columns=[
                    "StockCode",
                    "Description",
                    "merchandise_revenue",
                    "revenue_share_pct",
                    "cumulative_revenue",
                    "cumulative_revenue_share_pct",
                ]
            ),
        }

    # Aggregate by StockCode
    agg = (
        merchandise.groupby("StockCode")
        .agg(
            merchandise_revenue=("merchandise_sales_value", "sum"),
            Description=("Description", _get_representative_description),
        )
        .reset_index()
    )

    # Sort by revenue descending, then StockCode ascending for deterministic tie-breaking
    agg = agg.sort_values(["merchandise_revenue", "StockCode"], ascending=[False, True]).reset_index(
        drop=True
    )

    total_revenue = agg["merchandise_revenue"].sum()
    product_count = len(agg)

    if total_revenue > 0:
        agg["revenue_share_pct"] = agg["merchandise_revenue"] / total_revenue * 100
        agg["cumulative_revenue"] = agg["merchandise_revenue"].cumsum()
        agg["cumulative_revenue_share_pct"] = (
            agg["cumulative_revenue"] / total_revenue * 100
        )
    else:
        agg["revenue_share_pct"] = 0.0
        agg["cumulative_revenue"] = 0.0
        agg["cumulative_revenue_share_pct"] = 0.0

    # Top-N concentration
    top_n_revenue = agg.head(n)["merchandise_revenue"].sum()
    top_n_share_pct = (
        (top_n_revenue / total_revenue * 100) if total_revenue > 0 else 0.0
    )

    return {
        "total_merchandise_revenue": float(total_revenue),
        "product_count": int(product_count),
        "top_n": n,
        "top_n_revenue_share_pct": float(top_n_share_pct),
        "products": agg,
    }