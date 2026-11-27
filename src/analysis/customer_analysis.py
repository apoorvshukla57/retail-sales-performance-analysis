"""Customer-level analysis for retail sales performance.

This module provides customer-level sales, retention, concentration, and cohort
analysis for the Online Retail II analytical dataset.

All calculations use customer-specific fields from the analytical fact table or
prepared analytical DataFrame. Missing Customer IDs are excluded from customer-level
calculations but must never be removed from the underlying transaction data or
overall business revenue reporting.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Required columns for customer analysis
REQUIRED_COLUMNS: set[str] = {
    "Invoice",
    "InvoiceDate",
    "Customer ID",
    "Quantity",
    "standard_sales_value",
    "is_standard_sale",
}

# Default comparison periods (Jan-Nov 2010 vs Jan-Nov 2011)
DEFAULT_PREVIOUS_START = pd.Timestamp("2010-01-01")
DEFAULT_PREVIOUS_END = pd.Timestamp("2010-12-01")
DEFAULT_CURRENT_START = pd.Timestamp("2011-01-01")
DEFAULT_CURRENT_END = pd.Timestamp("2011-12-01")


def _validate_customer_data(df: pd.DataFrame) -> None:
    """Validate the analytical DataFrame for customer analysis.

    Args:
        df: Input DataFrame from the analytical pipeline.

    Raises:
        TypeError: If input is not a pandas DataFrame.
        ValueError: If required columns are missing, contain invalid dtypes,
            non-finite numeric values, or invalid boolean flags.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing = REQUIRED_COLUMNS.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        return

    # Check for duplicate column names
    if df.columns.duplicated().any():
        dups = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"Input contains duplicate column names: {dups}")

    # Validate boolean eligibility flag
    if not pd.api.types.is_bool_dtype(df["is_standard_sale"]):
        raise ValueError("'is_standard_sale' must have boolean dtype.")

    if df["is_standard_sale"].isna().any():
        raise ValueError("'is_standard_sale' contains missing values.")

    # Validate numeric fields
    for column in ("Quantity", "standard_sales_value"):
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"'{column}' must be numeric.")

        values = df[column].dropna().to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"'{column}' contains non-finite values.")

    # Validate standard-sale records
    standard = df.loc[df["is_standard_sale"]]
    if not standard.empty:
        for req_col in ("Invoice", "InvoiceDate", "Quantity", "standard_sales_value"):
            if standard[req_col].isna().any():
                raise ValueError(f"'{req_col}' contains missing values in standard sales.")

        if (standard["Quantity"] <= 0).any():
            raise ValueError("Standard-sale quantities must be positive.")

        if (standard["standard_sales_value"] < 0).any():
            raise ValueError("Standard-sale values cannot be negative.")


def _standard_customer_sales(df: pd.DataFrame) -> pd.DataFrame:
    """Filter to eligible standard sales with identified (non-missing) Customer ID.

    The original DataFrame is never modified.

    Args:
        df: Input DataFrame.

    Returns:
        A copy of eligible standard-sale records with non-null Customer ID.
    """
    _validate_customer_data(df)

    if df.empty:
        return df.copy()

    mask = df["is_standard_sale"] & df["Customer ID"].notna()
    subset = df.loc[mask].copy()

    # Ensure InvoiceDate is datetime
    if not pd.api.types.is_datetime64_any_dtype(subset["InvoiceDate"]):
        subset["InvoiceDate"] = pd.to_datetime(subset["InvoiceDate"])

    return subset


def _validate_positive_integer(n: int, param_name: str = "top_n") -> None:
    """Validate that n is a positive integer.

    Rejects booleans, non-integers, zero, and negative values.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"'{param_name}' must be a positive integer.")

    if n <= 0:
        raise ValueError(f"'{param_name}' must be a positive integer.")


def _validate_date_bounds(
    start_date: pd.Timestamp | None,
    end_date: pd.Timestamp | None,
    param_prefix: str = "",
) -> None:
    """Validate start_date and end_date consistency."""
    if start_date is not None and pd.isna(start_date):
        raise ValueError(f"{param_prefix}start_date cannot be NaT.")
    if end_date is not None and pd.isna(end_date):
        raise ValueError(f"{param_prefix}end_date cannot be NaT.")

    if start_date is not None and end_date is not None:
        if start_date >= end_date:
            raise ValueError(
                f"{param_prefix}start_date ({start_date}) must precede "
                f"{param_prefix}end_date ({end_date})."
            )


def customer_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate customer-level performance summary metrics.

    Calculates revenue, distinct orders, units, AOV, units per order, ASP,
    first and last purchase dates, and recency in days relative to the latest
    eligible transaction date in the dataset.

    Args:
        df: Prepared analytical DataFrame.

    Returns:
        DataFrame with customer-level summary metrics, sorted by revenue descending,
        Customer ID ascending.
    """
    columns = [
        "customer_id",
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
        "average_order_value",
        "units_per_order",
        "average_selling_price",
        "first_purchase_date",
        "last_purchase_date",
        "recency_days",
    ]

    _validate_customer_data(df)

    if df.empty:
        return pd.DataFrame(columns=columns)

    # Determine latest eligible InvoiceDate across ALL standard sales before excluding missing Customer IDs
    eligible_all = df.loc[df["is_standard_sale"]]
    if eligible_all.empty:
        return pd.DataFrame(columns=columns)

    latest_dataset_date = pd.to_datetime(eligible_all["InvoiceDate"]).max()

    # Filter to identified customers only
    mask = df["is_standard_sale"] & df["Customer ID"].notna()
    sales = df.loc[mask].copy()

    if sales.empty:
        return pd.DataFrame(columns=columns)

    if not pd.api.types.is_datetime64_any_dtype(sales["InvoiceDate"]):
        sales["InvoiceDate"] = pd.to_datetime(sales["InvoiceDate"])

    grouped = (
        sales.groupby("Customer ID", as_index=False)
        .agg(
            standard_sales_revenue=("standard_sales_value", "sum"),
            standard_sales_order_count=("Invoice", "nunique"),
            standard_sales_units=("Quantity", "sum"),
            first_purchase_date=("InvoiceDate", "min"),
            last_purchase_date=("InvoiceDate", "max"),
        )
        .rename(columns={"Customer ID": "customer_id"})
    )

    # Derived metrics
    order_cnt = grouped["standard_sales_order_count"]
    units = grouped["standard_sales_units"]
    rev = grouped["standard_sales_revenue"]

    grouped["average_order_value"] = np.where(order_cnt > 0, rev / order_cnt, np.nan)
    grouped["units_per_order"] = np.where(order_cnt > 0, units / order_cnt, np.nan)
    grouped["average_selling_price"] = np.where(units > 0, rev / units, np.nan)

    # Recency relative to latest transaction date in dataset (in days)
    grouped["recency_days"] = (latest_dataset_date - grouped["last_purchase_date"]).dt.days

    # Deterministic sorting: revenue descending, customer_id ascending
    grouped = grouped.sort_values(
        by=["standard_sales_revenue", "customer_id"],
        ascending=[False, True],
    ).reset_index(drop=True)

    return grouped[columns]


def top_customers(
    df: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    """Rank top customers by standard-sales revenue.

    Includes revenue share of total identified customer revenue, cumulative
    revenue share, and order/unit purchasing metrics.

    Args:
        df: Prepared analytical DataFrame.
        top_n: Positive integer number of top customers to return.

    Returns:
        DataFrame of top customers, sorted by revenue descending, customer_id ascending.
    """
    _validate_positive_integer(top_n, "top_n")

    summary_df = customer_summary(df)

    columns = [
        "rank",
        "customer_id",
        "standard_sales_revenue",
        "revenue_share",
        "cumulative_revenue_share",
        "standard_sales_order_count",
        "standard_sales_units",
        "average_order_value",
        "average_selling_price",
    ]

    if summary_df.empty:
        return pd.DataFrame(columns=columns)

    total_revenue = summary_df["standard_sales_revenue"].sum()

    top_df = summary_df.head(top_n).copy()

    if total_revenue > 0:
        top_df["revenue_share"] = top_df["standard_sales_revenue"] / total_revenue
        top_df["cumulative_revenue_share"] = top_df["standard_sales_revenue"].cumsum() / total_revenue
    else:
        top_df["revenue_share"] = 0.0
        top_df["cumulative_revenue_share"] = 0.0

    top_df["rank"] = np.arange(1, len(top_df) + 1, dtype=int)

    return top_df[columns].reset_index(drop=True)


def customer_purchase_trends(
    df: pd.DataFrame,
    period: str = "M",
) -> pd.DataFrame:
    """Calculate customer-level revenue, order, and unit trends over time periods.

    Args:
        df: Prepared analytical DataFrame.
        period: Pandas period frequency (default 'M' for monthly).

    Returns:
        DataFrame with period, customer_id, revenue, order count, and units,
        sorted chronologically by period ascending, customer_id ascending.
    """
    sales = _standard_customer_sales(df)

    columns = [
        "sales_period",
        "customer_id",
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
        "average_order_value",
        "average_selling_price",
    ]

    if sales.empty:
        return pd.DataFrame(columns=columns)

    sales["sales_period"] = (
        pd.to_datetime(sales["InvoiceDate"])
        .dt.to_period(period)
        .dt.to_timestamp()
    )

    grouped = (
        sales.groupby(["sales_period", "Customer ID"], as_index=False)
        .agg(
            standard_sales_revenue=("standard_sales_value", "sum"),
            standard_sales_order_count=("Invoice", "nunique"),
            standard_sales_units=("Quantity", "sum"),
        )
        .rename(columns={"Customer ID": "customer_id"})
    )

    order_cnt = grouped["standard_sales_order_count"]
    units = grouped["standard_sales_units"]
    rev = grouped["standard_sales_revenue"]

    grouped["average_order_value"] = np.where(order_cnt > 0, rev / order_cnt, np.nan)
    grouped["average_selling_price"] = np.where(units > 0, rev / units, np.nan)

    grouped = grouped.sort_values(
        by=["sales_period", "customer_id"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return grouped[columns]


def repeat_customer_analysis(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze one-time vs repeat customers using distinct invoices.

    Repeat customer definition: at least two distinct invoices within the observation period.
    Transaction lines are never mistaken for separate orders.

    Args:
        df: Prepared analytical DataFrame.

    Returns:
        Dictionary containing customer counts, repeat rate, order frequency distribution,
        and revenue breakdown.
    """
    sales = _standard_customer_sales(df)

    if sales.empty:
        return {
            "total_customers": 0,
            "one_time_customers": 0,
            "repeat_customers": 0,
            "repeat_customer_rate": 0.0,
            "total_revenue": 0.0,
            "one_time_customer_revenue": 0.0,
            "repeat_customer_revenue": 0.0,
            "repeat_revenue_share": 0.0,
            "order_frequency_distribution": {},
        }

    cust_summary = (
        sales.groupby("Customer ID", as_index=False)
        .agg(
            orders=("Invoice", "nunique"),
            revenue=("standard_sales_value", "sum"),
        )
    )

    total_customers = len(cust_summary)
    is_repeat = cust_summary["orders"] >= 2
    repeat_customers = int(is_repeat.sum())
    one_time_customers = total_customers - repeat_customers

    repeat_rate = float(repeat_customers / total_customers * 100.0) if total_customers > 0 else 0.0

    total_revenue = float(cust_summary["revenue"].sum())
    repeat_revenue = float(cust_summary.loc[is_repeat, "revenue"].sum())
    one_time_revenue = float(cust_summary.loc[~is_repeat, "revenue"].sum())

    repeat_rev_share = float(repeat_revenue / total_revenue * 100.0) if total_revenue > 0 else 0.0

    # Order frequency distribution (orders -> customer count)
    freq_series = cust_summary["orders"].value_counts().sort_index()
    order_freq_dist = {int(k): int(v) for k, v in freq_series.items()}

    return {
        "total_customers": total_customers,
        "one_time_customers": one_time_customers,
        "repeat_customers": repeat_customers,
        "repeat_customer_rate": repeat_rate,
        "total_revenue": total_revenue,
        "one_time_customer_revenue": one_time_revenue,
        "repeat_customer_revenue": repeat_revenue,
        "repeat_revenue_share": repeat_rev_share,
        "order_frequency_distribution": order_freq_dist,
    }


def customer_cohort_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze customer cohort retention over time.

    Cohorts are assigned based on each customer's first observed eligible standard-sale month
    using the full available history in the dataset.
    Generates all monthly calendar periods from each cohort month through the dataset's
    final eligible standard-sale month, including zero-activity months explicitly.

    Args:
        df: Prepared analytical DataFrame.

    Returns:
        DataFrame with cohort_month, cohort_size, activity_month, period_number,
        active_customers, and retention_rate.
    """
    _validate_customer_data(df)

    columns = [
        "cohort_month",
        "cohort_size",
        "activity_month",
        "period_number",
        "active_customers",
        "retention_rate",
    ]

    if df.empty:
        return pd.DataFrame(columns=columns)

    eligible_all = df.loc[df["is_standard_sale"]]
    if eligible_all.empty:
        return pd.DataFrame(columns=columns)

    # Determine final eligible standard-sale month in the entire dataset
    dataset_final_month = (
        pd.to_datetime(eligible_all["InvoiceDate"])
        .dt.to_period("M")
        .max()
        .to_timestamp()
    )

    sales = _standard_customer_sales(df)
    if sales.empty:
        return pd.DataFrame(columns=columns)

    sales["purchase_month"] = (
        sales["InvoiceDate"].dt.to_period("M").dt.to_timestamp()
    )

    # Determine cohort month for each customer
    first_purchase = (
        sales.groupby("Customer ID")["purchase_month"]
        .min()
        .reset_index()
        .rename(columns={"purchase_month": "cohort_month"})
    )

    sales_cohort = sales.merge(first_purchase, on="Customer ID")

    # Cohort sizes (total unique customers in each cohort)
    cohort_sizes = (
        first_purchase.groupby("cohort_month")["Customer ID"]
        .nunique()
        .reset_index()
        .rename(columns={"Customer ID": "cohort_size"})
    )

    # Actual observed active customers by cohort and activity month
    actual_activity = (
        sales_cohort.groupby(["cohort_month", "purchase_month"], as_index=False)
        .agg(active_customers=("Customer ID", "nunique"))
        .rename(columns={"purchase_month": "activity_month"})
    )

    # Build complete cohort calendar grid from cohort_month up to dataset_final_month
    calendar_rows: list[dict[str, Any]] = []
    for _, c_row in cohort_sizes.iterrows():
        c_month = c_row["cohort_month"]
        c_size = c_row["cohort_size"]
        # Generate all calendar months from c_month to dataset_final_month
        month_range = pd.date_range(start=c_month, end=dataset_final_month, freq="MS")
        for period_idx, act_month in enumerate(month_range):
            calendar_rows.append(
                {
                    "cohort_month": c_month,
                    "cohort_size": c_size,
                    "activity_month": act_month,
                    "period_number": period_idx,
                }
            )

    grid_df = pd.DataFrame(calendar_rows)
    if grid_df.empty:
        return pd.DataFrame(columns=columns)

    # Merge actual activity onto the complete grid (filling missing with 0 active customers)
    merged = grid_df.merge(
        actual_activity,
        on=["cohort_month", "activity_month"],
        how="left",
    )
    merged["active_customers"] = merged["active_customers"].fillna(0).astype(int)

    # Retention rate using constant original cohort size
    merged["retention_rate"] = np.where(
        merged["cohort_size"] > 0,
        (merged["active_customers"] / merged["cohort_size"]) * 100.0,
        0.0,
    )

    merged = merged.sort_values(
        by=["cohort_month", "period_number"],
        ascending=[True, True],
    ).reset_index(drop=True)

    return merged[columns]


def customer_revenue_concentration(
    df: pd.DataFrame,
    top_n_levels: list[int] | None = None,
) -> dict[str, Any]:
    """Calculate customer revenue concentration and shares.

    Handles empty data and zero total revenue safely.

    Args:
        df: Prepared analytical DataFrame.
        top_n_levels: List of top N thresholds (e.g. [10, 20, 50, 100]).

    Returns:
        Dictionary with overall identified customer revenue, customer count,
        Gini-like cumulative top-N shares, and top percentile metrics.
    """
    if top_n_levels is None:
        top_n_levels = [5, 10, 20, 50, 100]

    for n in top_n_levels:
        _validate_positive_integer(n, "top_n_levels element")

    summary_df = customer_summary(df)

    if summary_df.empty:
        return {
            "total_identified_customers": 0,
            "total_identified_revenue": 0.0,
            "top_n_concentration": {
                f"top_{n}": {
                    "customer_count": 0,
                    "revenue": 0.0,
                    "revenue_share": 0.0,
                }
                for n in top_n_levels
            },
            "top_percentile_concentration": {
                "top_1_pct_share": 0.0,
                "top_5_pct_share": 0.0,
                "top_10_pct_share": 0.0,
                "top_20_pct_share": 0.0,
            },
        }

    total_customers = len(summary_df)
    total_rev = float(summary_df["standard_sales_revenue"].sum())

    concentration: dict[str, dict[str, float | int]] = {}
    for n in top_n_levels:
        subset = summary_df.head(n)
        actual_n = len(subset)
        subset_rev = float(subset["standard_sales_revenue"].sum())
        share = float(subset_rev / total_rev * 100.0) if total_rev > 0 else 0.0
        concentration[f"top_{n}"] = {
            "customer_count": actual_n,
            "revenue": subset_rev,
            "revenue_share": share,
        }

    # Percentile concentration
    pct_concentration: dict[str, float] = {}
    for pct in [1, 5, 10, 20]:
        n_cutoff = max(1, int(np.ceil(total_customers * (pct / 100.0))))
        subset_rev = float(summary_df.head(n_cutoff)["standard_sales_revenue"].sum())
        pct_share = float(subset_rev / total_rev * 100.0) if total_rev > 0 else 0.0
        pct_concentration[f"top_{pct}_pct_share"] = pct_share

    return {
        "total_identified_customers": total_customers,
        "total_identified_revenue": total_rev,
        "top_n_concentration": concentration,
        "top_percentile_concentration": pct_concentration,
    }


def compare_customer_performance(
    df: pd.DataFrame,
    previous_start: pd.Timestamp = DEFAULT_PREVIOUS_START,
    previous_end: pd.Timestamp = DEFAULT_PREVIOUS_END,
    current_start: pd.Timestamp = DEFAULT_CURRENT_START,
    current_end: pd.Timestamp = DEFAULT_CURRENT_END,
) -> dict[str, Any]:
    """Compare customer performance between two date windows.

    Uses inclusive start and exclusive end boundary: [start, end).
    Identifies customer presence:
      - 'new': present in current window, not present in previous window
      - 'continuing': present in both previous and current windows
      - 'inactive': present in previous window, not present in current window

    Args:
        df: Prepared analytical DataFrame.
        previous_start: Start timestamp for previous window (inclusive).
        previous_end: End timestamp for previous window (exclusive).
        current_start: Start timestamp for current window (inclusive).
        current_end: End timestamp for current window (exclusive).

    Returns:
        Dictionary with period summaries, customer transitions, and detailed
        per-customer change comparison.
    """
    _validate_date_bounds(previous_start, previous_end, "previous_")
    _validate_date_bounds(current_start, current_end, "current_")

    sales = _standard_customer_sales(df)

    # Filter previous window [previous_start, previous_end)
    prev_mask = (sales["InvoiceDate"] >= previous_start) & (sales["InvoiceDate"] < previous_end)
    prev_sales = sales.loc[prev_mask]

    # Filter current window [current_start, current_end)
    curr_mask = (sales["InvoiceDate"] >= current_start) & (sales["InvoiceDate"] < current_end)
    curr_sales = sales.loc[curr_mask]

    prev_metrics = (
        prev_sales.groupby("Customer ID", as_index=False)
        .agg(
            previous_revenue=("standard_sales_value", "sum"),
            previous_orders=("Invoice", "nunique"),
            previous_units=("Quantity", "sum"),
        )
        .rename(columns={"Customer ID": "customer_id"})
    )

    curr_metrics = (
        curr_sales.groupby("Customer ID", as_index=False)
        .agg(
            current_revenue=("standard_sales_value", "sum"),
            current_orders=("Invoice", "nunique"),
            current_units=("Quantity", "sum"),
        )
        .rename(columns={"Customer ID": "customer_id"})
    )

    merged = prev_metrics.merge(curr_metrics, on="customer_id", how="outer").fillna(0)

    if merged.empty:
        customer_details = pd.DataFrame(
            columns=[
                "customer_id",
                "customer_status",
                "previous_revenue",
                "current_revenue",
                "revenue_change",
                "revenue_growth_pct",
                "previous_orders",
                "current_orders",
                "order_change",
                "previous_units",
                "current_units",
                "unit_change",
            ]
        )
        return {
            "previous_period": {
                "start": previous_start,
                "end": previous_end,
                "customer_count": 0,
                "revenue": 0.0,
                "orders": 0,
                "units": 0.0,
            },
            "current_period": {
                "start": current_start,
                "end": current_end,
                "customer_count": 0,
                "revenue": 0.0,
                "orders": 0,
                "units": 0.0,
            },
            "transition_counts": {
                "new": 0,
                "continuing": 0,
                "inactive": 0,
            },
            "transition_revenue": {
                "new": 0.0,
                "continuing_previous": 0.0,
                "continuing_current": 0.0,
                "inactive": 0.0,
            },
            "customer_comparison": customer_details,
        }

    # Classify status
    has_prev = merged["previous_orders"] > 0
    has_curr = merged["current_orders"] > 0

    conditions = [
        ~has_prev & has_curr,
        has_prev & has_curr,
        has_prev & ~has_curr,
    ]
    statuses = ["new", "continuing", "inactive"]
    merged["customer_status"] = np.select(conditions, statuses, default="unclassified")

    merged["revenue_change"] = merged["current_revenue"] - merged["previous_revenue"]
    merged["order_change"] = merged["current_orders"] - merged["previous_orders"]
    merged["unit_change"] = merged["current_units"] - merged["previous_units"]

    # Growth pct without infinities
    merged["revenue_growth_pct"] = np.where(
        merged["previous_revenue"] > 0,
        (merged["revenue_change"] / merged["previous_revenue"]) * 100.0,
        np.nan,
    )

    # Sort deterministically: absolute revenue change desc, customer_id asc
    merged["abs_revenue_change"] = merged["revenue_change"].abs()
    merged = merged.sort_values(
        by=["abs_revenue_change", "customer_id"],
        ascending=[False, True],
    ).drop(columns=["abs_revenue_change"]).reset_index(drop=True)

    transition_counts = {
        "new": int((merged["customer_status"] == "new").sum()),
        "continuing": int((merged["customer_status"] == "continuing").sum()),
        "inactive": int((merged["customer_status"] == "inactive").sum()),
    }

    transition_revenue = {
        "new": float(merged.loc[merged["customer_status"] == "new", "current_revenue"].sum()),
        "continuing_previous": float(
            merged.loc[merged["customer_status"] == "continuing", "previous_revenue"].sum()
        ),
        "continuing_current": float(
            merged.loc[merged["customer_status"] == "continuing", "current_revenue"].sum()
        ),
        "inactive": float(merged.loc[merged["customer_status"] == "inactive", "previous_revenue"].sum()),
    }

    return {
        "previous_period": {
            "start": previous_start,
            "end": previous_end,
            "customer_count": int(has_prev.sum()),
            "revenue": float(merged["previous_revenue"].sum()),
            "orders": int(prev_sales["Invoice"].nunique()) if not prev_sales.empty else 0,
            "units": float(merged["previous_units"].sum()),
        },
        "current_period": {
            "start": current_start,
            "end": current_end,
            "customer_count": int(has_curr.sum()),
            "revenue": float(merged["current_revenue"].sum()),
            "orders": int(curr_sales["Invoice"].nunique()) if not curr_sales.empty else 0,
            "units": float(merged["current_units"].sum()),
        },
        "transition_counts": transition_counts,
        "transition_revenue": transition_revenue,
        "customer_comparison": merged,
    }
