"""Customer-level analysis for retail sales performance."""

from typing import Dict, Any
import pandas as pd


def customer_segments(df: pd.DataFrame) -> pd.DataFrame:
    """Segment customers based on spending behavior.

    Args:
        df: Sales DataFrame with customer_id and total_amount.

    Returns:
        DataFrame with customer segments.
    """
    customer_metrics = (
        df.groupby("customer_id")
        .agg(
            total_spend=("total_amount", "sum"),
            transaction_count=("transaction_id", "count"),
            avg_order_value=("total_amount", "mean"),
            first_purchase=("transaction_date", "min"),
            last_purchase=("transaction_date", "max"),
        )
        .reset_index()
    )

    # Calculate recency in days
    latest_date = df["transaction_date"].max()
    customer_metrics["days_since_last_purchase"] = (
        pd.to_datetime(latest_date) - pd.to_datetime(customer_metrics["last_purchase"])
    ).dt.days

    # Assign segments based on spending and frequency
    customer_metrics["segment"] = pd.cut(
        customer_metrics["total_spend"],
        bins=[0, 100, 500, 2000, float("inf")],
        labels=["Bronze", "Silver", "Gold", "Platinum"],
    )

    return customer_metrics


def customer_lifetime_value(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate customer lifetime value.

    Args:
        df: Sales DataFrame with customer_id and total_amount.

    Returns:
        DataFrame with CLV metrics per customer.
    """
    customer_metrics = (
        df.groupby("customer_id")
        .agg(
            total_spend=("total_amount", "sum"),
            transaction_count=("transaction_id", "count"),
            avg_order_value=("total_amount", "mean"),
            first_purchase=("transaction_date", "min"),
            last_purchase=("transaction_date", "max"),
        )
        .reset_index()
    )

    customer_metrics["days_as_customer"] = (
        pd.to_datetime(customer_metrics["last_purchase"])
        - pd.to_datetime(customer_metrics["first_purchase"])
    ).dt.days + 1

    # Simple CLV: total spend / days * 365 (annualized)
    customer_metrics["clv_annualized"] = (
        customer_metrics["total_spend"] / customer_metrics["days_as_customer"] * 365
    )

    return customer_metrics


def repeat_customer_rate(df: pd.DataFrame) -> Dict[str, Any]:
    """Calculate repeat customer rate.

    Args:
        df: Sales DataFrame with customer_id.

    Returns:
        Dictionary with repeat customer metrics.
    """
    total_customers = df["customer_id"].nunique()
    customer_purchase_counts = df.groupby("customer_id")["transaction_id"].count()
    repeat_customers = (customer_purchase_counts > 1).sum()

    return {
        "total_customers": int(total_customers),
        "repeat_customers": int(repeat_customers),
        "repeat_customer_rate": float(repeat_customers / total_customers * 100) if total_customers > 0 else 0,
    }


def customer_retention(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze customer retention by cohort.

    Args:
        df: Sales DataFrame with customer_id and transaction_date.

    Returns:
        DataFrame with retention metrics.
    """
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    df["month"] = df["transaction_date"].dt.to_period("M")

    # Get first purchase month for each customer (cohort)
    cohorts = df.groupby("customer_id")["month"].min().reset_index()
    cohorts.columns = ["customer_id", "cohort_month"]

    # Merge back
    df = df.merge(cohorts, on="customer_id")

    # Calculate period number
    df["period_number"] = (df["month"] - df["cohort_month"]).apply(lambda x: x.n)

    # Count customers per cohort and period
    cohort_counts = (
        df.groupby(["cohort_month", "period_number"])["customer_id"]
        .nunique()
        .unstack()
    )

    # Calculate retention rates
    cohort_sizes = cohort_counts.iloc[:, 0]
    retention_rates = cohort_counts.div(cohort_sizes, axis=0) * 100

    return retention_rates


def top_customers(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Identify top spending customers.

    Args:
        df: Sales DataFrame with customer_id and total_amount.
        n: Number of top customers to return.

    Returns:
        DataFrame of top customers.
    """
    return (
        df.groupby("customer_id")
        .agg(
            total_spend=("total_amount", "sum"),
            transaction_count=("transaction_id", "count"),
            avg_order_value=("total_amount", "mean"),
        )
        .sort_values("total_spend", ascending=False)
        .head(n)
        .reset_index()
    )