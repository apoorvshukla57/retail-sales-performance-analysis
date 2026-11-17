"""Revenue analysis for retail sales performance."""

from typing import Dict, Any
import pandas as pd


def analyze_revenue_over_time(df: pd.DataFrame, period: str = "M") -> pd.DataFrame:
    """Analyze revenue trends over time.

    Args:
        df: Sales DataFrame with transaction_date and total_amount columns.
        period: Pandas resample period ('D', 'W', 'M', 'Q', 'Y').

    Returns:
        DataFrame with revenue metrics by period.
    """
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    revenue = df.groupby(pd.Grouper(key="transaction_date", freq=period)).agg(
        total_revenue=("total_amount", "sum"),
        transaction_count=("transaction_id", "count"),
        avg_transaction_value=("total_amount", "mean"),
        unique_customers=("customer_id", "nunique"),
    ).reset_index()

    revenue["revenue_growth"] = revenue["total_revenue"].pct_change() * 100
    revenue["rolling_7_period_avg"] = revenue["total_revenue"].rolling(window=7).mean()

    return revenue


def revenue_by_category(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze revenue by product category.

    Args:
        df: Sales DataFrame with category and total_amount columns.

    Returns:
        DataFrame with revenue metrics by category.
    """
    return (
        df.groupby("category")
        .agg(
            total_revenue=("total_amount", "sum"),
            transaction_count=("transaction_id", "count"),
            avg_transaction_value=("total_amount", "mean"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index()
    )


def revenue_by_store(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze revenue performance by store.

    Args:
        df: Sales DataFrame with store_id and total_amount columns.

    Returns:
        DataFrame with revenue metrics by store.
    """
    return (
        df.groupby("store_id")
        .agg(
            total_revenue=("total_amount", "sum"),
            transaction_count=("transaction_id", "count"),
            avg_transaction_value=("total_amount", "mean"),
            unique_customers=("customer_id", "nunique"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index()
    )


def revenue_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Generate a high-level revenue summary.

    Args:
        df: Sales DataFrame with total_amount column.

    Returns:
        Dictionary with summary statistics.
    """
    total_revenue = df["total_amount"].sum()
    total_transactions = df["transaction_id"].nunique()
    avg_transaction = df["total_amount"].mean()
    median_transaction = df["total_amount"].median()

    return {
        "total_revenue": float(total_revenue),
        "total_transactions": int(total_transactions),
        "average_transaction_value": float(avg_transaction),
        "median_transaction_value": float(median_transaction),
        "revenue_per_day": float(total_revenue / df["transaction_date"].nunique()),
    }