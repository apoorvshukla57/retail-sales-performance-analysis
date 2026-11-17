"""Product-level analysis for retail sales performance."""

from typing import Dict, Any, List
import pandas as pd


def top_products(df: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Identify top performing products by revenue.

    Args:
        df: Sales DataFrame with product_id, product_name, and total_amount.
        n: Number of top products to return.

    Returns:
        DataFrame of top products by revenue.
    """
    return (
        df.groupby(["product_id", "product_name"])
        .agg(
            total_revenue=("total_amount", "sum"),
            units_sold=("quantity", "sum"),
            transaction_count=("transaction_id", "count"),
        )
        .sort_values("total_revenue", ascending=False)
        .head(n)
        .reset_index()
    )


def product_sales_trends(df: pd.DataFrame, period: str = "M") -> pd.DataFrame:
    """Analyze product sales trends over time.

    Args:
        df: Sales DataFrame with product_id, transaction_date, and total_amount.
        period: Pandas resample period.

    Returns:
        DataFrame with product sales trends.
    """
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])

    return (
        df.groupby([pd.Grouper(key="transaction_date", freq=period), "product_id"])
        .agg(
            revenue=("total_amount", "sum"),
            units_sold=("quantity", "sum"),
        )
        .reset_index()
    )


def product_profitability(df: pd.DataFrame, cost_col: str = "cost_price") -> pd.DataFrame:
    """Analyze product profitability.

    Args:
        df: Sales DataFrame with total_amount and cost columns.
        cost_col: Name of the cost column.

    Returns:
        DataFrame with profitability metrics per product.
    """
    df = df.copy()
    df["profit"] = df["total_amount"] - df.get(cost_col, 0) * df["quantity"]
    df["margin_pct"] = (df["profit"] / df["total_amount"]) * 100

    return (
        df.groupby(["product_id", "product_name"])
        .agg(
            total_revenue=("total_amount", "sum"),
            total_profit=("profit", "sum"),
            avg_margin=("margin_pct", "mean"),
            units_sold=("quantity", "sum"),
        )
        .sort_values("total_profit", ascending=False)
        .reset_index()
    )


def slow_moving_products(df: pd.DataFrame, days_threshold: int = 90) -> pd.DataFrame:
    """Identify products with slow sales velocity.

    Args:
        df: Sales DataFrame with product_id and transaction_date.
        days_threshold: Days since last sale to consider slow-moving.

    Returns:
        DataFrame of slow-moving products.
    """
    df = df.copy()
    df["transaction_date"] = pd.to_datetime(df["transaction_date"])
    latest_date = df["transaction_date"].max()

    last_sale = df.groupby("product_id")["transaction_date"].max().reset_index()
    last_sale["days_since_sale"] = (latest_date - last_sale["transaction_date"]).dt.days

    return last_sale[last_sale["days_since_sale"] > days_threshold]


def category_performance(df: pd.DataFrame) -> pd.DataFrame:
    """Analyze performance by product category.

    Args:
        df: Sales DataFrame with category column.

    Returns:
        DataFrame with category performance metrics.
    """
    return (
        df.groupby("category")
        .agg(
            total_revenue=("total_amount", "sum"),
            total_profit=("profit", "sum") if "profit" in df.columns else ("total_amount", "sum"),
            units_sold=("quantity", "sum"),
            product_count=("product_id", "nunique"),
        )
        .sort_values("total_revenue", ascending=False)
        .reset_index()
    )