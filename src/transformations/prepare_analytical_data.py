
"""Transaction classification and analytical value preparation.

This module prepares standardised Online Retail II data for downstream
sales analysis.

It preserves all input rows and source columns. Transaction categories
are mutually exclusive, while the signed line value is retained for
every transaction with valid quantity and price values.
"""

from typing import Any, Dict, Tuple

import pandas as pd


REQUIRED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "Price",
]

TRANSACTION_CATEGORIES = [
    "accounting_adjustment",
    "cancellation_invoice",
    "negative_quantity_non_cancellation",
    "zero_quantity",
    "negative_price",
    "zero_price",
    "standard_sale",
    "other_unclassified",
]

OUTPUT_COLUMNS = [
    "transaction_category",
    "is_standard_sale",
    "line_value",
    "standard_sales_value",
]


def _validate_input(df: pd.DataFrame) -> None:
    """Validate the input DataFrame and required columns."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame must not be empty.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    existing_columns = [
        column
        for column in OUTPUT_COLUMNS
        if column in df.columns
    ]

    if existing_columns:
        raise ValueError(
            "Input already contains analytical output columns: "
            f"{existing_columns}"
        )

    for column in ["Quantity", "Price"]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(
                f"Column '{column}' must be numeric. "
                "Run standardize_sales_data() first."
            )


def classify_transactions(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Assign exactly one primary category to every transaction.

    Classification precedence:
    accounting adjustment > cancellation invoice >
    negative quantity > zero quantity > negative price >
    zero price > standard sale > other.

    The input DataFrame is never modified.
    """

    _validate_input(df)

    result = df.copy()

    invoice = (
        result["Invoice"]
        .astype("string")
        .str.strip()
    )

    stock_code = (
        result["StockCode"]
        .astype("string")
        .str.strip()
        .str.upper()
    )

    description = (
        result["Description"]
        .astype("string")
        .str.strip()
        .str.casefold()
    )

    quantity = result["Quantity"]
    price = result["Price"]

    # Derive the accounting adjustment from the observed dataset pattern.
    is_accounting_adjustment = (
        stock_code.eq("B").fillna(False)
        & description.eq("adjust bad debt").fillna(False)
    )

    is_cancellation = (
        invoice.str.startswith("C", na=False)
    )

    is_negative_quantity = quantity.lt(0).fillna(False)
    is_zero_quantity = quantity.eq(0).fillna(False)
    is_negative_price = price.lt(0).fillna(False)
    is_zero_price = price.eq(0).fillna(False)

    is_standard_sale = (
        quantity.gt(0).fillna(False)
        & price.gt(0).fillna(False)
    )

    # Start with the lowest-priority category.
    category = pd.Series(
        "other_unclassified",
        index=result.index,
        dtype="string",
    )

    # Assign lower-priority categories first.
    category.loc[is_standard_sale] = "standard_sale"
    category.loc[is_zero_price] = "zero_price"
    category.loc[is_negative_price] = "negative_price"
    category.loc[is_zero_quantity] = "zero_quantity"
    category.loc[is_negative_quantity] = (
        "negative_quantity_non_cancellation"
    )
    category.loc[is_cancellation] = "cancellation_invoice"
    category.loc[is_accounting_adjustment] = (
        "accounting_adjustment"
    )

    result["transaction_category"] = category

    result["is_standard_sale"] = (
        category.eq("standard_sale")
        .astype(bool)
    )

    return result


def calculate_line_values(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate signed transaction and standard sales values.

    line_value:
        Quantity multiplied by Price. Preserves negative values.

    standard_sales_value:
        line_value for standard sales only; zero for all other
        transaction categories.

    This function expects transaction_category to exist.
    """

    required_columns = [
        "Quantity",
        "Price",
        "transaction_category",
        "is_standard_sale",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if "line_value" in df.columns or "standard_sales_value" in df.columns:
        raise ValueError(
            "Input already contains calculated analytical value columns."
        )

    if not pd.api.types.is_numeric_dtype(df["Quantity"]):
        raise TypeError("Quantity must be numeric.")

    if not pd.api.types.is_numeric_dtype(df["Price"]):
        raise TypeError("Price must be numeric.")

    result = df.copy()

    result["line_value"] = (
        result["Quantity"] * result["Price"]
    )

    result["standard_sales_value"] = (
        result["line_value"].where(
            result["is_standard_sale"],
            0.0,
        )
    )

    return result


def _safe_float(value: Any):
    """Convert numeric report values to JSON-safe Python values."""

    if pd.isna(value):
        return None

    return float(value)


def build_classification_summary(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """Build a JSON-compatible transaction classification summary."""

    required_columns = [
        "transaction_category",
        "line_value",
        "standard_sales_value",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    categories = {}

    for category in TRANSACTION_CATEGORIES:
        subset = df.loc[
            df["transaction_category"].eq(category)
        ]

        categories[category] = {
            "row_count": int(len(subset)),
            "line_value": _safe_float(
                subset["line_value"].sum(min_count=1)
            ),
            "standard_sales_value": _safe_float(
                subset["standard_sales_value"].sum(min_count=1)
            ),
        }

    return {
        "total_rows": int(len(df)),
        "category_count": len(TRANSACTION_CATEGORIES),
        "categories": categories,
        "total_line_value": _safe_float(
            df["line_value"].sum(min_count=1)
        ),
        "total_standard_sales_value": _safe_float(
            df["standard_sales_value"].sum(min_count=1)
        ),
    }


def prepare_analytical_data(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Classify transactions, calculate values, and build a summary.

    Returns:
        A new analytical DataFrame and a JSON-compatible summary report.

    No rows are removed, and the original DataFrame is not modified.
    """

    classified_df = classify_transactions(df)

    analytical_df = calculate_line_values(
        classified_df
    )

    if len(analytical_df) != len(df):
        raise RuntimeError(
            "Analytical preparation unexpectedly changed the row count."
        )

    summary = build_classification_summary(
        analytical_df
    )

    return analytical_df, summary
