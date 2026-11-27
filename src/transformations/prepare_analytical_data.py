
"""Transaction classification and analytical value preparation.

This module prepares standardised Online Retail II data for downstream
sales analysis.

It preserves all input rows and source columns. Transaction categories
are mutually exclusive, while signed line values are retained for
every transaction with valid quantity and price values.

Special stock codes (M, DOT, POST) remain standard sales when eligible,
but are excluded from merchandise sales reporting.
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

# Special codes are retained in standard sales but excluded from
# ordinary merchandise reporting.
SPECIAL_STOCK_CODES = {
    "B": "accounting_adjustment",
    "M": "manual",
    "DOT": "postage",
    "POST": "postage",
}

STOCK_CODE_TYPES = [
    "merchandise",
    "manual",
    "postage",
    "accounting_adjustment",
    "unclassified",
]

OUTPUT_COLUMNS = [
    "transaction_category",
    "is_standard_sale",
    "stock_code_type",
    "is_merchandise_sale",
    "line_value",
    "standard_sales_value",
    "merchandise_quantity",
    "merchandise_sales_value",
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
    """Assign transaction and stock-code classifications.

    Transaction classification precedence:
    accounting adjustment > cancellation invoice >
    negative quantity > zero quantity > negative price >
    zero price > standard sale > other.

    Stock-code classification:
    M -> manual
    DOT, POST -> postage
    Other nonblank codes -> merchandise
    Missing or blank codes -> unclassified

    A merchandise sale must be both a standard sale and have a
    merchandise stock code.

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

    is_cancellation = invoice.str.startswith("C", na=False)

    is_negative_quantity = quantity.lt(0).fillna(False)
    is_zero_quantity = quantity.eq(0).fillna(False)
    is_negative_price = price.lt(0).fillna(False)
    is_zero_price = price.eq(0).fillna(False)

    is_standard_sale = (
        quantity.gt(0).fillna(False)
        & price.gt(0).fillna(False)
    )

    # Start with the lowest-priority transaction category.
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
        category.eq("standard_sale").astype(bool)
    )

    # Classify stock codes independently from transaction categories.
    # This allows special-code transactions to remain standard sales
    # without being counted as ordinary merchandise.
    valid_stock_code = stock_code.notna() & stock_code.ne("")

    stock_code_type = pd.Series(
        "unclassified",
        index=result.index,
        dtype="string",
    )

    stock_code_type.loc[valid_stock_code] = "merchandise"

    for special_code, code_type in SPECIAL_STOCK_CODES.items():
        stock_code_type.loc[
            stock_code.eq(special_code).fillna(False)
        ] = code_type

    result["stock_code_type"] = stock_code_type

    result["is_merchandise_sale"] = (
        result["is_standard_sale"]
        & result["stock_code_type"].eq("merchandise")
    ).astype(bool)

    return result


def calculate_line_values(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Calculate signed, standard-sales, and merchandise values.

    line_value:
        Quantity multiplied by Price. Preserves negative values.

    standard_sales_value:
        line_value for standard sales only; zero for all other
        transaction categories.

    merchandise_quantity:
        Quantity for eligible merchandise sales; zero otherwise.

    merchandise_sales_value:
        line_value for eligible merchandise sales; zero otherwise.

    Special stock codes remain included in standard_sales_value.
    """

    required_columns = [
        "Quantity",
        "Price",
        "transaction_category",
        "is_standard_sale",
        "stock_code_type",
        "is_merchandise_sale",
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

    calculated_columns = [
        "line_value",
        "standard_sales_value",
        "merchandise_quantity",
        "merchandise_sales_value",
    ]

    existing_columns = [
        column
        for column in calculated_columns
        if column in df.columns
    ]

    if existing_columns:
        raise ValueError(
            "Input already contains calculated analytical value "
            f"columns: {existing_columns}"
        )

    for column in ["Quantity", "Price"]:
        if not pd.api.types.is_numeric_dtype(df[column]):
            raise TypeError(f"{column} must be numeric.")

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

    result["merchandise_quantity"] = (
        result["Quantity"].where(
            result["is_merchandise_sale"],
            0,
        )
    )

    result["merchandise_sales_value"] = (
        result["line_value"].where(
            result["is_merchandise_sale"],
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
        "stock_code_type",
        "line_value",
        "standard_sales_value",
        "is_merchandise_sale",
        "merchandise_quantity",
        "merchandise_sales_value",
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

    stock_code_types = {}

    for code_type in STOCK_CODE_TYPES:
        subset = df.loc[df["stock_code_type"].eq(code_type)]

        stock_code_types[code_type] = {
            "row_count": int(len(subset)),
            "standard_sales_value": _safe_float(
                subset["standard_sales_value"].sum(min_count=1)
            ),
            "merchandise_sales_value": _safe_float(
                subset["merchandise_sales_value"].sum(min_count=1)
            ),
        }

    return {
        "total_rows": int(len(df)),
        "category_count": len(TRANSACTION_CATEGORIES),
        "categories": categories,
        "stock_code_types": stock_code_types,
        "merchandise_sale_line_count": int(
            df["is_merchandise_sale"].sum()
        ),
        "total_line_value": _safe_float(
            df["line_value"].sum(min_count=1)
        ),
        "total_standard_sales_value": _safe_float(
            df["standard_sales_value"].sum(min_count=1)
        ),
        "total_merchandise_quantity": _safe_float(
            df["merchandise_quantity"].sum(min_count=1)
        ),
        "total_merchandise_sales_value": _safe_float(
            df["merchandise_sales_value"].sum(min_count=1)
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

    analytical_df = calculate_line_values(classified_df)

    if len(analytical_df) != len(df):
        raise RuntimeError(
            "Analytical preparation unexpectedly changed the row count."
        )

    summary = build_classification_summary(analytical_df)

    return analytical_df, summary
