
"""DuckDB analytical warehouse for retail sales performance analysis.

Builds a transactional DuckDB database containing a fact table and five
analytical reporting views.

Features:
- Transactional database creation with rollback on failure
- Persistent and in-memory database support
- Idempotent warehouse rebuild
- Standard-sales and merchandise-performance reporting
- Stock-code-type reporting and reconciliation
- Comprehensive input validation
- Python-SQL reconciliation
- Input DataFrame immutability
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------

FACT_TABLE_NAME = "fact_retail_transactions"

BASE_VIEW_NAMES: list[str] = [
    "vw_monthly_sales_performance",
    "vw_country_sales_performance",
    "vw_product_sales_performance",
    "vw_transaction_category_summary",
    "vw_stock_code_type_summary",
]

CUSTOMER_VIEW_NAMES: list[str] = [
    "vw_customer_sales_performance",
    "vw_monthly_customer_sales_performance",
]

VIEW_NAMES: list[str] = BASE_VIEW_NAMES + CUSTOMER_VIEW_NAMES

DEFAULT_DB_PATH = "warehouse.duckdb"

SPECIAL_STOCK_CODES = {
    "B": "accounting_adjustment",
    "M": "manual",
    "DOT": "postage",
    "POST": "postage",
}

VALID_STOCK_CODE_TYPES = [
    "merchandise",
    "manual",
    "postage",
    "accounting_adjustment",
    "unclassified",
]

REQUIRED_ANALYTICAL_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
    "source_sheet",
    "source_year",
    "is_cancellation_invoice",
    "is_negative_quantity",
    "is_zero_quantity",
    "is_negative_price",
    "is_zero_price",
    "is_missing_customer",
    "is_missing_description",
    "is_duplicate_within_source",
    "duplicate_occurrence_number",
    "is_accounting_adjustment",
    "transaction_category",
    "is_standard_sale",
    "stock_code_type",
    "is_merchandise_sale",
    "line_value",
    "standard_sales_value",
    "merchandise_quantity",
    "merchandise_sales_value",
]

FINITE_NUMERIC_COLUMNS = [
    "Quantity",
    "Price",
    "line_value",
    "standard_sales_value",
    "merchandise_quantity",
    "merchandise_sales_value",
]

VALID_TRANSACTION_CATEGORIES = [
    "accounting_adjustment",
    "cancellation_invoice",
    "negative_quantity_non_cancellation",
    "zero_quantity",
    "negative_price",
    "zero_price",
    "standard_sale",
    "other_unclassified",
]


# ---------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------

def _expected_stock_code_type(value: Any) -> str:
    """Return the expected stock-code classification."""
    if pd.isna(value) or str(value).strip() == "":
        return "unclassified"

    code = str(value).strip().upper()

    if code in SPECIAL_STOCK_CODES:
        return SPECIAL_STOCK_CODES[code]

    return "merchandise"


def validate_analytical_dataframe(df: pd.DataFrame) -> None:
    """Validate the analytical DataFrame before warehouse construction."""

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame must not be empty.")

    if df.columns.duplicated().any():
        raise ValueError("DataFrame contains duplicate column names.")

    missing_columns = [
        col for col in REQUIRED_ANALYTICAL_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"missing required columns: {missing_columns}"
        )

    # Finite numeric values
    for col in FINITE_NUMERIC_COLUMNS:
        if not pd.api.types.is_numeric_dtype(df[col]):
            raise ValueError(
                f"Column '{col}' must contain numeric values."
            )

        if not np.isfinite(df[col]).all():
            raise ValueError(
                f"Column '{col}' contains non-finite values."
            )

    # Required classifications
    if df["transaction_category"].isna().any():
        raise ValueError(
            "transaction_category contains missing values."
        )

    if df["stock_code_type"].isna().any():
        raise ValueError(
            "stock_code_type contains missing values."
        )

    if df["InvoiceDate"].isna().any():
        raise ValueError("InvoiceDate contains missing values.")

    invalid_categories = (
        set(df["transaction_category"].unique())
        - set(VALID_TRANSACTION_CATEGORIES)
    )

    if invalid_categories:
        raise ValueError(
            f"Invalid transaction categories: {sorted(invalid_categories)}"
        )

    invalid_stock_types = (
        set(df["stock_code_type"].unique())
        - set(VALID_STOCK_CODE_TYPES)
    )

    if invalid_stock_types:
        raise ValueError(
            f"Invalid stock-code types: {sorted(invalid_stock_types)}"
        )

    # Transaction category and standard-sale flag
    expected_standard = df["transaction_category"].eq("standard_sale")

    if not df["is_standard_sale"].eq(expected_standard).all():
        raise ValueError(
            "Inconsistent standard_sale classification: "
            "transaction_category and is_standard_sale disagree."
        )

    # Stock-code classification
    expected_stock_types = df["StockCode"].map(
        _expected_stock_code_type
    )

    if not df["stock_code_type"].eq(expected_stock_types).all():
        raise ValueError(
            "stock_code_type does not match StockCode classification."
        )

    # Merchandise eligibility
    expected_merchandise = (
        df["is_standard_sale"]
        & df["stock_code_type"].eq("merchandise")
    )

    if not df["is_merchandise_sale"].eq(expected_merchandise).all():
        raise ValueError(
            "is_merchandise_sale does not match standard-sale "
            "and stock-code eligibility."
        )

    # Financial calculations
    expected_line_value = df["Quantity"] * df["Price"]

    if not np.allclose(
        df["line_value"],
        expected_line_value,
        equal_nan=True,
    ):
        raise ValueError(
            "line_value does not match Quantity * Price."
        )

    expected_standard = df["line_value"].where(
        df["is_standard_sale"], 0.0
    )

    if not np.allclose(
        df["standard_sales_value"],
        expected_standard,
        equal_nan=True,
    ):
        raise ValueError(
            "standard_sales_value does not match expected values."
        )

    expected_merchandise_quantity = df["Quantity"].where(
        expected_merchandise, 0
    )

    if not np.allclose(
        df["merchandise_quantity"],
        expected_merchandise_quantity,
    ):
        raise ValueError(
            "merchandise_quantity does not match merchandise eligibility."
        )

    expected_merchandise_value = df["line_value"].where(
        expected_merchandise, 0.0
    )

    if not np.allclose(
        df["merchandise_sales_value"],
        expected_merchandise_value,
        equal_nan=True,
    ):
        raise ValueError(
            "merchandise_sales_value does not match merchandise eligibility."
        )


# ---------------------------------------------------------------------
# Python-side reconciliation
# ---------------------------------------------------------------------

def _compute_python_reconciliation(
    df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute expected warehouse metrics independently in Python."""

    df_copy = df.copy()

    df_copy["sales_month"] = (
        df_copy["InvoiceDate"]
        .dt.to_period("M")
        .dt.to_timestamp()
    )

    country_df = df_copy.copy()

    country_df["country"] = (
        country_df["Country"]
        .fillna("")
        .astype(str)
        .str.strip()
        .replace("", "Unknown")
    )

    total_rows = len(df_copy)

    standard = df_copy[df_copy["is_standard_sale"]]
    merchandise = df_copy[df_copy["is_merchandise_sale"]]

    monthly = df_copy.groupby("sales_month").agg(
        standard_sales_revenue=("standard_sales_value", "sum"),
        standard_sales_units=("Quantity", lambda x: 0),
    ).reset_index()

    monthly_standard = standard.groupby("sales_month").agg(
        standard_sales_revenue=("standard_sales_value", "sum"),
        standard_sales_order_count=("Invoice", "nunique"),
        standard_sales_units=("Quantity", "sum"),
    ).reset_index()

    monthly_merchandise = merchandise.groupby("sales_month").agg(
        merchandise_sales_revenue=("merchandise_sales_value", "sum"),
        merchandise_sales_order_count=("Invoice", "nunique"),
        merchandise_sales_units=("merchandise_quantity", "sum"),
        merchandise_sale_line_count=("Invoice", "size"),
    ).reset_index()

    monthly_metrics = monthly_standard.merge(
        monthly_merchandise,
        on="sales_month",
        how="outer",
    ).fillna(0)

    country_standard = (
        country_df[country_df["is_standard_sale"]]
        .groupby("country")
        .agg(
            standard_sales_revenue=("standard_sales_value", "sum"),
            standard_sales_order_count=("Invoice", "nunique"),
            standard_sales_units=("Quantity", "sum"),
        )
        .reset_index()
    )

    country_merchandise = (
        country_df[country_df["is_merchandise_sale"]]
        .groupby("country")
        .agg(
            merchandise_sales_revenue=("merchandise_sales_value", "sum"),
            merchandise_sales_order_count=("Invoice", "nunique"),
            merchandise_sales_units=("merchandise_quantity", "sum"),
        )
        .reset_index()
    )

    country_metrics = country_standard.merge(
        country_merchandise,
        on="country",
        how="outer",
    ).fillna(0)

    product_metrics = (
        df_copy.groupby(["StockCode", "stock_code_type"], dropna=False)
        .agg(
            standard_sales_revenue=("standard_sales_value", "sum"),
            standard_sales_order_count=(
                "Invoice",
                lambda x: x[df_copy.loc[x.index, "is_standard_sale"]].nunique(),
            ),
            standard_sales_units=(
                "Quantity",
                lambda x: x[
                    df_copy.loc[x.index, "is_standard_sale"]
                ].sum(),
            ),
            merchandise_sales_revenue=(
                "merchandise_sales_value",
                "sum",
            ),
            merchandise_sales_units=("merchandise_quantity", "sum"),
            merchandise_sale_line_count=(
                "is_merchandise_sale",
                "sum",
            ),
        )
        .reset_index()
        .rename(columns={"StockCode": "stock_code"})
    )

    category_summary = (
        df_copy.groupby("transaction_category")
        .agg(
            row_count=("Invoice", "size"),
            standard_sales_value=("standard_sales_value", "sum"),
            signed_line_value=("line_value", "sum"),
            merchandise_sales_value=("merchandise_sales_value", "sum"),
            merchandise_quantity=("merchandise_quantity", "sum"),
        )
        .reset_index()
    )

    stock_code_type_summary = (
        df_copy.groupby("stock_code_type")
        .agg(
            row_count=("Invoice", "size"),
            standard_sales_value=("standard_sales_value", "sum"),
            merchandise_sales_value=("merchandise_sales_value", "sum"),
            merchandise_quantity=("merchandise_quantity", "sum"),
            merchandise_sale_line_count=("is_merchandise_sale", "sum"),
        )
        .reset_index()
    )

    # Customer-level metrics for identified customers with standard sales
    customer_standard = standard[standard["Customer ID"].notna()]
    customer_metrics = {
        "identified_customer_count": int(customer_standard["Customer ID"].nunique()),
        "customer_standard_sales_revenue": float(customer_standard["standard_sales_value"].sum()),
        "customer_distinct_orders": int(customer_standard["Invoice"].nunique()),
        "customer_standard_sales_units": float(customer_standard["Quantity"].sum()),
    }

    # Monthly customer metrics for identified customers with standard sales
    monthly_customer = (
        customer_standard.groupby("sales_month")
        .agg(
            customer_revenue=("standard_sales_value", "sum"),
            customer_orders=("Invoice", "nunique"),
            customer_units=("Quantity", "sum"),
            active_customer_count=("Customer ID", "nunique"),
        )
        .reset_index()
    )

    return {
        "total_rows": int(total_rows),
        "standard_sales_value": float(
            df_copy["standard_sales_value"].sum()
        ),
        "total_line_value": float(df_copy["line_value"].sum()),
        "merchandise_sales_value": float(
            df_copy["merchandise_sales_value"].sum()
        ),
        "merchandise_quantity": float(
            df_copy["merchandise_quantity"].sum()
        ),
        "merchandise_sale_line_count": int(
            df_copy["is_merchandise_sale"].sum()
        ),
        "monthly_standard": monthly_metrics.to_dict("records"),
        "country_standard": country_metrics.to_dict("records"),
        "product_standard": product_metrics.to_dict("records"),
        "category_summary": category_summary.to_dict("records"),
        "stock_code_type_summary": (
            stock_code_type_summary.to_dict("records")
        ),
        "customer_metrics": customer_metrics,
        "monthly_customer": monthly_customer.to_dict("records"),
    }


# ---------------------------------------------------------------------
# Fact table and views
# ---------------------------------------------------------------------

def _create_fact_table(
    conn: duckdb.DuckDBPyConnection,
    df: pd.DataFrame,
) -> None:
    """Create or replace the fact table."""

    conn.register("temp_analytical_df", df)

    try:
        conn.execute(f"""
            CREATE OR REPLACE TABLE {FACT_TABLE_NAME} AS
            SELECT * FROM temp_analytical_df
        """)
    finally:
        conn.unregister("temp_analytical_df")


def _create_views(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all five reporting views."""

    # 1. Monthly performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_monthly_sales_performance AS
        SELECT
            date_trunc('month', "InvoiceDate")::DATE AS sales_month,

            SUM("standard_sales_value")
                AS standard_sales_revenue,

            COUNT(DISTINCT CASE
                WHEN "is_standard_sale" THEN "Invoice"
            END) AS standard_sales_order_count,

            SUM(CASE
                WHEN "is_standard_sale" THEN "Quantity"
                ELSE 0
            END) AS standard_sales_units,

            SUM("standard_sales_value") /
                NULLIF(COUNT(DISTINCT CASE
                    WHEN "is_standard_sale" THEN "Invoice"
                END), 0) AS average_order_value,

            SUM("standard_sales_value") /
                NULLIF(SUM(CASE
                    WHEN "is_standard_sale" THEN "Quantity"
                    ELSE 0
                END), 0) AS average_selling_price,

            SUM("merchandise_sales_value")
                AS merchandise_sales_revenue,

            COUNT(DISTINCT CASE
                WHEN "is_merchandise_sale" THEN "Invoice"
            END) AS merchandise_sales_order_count,

            SUM("merchandise_quantity")
                AS merchandise_sales_units,

            SUM(CASE
                WHEN "is_merchandise_sale" THEN 1
                ELSE 0
            END) AS merchandise_sale_line_count,

            SUM("merchandise_sales_value") /
                NULLIF(COUNT(DISTINCT CASE
                    WHEN "is_merchandise_sale" THEN "Invoice"
                END), 0) AS merchandise_average_order_value,

            SUM("merchandise_sales_value") /
                NULLIF(SUM("merchandise_quantity"), 0)
                AS merchandise_average_selling_price,

            SUM(CASE
                WHEN "transaction_category" = 'cancellation_invoice'
                THEN 1 ELSE 0
            END) AS cancellation_line_count,

            SUM(CASE
                WHEN "transaction_category" = 'cancellation_invoice'
                THEN "line_value" ELSE 0
            END) AS cancellation_signed_line_value,

            SUM(CASE
                WHEN "transaction_category" = 'accounting_adjustment'
                THEN 1 ELSE 0
            END) AS accounting_adjustment_line_count,

            SUM(CASE
                WHEN "transaction_category" = 'accounting_adjustment'
                THEN "line_value" ELSE 0
            END) AS accounting_adjustment_value,

            SUM(CASE
                WHEN "transaction_category" =
                    'negative_quantity_non_cancellation'
                THEN 1 ELSE 0
            END) AS non_cancellation_negative_quantity_line_count,

            SUM(CASE
                WHEN "transaction_category" =
                    'negative_quantity_non_cancellation'
                THEN "line_value" ELSE 0
            END) AS non_cancellation_negative_quantity_signed_line_value

        FROM {FACT_TABLE_NAME}
        GROUP BY date_trunc('month', "InvoiceDate")::DATE
        ORDER BY sales_month
    """)

    # 2. Country performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_country_sales_performance AS
        WITH country_clean AS (
            SELECT
                CASE
                    WHEN "Country" IS NULL OR TRIM("Country") = ''
                    THEN 'Unknown'
                    ELSE TRIM("Country")
                END AS country,
                *
            FROM {FACT_TABLE_NAME}
        )
        SELECT
            country,

            SUM("standard_sales_value")
                AS standard_sales_revenue,

            COUNT(DISTINCT CASE
                WHEN "is_standard_sale" THEN "Invoice"
            END) AS standard_sales_order_count,

            SUM(CASE
                WHEN "is_standard_sale" THEN "Quantity"
                ELSE 0
            END) AS standard_sales_units,

            SUM("standard_sales_value") /
                NULLIF(COUNT(DISTINCT CASE
                    WHEN "is_standard_sale" THEN "Invoice"
                END), 0) AS average_order_value,

            SUM("merchandise_sales_value")
                AS merchandise_sales_revenue,

            COUNT(DISTINCT CASE
                WHEN "is_merchandise_sale" THEN "Invoice"
            END) AS merchandise_sales_order_count,

            SUM("merchandise_quantity")
                AS merchandise_sales_units,

            SUM("merchandise_sales_value") /
                NULLIF(COUNT(DISTINCT CASE
                    WHEN "is_merchandise_sale" THEN "Invoice"
                END), 0) AS merchandise_average_order_value

        FROM country_clean
        GROUP BY country
        ORDER BY standard_sales_revenue DESC
    """)

    # 3. Product performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_product_sales_performance AS
        SELECT
            "StockCode" AS stock_code,
            "stock_code_type" AS stock_code_type,

            SUM("standard_sales_value")
                AS standard_sales_revenue,

            COUNT(DISTINCT CASE
                WHEN "is_standard_sale" THEN "Invoice"
            END) AS standard_sales_order_count,

            SUM(CASE
                WHEN "is_standard_sale" THEN "Quantity"
                ELSE 0
            END) AS standard_sales_units,

            SUM("standard_sales_value") /
                NULLIF(SUM(CASE
                    WHEN "is_standard_sale" THEN "Quantity"
                    ELSE 0
                END), 0) AS average_selling_price,

            SUM("merchandise_sales_value")
                AS merchandise_sales_revenue,

            SUM("merchandise_quantity")
                AS merchandise_sales_units,

            SUM(CASE
                WHEN "is_merchandise_sale" THEN 1
                ELSE 0
            END) AS merchandise_sale_line_count,

            COUNT(DISTINCT CASE
                WHEN "is_merchandise_sale" THEN "Invoice"
            END) AS merchandise_sales_order_count

        FROM {FACT_TABLE_NAME}
        GROUP BY "StockCode", "stock_code_type"
        ORDER BY standard_sales_revenue DESC
    """)

    # 4. Transaction category summary
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_transaction_category_summary AS
        SELECT
            "transaction_category" AS transaction_category,
            COUNT(*) AS row_count,
            SUM("standard_sales_value") AS standard_sales_value,
            SUM("line_value") AS signed_line_value,
            SUM("merchandise_sales_value") AS merchandise_sales_value,
            SUM("merchandise_quantity") AS merchandise_quantity
        FROM {FACT_TABLE_NAME}
        GROUP BY "transaction_category"
        ORDER BY transaction_category
    """)

    # 5. Stock-code-type summary
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_stock_code_type_summary AS
        SELECT
            "stock_code_type" AS stock_code_type,
            COUNT(*) AS row_count,
            SUM("standard_sales_value") AS standard_sales_value,
            SUM("merchandise_sales_value") AS merchandise_sales_value,
            SUM("merchandise_quantity") AS merchandise_quantity,
            SUM(CASE
                WHEN "is_merchandise_sale" THEN 1
                ELSE 0
            END) AS merchandise_sale_line_count
        FROM {FACT_TABLE_NAME}
        GROUP BY "stock_code_type"
        ORDER BY stock_code_type
    """)

    # 6. Customer sales performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_customer_sales_performance AS
        SELECT
            "Customer ID" AS customer_id,
            SUM("standard_sales_value") AS standard_sales_revenue,
            COUNT(DISTINCT "Invoice") AS standard_sales_order_count,
            SUM("Quantity") AS standard_sales_units,
            SUM("standard_sales_value") / NULLIF(COUNT(DISTINCT "Invoice"), 0) AS average_order_value,
            SUM("Quantity") / NULLIF(COUNT(DISTINCT "Invoice"), 0)::DOUBLE AS units_per_order,
            SUM("standard_sales_value") / NULLIF(SUM("Quantity"), 0) AS average_selling_price,
            MIN("InvoiceDate") AS first_purchase_date,
            MAX("InvoiceDate") AS last_purchase_date
        FROM {FACT_TABLE_NAME}
        WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
        GROUP BY "Customer ID"
        ORDER BY standard_sales_revenue DESC, customer_id ASC
    """)

    # 7. Monthly customer sales performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_monthly_customer_sales_performance AS
        SELECT
            date_trunc('month', "InvoiceDate")::DATE AS sales_month,
            "Customer ID" AS customer_id,
            SUM("standard_sales_value") AS standard_sales_revenue,
            COUNT(DISTINCT "Invoice") AS standard_sales_order_count,
            SUM("Quantity") AS standard_sales_units,
            SUM("standard_sales_value") / NULLIF(COUNT(DISTINCT "Invoice"), 0) AS average_order_value,
            SUM("Quantity") / NULLIF(COUNT(DISTINCT "Invoice"), 0)::DOUBLE AS units_per_order,
            SUM("standard_sales_value") / NULLIF(SUM("Quantity"), 0) AS average_selling_price
        FROM {FACT_TABLE_NAME}
        WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
        GROUP BY date_trunc('month', "InvoiceDate")::DATE, "Customer ID"
        ORDER BY sales_month ASC, standard_sales_revenue DESC, customer_id ASC
    """)


# ---------------------------------------------------------------------
# Reconciliation
# ---------------------------------------------------------------------

def _assert_close(
    name: str,
    sql_value: Any,
    python_value: Any,
) -> None:
    """Raise a descriptive error when numeric metrics do not reconcile."""

    if sql_value is None:
        sql_value = 0.0

    if python_value is None:
        python_value = 0.0

    if not np.isclose(
        float(sql_value),
        float(python_value),
        rtol=1e-9,
        atol=1e-6,
    ):
        raise ValueError(
            f"reconciliation failed: {name} mismatch. "
            f"python={python_value}, sql={sql_value}"
        )


def _verify_reconciliation(
    conn: duckdb.DuckDBPyConnection,
    metrics: dict[str, Any],
) -> bool:
    """Verify fact-table totals and reporting-view reconciliation."""

    sql_rows = conn.execute(
        f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}"
    ).fetchone()[0]

    if sql_rows != metrics["total_rows"]:
        raise ValueError(
            "reconciliation failed: row count mismatch. "
            f"python={metrics['total_rows']}, sql={sql_rows}"
        )

    # Fact table totals
    fact_totals = conn.execute(f"""
        SELECT
            SUM(standard_sales_value),
            SUM(line_value),
            SUM(merchandise_sales_value),
            SUM(merchandise_quantity),
            SUM(CASE WHEN is_merchandise_sale THEN 1 ELSE 0 END)
        FROM {FACT_TABLE_NAME}
    """).fetchone()

    fact_names = [
        "standard_sales_value",
        "total_line_value",
        "merchandise_sales_value",
        "merchandise_quantity",
        "merchandise_sale_line_count",
    ]

    expected_values = [
        metrics["standard_sales_value"],
        metrics["total_line_value"],
        metrics["merchandise_sales_value"],
        metrics["merchandise_quantity"],
        metrics["merchandise_sale_line_count"],
    ]

    for name, sql_value, expected in zip(
        fact_names, fact_totals, expected_values
    ):
        _assert_close(name, sql_value, expected)

    # Reporting-view totals
    view_checks = {
        "vw_monthly_sales_performance": (
            "standard_sales_revenue",
            "standard_sales_units",
            "merchandise_sales_revenue",
            "merchandise_sales_units",
            "merchandise_sale_line_count",
        ),
        "vw_country_sales_performance": (
            "standard_sales_revenue",
            "standard_sales_units",
            "merchandise_sales_revenue",
            "merchandise_sales_units",
        ),
        "vw_product_sales_performance": (
            "standard_sales_revenue",
            "standard_sales_units",
            "merchandise_sales_revenue",
            "merchandise_sales_units",
            "merchandise_sale_line_count",
        ),
        "vw_transaction_category_summary": (
            "standard_sales_value",
            "signed_line_value",
            "merchandise_sales_value",
            "merchandise_quantity",
        ),
        "vw_stock_code_type_summary": (
            "standard_sales_value",
            "merchandise_sales_value",
            "merchandise_quantity",
            "merchandise_sale_line_count",
        ),
    }

    for view_name, columns in view_checks.items():
        sql_totals = conn.execute(
            f"SELECT {', '.join(f'SUM({col})' for col in columns)} "
            f"FROM {view_name}"
        ).fetchone()

        expected = {
            "standard_sales_revenue": metrics["standard_sales_value"],
            "standard_sales_value": metrics["standard_sales_value"],
            "signed_line_value": metrics["total_line_value"],
            "standard_sales_units": float(
                conn.execute(f"""
                    SELECT SUM(Quantity)
                    FROM {FACT_TABLE_NAME}
                    WHERE is_standard_sale
                """).fetchone()[0] or 0
            ),
            "merchandise_sales_revenue": metrics["merchandise_sales_value"],
            "merchandise_sales_value": metrics["merchandise_sales_value"],
            "merchandise_sales_units": metrics["merchandise_quantity"],
            "merchandise_quantity": metrics["merchandise_quantity"],
            "merchandise_sale_line_count": metrics[
                "merchandise_sale_line_count"
            ],
        }

        for column, sql_value in zip(columns, sql_totals):
            _assert_close(
                f"{view_name}.{column}",
                sql_value,
                expected[column],
            )

    # Stock-code-type reconciliation, including individual categories
    sql_stock_types = conn.execute("""
        SELECT
            stock_code_type,
            row_count,
            standard_sales_value,
            merchandise_sales_value,
            merchandise_quantity,
            merchandise_sale_line_count
        FROM vw_stock_code_type_summary
    """).df()

    python_stock_types = pd.DataFrame(
        metrics["stock_code_type_summary"]
    )

    comparison = python_stock_types.merge(
        sql_stock_types,
        on="stock_code_type",
        suffixes=("_python", "_sql"),
        validate="one_to_one",
    )

    if len(comparison) != len(python_stock_types):
        raise ValueError(
            "reconciliation failed: stock-code-type categories differ."
        )

    for column in [
        "row_count",
        "standard_sales_value",
        "merchandise_sales_value",
        "merchandise_quantity",
        "merchandise_sale_line_count",
    ]:
        for _, row in comparison.iterrows():
            _assert_close(
                f"stock_code_type.{row['stock_code_type']}.{column}",
                row[f"{column}_sql"],
                row[f"{column}_python"],
            )

    # Independent customer reconciliation
    cm = metrics.get("customer_metrics", {})
    sql_cust = conn.execute(f"""
        SELECT
            COUNT(DISTINCT customer_id) AS identified_customer_count,
            COALESCE(SUM(standard_sales_revenue), 0.0) AS customer_standard_sales_revenue,
            COALESCE(SUM(standard_sales_units), 0.0) AS customer_standard_sales_units
        FROM vw_customer_sales_performance
    """).fetchone()

    sql_cust_orders = conn.execute(f"""
        SELECT COUNT(DISTINCT "Invoice")
        FROM {FACT_TABLE_NAME}
        WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
    """).fetchone()[0]

    _assert_close("identified_customer_count", sql_cust[0], cm.get("identified_customer_count", 0))
    _assert_close("customer_standard_sales_revenue", sql_cust[1], cm.get("customer_standard_sales_revenue", 0.0))
    _assert_close("customer_standard_sales_units", sql_cust[2], cm.get("customer_standard_sales_units", 0.0))
    _assert_close("customer_distinct_orders", sql_cust_orders, cm.get("customer_distinct_orders", 0))

    # Monthly customer reconciliation
    sql_monthly_cust_view = conn.execute(f"""
        SELECT
            date_trunc('month', "InvoiceDate")::DATE AS sales_month,
            COALESCE(SUM("standard_sales_value"), 0.0) AS customer_revenue,
            COUNT(DISTINCT "Invoice") AS customer_orders,
            COALESCE(SUM("Quantity"), 0.0) AS customer_units
        FROM {FACT_TABLE_NAME}
        WHERE "is_standard_sale" = true AND "Customer ID" IS NOT NULL
        GROUP BY date_trunc('month', "InvoiceDate")::DATE
        ORDER BY sales_month
    """).df()

    python_monthly_cust = pd.DataFrame(metrics.get("monthly_customer", []))

    if python_monthly_cust.empty and sql_monthly_cust_view.empty:
        pass
    elif python_monthly_cust.empty or sql_monthly_cust_view.empty:
        raise ValueError(
            "reconciliation failed: monthly customer view month count mismatch. "
            f"python={len(python_monthly_cust)}, sql={len(sql_monthly_cust_view)}"
        )
    else:
        py_m_cust = python_monthly_cust.copy()
        py_m_cust["sales_month"] = pd.to_datetime(py_m_cust["sales_month"]).dt.date
        sql_m_cust = sql_monthly_cust_view.copy()
        sql_m_cust["sales_month"] = pd.to_datetime(sql_m_cust["sales_month"]).dt.date

        py_months = set(py_m_cust["sales_month"])
        sql_months = set(sql_m_cust["sales_month"])

        if py_months != sql_months:
            missing_in_sql = py_months - sql_months
            missing_in_py = sql_months - py_months
            raise ValueError(
                "reconciliation failed: monthly customer view month sets differ. "
                f"missing_in_sql={sorted(missing_in_sql)}, missing_in_python={sorted(missing_in_py)}"
            )

        m_comp = py_m_cust.merge(
            sql_m_cust,
            on="sales_month",
            suffixes=("_python", "_sql"),
            how="outer",
            validate="one_to_one",
        )

        if len(m_comp) != len(py_m_cust):
            raise ValueError(
                "reconciliation failed: monthly customer view row count mismatch. "
                f"python={len(py_m_cust)}, merged={len(m_comp)}"
            )

        for _, row in m_comp.iterrows():
            month_str = str(row["sales_month"])
            _assert_close(
                f"monthly_customer.{month_str}.customer_revenue",
                row["customer_revenue_sql"],
                row["customer_revenue_python"],
            )
            _assert_close(
                f"monthly_customer.{month_str}.customer_orders",
                row["customer_orders_sql"],
                row["customer_orders_python"],
            )
            _assert_close(
                f"monthly_customer.{month_str}.customer_units",
                row["customer_units_sql"],
                row["customer_units_python"],
            )

    return True


# ---------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------

def build_duckdb_warehouse(
    analytical_df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Build or refresh the DuckDB analytical warehouse."""

    validate_analytical_dataframe(analytical_df)

    python_metrics = _compute_python_reconciliation(
        analytical_df
    )

    db_path_str = str(db_path)
    is_memory = db_path_str == ":memory:"

    if not is_memory:
        Path(db_path_str).parent.mkdir(
            parents=True,
            exist_ok=True,
        )

    conn = None

    try:
        conn = duckdb.connect(db_path_str)

        conn.execute("BEGIN TRANSACTION")

        try:
            _create_fact_table(conn, analytical_df)
            _create_views(conn)

            reconciled = _verify_reconciliation(
                conn,
                python_metrics,
            )

            conn.execute("COMMIT")

        except Exception:
            conn.execute("ROLLBACK")
            raise

        actual_count = conn.execute(
            f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}"
        ).fetchone()[0]

        category_reconciliation = {
            item["transaction_category"]: {
                "row_count": int(item["row_count"]),
                "standard_sales_value": float(
                    item["standard_sales_value"]
                ),
                "signed_line_value": float(
                    item["signed_line_value"]
                ),
                "merchandise_sales_value": float(
                    item["merchandise_sales_value"]
                ),
                "merchandise_quantity": float(
                    item["merchandise_quantity"]
                ),
            }
            for item in python_metrics["category_summary"]
        }

        stock_code_type_reconciliation = {
            item["stock_code_type"]: {
                "row_count": int(item["row_count"]),
                "standard_sales_value": float(
                    item["standard_sales_value"]
                ),
                "merchandise_sales_value": float(
                    item["merchandise_sales_value"]
                ),
                "merchandise_quantity": float(
                    item["merchandise_quantity"]
                ),
                "merchandise_sale_line_count": int(
                    item["merchandise_sale_line_count"]
                ),
            }
            for item in python_metrics["stock_code_type_summary"]
        }

        # Customer reconciliation report
        cm = python_metrics.get("customer_metrics", {})
        customer_reconciliation = {
            "identified_customer_count": int(cm.get("identified_customer_count", 0)),
            "customer_standard_sales_revenue": float(cm.get("customer_standard_sales_revenue", 0.0)),
            "customer_distinct_orders": int(cm.get("customer_distinct_orders", 0)),
            "customer_standard_sales_units": float(cm.get("customer_standard_sales_units", 0.0)),
        }

        report = {
            "database_path": db_path_str,
            "fact_table_name": FACT_TABLE_NAME,
            "total_rows": int(actual_count),
            "distinct_invoice_count": int(
                conn.execute(
                    f'SELECT COUNT(DISTINCT "Invoice") '
                    f'FROM {FACT_TABLE_NAME}'
                ).fetchone()[0]
            ),
            "views_created": VIEW_NAMES.copy(),
            "standard_sales_value": float(
                python_metrics["standard_sales_value"]
            ),
            "signed_line_value": float(
                python_metrics["total_line_value"]
            ),
            "merchandise_sales_value": float(
                python_metrics["merchandise_sales_value"]
            ),
            "merchandise_quantity": float(
                python_metrics["merchandise_quantity"]
            ),
            "merchandise_sale_line_count": int(
                python_metrics["merchandise_sale_line_count"]
            ),
            "category_reconciliation": category_reconciliation,
            "stock_code_type_reconciliation": (
                stock_code_type_reconciliation
            ),
            "customer_reconciliation": customer_reconciliation,
            "reconciled": bool(reconciled),
        }

        logger.info(
            "Warehouse built successfully: %s rows, %s views, "
            "reconciled=%s",
            actual_count,
            len(VIEW_NAMES),
            reconciled,
        )

        return report

    finally:
        if conn is not None:
            conn.close()


def query_view(
    view_name: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Query an approved analytical reporting view."""

    if view_name not in VIEW_NAMES:
        raise ValueError(
            f"Invalid view name: '{view_name}'. "
            f"Allowed views: {VIEW_NAMES}"
        )

    conn = None

    try:
        conn = duckdb.connect(
            str(db_path),
            read_only=True,
        )

        return conn.execute(
            f"SELECT * FROM {view_name}"
        ).df()

    finally:
        if conn is not None:
            conn.close()
