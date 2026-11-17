"""DuckDB analytical warehouse for retail sales performance analysis.

This module builds a transactional DuckDB database containing a fact table
and analytical reporting views for sales performance analysis.

Features:
- Transactional database creation with rollback on failure
- Persistent and in-memory database support
- Idempotent warehouse rebuild without duplicate fact rows
- Four analytical reporting views with business-rule compliance
- Comprehensive input validation and Python-SQL reconciliation
- Input DataFrame immutability guarantee
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# -------------------------------------------------------------------------
# Constants
# -------------------------------------------------------------------------

FACT_TABLE_NAME = "fact_retail_transactions"

VIEW_NAMES: list[str] = [
    "vw_monthly_sales_performance",
    "vw_country_sales_performance",
    "vw_product_sales_performance",
    "vw_transaction_category_summary",
]

DEFAULT_DB_PATH = "warehouse.duckdb"

# Required columns that must exist in the analytical DataFrame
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
    "line_value",
    "standard_sales_value",
]

# Numeric columns that must contain only finite values
FINITE_NUMERIC_COLUMNS = [
    "Quantity",
    "Price",
    "line_value",
    "standard_sales_value",
]

# Valid transaction categories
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


# -------------------------------------------------------------------------
# Validation
# -------------------------------------------------------------------------

def validate_analytical_dataframe(df: pd.DataFrame) -> None:
    """Validate the analytical DataFrame before warehouse build.

    Args:
        df: DataFrame to validate.

    Raises:
        TypeError: If input is not a pandas DataFrame.
        ValueError: If validation fails (missing columns, empty, duplicates,
                    non-finite values, missing categories, missing dates,
                    inconsistent classification, or value mismatch).
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("Input DataFrame must not be empty.")

    # Check for duplicate column names
    if df.columns.duplicated().any():
        raise ValueError("DataFrame contains duplicate column names.")

    # Check for missing required columns
    missing_columns = [col for col in REQUIRED_ANALYTICAL_COLUMNS if col not in df.columns]
    if missing_columns:
        raise ValueError(f"missing required columns: {missing_columns}")

    # Check for non-finite numeric values
    for col in FINITE_NUMERIC_COLUMNS:
        if col in df.columns:
            series = df[col]
            if pd.api.types.is_numeric_dtype(series):
                non_finite_mask = ~np.isfinite(series)
                if non_finite_mask.any():
                    raise ValueError(
                        f"Column '{col}' contains non-finite values (inf, -inf, or NaN)."
                    )

    # Check for missing transaction_category values
    if "transaction_category" in df.columns and df["transaction_category"].isna().any():
        raise ValueError("transaction_category contains missing values.")

    # Check for missing InvoiceDate values
    if "InvoiceDate" in df.columns and df["InvoiceDate"].isna().any():
        raise ValueError("InvoiceDate contains missing values.")

    # Check consistency between transaction_category and is_standard_sale
    if "transaction_category" in df.columns and "is_standard_sale" in df.columns:
        inconsistent = df[
            (df["transaction_category"] == "standard_sale") != (df["is_standard_sale"] == True)
        ]
        if len(inconsistent) > 0:
            raise ValueError(
                "Inconsistent standard_sale classification: "
                "transaction_category and is_standard_sale disagree."
            )

    # Validate line_value = Quantity * Price
    if all(col in df.columns for col in ["Quantity", "Price", "line_value"]):
        expected_line_value = df["Quantity"] * df["Price"]
        if not np.allclose(df["line_value"], expected_line_value, equal_nan=True):
            raise ValueError("line_value does not match Quantity * Price.")

    # Validate standard_sales_value: line_value for standard sales, 0 otherwise
    if all(col in df.columns for col in ["line_value", "is_standard_sale", "standard_sales_value"]):
        expected_standard = df["line_value"].where(df["is_standard_sale"], 0.0)
        if not np.allclose(df["standard_sales_value"], expected_standard, equal_nan=True):
            raise ValueError(
                "standard_sales_value does not match expected values: "
                "line_value for standard sales, 0 otherwise."
            )


# -------------------------------------------------------------------------
# Internal: Python-side reconciliation computation
# -------------------------------------------------------------------------

def _compute_python_reconciliation(df: pd.DataFrame) -> dict[str, Any]:
    """Compute expected reconciliation metrics from the DataFrame in Python.

    Args:
        df: Analytical DataFrame.

    Returns:
        Dictionary with reconciliation metrics.
    """
    total_rows = len(df)
    standard_sales_value = float(df.loc[df["is_standard_sale"], "standard_sales_value"].sum())
    total_line_value = float(df["line_value"].sum())

    # Monthly metrics for reconciliation
    df_copy = df.copy()
    df_copy["sales_month"] = df_copy["InvoiceDate"].dt.to_period("M").dt.to_timestamp()

    monthly_standard = df_copy[df_copy["is_standard_sale"]].groupby("sales_month").agg(
        standard_sales_revenue=("standard_sales_value", "sum"),
        standard_sales_order_count=("Invoice", "nunique"),
        standard_sales_units=("Quantity", "sum"),
    ).reset_index()

    # Country metrics - use same column name as SQL view ("country")
    country_df = df_copy.copy()
    country_df["country"] = country_df["Country"].replace("", pd.NA).fillna("Unknown")
    country_df["country"] = country_df["country"].str.strip()
    country_df.loc[country_df["country"] == "", "country"] = "Unknown"

    country_standard = country_df[country_df["is_standard_sale"]].groupby("country").agg(
        standard_sales_revenue=("standard_sales_value", "sum"),
        standard_sales_order_count=("Invoice", "nunique"),
        standard_sales_units=("Quantity", "sum"),
    ).reset_index()

    # Product metrics - use same column name as SQL view ("stock_code")
    product_standard = df_copy[df_copy["is_standard_sale"]].groupby("StockCode").agg(
        standard_sales_revenue=("standard_sales_value", "sum"),
        standard_sales_order_count=("Invoice", "nunique"),
        standard_sales_units=("Quantity", "sum"),
    ).reset_index()
    product_standard = product_standard.rename(columns={"StockCode": "stock_code"})

    # Transaction category summary
    cat_summary = df_copy.groupby("transaction_category").agg(
        row_count=("Invoice", "size"),
        standard_sales_value=("standard_sales_value", "sum"),
        signed_line_value=("line_value", "sum"),
    ).reset_index()

    return {
        "total_rows": total_rows,
        "standard_sales_value": standard_sales_value,
        "total_line_value": total_line_value,
        "monthly_standard": monthly_standard.to_dict("records"),
        "country_standard": country_standard.to_dict("records"),
        "product_standard": product_standard.to_dict("records"),
        "category_summary": cat_summary.to_dict("records"),
    }


# -------------------------------------------------------------------------
# Internal: Database operations
# -------------------------------------------------------------------------

def _create_fact_table(conn: duckdb.DuckDBPyConnection, df: pd.DataFrame) -> None:
    """Create or replace the fact table with all input rows and columns.

    Args:
        conn: DuckDB connection.
        df: Analytical DataFrame.
    """
    # Register DataFrame as a temporary view
    conn.register("temp_analytical_df", df)

    # Create fact table with all columns from the DataFrame
    conn.execute(f"""
        CREATE OR REPLACE TABLE {FACT_TABLE_NAME} AS
        SELECT * FROM temp_analytical_df
    """)

    conn.unregister("temp_analytical_df")


def _create_views(conn: duckdb.DuckDBPyConnection) -> None:
    """Create all analytical reporting views.

    Args:
        conn: DuckDB connection.
    """
    # View 1: Monthly Sales Performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_monthly_sales_performance AS
        WITH monthly AS (
            SELECT
                date_trunc('month', "InvoiceDate")::DATE AS sales_month,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) AS standard_sales_revenue,
                COUNT(DISTINCT CASE WHEN "is_standard_sale" THEN "Invoice" END) AS standard_sales_order_count,
                SUM(CASE WHEN "is_standard_sale" THEN "Quantity" ELSE 0 END) AS standard_sales_units,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) /
                    NULLIF(COUNT(DISTINCT CASE WHEN "is_standard_sale" THEN "Invoice" END), 0) AS average_order_value,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) /
                    NULLIF(SUM(CASE WHEN "is_standard_sale" THEN "Quantity" ELSE 0 END), 0) AS average_selling_price,
                SUM(CASE WHEN "transaction_category" = 'cancellation_invoice' THEN 1 ELSE 0 END) AS cancellation_line_count,
                SUM(CASE WHEN "transaction_category" = 'cancellation_invoice' THEN "line_value" ELSE 0 END) AS cancellation_signed_line_value,
                SUM(CASE WHEN "transaction_category" = 'accounting_adjustment' THEN 1 ELSE 0 END) AS accounting_adjustment_line_count,
                SUM(CASE WHEN "transaction_category" = 'accounting_adjustment' THEN "line_value" ELSE 0 END) AS accounting_adjustment_value,
                SUM(CASE WHEN "transaction_category" = 'negative_quantity_non_cancellation' THEN 1 ELSE 0 END) AS non_cancellation_negative_quantity_line_count,
                SUM(CASE WHEN "transaction_category" = 'negative_quantity_non_cancellation' THEN "line_value" ELSE 0 END) AS non_cancellation_negative_quantity_signed_line_value
            FROM {FACT_TABLE_NAME}
            GROUP BY date_trunc('month', "InvoiceDate")::DATE
        )
        SELECT
            sales_month,
            standard_sales_revenue,
            standard_sales_order_count,
            standard_sales_units,
            average_order_value,
            average_selling_price,
            cancellation_line_count,
            cancellation_signed_line_value,
            accounting_adjustment_line_count,
            accounting_adjustment_value,
            non_cancellation_negative_quantity_line_count,
            non_cancellation_negative_quantity_signed_line_value
        FROM monthly
        ORDER BY sales_month
    """)

    # View 2: Country Sales Performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_country_sales_performance AS
        WITH country_clean AS (
            SELECT
                *,
                CASE
                    WHEN "Country" IS NULL OR TRIM("Country") = '' THEN 'Unknown'
                    ELSE TRIM("Country")
                END AS country_clean
            FROM {FACT_TABLE_NAME}
        ),
        country_agg AS (
            SELECT
                country_clean AS country,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) AS standard_sales_revenue,
                COUNT(DISTINCT CASE WHEN "is_standard_sale" THEN "Invoice" END) AS standard_sales_order_count,
                SUM(CASE WHEN "is_standard_sale" THEN "Quantity" ELSE 0 END) AS standard_sales_units,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) /
                    NULLIF(COUNT(DISTINCT CASE WHEN "is_standard_sale" THEN "Invoice" END), 0) AS average_order_value
            FROM country_clean
            GROUP BY country_clean
        )
        SELECT
            country,
            standard_sales_revenue,
            standard_sales_order_count,
            standard_sales_units,
            average_order_value
        FROM country_agg
        ORDER BY standard_sales_revenue DESC
    """)

    # View 3: Product Sales Performance
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_product_sales_performance AS
        WITH product_agg AS (
            SELECT
                "StockCode" AS stock_code,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) AS standard_sales_revenue,
                COUNT(DISTINCT CASE WHEN "is_standard_sale" THEN "Invoice" END) AS standard_sales_order_count,
                SUM(CASE WHEN "is_standard_sale" THEN "Quantity" ELSE 0 END) AS standard_sales_units,
                SUM(CASE WHEN "is_standard_sale" THEN "standard_sales_value" ELSE 0 END) /
                    NULLIF(SUM(CASE WHEN "is_standard_sale" THEN "Quantity" ELSE 0 END), 0) AS average_selling_price
            FROM {FACT_TABLE_NAME}
            GROUP BY "StockCode"
        )
        SELECT
            stock_code,
            standard_sales_revenue,
            standard_sales_order_count,
            standard_sales_units,
            average_selling_price
        FROM product_agg
        ORDER BY standard_sales_revenue DESC
    """)

    # View 4: Transaction Category Summary
    conn.execute(f"""
        CREATE OR REPLACE VIEW vw_transaction_category_summary AS
        SELECT
            "transaction_category" AS transaction_category,
            COUNT(*) AS row_count,
            SUM("standard_sales_value") AS standard_sales_value,
            SUM("line_value") AS signed_line_value
        FROM {FACT_TABLE_NAME}
        GROUP BY "transaction_category"
        ORDER BY transaction_category
    """)


def _verify_reconciliation(conn: duckdb.DuckDBPyConnection, python_metrics: dict[str, Any]) -> bool:
    """Verify Python-SQL reconciliation.

    Args:
        conn: DuckDB connection.
        python_metrics: Metrics computed in Python.

    Returns:
        True if reconciliation passes.

    Raises:
        ValueError: If reconciliation fails.
    """
    # Verify total row count
    sql_count = conn.execute(f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}").fetchone()[0]
    if sql_count != python_metrics["total_rows"]:
        raise ValueError(
            f"reconciliation failed: row count mismatch. "
            f"python={python_metrics['total_rows']}, sql={sql_count}"
        )

    # Verify standard sales value
    sql_standard = conn.execute(
        f"SELECT SUM(standard_sales_value) FROM {FACT_TABLE_NAME} WHERE is_standard_sale"
    ).fetchone()[0]
    if sql_standard is None:
        sql_standard = 0.0
    if not np.isclose(sql_standard, python_metrics["standard_sales_value"]):
        raise ValueError(
            f"reconciliation failed: standard_sales_value mismatch. "
            f"python={python_metrics['standard_sales_value']}, sql={sql_standard}"
        )

    # Verify total line value
    sql_line = conn.execute(
        f"SELECT SUM(line_value) FROM {FACT_TABLE_NAME}"
    ).fetchone()[0]
    if sql_line is None:
        sql_line = 0.0
    if not np.isclose(sql_line, python_metrics["total_line_value"]):
        raise ValueError(
            f"reconciliation failed: total_line_value mismatch. "
            f"python={python_metrics['total_line_value']}, sql={sql_line}"
        )

    # Verify monthly metrics - check totals only
    monthly_sql = conn.execute("""
        SELECT
            SUM(standard_sales_revenue) as total_revenue,
            SUM(standard_sales_order_count) as total_orders,
            SUM(standard_sales_units) as total_units
        FROM vw_monthly_sales_performance
    """).df()

    if not monthly_sql.empty:
        row = monthly_sql.iloc[0]
        # Get Python totals
        monthly_py = pd.DataFrame(python_metrics["monthly_standard"])
        if not monthly_py.empty:
            py_revenue = monthly_py["standard_sales_revenue"].sum()
            py_orders = monthly_py["standard_sales_order_count"].sum()
            py_units = monthly_py["standard_sales_units"].sum()

            if not np.isclose(row["total_revenue"], py_revenue):
                raise ValueError(
                    f"reconciliation failed: monthly revenue mismatch. "
                    f"python={py_revenue}, sql={row['total_revenue']}"
                )
            if not np.isclose(row["total_orders"], py_orders):
                raise ValueError(
                    f"reconciliation failed: monthly orders mismatch. "
                    f"python={py_orders}, sql={row['total_orders']}"
                )
            if not np.isclose(row["total_units"], py_units):
                raise ValueError(
                    f"reconciliation failed: monthly units mismatch. "
                    f"python={py_units}, sql={row['total_units']}"
                )

    # Verify country metrics - check totals only
    country_sql = conn.execute("""
        SELECT
            SUM(standard_sales_revenue) as total_revenue,
            SUM(standard_sales_order_count) as total_orders,
            SUM(standard_sales_units) as total_units
        FROM vw_country_sales_performance
    """).df()

    if not country_sql.empty:
        row = country_sql.iloc[0]
        country_py = pd.DataFrame(python_metrics["country_standard"])
        if not country_py.empty:
            py_revenue = country_py["standard_sales_revenue"].sum()
            py_orders = country_py["standard_sales_order_count"].sum()
            py_units = country_py["standard_sales_units"].sum()

            if not np.isclose(row["total_revenue"], py_revenue):
                raise ValueError(
                    f"reconciliation failed: country revenue mismatch. "
                    f"python={py_revenue}, sql={row['total_revenue']}"
                )
            if not np.isclose(row["total_orders"], py_orders):
                raise ValueError(
                    f"reconciliation failed: country orders mismatch. "
                    f"python={py_orders}, sql={row['total_orders']}"
                )
            if not np.isclose(row["total_units"], py_units):
                raise ValueError(
                    f"reconciliation failed: country units mismatch. "
                    f"python={py_units}, sql={row['total_units']}"
                )

    # Verify product metrics - check totals only
    product_sql = conn.execute("""
        SELECT
            SUM(standard_sales_revenue) as total_revenue,
            SUM(standard_sales_order_count) as total_orders,
            SUM(standard_sales_units) as total_units
        FROM vw_product_sales_performance
    """).df()

    if not product_sql.empty:
        row = product_sql.iloc[0]
        product_py = pd.DataFrame(python_metrics["product_standard"])
        if not product_py.empty:
            py_revenue = product_py["standard_sales_revenue"].sum()
            py_orders = product_py["standard_sales_order_count"].sum()
            py_units = product_py["standard_sales_units"].sum()

            if not np.isclose(row["total_revenue"], py_revenue):
                raise ValueError(
                    f"reconciliation failed: product revenue mismatch. "
                    f"python={py_revenue}, sql={row['total_revenue']}"
                )
            if not np.isclose(row["total_orders"], py_orders):
                raise ValueError(
                    f"reconciliation failed: product orders mismatch. "
                    f"python={py_orders}, sql={row['total_orders']}"
                )
            if not np.isclose(row["total_units"], py_units):
                raise ValueError(
                    f"reconciliation failed: product units mismatch. "
                    f"python={py_units}, sql={row['total_units']}"
                )

    # Verify category summary - check totals only
    cat_sql = conn.execute("""
        SELECT
            SUM(row_count) as total_rows,
            SUM(standard_sales_value) as total_standard_sales,
            SUM(signed_line_value) as total_line_value
        FROM vw_transaction_category_summary
    """).df()

    if not cat_sql.empty:
        row = cat_sql.iloc[0]
        cat_py = pd.DataFrame(python_metrics["category_summary"])
        if not cat_py.empty:
            py_rows = cat_py["row_count"].sum()
            py_standard = cat_py["standard_sales_value"].sum()
            py_line = cat_py["signed_line_value"].sum()

            if not np.isclose(row["total_rows"], py_rows):
                raise ValueError(
                    f"reconciliation failed: category rows mismatch. "
                    f"python={py_rows}, sql={row['total_rows']}"
                )
            if not np.isclose(row["total_standard_sales"], py_standard):
                raise ValueError(
                    f"reconciliation failed: category standard_sales mismatch. "
                    f"python={py_standard}, sql={row['total_standard_sales']}"
                )
            if not np.isclose(row["total_line_value"], py_line):
                raise ValueError(
                    f"reconciliation failed: category line_value mismatch. "
                    f"python={py_line}, sql={row['total_line_value']}"
                )

    return True


# -------------------------------------------------------------------------
# Public API
# -------------------------------------------------------------------------

def build_duckdb_warehouse(
    analytical_df: pd.DataFrame,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> dict[str, Any]:
    """Build or refresh the DuckDB analytical warehouse.

    Creates a transactional database with a fact table and four reporting views.
    Performs comprehensive validation and Python-SQL reconciliation.

    Args:
        analytical_df: Prepared analytical DataFrame from prepare_analytical_data().
        db_path: Database file path, or ":memory:" for in-memory database.

    Returns:
        Report dictionary with keys:
        - database_path: str
        - fact_table_name: str
        - total_rows: int
        - views_created: List[str]
        - standard_sales_value: float
        - reconciled: bool

    Raises:
        ValueError: If validation fails or reconciliation fails.
        TypeError: If input is not a DataFrame.
    """
    # Validate input
    validate_analytical_dataframe(analytical_df)

    # Compute Python-side reconciliation metrics before any DB operations
    python_metrics = _compute_python_reconciliation(analytical_df)

    # Normalize db_path
    db_path_str = str(db_path)
    is_memory = db_path_str == ":memory:"

    # For persistent databases, ensure parent directory exists
    if not is_memory:
        Path(db_path_str).parent.mkdir(parents=True, exist_ok=True)

    # Use a single connection for the entire transaction
    conn = None
    try:
        conn = duckdb.connect(db_path_str)

        # Begin transaction
        conn.execute("BEGIN TRANSACTION")

        try:
            # Create/replace fact table
            _create_fact_table(conn, analytical_df)

            # Create all views
            _create_views(conn)

            # Verify reconciliation
            _verify_reconciliation(conn, python_metrics)

            # Commit transaction
            conn.execute("COMMIT")

        except Exception:
            # Rollback on any error
            conn.execute("ROLLBACK")
            raise

        # Verify row count after commit
        actual_count = conn.execute(f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}").fetchone()[0]

        # Build category-level reconciliation details.
        category_reconciliation = {
            item["transaction_category"]: {
                "row_count": int(item["row_count"]),
                "standard_sales_value": float(
                    item["standard_sales_value"]
                ),
                "signed_line_value": float(
                    item["signed_line_value"]
                ),
            }
            for item in python_metrics["category_summary"]
        }

        # Build the complete warehouse audit report.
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
            "category_reconciliation": category_reconciliation,
            "reconciled": True,
        }

        logger.info(
            "Warehouse built successfully: %s rows, %s views, reconciled=%s",
            actual_count, len(VIEW_NAMES), report["reconciled"]
        )

        return report

    finally:
        if conn is not None:
            conn.close()


def query_view(
    view_name: str,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> pd.DataFrame:
    """Query a specific analytical view from the warehouse.

    Args:
        view_name: Name of the view to query. Must be in VIEW_NAMES.
        db_path: Database file path, or ":memory:".

    Returns:
        DataFrame with view results.

    Raises:
        ValueError: If view_name is not in the allowed VIEW_NAMES.
    """
    if view_name not in VIEW_NAMES:
        raise ValueError(
            f"Invalid view name: '{view_name}'. "
            f"Allowed views: {VIEW_NAMES}"
        )

    db_path_str = str(db_path)
    conn = None
    try:
        conn = duckdb.connect(db_path_str, read_only=True)
        result = conn.execute(f"SELECT * FROM {view_name}").df()
        return result
    finally:
        if conn is not None:
            conn.close()