import sys
from pathlib import Path

import duckdb

# Add the project root to Python's import path.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.warehouse.duckdb_warehouse import (
    DEFAULT_DB_PATH,
    FACT_TABLE_NAME,
)

con = duckdb.connect(str(DEFAULT_DB_PATH), read_only=True)
table = f'"{FACT_TABLE_NAME}"'


def display(title, query):
    print("\n" + "=" * 110)
    print(title)
    print("=" * 110)

    result = con.execute(query).df()

    if result.empty:
        print("No records found.")
    else:
        print(result.to_string(index=False))

    return result


# A. StockCode M: largest individual revenue entries

manual_sql = f"""
SELECT
    "Invoice",
    "InvoiceDate",
    "Country",
    "Quantity",
    "Price",
    standard_sales_value,
    "Description",
    source_sheet
FROM {table}
WHERE
    is_standard_sale = TRUE
    AND CAST("StockCode" AS VARCHAR) = 'M'
    AND YEAR("InvoiceDate") IN (2010, 2011)
    AND MONTH("InvoiceDate") BETWEEN 1 AND 11
ORDER BY standard_sales_value DESC
LIMIT 30
"""

display("STOCKCODE M: TOP 30 INDIVIDUAL REVENUE LINES", manual_sql)


# B. Denmark: unusually large, low-price transaction lines

denmark_outliers_sql = f"""
SELECT
    "Invoice",
    "InvoiceDate",
    CAST("StockCode" AS VARCHAR) AS stock_code,
    "Description",
    "Quantity",
    "Price",
    standard_sales_value,
    "Country",
    source_sheet
FROM {table}
WHERE
    is_standard_sale = TRUE
    AND "Country" = 'Denmark'
    AND YEAR("InvoiceDate") IN (2010, 2011)
    AND MONTH("InvoiceDate") BETWEEN 1 AND 11
    AND "Quantity" >= 1000
    AND "Price" <= 0.15
ORDER BY "Quantity" DESC
"""

display(
    "DENMARK: LARGE QUANTITY / LOW PRICE LINES",
    denmark_outliers_sql,
)


# C. Denmark: quantify the effect of these lines

denmark_sensitivity_sql = f"""
SELECT
    YEAR("InvoiceDate") AS sales_year,

    COUNT(*) AS all_standard_sales_lines,
    COUNT(DISTINCT "Invoice") AS all_orders,
    SUM("Quantity") AS all_units,
    ROUND(SUM(standard_sales_value), 2) AS all_revenue,

    SUM(
        CASE
            WHEN "Quantity" >= 1000 AND "Price" <= 0.15
            THEN 1 ELSE 0
        END
    ) AS unusual_lines,

    COUNT(DISTINCT CASE
        WHEN "Quantity" >= 1000 AND "Price" <= 0.15
        THEN "Invoice"
    END) AS unusual_line_orders,

    SUM(
        CASE
            WHEN "Quantity" >= 1000 AND "Price" <= 0.15
            THEN "Quantity" ELSE 0
        END
    ) AS unusual_units,

    ROUND(SUM(
        CASE
            WHEN "Quantity" >= 1000 AND "Price" <= 0.15
            THEN standard_sales_value ELSE 0
        END
    ), 2) AS unusual_revenue,

    SUM(
        CASE
            WHEN "Quantity" < 1000 OR "Price" > 0.15
            THEN "Quantity" ELSE 0
        END
    ) AS remaining_units,

    ROUND(SUM(
        CASE
            WHEN "Quantity" < 1000 OR "Price" > 0.15
            THEN standard_sales_value ELSE 0
        END
    ), 2) AS remaining_revenue

FROM {table}
WHERE
    is_standard_sale = TRUE
    AND "Country" = 'Denmark'
    AND YEAR("InvoiceDate") IN (2010, 2011)
    AND MONTH("InvoiceDate") BETWEEN 1 AND 11
GROUP BY 1
ORDER BY 1
"""

display("DENMARK: SENSITIVITY ANALYSIS", denmark_sensitivity_sql)


# D. Merchandise performance excluding M and DOT.
# This is a sensitivity view, not a replacement for total sales.

merchandise_sql = f"""
SELECT
    YEAR("InvoiceDate") AS sales_year,

    COUNT(*) AS line_count,
    COUNT(DISTINCT "Invoice") AS order_count,
    SUM("Quantity") AS units,
    ROUND(SUM(standard_sales_value), 2) AS revenue,

    ROUND(
        SUM(standard_sales_value) / NULLIF(SUM("Quantity"), 0),
        4
    ) AS weighted_asp

FROM {table}
WHERE
    is_standard_sale = TRUE
    AND YEAR("InvoiceDate") IN (2010, 2011)
    AND MONTH("InvoiceDate") BETWEEN 1 AND 11
    AND CAST("StockCode" AS VARCHAR) NOT IN ('M', 'DOT')

GROUP BY 1
ORDER BY 1
"""

display(
    "SENSITIVITY: MERCHANDISE EXCLUDING M AND DOT",
    merchandise_sql,
)


display(
    "DENMARK: THE THREE HIGH-VOLUME INVOICES",
    f"""
    SELECT
        CAST("Invoice" AS VARCHAR) AS invoice,
        MIN("InvoiceDate") AS invoice_date,
        COUNT(*) AS line_count,
        COUNT(DISTINCT "StockCode") AS distinct_products,
        SUM("Quantity") AS total_units,
        SUM("standard_sales_value") AS total_revenue
    FROM {table}
    WHERE "Country" = 'Denmark'
      AND CAST("Invoice" AS VARCHAR) IN ('495194', '497946', '501534')
      AND is_standard_sale = TRUE
    GROUP BY CAST("Invoice" AS VARCHAR)
    ORDER BY invoice
    """
)

display(
    "SPECIAL CODES: M, DOT AND POST BY YEAR",
    f"""
    SELECT
        YEAR("InvoiceDate") AS sales_year,
        "StockCode" AS stock_code,
        ANY_VALUE("Description") AS description,
        COUNT(*) AS line_count,
        COUNT(DISTINCT "Invoice") AS order_count,
        SUM("Quantity") AS units,
        SUM("standard_sales_value") AS revenue
    FROM {table}
    WHERE "StockCode" IN ('M', 'DOT', 'POST')
      AND (
    (
        "InvoiceDate" >= DATE '2010-01-01'
        AND "InvoiceDate" < DATE '2010-12-01'
    )
    OR
    (
        "InvoiceDate" >= DATE '2011-01-01'
        AND "InvoiceDate" < DATE '2011-12-01'
    )
)
      AND is_standard_sale = TRUE
    GROUP BY YEAR("InvoiceDate"), "StockCode"
    ORDER BY sales_year, stock_code
    """
)


    
display(
    "FINAL MERCHANDISE PERFORMANCE: EXCLUDING M, DOT AND POST",
    f"""
    SELECT
        YEAR("InvoiceDate") AS sales_year,

        COUNT(*) AS line_count,

        COUNT(DISTINCT "Invoice") AS order_count,

        SUM("Quantity") AS units,

        SUM("standard_sales_value") AS merchandise_revenue,

        SUM("standard_sales_value")
            / NULLIF(SUM("Quantity"), 0)
            AS weighted_average_selling_price

    FROM {table}

    WHERE is_standard_sale = TRUE

      AND "StockCode" NOT IN ('M', 'DOT', 'POST')

      AND (
            (
                "InvoiceDate" >= DATE '2010-01-01'
                AND "InvoiceDate" < DATE '2010-12-01'
            )
            OR
            (
                "InvoiceDate" >= DATE '2011-01-01'
                AND "InvoiceDate" < DATE '2011-12-01'
            )
      )

    GROUP BY YEAR("InvoiceDate")

    ORDER BY sales_year
    """
)

con.close()
