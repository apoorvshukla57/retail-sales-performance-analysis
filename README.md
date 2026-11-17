# Retail Sales Performance Analysis

## Project Overview

This project analyzes the UCI Online Retail II dataset to derive actionable
sales performance and business driver insights. It follows a medallion-style
pipeline (raw → staged/analytical → warehouse) with explicit validation,
profiling, transformation, and reconciliation stages.

## Directory Structure

- `data/` - Data storage
  - `raw/` - Immutable raw source files (Excel workbook)
  - `staging/` - Staged and intermediate data artifacts
  - `warehouse/` - DuckDB analytical database
- `notebooks/` - Exploratory analysis and investigation notebooks
- `src/` - Source code
  - `ingestion/` - Excel ingestion and metadata
  - `quality/` - Validation and profiling
  - `transformations/` - Cleaning, standardisation, analytical preparation
  - `warehouse/` - DuckDB analytical warehouse builder and views
  - `pipelines/` - Pipeline orchestration
- `tests/` - Unit and integration tests
- `reports/` - Generated JSON audit and warehouse reports

## Getting Started

1. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
2. Run the test suite:
   ```powershell
   python -m pytest -q
   ```
3. Run the full pipeline (requires the source workbook in `data/raw/`):
   ```powershell
   python -m src.pipelines.run_pipeline
   ```

## DuckDB Analytical Warehouse

### Why DuckDB

DuckDB provides a fast, embedded analytical database that runs in-process
without a separate server. It is well suited for local analytical workloads,
supports SQL views over Parquet/columnar data patterns, and integrates
directly with pandas for reproducible, file-based warehouse builds.

### Architecture

The warehouse is built as the final stage of the pipeline from the prepared
transaction-level analytical DataFrame (`analytical_df`). Python
transformations remain the source of truth for business classification
(e.g. `transaction_category`, `is_standard_sale`, `line_value`,
`standard_sales_value`); SQL views aggregate over these prepared columns and
do not reimplement classification logic.

### Database Location

- Default: `data/warehouse/retail_analytics.duckdb`
- Configurable via the `warehouse_db_path` argument to `run_pipeline`
- In-memory builds (`:memory:`) are supported for testing

### Fact Table

`fact_retail_transactions`

- Preserves transaction-level granularity (no aggregation on load)
- Preserves all source, provenance, quality-flag, and analytical columns
- Created or replaced atomically within a transaction; rebuilds do not
  duplicate rows

### SQL Views

| View | Description | Scope |
| --- | --- | --- |
| `vw_monthly_sales_performance` | Monthly standard sales metrics plus cancellation, non-cancellation negative-quantity, and accounting-adjustment measures | All transactions grouped by calendar month |
| `vw_country_sales_performance` | Country-level standard sales metrics | Standard-sale records only; rows with missing country excluded from view (retained in fact table) |
| `vw_product_sales_performance` | Product-level standard sales metrics grouped by StockCode | Standard-sale records only |
| `vw_transaction_category_summary` | Row counts and values by transaction category | Every category present in the fact table |

### Metric Definitions

- **Standard sales revenue**: sum of `standard_sales_value` (prepared by Python;
  standard-sale records only). This is **not** net revenue after cancellations.
- **Standard sales order count**: count of distinct `Invoice` values among
  standard-sale records.
- **Standard sales units**: sum of `Quantity` among standard-sale records.
- **Average order value (AOV)**: standard sales revenue ÷ standard sales order
  count (zero-safe).
- **Average selling price**: standard sales revenue ÷ standard sales units
  (zero-safe; used in product/monthly views as defined).
- **Cancellation signed line value / count**: aggregated from rows where
  `transaction_category = 'cancellation_invoice'`. Cancellations are reported
  separately and are not subtracted from standard sales revenue.
- **Non-cancellation negative-quantity measures**: aggregated from rows where
  `transaction_category = 'negative_quantity_non_cancellation'`.
- **Accounting adjustment value / count**: aggregated from rows where
  `transaction_category = 'accounting_adjustment'`. Adjustments are not mixed
  into standard sales revenue.

The warehouse does **not** provide accounting-certified net revenue and does
**not** assume cancellations represent matched refunds.

### Reconciliation Methodology

After loading, the warehouse reconciles against the source analytical
DataFrame and raises an error on any discrepancy:

- Total row count
- Distinct invoice count
- Total standard sales value
- Total signed line value
- Per-category row counts, signed line values, and standard sales values

Floating-point comparisons use a small tolerance. A structured reconciliation
report is returned by the builder and exported as `reports/warehouse_report.json`.

### Building the Warehouse

Via the pipeline (recommended):

```powershell
python -m src.pipelines.run_pipeline
```

Programmatically:

```python
from src.warehouse.duckdb_warehouse import build_duckdb_warehouse

report = build_duckdb_warehouse(analytical_df, db_path="data/warehouse/retail_analytics.duckdb")
print(report["reconciled"], report["total_rows"])
```

### Querying the Views

Python:

```python
from src.warehouse.duckdb_warehouse import query_view

monthly = query_view("vw_monthly_sales_performance")
country = query_view("vw_country_sales_performance")
products = query_view("vw_product_sales_performance")
categories = query_view("vw_transaction_category_summary")
```

SQL (via DuckDB CLI or Python connection):

```sql
SELECT * FROM vw_monthly_sales_performance ORDER BY sales_month;
SELECT * FROM vw_country_sales_performance ORDER BY standard_sales_revenue DESC;
SELECT * FROM vw_product_sales_performance ORDER BY standard_sales_revenue DESC LIMIT 20;
SELECT * FROM vw_transaction_category_summary;
```

## Reports

Pipeline runs export JSON reports to `reports/`:

- `ingestion_metadata.json`
- `validation_report.json`
- `profiling_report.json`
- `transformation_report.json`
- `transaction_classification_report.json`
- `warehouse_report.json`