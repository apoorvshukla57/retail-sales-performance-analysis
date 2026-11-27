# Retail Sales Performance Analysis

## Project Overview

This project investigates **why sales changed** using the UCI Online Retail II
dataset. It combines reproducible data engineering, independent analytical
reconciliation, business-driver decomposition, and a four-page Power BI
dashboard to produce evidence-backed findings for business decision-making.

The analytical workflow follows a medallion-style pipeline
(raw, staged/analytical, and warehouse layers), with explicit validation, profiling,
transformation, reconciliation, and audit stages.

The analysis examines revenue and order drivers, product and assortment
performance, customer transitions, geographic performance, and transaction
diagnostics. Measured effects are distinguished from interpretation and
hypotheses; the available data does not establish causality.

## Directory Structure

- `data/` - Data storage
  - `raw/` - Immutable raw source workbook (gitignored)
  - `staging/` - Staged and intermediate artifacts (gitignored)
  - `exports/powerbi/` - Supporting Parquet tables and export manifest
- `notebooks/` - Exploratory analysis and investigation notebooks
- `src/` - Source code
  - `ingestion/` - Excel ingestion and metadata
  - `quality/` - Validation and profiling
  - `transformations/` - Cleaning, standardisation, analytical preparation
  - `warehouse/` - DuckDB analytical warehouse builder and views
  - `pipelines/` - Pipeline orchestration
  - `analysis/` - Revenue, product, customer, country, and integrated analysis
- `tests/` - Unit and integration tests (325 tests)
- `scripts/` - Independent audit, report-generation, and export scripts
- `reports/` - Pipeline outputs, business synthesis, and analytical audit evidence
- `powerbi/` - Final Power BI report (`.pbix`) and PDF export
- `docs/` - Supporting project documentation

## Environment Setup

- **Python version:** 3.9 or higher (per `pyproject.toml`)
- **Create virtual environment:**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\Activate.ps1
  ```
- **Install dependencies:**
  ```powershell
  pip install -r requirements.txt
  ```
  Or install from `pyproject.toml`:
  ```powershell
  pip install -e ".[dev]"
  ```
- **Development/test dependencies** (included in `[dev]`): pytest, ruff, black, jupyter, matplotlib, seaborn

## Dataset Setup

- **Source:** UCI Machine Learning Repository — Online Retail II dataset
  (Chen, D. (2019). Online Retail II. UCI Machine Learning Repository.
  https://doi.org/10.24432/C5CG6D)
- **Required file:** `online_retail_II.xlsx`
- **Required location:** `data/raw/online_retail_II.xlsx`
- The raw workbook is **not included** in the repository (gitignored). Users must
  download it from the UCI repository and place it in `data/raw/`.
- The pipeline creates `data/raw/` and `data/staging/` if they do not exist,
  but the raw workbook must be present before running.

## Getting Started

1. Install dependencies (see Environment Setup above).
2. Obtain the dataset and place it in `data/raw/online_retail_II.xlsx`.
3. Run the full pipeline:
   ```powershell
   python -m src.pipelines.run_pipeline
   ```
4. Run the test suite:
   ```powershell
   python -m pytest -q
   ```

## Pipeline Execution

- **Exact command:** `python -m src.pipelines.run_pipeline`
- **Prerequisites:** Raw workbook at `data/raw/online_retail_II.xlsx`, dependencies installed
- **Expected outputs:**
  - `warehouse.duckdb` — DuckDB analytical warehouse (generated, gitignored)
  - JSON reports in `reports/`: `ingestion_metadata.json`, `validation_report.json`,
    `profiling_report.json`, `transformation_report.json`,
    `transaction_classification_report.json`, `warehouse_report.json`
- **Warehouse regeneration:** `warehouse.duckdb` is generated and gitignored. To
  regenerate, delete the existing file and rerun the pipeline command. The pipeline
  rebuilds the warehouse atomically from the prepared analytical DataFrame.

## Analytical Audit Commands

Run independent reconciliation audits:

```powershell
python -m scripts.audit_customer_analysis
python -m scripts.product_analysis_audit
python -m scripts.audit_integrated_driver_analysis
python -m scripts.audit_country_analysis
python -m scripts.generate_business_synthesis
python -m scripts.audit_business_synthesis
```

These commands generate the business synthesis and independent audit reports in `reports/`:
- `reports/customer_analysis_audit_report.json`
- `reports/product_analysis_audit_report.json`
- `reports/integrated_driver_analysis_audit_report.json`
- `reports/country_analysis_audit_report.json`
- `reports/business_synthesis_report.json`
- `reports/business_synthesis_audit_report.json`

The business synthesis is generated from the analytical outputs and has a
separate audit command. The country audit independently checks country-level
results and reconciliation.

## DuckDB Analytical Warehouse

### Why DuckDB

DuckDB provides a fast, embedded analytical database that runs in-process
without a separate server. It is well suited for local analytical workloads,
supports SQL views over columnar data, and integrates directly with pandas for
reproducible, file-based warehouse builds.

### Architecture

The warehouse is built as the final stage of the pipeline from the prepared
transaction-level analytical DataFrame (`analytical_df`). Python
transformations remain the source of truth for business classification
(e.g. `transaction_category`, `is_standard_sale`, `line_value`,
`standard_sales_value`); SQL views aggregate over these prepared columns and
do not reimplement classification logic.

### Database Location

- Default: `warehouse.duckdb` (project root)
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
| `vw_stock_code_type_summary` | Row counts and values by stock code type | Every stock code type present in the fact table |
| `vw_customer_sales_performance` | Customer-level standard sales metrics (revenue, orders, units, AOV, UPO, ASP, first/last purchase) | Standard-sale records with identified Customer ID only |
| `vw_monthly_customer_sales_performance` | Monthly customer-level standard sales metrics | Standard-sale records with identified Customer ID only, grouped by month |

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
- **Merchandise revenue**: sum of `merchandise_sales_value` for rows where
  `is_merchandise_sale = true`. Merchandise is a subset of standard sales.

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

report = build_duckdb_warehouse(analytical_df, db_path="warehouse.duckdb")
print(report["reconciled"], report["total_rows"])
```

### Querying the Views

Python:

```python
from src.warehouse.duckdb_warehouse import query_view

monthly = query_view("vw_monthly_sales_performance")
products = query_view("vw_product_sales_performance")
customers = query_view("vw_customer_sales_performance")
```

SQL (via DuckDB CLI or Python connection):

```sql
SELECT * FROM vw_monthly_sales_performance ORDER BY sales_month;
SELECT * FROM vw_product_sales_performance ORDER BY standard_sales_revenue DESC LIMIT 20;
SELECT * FROM vw_customer_sales_performance ORDER BY standard_sales_revenue DESC LIMIT 20;
```

## Analytics Engineering & Technical Implementation

This project is built as a modular, reproducible analytics engineering workflow rather than a collection of standalone analysis scripts. The implementation separates data preparation, analytical logic, warehouse operations, validation, and reporting.

### End-to-End Data Pipeline

The workflow follows a structured sequence:

1. **Ingestion and profiling:** Load the source retail transaction data and assess its structure, completeness, and quality.
2. **Cleaning and classification:** Apply documented data-cleaning rules and classify transaction records for downstream analysis.
3. **Analytical preparation:** Transform validated source data into reusable analytical datasets.
4. **Business analysis:** Execute modular analyses covering revenue drivers, customers, countries, products, and integrated business performance.
5. **Warehouse construction:** Build the DuckDB analytical warehouse and its reporting-oriented SQL views.
6. **Data delivery:** Export curated analytical tables to Parquet for consumption by Power BI.
7. **Validation and audit:** Generate independent audit reports and verify key analytical and reconciliation results.

### Modular Python Architecture

- Separate modules organize ingestion, transformations, analytical logic, and warehouse operations.
- Reusable analytical functions reduce duplicated business logic across analyses.
- Dedicated scripts provide explicit entry points for pipeline execution, analysis generation, audits, and Power BI exports.
- Configuration and project metadata are maintained through `pyproject.toml`.

### Data Quality and Validation

Data quality is treated as an integral part of the workflow:

- Validate expected data structures and analytical assumptions.
- Apply explicit transaction classification and transformation rules.
- Produce ingestion, transformation, and warehouse metadata reports.
- Independently audit analytical outputs, including customer, country, product, integrated driver, and business synthesis results.
- Use reconciliation checks to verify that key revenue calculations remain internally consistent.

### Analytical Warehouse and Data Delivery

- DuckDB provides a persistent analytical warehouse with structured tables and SQL views.
- Curated Parquet exports provide a portable interface between Python-based analysis and Power BI.
- An export manifest documents the generated Power BI data extracts.
- Supporting documentation records the Power BI data model, implementation checklist, and DAX measures.

### Automated Testing and Reproducibility

- The project includes automated tests covering pipeline execution, transformations, analytical modules, warehouse operations, and Power BI exports.
- The complete test suite passed **325 tests**.
- The documented setup and execution steps allow the workflow to be reproduced from the source dataset.
- Generated reports and audit outputs provide evidence for reviewing analytical results and data processing.

The implementation focuses on reproducibility, modularity, data integrity, and traceable analytical outputs. It does not claim production orchestration, automated deployment, or real-time processing.

## Reports and Audit Evidence

The `reports/` directory contains pipeline metadata, validation and profiling
outputs, transformation and transaction-classification reports, warehouse
reconciliation results, and independent analytical audit reports.

The repository includes selected JSON reports as reproducibility and audit
evidence. Running the pipeline and audit commands regenerates their respective
outputs. Machine-specific absolute paths are not used in the published
metadata.

The short placeholder file `reports/business_synthesis_report.md` is not a
published deliverable; the structured business synthesis is provided in JSON.

## Power BI Dashboard

The final report is available in `powerbi/`:

- `Retail_Sales_Performance_Analysis.pbix` - Power BI Desktop report
- `Retail_Sales_Performance_Analysis.pdf` - Exported report for review

### Data model and prerequisites

- **Warehouse:** The DuckDB database is generated locally as `warehouse.duckdb`.
- **Driver:** Install the DuckDB ODBC driver on the machine running Power BI
  Desktop.
- **Connection mode:** The report uses imported data; DirectQuery support is
  not assumed.
- **Core model:** The transaction fact table and customer, country, date, and
  product dimensions are imported from the DuckDB warehouse.
- **Supporting analytical tables:** The Power BI export directory contains
  Parquet outputs for revenue decomposition, product decomposition,
  customer transitions, and customer cohorts.
- **Model helper tables:** The report also uses disconnected helper tables
  for revenue-driver and product-lifecycle visual behaviour.

Rebuild the warehouse by running the pipeline, then regenerate the Power BI
supporting exports with:

```powershell
python -m scripts.export_powerbi_tables
```

Open the PBIX in Power BI Desktop and configure local data-source paths and
credentials as required by your environment.

## Methodology and Limitations

- **Standard sales vs. merchandise sales:** Standard sales include all eligible
  sale transactions (including manual/postage). Merchandise revenue is a subset
  restricted to `is_merchandise_sale = true`. They are not interchangeable.
- **Missing Customer ID treatment:** Transactions with missing Customer IDs are
  excluded from customer-level analysis but remain in overall standard-sales
  revenue. Missing-customer revenue is reported separately.
- **Comparison windows:** January–November 2010 vs. January–November 2011.
  December is excluded from both periods. December 2011 is partial and must not
  enter the comparison.
- **ASP interpretation:** Average selling price reflects both price changes and
  product-mix effects. It is not a pure price index.
- **Customer definitions:** "New" means present in the current window but not
  the previous. "Inactive" means present in the previous window but not the
  current. Neither label proves actual acquisition or permanent churn.
- **No causal claims:** The dataset does not contain promotion, campaign, or
  marketing fields. Findings use associative language ("associated with",
  "contributed to") and do not infer causal mechanisms.
- **Product lifecycle:** Continuing/new/discontinued classification is based on
  presence in the two comparison periods, not on revenue positivity.
- **Reconciliation identities:** Four identities are verified:
  1. Identified + Missing = Total standard-sales revenue
  2. Order volume + Units per order + ASP = Total revenue change
  3. Quantity + ASP + Assortment = Merchandise revenue change
  4. Customer transition components = Identified-customer revenue change
- **Data source:** UCI Online Retail II. No external data enrichment is applied.
- **Test suite:** 325 tests passed. The full suite takes approximately
  nine minutes because integrated tests repeatedly load warehouse data.
