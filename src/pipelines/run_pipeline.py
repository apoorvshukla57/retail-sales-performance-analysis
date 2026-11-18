
"""Main pipeline for UCI Online Retail II sales performance analysis.

Pipeline stages:
1. Load source workbook.
2. Validate source data.
3. Generate source profiling report.
4. Resolve verified worksheet overlap.
5. Standardise data types, identifiers, and text values.
6. Flag remaining within-worksheet duplicates.
7. Prepare analytical data and classify transactions.
8. Export audit and analytical reports.
9. Build or refresh the DuckDB analytical warehouse.

The pipeline preserves source data, retains anomalies, and never silently
deletes within-worksheet duplicate records.
"""

import json
from pathlib import Path
from typing import Any, Optional, Union

from src.ingestion.load_data import load_online_retail_data
from src.quality.validate_data import validate_sales_data
from src.quality.profile_data import profile_sales_data

from src.transformations.clean_data import (
    resolve_source_overlap,
    standardize_sales_data,
    flag_duplicate_records,
)

from src.transformations.prepare_analytical_data import (
    prepare_analytical_data,
)
from src.warehouse.duckdb_warehouse import (
    DEFAULT_DB_PATH,
    build_duckdb_warehouse,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_ROOT / "reports"
WAREHOUSE_DB_PATH = PROJECT_ROOT / DEFAULT_DB_PATH


BUSINESS_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]


def save_json_report(
    report: Any,
    output_path: Path,
) -> None:
    """Save a report as formatted JSON."""

    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False,
            default=str,
            allow_nan=False,
        )


def run_pipeline(
    file_path: Optional[Union[str, Path]] = None,
    reports_dir: Union[str, Path] = REPORTS_DIR,
    warehouse_db_path: Optional[Union[str, Path]] = None,
) -> dict:
    """Execute the complete Online Retail II processing pipeline."""

    reports_dir = Path(reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    if warehouse_db_path is None:
        warehouse_db_path = WAREHOUSE_DB_PATH

    print("=" * 65)
    print("ONLINE RETAIL II - DATA PROCESSING PIPELINE")
    print("=" * 65)

    # ---------------------------------------------------------
    # STEP 1: DATA INGESTION
    # ---------------------------------------------------------

    print("\n[1/8] Loading source workbook...")

    raw_df, metadata = load_online_retail_data(
        file_path=file_path
    )

    print(f"Rows loaded: {len(raw_df):,}")
    print(f"Columns loaded: {raw_df.shape[1]}")
    print(f"Worksheets: {metadata.sheets_loaded}")

    save_json_report(
        metadata.to_dict(),
        reports_dir / "ingestion_metadata.json",
    )

    # ---------------------------------------------------------
    # STEP 2: DATA VALIDATION
    # ---------------------------------------------------------

    print("\n[2/8] Validating source data...")

    quality_report = validate_sales_data(raw_df)

    save_json_report(
        quality_report,
        reports_dir / "validation_report.json",
    )

    print(f"Validation passed: {quality_report['passed']}")
    print(
        "Pipeline blocking required: "
        f"{quality_report['should_block_pipeline']}"
    )

    if quality_report["should_block_pipeline"]:
        print("\nCRITICAL DATA QUALITY ISSUES DETECTED.")

        for error in quality_report.get("errors", []):
            print(f" - {error.get('message', error)}")

        raise RuntimeError(
            "Pipeline stopped because critical data quality "
            "validation failures were detected."
        )

    print("Validation completed. Non-critical warnings are retained.")

    # ---------------------------------------------------------
    # STEP 3: SOURCE DATA PROFILING
    # ---------------------------------------------------------

    print("\n[3/8] Profiling source data...")

    profiling_report = profile_sales_data(
        raw_df,
        output_path=reports_dir / "profiling_report.json",
    )

    print(f"Profiled rows: {len(raw_df):,}")
    print("Profiling report saved.")

    # ---------------------------------------------------------
    # STEP 4: RESOLVE VERIFIED SOURCE OVERLAP
    # ---------------------------------------------------------

    print("\n[4/8] Resolving verified worksheet overlap...")

    overlap_resolved_df, transformation_report = resolve_source_overlap(
        raw_df,
        preferred_source="Year 2009-2010",
        strict=True,
    )

    print(
        "Rows removed through verified overlap: "
        f"{transformation_report['rows_removed']:,}"
    )

    print(f"Rows retained: {len(overlap_resolved_df):,}")

    # ---------------------------------------------------------
    # STEP 5: STANDARDISE DATA
    # ---------------------------------------------------------

    print("\n[5/8] Standardising data...")

    standardised_df = standardize_sales_data(
        overlap_resolved_df
    )

    if len(standardised_df) != len(overlap_resolved_df):
        raise RuntimeError(
            "Standardisation unexpectedly changed the row count."
        )

    transformation_report["standardization"] = {
        "rows_before": len(overlap_resolved_df),
        "rows_after": len(standardised_df),
        "rows_removed": (
            len(overlap_resolved_df) - len(standardised_df)
        ),
        "identifier_columns": ["Invoice", "StockCode"],
        "numeric_columns": [
            "Quantity",
            "Price",
            "Customer ID",
        ],
        "date_columns": ["InvoiceDate"],
        "text_columns": ["Description", "Country"],
        "business_flags_created": [
            "is_cancellation_invoice",
            "is_negative_quantity",
            "is_zero_quantity",
            "is_negative_price",
            "is_zero_price",
            "is_missing_customer",
            "is_missing_description",
            "is_accounting_adjustment",
        ],
    }

    print(f"Rows standardised: {len(standardised_df):,}")
    print("Data types and business flags standardised.")

    # ---------------------------------------------------------
    # STEP 6: FLAG REMAINING DUPLICATES
    # ---------------------------------------------------------

    print("\n[6/8] Flagging remaining within-worksheet duplicates...")

    flagged_df = flag_duplicate_records(
        standardised_df
    )

    flagged_rows = int(
        flagged_df["is_duplicate_within_source"].sum()
    )

    duplicate_subset = BUSINESS_COLUMNS + ["source_sheet"]

    excess_duplicates = int(
        flagged_df.duplicated(
            subset=duplicate_subset,
            keep="first",
        ).sum()
    )

    transformation_report["rows_flagged_as_duplicates"] = flagged_rows
    transformation_report["remaining_duplicate_excess"] = (
        excess_duplicates
    )

    transformation_report["duplicate_flagging"] = {
        "rows_processed": len(flagged_df),
        "rows_flagged": flagged_rows,
        "excess_duplicate_occurrences": excess_duplicates,
        "duplicate_key_columns": duplicate_subset,
        "duplicates_deleted": 0,
    }

    print(f"Rows flagged: {flagged_rows:,}")
    print(f"Excess duplicate occurrences: {excess_duplicates:,}")
    print("No remaining duplicate records were deleted.")

    # ---------------------------------------------------------
    # STEP 7: ANALYTICAL DATA PREPARATION
    # ---------------------------------------------------------

    print("\n[7/8] Classifying transactions and calculating values...")

    analytical_df, classification_report = prepare_analytical_data(
        flagged_df
    )

    # Analytical preparation must preserve all input records.
    if len(analytical_df) != len(flagged_df):
        raise RuntimeError(
            "Analytical preparation unexpectedly changed the row count."
        )

    # Verify that every row received a valid transaction category.
    if analytical_df["transaction_category"].isna().any():
        raise RuntimeError(
            "Transaction classification produced missing categories."
        )

    # Verify that standard sales are a subset of the final dataset.
    if int(analytical_df["is_standard_sale"].sum()) != (
        classification_report["categories"]["standard_sale"]["row_count"]
    ):
        raise RuntimeError(
            "Standard sales count does not match the classification report."
        )

    
    transformation_report["analytical_preparation"] = {
        "rows_before": len(flagged_df),
        "rows_after": len(analytical_df),
        "rows_removed": len(flagged_df) - len(analytical_df),

        "transaction_categories": classification_report["category_count"],

        "standard_sale_rows": int(
            analytical_df["is_standard_sale"].sum()
        ),

        "merchandise_sale_rows": int(
            analytical_df["is_merchandise_sale"].sum()
        ),

        "financial_columns_created": [
            "line_value",
            "standard_sales_value",
            "merchandise_sales_value",
        ],

        "classification_columns_created": [
            "transaction_category",
            "is_standard_sale",
            "is_merchandise_sale",
            "stock_code_type",
        ],

        "merchandise_columns_created": [
            "merchandise_quantity",
            "merchandise_sales_value",
        ],

        "stock_code_type_summary": (
            classification_report["stock_code_types"]
        ),

        "transaction_category_column": "transaction_category",
        "stock_code_type_column": "stock_code_type",
    }


    print(f"Rows classified: {len(analytical_df):,}")
    print(
        "Transaction categories: "
        f"{classification_report['category_count']}"
    )
    print(
        "Standard sale rows: "
        f"{int(analytical_df['is_standard_sale'].sum()):,}"
    )
    print(
        "Standard sales value: "
        f"{classification_report['total_standard_sales_value']:,.2f}"
    )

    # ---------------------------------------------------------
    # STEP 8: EXPORT AUDIT AND ANALYTICAL REPORTS
    # ---------------------------------------------------------

    print("\n[8/9] Exporting audit and analytical reports...")

    save_json_report(
        classification_report,
        reports_dir / "transaction_classification_report.json",
    )

    save_json_report(
        transformation_report,
        reports_dir / "transformation_report.json",
    )

    # ---------------------------------------------------------
    # STEP 9: BUILD DUCKDB ANALYTICAL WAREHOUSE
    # ---------------------------------------------------------

    print("\n[9/9] Building DuckDB analytical warehouse...")

    warehouse_report = build_duckdb_warehouse(
        analytical_df,
        db_path=warehouse_db_path,
    )

    save_json_report(
        warehouse_report,
        reports_dir / "warehouse_report.json",
    )

    print(f"Warehouse database: {warehouse_report['database_path']}")
    print(f"Fact table: {warehouse_report['fact_table_name']}")
    print(f"Rows loaded: {warehouse_report['total_rows']:,}")
    print(f"Views created: {len(warehouse_report['views_created'])}")
    print(f"Reconciled: {warehouse_report['reconciled']}")

    # ---------------------------------------------------------
    # PIPELINE SUMMARY
    # ---------------------------------------------------------

    print("\n" + "=" * 65)
    print("PIPELINE EXECUTION SUMMARY")
    print("=" * 65)

    print(f"Original rows: {len(raw_df):,}")

    print(
        "Rows removed through verified overlap: "
        f"{transformation_report['rows_removed']:,}"
    )

    print(f"Final analytical rows: {len(analytical_df):,}")
    print(f"Duplicate rows flagged: {flagged_rows:,}")
    print(f"Duplicate excess retained: {excess_duplicates:,}")

    print(
        "Standard sales value: "
        f"{classification_report['total_standard_sales_value']:,.2f}"
    )

    print(f"Warehouse reconciled: {warehouse_report['reconciled']}")

    print("\nReports generated:")

    report_names = [
        "ingestion_metadata.json",
        "validation_report.json",
        "profiling_report.json",
        "transformation_report.json",
        "transaction_classification_report.json",
        "warehouse_report.json",
    ]

    for report_name in report_names:
        print(f" - {reports_dir / report_name}")

    print("\nPIPELINE COMPLETED SUCCESSFULLY.")

    return {
        "raw_df": raw_df,
        "sales_df": flagged_df,
        "analytical_df": analytical_df,
        "metadata": metadata,
        "quality_report": quality_report,
        "profiling_report": profiling_report,
        "transformation_report": transformation_report,
        "classification_report": classification_report,
        "warehouse_report": warehouse_report,
    }


if __name__ == "__main__":
    run_pipeline()
