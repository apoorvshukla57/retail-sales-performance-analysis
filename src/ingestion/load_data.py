
"""Excel ingestion for the UCI Online Retail II dataset.

This module reads the raw Excel workbook and nothing else.

Original column names and source values are preserved.
Data cleaning and standardisation belong in
src.transformations.clean_data.

Each financial-year worksheet is read independently,
validated against the expected schema, and combined.
"""

from pathlib import Path
from typing import List, Optional, Tuple

import pandas as pd

from src.utils import IngestionMetadata, compute_file_sha256


# Original columns in the UCI Online Retail II dataset.
EXPECTED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]

# Columns added by this ingestion module.
PROVENANCE_COLUMNS = [
    "source_sheet",
    "source_year",
]


def _validate_expected_columns(
    expected_columns: List[str],
) -> None:
    """Validate the expected source schema configuration."""

    if not expected_columns:
        raise ValueError(
            "Expected columns cannot be empty."
        )

    if len(expected_columns) != len(set(expected_columns)):
        raise ValueError(
            "Expected columns must not contain duplicates."
        )

    reserved_columns = (
        set(expected_columns).intersection(PROVENANCE_COLUMNS)
    )

    if reserved_columns:
        raise ValueError(
            "Expected columns cannot use reserved provenance "
            f"names: {sorted(reserved_columns)}"
        )


def _derive_source_year(
    sheet_name: str,
) -> Optional[str]:
    """Extract the financial-year label from a worksheet name."""

    if sheet_name.startswith("Year "):
        return sheet_name.replace("Year ", "", 1).strip()

    return None


def list_worksheets(file_path: str) -> List[str]:
    """Return all worksheet names in an Excel workbook."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Workbook not found: {path}"
        )

    with pd.ExcelFile(
        path,
        engine="openpyxl",
    ) as excel_file:
        return excel_file.sheet_names


def load_online_retail_data(
    file_path: Optional[str] = None,
    sheet_name: Optional[str] = None,
    expected_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, IngestionMetadata]:
    """Load one or all worksheets from the Online Retail II workbook.

    Parameters
    ----------
    file_path:
        Path to the Excel workbook. Defaults to
        data/raw/online_retail_II.xlsx.

    sheet_name:
        Optional worksheet name. If omitted, all worksheets
        are loaded.

    expected_columns:
        Expected original source columns. Defaults to
        EXPECTED_COLUMNS.

    Returns
    -------
    Tuple[pd.DataFrame, IngestionMetadata]
        Combined raw DataFrame and ingestion metadata.

    Notes
    -----
    This function does not clean, standardise, filter,
    or delete source records.

    Pandas' Excel type inference is preserved.
    """

    # Resolve the workbook path.
    if file_path is None:
        path = Path("data/raw/online_retail_II.xlsx")
    else:
        path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Workbook not found: {path}"
        )

    # Select and validate the expected schema.
    columns_to_validate = (
        EXPECTED_COLUMNS
        if expected_columns is None
        else expected_columns
    )

    _validate_expected_columns(columns_to_validate)

    frames = []
    sheets_loaded = []
    schema_issues = {}

    # Read workbook metadata and identify worksheets.
    with pd.ExcelFile(
        path,
        engine="openpyxl",
    ) as excel_file:

        available_sheets = excel_file.sheet_names

        if not available_sheets:
            raise ValueError(
                "The Excel workbook contains no worksheets."
            )

        # Select requested worksheets.
        if sheet_name is not None:

            if sheet_name not in available_sheets:
                raise ValueError(
                    f"Worksheet '{sheet_name}' not found. "
                    f"Available worksheets: {available_sheets}"
                )

            sheets_to_load = [sheet_name]

        else:
            sheets_to_load = available_sheets

        # Process each worksheet independently.
        for name in sheets_to_load:

            # Read the worksheet without standardising columns.
            df = pd.read_excel(
                path,
                sheet_name=name,
                engine="openpyxl",
            )

            # Identify missing expected columns.
            missing_columns = [
                column
                for column in columns_to_validate
                if column not in df.columns
            ]

            # Identify unexpected source columns.
            unexpected_columns = [
                column
                for column in df.columns
                if column not in columns_to_validate
            ]

            # Record schema differences.
            schema_issues[name] = {
                "missing_columns": missing_columns,
                "unexpected_columns": unexpected_columns,
            }

            # Prevent accidental overwriting of source columns.
            collisions = (
                set(df.columns).intersection(PROVENANCE_COLUMNS)
            )

            if collisions:
                raise ValueError(
                    f"Worksheet '{name}' contains reserved "
                    f"provenance columns: {sorted(collisions)}"
                )

            # Add provenance information.
            df["source_sheet"] = name
            df["source_year"] = _derive_source_year(name)

            frames.append(df)
            sheets_loaded.append(name)

    if not frames:
        raise ValueError(
            "No worksheets were loaded from the workbook."
        )

    # Combine worksheets without deleting or filtering records.
    combined_df = pd.concat(
        frames,
        ignore_index=True,
    )

    # Calculate workbook metadata.
    metadata = IngestionMetadata(
        file_path=str(path.resolve()),
        file_name=path.name,
        file_size_bytes=path.stat().st_size,
        file_hash=compute_file_sha256(path),
        sheets_loaded=sheets_loaded,
        total_rows=len(combined_df),
        total_columns=len(combined_df.columns),
        schema_issues=schema_issues,
    )

    return combined_df, metadata
