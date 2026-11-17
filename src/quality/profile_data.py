"""Detailed profiling for the UCI Online Retail II dataset.

This module investigates data patterns and anomalies without modifying
the original DataFrame or making cleaning decisions.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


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

GROUPING_COLUMNS = ["source_sheet", "source_year"]


def _to_json_safe(value: Any) -> Any:
    """Convert Pandas and NumPy values into JSON-compatible values."""
    if isinstance(value, dict):
        return {str(k): _to_json_safe(v) for k, v in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_json_safe(v) for v in value]

    if pd.isna(value):
        return None

    if hasattr(value, "item"):
        return _to_json_safe(value.item())

    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()

    return value


def _records_to_json_safe(df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Convert a small DataFrame sample into JSON-compatible records."""
    return _to_json_safe(df.to_dict(orient="records"))


def _require_columns(df: pd.DataFrame) -> None:
    """Ensure the DataFrame contains the expected source columns."""
    missing = [column for column in BUSINESS_COLUMNS if column not in df.columns]

    if missing:
        raise ValueError(
            f"Cannot profile the dataset. Missing required columns: {missing}"
        )


def _profile_missing_values(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarise missing values overall and by source worksheet/year."""
    missing_counts = df[BUSINESS_COLUMNS].isna().sum()

    overall = {
        column: {
            "missing_count": int(missing_counts[column]),
            "missing_percentage": round(
                float(missing_counts[column] / len(df) * 100), 4
            ) if len(df) else 0.0,
        }
        for column in BUSINESS_COLUMNS
    }

    grouped = {}

    available_group_columns = [
        column for column in GROUPING_COLUMNS if column in df.columns
    ]

    if available_group_columns:
        grouped_df = df.groupby(
            available_group_columns,
            dropna=False,
            sort=True,
        )

        for group_key, group in grouped_df:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)

            group_name = " | ".join(
                f"{column}={value}"
                for column, value in zip(available_group_columns, group_key)
            )

            grouped[group_name] = {
                "row_count": int(len(group)),
                "missing_values": {
                    column: {
                        "missing_count": int(group[column].isna().sum()),
                        "missing_percentage": round(
                            float(group[column].isna().mean() * 100), 4
                        ),
                    }
                    for column in BUSINESS_COLUMNS
                },
            }

    return {
        "total_missing_cells": int(missing_counts.sum()),
        "overall": overall,
        "by_source_group": grouped,
    }


def _profile_duplicates(df: pd.DataFrame) -> Dict[str, Any]:
    """Compare duplicates across business columns and across all columns."""
    business_duplicate_mask = df.duplicated(
        subset=BUSINESS_COLUMNS,
        keep=False,
    )

    business_excess_mask = df.duplicated(
        subset=BUSINESS_COLUMNS,
        keep="first",
    )

    business_duplicate_groups = (
        df.loc[business_duplicate_mask]
        .groupby(BUSINESS_COLUMNS, dropna=False)
        .size()
    )

    full_duplicate_mask = df.duplicated(keep=False)
    full_excess_mask = df.duplicated(keep="first")

    return {
        "business_columns": {
            "columns_compared": BUSINESS_COLUMNS,
            "rows_in_duplicate_groups": int(business_duplicate_mask.sum()),
            "excess_duplicate_rows": int(business_excess_mask.sum()),
            "duplicate_groups": int((business_duplicate_groups > 1).sum()),
        },
        "all_columns_including_provenance": {
            "rows_in_duplicate_groups": int(full_duplicate_mask.sum()),
            "excess_duplicate_rows": int(full_excess_mask.sum()),
        },
        "interpretation": (
            "Duplicate counts are descriptive only. No rows are removed. "
            "Repeated invoice numbers alone are not treated as duplicates."
        ),
    }


def _profile_quantity_and_cancellations(
    df: pd.DataFrame,
    sample_limit: int = 10,
) -> Dict[str, Any]:
    """Investigate negative quantities and cancellation invoice prefixes."""
    working = df.copy()

    invoice_text = working["Invoice"].astype("string").str.strip()
    is_cancellation = invoice_text.str.upper().str.startswith(
        "C", na=False
    )

    quantity = pd.to_numeric(working["Quantity"], errors="coerce")

    negative_quantity = quantity < 0
    zero_quantity = quantity == 0

    negative_without_prefix = negative_quantity & ~is_cancellation
    cancellation_without_negative = is_cancellation & ~negative_quantity
    cancellation_with_negative = is_cancellation & negative_quantity

    sample_columns = [
        column
        for column in [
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
        ]
        if column in working.columns
    ]

    return {
        "total_rows": int(len(working)),
        "negative_quantity_rows": int(negative_quantity.sum()),
        "zero_quantity_rows": int(zero_quantity.sum()),
        "cancellation_invoice_rows": int(is_cancellation.sum()),
        "cancellation_rows_with_negative_quantity": int(
            cancellation_with_negative.sum()
        ),
        "cancellation_rows_without_negative_quantity": int(
            cancellation_without_negative.sum()
        ),
        "negative_quantity_rows_without_cancellation_prefix": int(
            negative_without_prefix.sum()
        ),
        "negative_quantity_range": {
            "minimum": (
                float(quantity[negative_quantity].min())
                if negative_quantity.any()
                else None
            ),
            "maximum": (
                float(quantity[negative_quantity].max())
                if negative_quantity.any()
                else None
            ),
        },
        "negative_quantity_without_prefix_examples": _records_to_json_safe(
            working.loc[negative_without_prefix, sample_columns].head(sample_limit)
        ),
        "cancellation_without_negative_quantity_examples": _records_to_json_safe(
            working.loc[
                cancellation_without_negative, sample_columns
            ].head(sample_limit)
        ),
    }


def _profile_prices(
    df: pd.DataFrame,
    sample_limit: int = 10,
) -> Dict[str, Any]:
    """Investigate negative, zero, and positive prices."""
    working = df.copy()
    price = pd.to_numeric(working["Price"], errors="coerce")

    negative = price < 0
    zero = price == 0
    positive = price > 0

    sample_columns = [
        column
        for column in [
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
        ]
        if column in working.columns
    ]

    return {
        "negative_price_rows": int(negative.sum()),
        "zero_price_rows": int(zero.sum()),
        "positive_price_rows": int(positive.sum()),
        "unparseable_price_rows": int(price.isna().sum()),
        "price_range": {
            "minimum": float(price.min()) if price.notna().any() else None,
            "maximum": float(price.max()) if price.notna().any() else None,
        },
        "negative_price_examples": _records_to_json_safe(
            working.loc[negative, sample_columns].head(sample_limit)
        ),
        "zero_price_examples": _records_to_json_safe(
            working.loc[zero, sample_columns].head(sample_limit)
        ),
    }


def _profile_source_groups(df: pd.DataFrame) -> Dict[str, Any]:
    """Summarise row counts and date ranges by worksheet and financial year."""
    available_group_columns = [
        column for column in GROUPING_COLUMNS if column in df.columns
    ]

    if not available_group_columns:
        return {
            "available": False,
            "reason": "No source worksheet/year provenance columns found.",
        }

    result = {}

    for group_key, group in df.groupby(
        available_group_columns,
        dropna=False,
        sort=True,
    ):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)

        group_name = " | ".join(
            f"{column}={value}"
            for column, value in zip(available_group_columns, group_key)
        )

        dates = pd.to_datetime(group["InvoiceDate"], errors="coerce")

        result[group_name] = {
            "row_count": int(len(group)),
            "distinct_invoice_count": int(group["Invoice"].nunique(dropna=True)),
            "missing_customer_id_rows": int(group["Customer ID"].isna().sum()),
            "negative_quantity_rows": int(
                (pd.to_numeric(group["Quantity"], errors="coerce") < 0).sum()
            ),
            "negative_price_rows": int(
                (pd.to_numeric(group["Price"], errors="coerce") < 0).sum()
            ),
            "date_minimum": (
                dates.min().isoformat() if dates.notna().any() else None
            ),
            "date_maximum": (
                dates.max().isoformat() if dates.notna().any() else None
            ),
        }

    return {
        "available": True,
        "groups": result,
    }


def profile_sales_data(
    df: pd.DataFrame,
    sample_limit: int = 10,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Generate a detailed, non-destructive profiling report.

    Args:
        df: Loaded Online Retail II DataFrame.
        sample_limit: Maximum anomaly examples included per category.
        output_path: Optional path for exporting the JSON report.

    Returns:
        A JSON-compatible dictionary containing profiling results.

    Raises:
        ValueError: If required source columns are missing or sample_limit
            is negative.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if sample_limit < 0:
        raise ValueError("sample_limit cannot be negative.")

    _require_columns(df)

    report = {
        "dataset": {
            "row_count": int(len(df)),
            "column_count": int(df.shape[1]),
            "columns": list(df.columns),
            "source_worksheets": (
                sorted(df["source_sheet"].dropna().astype(str).unique().tolist())
                if "source_sheet" in df.columns
                else []
            ),
            "source_years": (
                sorted(df["source_year"].dropna().astype(str).unique().tolist())
                if "source_year" in df.columns
                else []
            ),
        },
        "missing_values": _profile_missing_values(df),
        "duplicates": _profile_duplicates(df),
        "quantity_and_cancellations": _profile_quantity_and_cancellations(
            df, sample_limit
        ),
        "prices": _profile_prices(df, sample_limit),
        "source_groups": _profile_source_groups(df),
        "cleaning_decisions": (
            "No records were deleted, filled, standardised, or modified. "
            "Review the findings before defining cleaning rules."
        ),
    }

    report = _to_json_safe(report)

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)

        with destination.open("w", encoding="utf-8") as file:
            json.dump(report, file, indent=4, ensure_ascii=False)

    return report