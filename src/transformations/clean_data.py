
"""Evidence-based transformations for the UCI Online Retail II dataset.

This module provides three transformations:

1. Resolve the verified overlap between the two source worksheets.
2. Flag remaining within-worksheet duplicate records.
3. Standardize source columns and create business-quality flags.

All transformations return new DataFrames. The original input
DataFrame is never modified, and no business records are silently deleted
by standardization or duplicate flagging.
"""

import math
from numbers import Integral, Real
from typing import Any, Dict, Optional, Sequence, Tuple, Union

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

SOURCE_COLUMN = "source_sheet"
DATE_COLUMN = "InvoiceDate"

# Verified overlapping period in the two UCI source worksheets.
OVERLAP_START = pd.Timestamp("2010-12-01 00:00:00")
OVERLAP_END = pd.Timestamp("2010-12-09 23:59:59")


# =============================================================
# Shared validation helpers
# =============================================================

def _validate_columns(
    df: pd.DataFrame,
    required_columns: Sequence[str],
) -> None:
    """Raise a clear error when required columns are missing."""

    missing = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )


def _duplicate_excess_by_source(
    df: pd.DataFrame,
    business_columns: Sequence[str],
    source_column: str,
) -> Dict[Any, int]:
    """Count excess business-record occurrences within each source."""

    result: Dict[Any, int] = {}

    for source, source_df in df.groupby(
        source_column,
        dropna=False,
        sort=False,
    ):
        excess = source_df.duplicated(
            subset=list(business_columns),
            keep="first",
        ).sum()

        result[source] = int(excess)

    return result


# =============================================================
# 1. Source worksheet overlap resolution
# =============================================================

def resolve_source_overlap(
    df: pd.DataFrame,
    business_columns: Optional[Sequence[str]] = None,
    source_column: str = SOURCE_COLUMN,
    date_column: str = DATE_COLUMN,
    preferred_source: Optional[str] = None,
    overlap_start: Union[str, pd.Timestamp] = OVERLAP_START,
    overlap_end: Union[str, pd.Timestamp] = OVERLAP_END,
    strict: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Remove verified repeated records from the secondary worksheet.

    Matching is based on all business columns, including missing values.
    Only matching records inside the verified overlapping date window
    are eligible for removal.

    By default, unequal occurrence counts across worksheets raise an
    error. This prevents uncertain records from being removed silently.

    The first source worksheet encountered is preferred unless
    ``preferred_source`` is explicitly supplied.

    Returns:
        A tuple containing:
        - A new DataFrame with verified overlap rows excluded.
        - A transformation report.

    Raises:
        TypeError: If the input is not a DataFrame.
        ValueError: If required columns are missing, more than two
            source worksheets are supplied, matching records occur
            outside the verified date window, or occurrence counts
            differ when strict mode is enabled.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    if business_columns is None:
        business_columns = BUSINESS_COLUMNS

    business_columns = list(business_columns)

    _validate_columns(
        df,
        business_columns + [source_column, date_column],
    )

    if df[source_column].isna().any():
        raise ValueError(
            f"Column '{source_column}' contains missing values."
        )

    if df[date_column].isna().any():
        raise ValueError(
            f"Column '{date_column}' contains missing values. "
            "Resolve or investigate missing dates before overlap handling."
        )

    sources = df[source_column].drop_duplicates().tolist()

    if len(sources) > 2:
        raise ValueError(
            "This overlap resolver currently supports at most two "
            f"source worksheets. Found: {sources}"
        )

    if not sources:
        raise ValueError(
            "The input DataFrame contains no source worksheets."
        )

    if preferred_source is None:
        preferred_source = sources[0]

    if preferred_source not in sources:
        raise ValueError(
            f"Preferred source '{preferred_source}' was not found. "
            f"Available sources: {sources}"
        )

    secondary_source = next(
        (
            source
            for source in sources
            if source != preferred_source
        ),
        None,
    )

    rows_before = len(df)

    duplicate_excess_before = _duplicate_excess_by_source(
        df,
        business_columns,
        source_column,
    )

    # One source worksheet means there is no cross-worksheet overlap.
    if secondary_source is None:
        result = df.copy()

        report = {
            "rows_before": rows_before,
            "rows_after": rows_before,
            "rows_removed": 0,
            "preferred_source": preferred_source,
            "excluded_source": None,
            "shared_business_record_groups": 0,
            "overlap_rows_removed": 0,
            "within_source_duplicate_excess_before": (
                duplicate_excess_before
            ),
            "within_source_duplicate_excess_after": (
                duplicate_excess_before
            ),
        }

        return result, report

    # Assign a temporary ID to every unique business record.
    # dropna=False ensures that missing values participate in matching.
    group_ids = df.groupby(
        business_columns,
        dropna=False,
        sort=False,
    ).ngroup()

    count_frame = pd.DataFrame(
        {
            "_business_group_id": group_ids.to_numpy(),
            source_column: df[source_column].to_numpy(),
        }
    )

    counts = (
        count_frame
        .groupby(
            ["_business_group_id", source_column],
            dropna=False,
            sort=False,
        )
        .size()
        .unstack(fill_value=0)
    )

    shared = counts[
        (counts[preferred_source] > 0)
        & (counts[secondary_source] > 0)
    ]

    # Verify that all shared records belong to the known overlap period.
    date_frame = pd.DataFrame(
        {
            "_business_group_id": group_ids.to_numpy(),
            date_column: df[date_column].to_numpy(),
        }
    )

    group_dates = date_frame.groupby(
        "_business_group_id",
        sort=False,
    )[date_column].first()

    start = pd.Timestamp(overlap_start)
    end = pd.Timestamp(overlap_end)

    shared_dates = group_dates.reindex(shared.index)

    shared_inside_overlap = shared_dates.between(
        start,
        end,
    )

    outside_overlap_count = int(
        (~shared_inside_overlap).sum()
    )

    if outside_overlap_count:
        raise ValueError(
            f"Found {outside_overlap_count} shared business-record groups "
            "outside the verified overlap date window. "
            "Investigate these records before removing anything."
        )

    shared_in_overlap = shared.loc[
        shared_inside_overlap
    ]

    # Verify that both worksheets contain the same number of occurrences
    # for every shared business record.
    unequal_counts = shared_in_overlap[
        shared_in_overlap[preferred_source]
        != shared_in_overlap[secondary_source]
    ]

    if strict and not unequal_counts.empty:
        examples = unequal_counts.head(5).to_dict("index")

        raise ValueError(
            f"Found {len(unequal_counts)} shared business-record groups "
            "with unequal occurrence counts. No rows were removed. "
            f"Examples: {examples}"
        )

    shared_group_ids = set(
        shared_in_overlap.index.tolist()
    )

    # Identify each occurrence within its own source worksheet.
    working = df.copy()

    working["_business_group_id"] = group_ids.to_numpy()

    working["_occurrence_in_source"] = (
        working.groupby(
            ["_business_group_id", source_column],
            dropna=False,
            sort=False,
        ).cumcount()
    )

    # Remove matching occurrences from the secondary worksheet only.
    # With strict=True, occurrence counts have already been verified equal.
    preferred_counts = counts[preferred_source]

    working["_preferred_count"] = (
        working["_business_group_id"]
        .map(preferred_counts)
        .fillna(0)
        .astype("int64")
    )

    remove_mask = (
        (working[source_column] == secondary_source)
        & working["_business_group_id"].isin(shared_group_ids)
        & (
            working["_occurrence_in_source"]
            < working["_preferred_count"]
        )
    )

    rows_removed = int(
        remove_mask.sum()
    )

    # Keep only original columns; temporary helper columns are discarded.
    result = working.loc[
        ~remove_mask,
        df.columns,
    ].copy()

    duplicate_excess_after = _duplicate_excess_by_source(
        result,
        business_columns,
        source_column,
    )

    report = {
        "rows_before": rows_before,
        "rows_after": len(result),
        "rows_removed": rows_removed,
        "preferred_source": preferred_source,
        "excluded_source": secondary_source,
        "overlap_start": str(start),
        "overlap_end": str(end),
        "shared_business_record_groups": len(shared_in_overlap),
        "overlap_rows_removed": rows_removed,
        "within_source_duplicate_excess_before": (
            duplicate_excess_before
        ),
        "within_source_duplicate_excess_after": (
            duplicate_excess_after
        ),
        "remaining_within_source_duplicate_excess": sum(
            duplicate_excess_after.values()
        ),
    }

    return result, report


# =============================================================
# 2. Within-source duplicate flagging
# =============================================================

def flag_duplicate_records(
    df: pd.DataFrame,
    business_columns: Optional[Sequence[str]] = None,
    source_column: str = SOURCE_COLUMN,
) -> pd.DataFrame:
    """Flag repeated business records within each source worksheet.

    No rows are removed.

    Two columns are added:
    - is_duplicate_within_source
    - duplicate_occurrence_number

    Non-duplicate rows receive occurrence number 0.
    Duplicate groups receive occurrence numbers starting at 1.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    if business_columns is None:
        business_columns = BUSINESS_COLUMNS

    business_columns = list(business_columns)

    _validate_columns(
        df,
        business_columns + [source_column],
    )

    flag_column = "is_duplicate_within_source"
    occurrence_column = "duplicate_occurrence_number"

    existing = [
        column
        for column in [
            flag_column,
            occurrence_column,
        ]
        if column in df.columns
    ]

    if existing:
        raise ValueError(
            f"Duplicate flag columns already exist: {existing}"
        )

    result = df.copy()

    grouped = result.groupby(
        business_columns + [source_column],
        dropna=False,
        sort=False,
    )

    group_sizes = grouped[source_column].transform(
        "size"
    )

    occurrence_numbers = grouped.cumcount() + 1

    is_duplicate = group_sizes > 1

    result[flag_column] = is_duplicate.astype(bool)

    result[occurrence_column] = (
        occurrence_numbers
        .where(is_duplicate, 0)
        .astype("int64")
    )

    return result


# =============================================================
# 3. Standardization helper functions
# =============================================================

def _standardize_identifier_value(
    value: Any,
) -> Any:
    """Convert an identifier to a clean string without losing its value.

    Examples:
        489434       -> "489434"
        489434.0     -> "489434"
        "489434.0"   -> "489434"
        "00123"      -> "00123"
        "POST"       -> "POST"
        None         -> pd.NA
    """

    if pd.isna(value):
        return pd.NA

    if isinstance(value, Integral):
        return str(int(value))

    if isinstance(value, Real):
        if (
            math.isfinite(float(value))
            and float(value).is_integer()
        ):
            return str(int(value))

    text = str(value).strip()

    if not text:
        return pd.NA

    # Remove an accidental decimal suffix from whole-number identifiers.
    # Preserve alphanumeric values and identifiers with meaningful zeros.
    if text.endswith(".0"):
        try:
            numeric_value = float(text)

            if (
                math.isfinite(numeric_value)
                and numeric_value.is_integer()
            ):
                return text[:-2]

        except ValueError:
            pass

    return text


def _convert_numeric_column(
    series: pd.Series,
    column_name: str,
) -> pd.Series:
    """Convert a column to numeric and reject invalid non-missing values.

    Infinite values are rejected because they cannot be used safely
    in ordinary sales calculations.
    """

    cleaned = series.copy()

    # Treat whitespace-only strings as missing.
    if (
        pd.api.types.is_object_dtype(cleaned)
        or pd.api.types.is_string_dtype(cleaned)
    ):
        cleaned = cleaned.replace(
            r"^\s*$",
            pd.NA,
            regex=True,
        )

    converted = pd.to_numeric(
        cleaned,
        errors="coerce",
    )

    invalid_mask = (
        cleaned.notna()
        & (
            converted.isna()
            | converted.isin([
                float("inf"),
                float("-inf"),
            ])
        )
    )

    if invalid_mask.any():
        examples = (
            cleaned.loc[invalid_mask]
            .head(5)
            .tolist()
        )

        raise ValueError(
            f"Column '{column_name}' contains "
            f"{int(invalid_mask.sum())} invalid numeric values. "
            f"Examples: {examples}"
        )

    return converted


# =============================================================
# 4. Sales data standardization
# =============================================================

def standardize_sales_data(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """Standardize Online Retail II columns and create business flags.

    The function:

    - Converts Invoice and StockCode into string identifiers.
    - Converts Customer ID and Quantity into nullable integers.
    - Converts Price into a numeric column.
    - Converts InvoiceDate into datetime.
    - Trims surrounding whitespace from Description and Country.
    - Converts blank text values into missing values.
    - Adds explicit transaction-quality and business flags.

    No rows are removed.

    The original input DataFrame is never modified.

    Raises:
        TypeError: If the input is not a DataFrame.
        ValueError: If required columns are missing, values cannot be
            converted safely, or output flag columns already exist.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "df must be a pandas DataFrame."
        )

    _validate_columns(
        df,
        BUSINESS_COLUMNS,
    )

    result = df.copy()

    # ---------------------------------------------------------
    # 1. Standardize identifiers
    # ---------------------------------------------------------

    result["Invoice"] = (
        result["Invoice"]
        .map(_standardize_identifier_value)
        .astype("string")
    )

    result["StockCode"] = (
        result["StockCode"]
        .map(_standardize_identifier_value)
        .astype("string")
    )

    # ---------------------------------------------------------
    # 2. Standardize text columns
    # ---------------------------------------------------------

    for column in [
        "Description",
        "Country",
    ]:
        result[column] = (
            result[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

    # ---------------------------------------------------------
    # 3. Standardize numeric columns
    # ---------------------------------------------------------

    quantity = _convert_numeric_column(
        result["Quantity"],
        "Quantity",
    )

    fractional_quantity = (
        quantity.notna()
        & (quantity % 1 != 0)
    )

    if fractional_quantity.any():
        examples = (
            quantity.loc[fractional_quantity]
            .head(5)
            .tolist()
        )

        raise ValueError(
            "Quantity contains fractional values. "
            f"Examples: {examples}"
        )

    result["Quantity"] = quantity.astype("Int64")

    result["Price"] = (
        _convert_numeric_column(
            result["Price"],
            "Price",
        ).astype("float64")
    )

    customer_id = _convert_numeric_column(
        result["Customer ID"],
        "Customer ID",
    )

    fractional_customer_ids = (
        customer_id.notna()
        & (customer_id % 1 != 0)
    )

    if fractional_customer_ids.any():
        examples = (
            customer_id.loc[fractional_customer_ids]
            .head(5)
            .tolist()
        )

        raise ValueError(
            "Customer ID contains fractional values. "
            f"Examples: {examples}"
        )

    result["Customer ID"] = (
        customer_id.astype("Int64")
    )

    # ---------------------------------------------------------
    # 4. Standardize dates
    # ---------------------------------------------------------

    original_dates = result["InvoiceDate"].copy()

    if (
        pd.api.types.is_object_dtype(original_dates)
        or pd.api.types.is_string_dtype(original_dates)
    ):
        original_dates = original_dates.replace(
            r"^\s*$",
            pd.NA,
            regex=True,
        )

    # format="mixed" allows Pandas to infer each value's date format
    # independently. This avoids the single-format inference warning
    # while retaining errors="coerce" for explicit invalid-date detection.
    converted_dates = pd.to_datetime(
        original_dates,
        format="mixed",
        errors="coerce",
    )

    invalid_dates = (
        original_dates.notna()
        & converted_dates.isna()
    )

    if invalid_dates.any():
        examples = (
            original_dates.loc[invalid_dates]
            .head(5)
            .tolist()
        )

        raise ValueError(
            "InvoiceDate contains invalid date values. "
            f"Examples: {examples}"
        )

    result["InvoiceDate"] = converted_dates

    # ---------------------------------------------------------
    # 5. Create explicit business and quality flags
    # ---------------------------------------------------------

    flag_columns = [
        "is_cancellation_invoice",
        "is_negative_quantity",
        "is_zero_quantity",
        "is_negative_price",
        "is_zero_price",
        "is_missing_customer",
        "is_missing_description",
        "is_accounting_adjustment",
    ]

    existing_flags = [
        column
        for column in flag_columns
        if column in result.columns
    ]

    if existing_flags:
        raise ValueError(
            "Business flag columns already exist: "
            f"{existing_flags}"
        )

    invoice_values = result["Invoice"].str.upper()

    description_values = (
        result["Description"]
        .str.casefold()
    )

    stock_code_values = (
        result["StockCode"]
        .str.upper()
    )

    result["is_cancellation_invoice"] = (
        invoice_values.str.startswith(
            "C",
            na=False,
        )
    )

    result["is_negative_quantity"] = (
        (result["Quantity"] < 0)
        .fillna(False)
    )

    result["is_zero_quantity"] = (
        (result["Quantity"] == 0)
        .fillna(False)
    )

    result["is_negative_price"] = (
        (result["Price"] < 0)
        .fillna(False)
    )

    result["is_zero_price"] = (
        (result["Price"] == 0)
        .fillna(False)
    )

    result["is_missing_customer"] = (
        result["Customer ID"].isna()
    )

    result["is_missing_description"] = (
        result["Description"].isna()
    )

    # Evidence-based identification of the dataset's
    # specific "Adjust bad debt" accounting records.
    result["is_accounting_adjustment"] = (
        stock_code_values.eq("B").fillna(False)
        & description_values.eq("adjust bad debt").fillna(False)
    )

    return result
