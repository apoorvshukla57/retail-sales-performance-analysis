
"""Data quality validation for the UCI Online Retail II dataset."""

from __future__ import annotations

import json
import logging
import math

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import pandas as pd


logger = logging.getLogger(__name__)


# Expected columns in the original UCI Online Retail II dataset.
REQUIRED_COLUMNS = [
    "Invoice",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "Price",
    "Customer ID",
    "Country",
]

NUMERIC_COLUMNS = [
    "Quantity",
    "Price",
    "Customer ID",
]

DATE_COLUMNS = [
    "InvoiceDate",
]


# ---------------------------------------------------------------------
# JSON serialization utilities
# ---------------------------------------------------------------------

def _make_json_safe(value: Any) -> Any:
    """Recursively convert pandas and NumPy values into JSON-safe values."""

    if value is None or value is pd.NA or value is pd.NaT:
        return None

    if isinstance(value, dict):
        return {
            str(key): _make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [
            _make_json_safe(item)
            for item in value
        ]

    if hasattr(value, "isoformat"):
        return value.isoformat()

    if hasattr(value, "item"):
        return _make_json_safe(value.item())

    if isinstance(value, float) and not math.isfinite(value):
        return None

    if isinstance(value, (str, int, float, bool)):
        return value

    return str(value)


def _json_serializer(value: Any) -> Any:
    """Fallback serializer for JSON encoding."""
    return _make_json_safe(value)


# ---------------------------------------------------------------------
# Validation result models
# ---------------------------------------------------------------------

@dataclass
class ValidationCheck:
    """Stores the result of an individual data quality check."""

    name: str
    status: str
    critical: bool
    message: str
    details: Dict[str, Any] = field(default_factory=dict)


@dataclass
class DataQualityReport:
    """Stores the complete data quality validation report."""

    total_rows: int
    total_columns: int
    checks: List[ValidationCheck] = field(default_factory=list)

    @property
    def passed_checks(self) -> List[ValidationCheck]:
        return [
            check
            for check in self.checks
            if check.status == "passed"
        ]

    @property
    def warnings(self) -> List[ValidationCheck]:
        return [
            check
            for check in self.checks
            if check.status == "warning"
        ]

    @property
    def errors(self) -> List[ValidationCheck]:
        return [
            check
            for check in self.checks
            if check.status == "error"
        ]

    @property
    def critical_failures(self) -> List[ValidationCheck]:
        return [
            check
            for check in self.checks
            if check.critical and check.status == "error"
        ]

    @property
    def passed(self) -> bool:
        return len(self.critical_failures) == 0

    @property
    def should_block_pipeline(self) -> bool:
        return not self.passed

    def to_dict(self) -> Dict[str, Any]:
        """Convert the report into JSON-compatible Python objects."""

        result = {
            "total_rows": self.total_rows,
            "total_columns": self.total_columns,
            "passed": self.passed,
            "should_block_pipeline": self.should_block_pipeline,
            "summary": {
                "passed_checks": len(self.passed_checks),
                "warnings": len(self.warnings),
                "errors": len(self.errors),
                "critical_failures": len(self.critical_failures),
            },
            "checks": [
                asdict(check)
                for check in self.checks
            ],
        }

        return _make_json_safe(result)

    def to_json(self, indent: int = 4) -> str:
        """Convert the report into a formatted JSON string."""

        return json.dumps(
            self.to_dict(),
            indent=indent,
            default=_json_serializer,
        )


# ---------------------------------------------------------------------
# Data validator
# ---------------------------------------------------------------------

class DataValidator:
    """
    Validates data quality for the UCI Online Retail II dataset.

    The validator does not modify the original DataFrame.

    Critical errors:
        - Missing required columns.
        - Empty DataFrame.
        - Unparseable non-null numeric/date values.

    Warnings:
        - Missing values.
        - Exact duplicate rows.
        - Negative or zero quantities.
        - Negative or zero prices.
        - Cancellation invoices.
    """

    def __init__(self, df: pd.DataFrame):

        if not isinstance(df, pd.DataFrame):
            raise TypeError(
                "DataValidator expects a pandas DataFrame."
            )

        self.df = df

        self.errors: List[Dict[str, Any]] = []

        self.report = DataQualityReport(
            total_rows=len(df),
            total_columns=len(df.columns),
        )

    # -----------------------------------------------------------------
    # Internal helpers
    # -----------------------------------------------------------------

    def _add_check(
        self,
        name: str,
        status: str,
        critical: bool,
        message: str,
        details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Add a validation result to the report."""

        check = ValidationCheck(
            name=name,
            status=status,
            critical=critical,
            message=message,
            details=details or {},
        )

        self.report.checks.append(check)

        if status == "error":
            self.errors.append(asdict(check))

        log_method = {
            "passed": logger.info,
            "warning": logger.warning,
            "error": logger.error,
        }.get(status, logger.info)

        log_method("%s: %s", name, message)

    def _has_columns(self, columns: List[str]) -> bool:
        """Check whether all requested columns exist."""

        return all(
            column in self.df.columns
            for column in columns
        )

    def _get_numeric_values(
        self,
        column: str,
    ) -> Optional[pd.Series]:
        """Return numeric values without modifying the source."""

        if column not in self.df.columns:
            return None

        return pd.to_numeric(
            self.df[column],
            errors="coerce",
        )

    def _get_dates(
        self,
        column: str,
    ) -> Optional[pd.Series]:
        """Return parsed dates without modifying the source."""

        if column not in self.df.columns:
            return None

        return pd.to_datetime(
            self.df[column],
            errors="coerce",
        )

    # -----------------------------------------------------------------
    # Required columns
    # -----------------------------------------------------------------

    def check_required_columns(self) -> "DataValidator":
        """Validate the presence of all required dataset columns."""

        missing_columns = [
            column
            for column in REQUIRED_COLUMNS
            if column not in self.df.columns
        ]

        if missing_columns:
            self._add_check(
                name="required_columns",
                status="error",
                critical=True,
                message="Required columns are missing.",
                details={
                    "missing_columns": missing_columns,
                    "expected_columns": REQUIRED_COLUMNS,
                },
            )
        else:
            self._add_check(
                name="required_columns",
                status="passed",
                critical=False,
                message="All required columns are present.",
                details={
                    "required_column_count": len(REQUIRED_COLUMNS)
                },
            )

        return self

    # -----------------------------------------------------------------
    # Empty DataFrame
    # -----------------------------------------------------------------

    def check_empty_dataframe(self) -> "DataValidator":
        """Check whether the DataFrame contains records."""

        if self.df.empty:
            self._add_check(
                name="empty_dataframe",
                status="error",
                critical=True,
                message="The input DataFrame contains no records.",
                details={
                    "total_rows": 0
                },
            )
        else:
            self._add_check(
                name="empty_dataframe",
                status="passed",
                critical=False,
                message="The DataFrame contains records.",
                details={
                    "total_rows": len(self.df)
                },
            )

        return self

    # -----------------------------------------------------------------
    # Missing values
    # -----------------------------------------------------------------

    def check_missing_values(
        self,
        columns: Optional[List[str]] = None,
    ) -> "DataValidator":
        """
        Report missing values by column.

        Missing Customer IDs and Descriptions are warnings.
        They are not automatically removed or imputed.
        """

        selected_columns = (
            columns
            if columns is not None
            else list(self.df.columns)
        )

        available_columns = [
            column
            for column in selected_columns
            if column in self.df.columns
        ]

        missing_columns = [
            column
            for column in selected_columns
            if column not in self.df.columns
        ]

        if not available_columns:
            self._add_check(
                name="missing_values",
                status="warning",
                critical=False,
                message="No available columns for missing-value analysis.",
                details={
                    "unavailable_columns": missing_columns
                },
            )
            return self

        missing_counts = (
            self.df[available_columns]
            .isna()
            .sum()
        )

        missing_details = {
            column: int(count)
            for column, count in missing_counts.items()
            if count > 0
        }

        total_missing = int(missing_counts.sum())

        details = {
            "total_missing_values": total_missing,
            "missing_by_column": missing_details,
            "unavailable_columns": missing_columns,
        }

        # Include convenient keys expected by the project tests.
        details.update({
            "missing_customer_id": int(
                self.df["Customer ID"].isna().sum()
            ) if "Customer ID" in self.df.columns else 0,

            "missing_description": int(
                self.df["Description"].isna().sum()
            ) if "Description" in self.df.columns else 0,
        })

        if total_missing > 0 or missing_columns:
            self._add_check(
                name="missing_values",
                status="warning",
                critical=False,
                message="Missing values were detected.",
                details=details,
            )
        else:
            self._add_check(
                name="missing_values",
                status="passed",
                critical=False,
                message="No missing values were detected.",
                details=details,
            )

        return self

    # -----------------------------------------------------------------
    # Duplicate records
    # -----------------------------------------------------------------

    def check_duplicates(self) -> "DataValidator":
        """Identify exact duplicate rows without deleting them."""

        duplicate_count = int(
            self.df.duplicated(keep="first").sum()
        )

        if duplicate_count > 0:
            self._add_check(
                name="exact_duplicates",
                status="warning",
                critical=False,
                message="Exact duplicate rows were detected.",
                details={
                    "duplicate_count": duplicate_count,
                    "total_rows": len(self.df),
                },
            )
        else:
            self._add_check(
                name="exact_duplicates",
                status="passed",
                critical=False,
                message="No exact duplicate rows were detected.",
                details={
                    "duplicate_count": 0
                },
            )

        return self

    # -----------------------------------------------------------------
    # Numeric and date parsing
    # -----------------------------------------------------------------

    def check_numeric_and_date_parsing(
        self,
    ) -> "DataValidator":
        """
        Validate numeric and date parsing separately by column.

        Non-null values that cannot be parsed are critical errors.
        Missing values are handled by the missing-value check.
        """

        for column in NUMERIC_COLUMNS:

            if column not in self.df.columns:
                continue

            original = self.df[column]

            converted = pd.to_numeric(
                original,
                errors="coerce",
            )

            invalid_mask = (
                original.notna()
                & converted.isna()
            )

            invalid_count = int(invalid_mask.sum())

            if invalid_count > 0:
                self._add_check(
                    name=f"numeric_parsing_{column}",
                    status="error",
                    critical=True,
                    message=f"Unparseable numeric values found in {column}.",
                    details={
                        "column": column,
                        "invalid_count": invalid_count,
                    },
                )
            else:
                self._add_check(
                    name=f"numeric_parsing_{column}",
                    status="passed",
                    critical=False,
                    message=f"Numeric values in {column} are parseable.",
                    details={
                        "column": column,
                        "invalid_count": 0,
                    },
                )

        for column in DATE_COLUMNS:

            if column not in self.df.columns:
                continue

            original = self.df[column]

            converted = pd.to_datetime(
                original,
                errors="coerce",
            )

            invalid_mask = (
                original.notna()
                & converted.isna()
            )

            invalid_count = int(invalid_mask.sum())

            if invalid_count > 0:
                self._add_check(
                    name=f"date_parsing_{column}",
                    status="error",
                    critical=True,
                    message=f"Unparseable date values found in {column}.",
                    details={
                        "column": column,
                        "invalid_count": invalid_count,
                    },
                )
            else:
                self._add_check(
                    name=f"date_parsing_{column}",
                    status="passed",
                    critical=False,
                    message=f"Date values in {column} are parseable.",
                    details={
                        "column": column,
                        "invalid_count": 0,
                    },
                )

        return self

    # -----------------------------------------------------------------
    # Column data types
    # -----------------------------------------------------------------

    def check_column_data_types(self) -> "DataValidator":
        """Record the current data types of available columns."""

        dtype_details = {
            column: str(self.df[column].dtype)
            for column in self.df.columns
        }

        self._add_check(
            name="column_data_types",
            status="passed",
            critical=False,
            message="Column data types were recorded.",
            details={
                "column_data_types": dtype_details
            },
        )

        return self

    # -----------------------------------------------------------------
    # Quantity validation
    # -----------------------------------------------------------------

    def check_quantity_values(self) -> "DataValidator":
        """Report negative and zero quantity values together."""

        values = self._get_numeric_values("Quantity")

        if values is None:
            return self

        negative_count = int((values < 0).sum())
        zero_count = int((values == 0).sum())

        if negative_count > 0 or zero_count > 0:
            self._add_check(
                name="quantity_values",
                status="warning",
                critical=False,
                message="Negative or zero quantities were detected.",
                details={
                    "negative_count": negative_count,
                    "zero_count": zero_count,
                    "minimum_quantity": values.min(),
                    "maximum_quantity": values.max(),
                },
            )
        else:
            self._add_check(
                name="quantity_values",
                status="passed",
                critical=False,
                message="No negative or zero quantities were detected.",
                details={
                    "negative_count": 0,
                    "zero_count": 0,
                },
            )

        return self

    # -----------------------------------------------------------------
    # Price validation
    # -----------------------------------------------------------------

    def check_price_values(self) -> "DataValidator":
        """Report negative and zero prices together."""

        values = self._get_numeric_values("Price")

        if values is None:
            return self

        negative_count = int((values < 0).sum())
        zero_count = int((values == 0).sum())

        if negative_count > 0 or zero_count > 0:
            self._add_check(
                name="price_values",
                status="warning",
                critical=False,
                message="Negative or zero prices were detected.",
                details={
                    "negative_count": negative_count,
                    "zero_count": zero_count,
                    "minimum_price": values.min(),
                    "maximum_price": values.max(),
                },
            )
        else:
            self._add_check(
                name="price_values",
                status="passed",
                critical=False,
                message="No negative or zero prices were detected.",
                details={
                    "negative_count": 0,
                    "zero_count": 0,
                },
            )

        return self

    # -----------------------------------------------------------------
    # Cancellation invoice validation
    # -----------------------------------------------------------------

    def check_cancellation_invoices(
        self,
    ) -> "DataValidator":
        """Identify cancellation invoices using the C prefix."""

        if "Invoice" not in self.df.columns:
            return self

        invoice_values = (
            self.df["Invoice"]
            .astype("string")
            .str.strip()
        )

        cancellation_mask = (
            invoice_values
            .str.upper()
            .str.startswith("C", na=False)
        )

        cancellation_row_count = int(
            cancellation_mask.sum()
        )

        cancellation_invoice_count = int(
            self.df.loc[
                cancellation_mask,
                "Invoice",
            ].nunique()
        )

        status = (
            "warning"
            if cancellation_row_count > 0
            else "passed"
        )

        self._add_check(
            name="cancellation_invoice_prefix",
            status=status,
            critical=False,
            message=(
                "Cancellation invoices were identified."
                if cancellation_row_count > 0
                else "No cancellation invoices were identified."
            ),
            details={
                "cancellation_invoice_row_count": cancellation_row_count,
                "cancellation_invoice_count": cancellation_invoice_count,
            },
        )

        return self

    def check_cancellation_quantity_relationship(
        self,
    ) -> "DataValidator":
        """
        Compare cancellation invoice rows with negative quantity rows.

        These are separate concepts and are not assumed to be identical.
        """

        if not self._has_columns(["Invoice", "Quantity"]):
            return self

        invoice_values = (
            self.df["Invoice"]
            .astype("string")
            .str.strip()
        )

        cancellation_mask = (
            invoice_values
            .str.upper()
            .str.startswith("C", na=False)
        )

        quantities = pd.to_numeric(
            self.df["Quantity"],
            errors="coerce",
        )

        negative_quantity_mask = quantities < 0

        cancellation_rows_with_negative_quantity = int(
            (
                cancellation_mask
                & negative_quantity_mask
            ).sum()
        )

        cancellation_rows_without_negative_quantity = int(
            (
                cancellation_mask
                & ~negative_quantity_mask
            ).sum()
        )

        negative_quantity_rows_without_cancellation_prefix = int(
            (
                ~cancellation_mask
                & negative_quantity_mask
            ).sum()
        )

        self._add_check(
            name="cancellation_quantity_relationship",
            status="passed",
            critical=False,
            message="Cancellation invoices and negative quantities were compared.",
            details={
                "cancellation_rows_with_negative_quantity": (
                    cancellation_rows_with_negative_quantity
                ),
                "cancellation_rows_without_negative_quantity": (
                    cancellation_rows_without_negative_quantity
                ),
                "negative_quantity_rows_without_cancellation_prefix": (
                    negative_quantity_rows_without_cancellation_prefix
                ),
            },
        )

        return self

    # -----------------------------------------------------------------
    # Invoice date range
    # -----------------------------------------------------------------

    def check_date_range(self) -> "DataValidator":
        """Identify the minimum and maximum invoice dates."""

        dates = self._get_dates("InvoiceDate")

        if dates is None:
            return self

        valid_dates = dates.dropna()

        if valid_dates.empty:
            self._add_check(
                name="invoice_date_range",
                status="warning",
                critical=False,
                message="No valid invoice dates are available.",
                details={
                    "valid_date_count": 0,
                    "invalid_or_missing_date_count": len(dates),
                },
            )
        else:
            self._add_check(
                name="invoice_date_range",
                status="passed",
                critical=False,
                message="Invoice date range was identified.",
                details={
                    "minimum_date": valid_dates.min(),
                    "maximum_date": valid_dates.max(),
                    "valid_date_count": len(valid_dates),
                    "invalid_or_missing_date_count": int(
                        dates.isna().sum()
                    ),
                },
            )

        return self

    # -----------------------------------------------------------------
    # Run all checks
    # -----------------------------------------------------------------

    def run_all_checks(self) -> DataQualityReport:
        """Execute the complete data quality validation suite."""

        # Reset the report to avoid duplicate checks on repeated runs.
        self.report = DataQualityReport(
            total_rows=len(self.df),
            total_columns=len(self.df.columns),
        )

        self.errors = []

        self.check_required_columns()
        self.check_empty_dataframe()
        self.check_missing_values()
        self.check_duplicates()

        self.check_numeric_and_date_parsing()
        self.check_column_data_types()

        self.check_quantity_values()
        self.check_price_values()

        self.check_cancellation_invoices()
        self.check_cancellation_quantity_relationship()

        self.check_date_range()

        logger.info(
            "Validation completed | Passed: %s | Warnings: %s | Errors: %s",
            len(self.report.passed_checks),
            len(self.report.warnings),
            len(self.report.errors),
        )

        return self.report


# ---------------------------------------------------------------------
# Public validation function
# ---------------------------------------------------------------------

def validate_sales_data(
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Validate a sales DataFrame and return a JSON-compatible report.

    Example:
        report = validate_sales_data(df)

        if report["should_block_pipeline"]:
            print("Pipeline blocked due to critical errors.")
    """

    validator = DataValidator(df)

    report = validator.run_all_checks()

    return report.to_dict()
