
"""Unit tests for the Online Retail II data validator."""

import json

import pandas as pd
import pytest

from src.quality.validate_data import (
    DataValidator,
    REQUIRED_COLUMNS,
    validate_sales_data,
)


@pytest.fixture
def valid_sales_data():
    """Create a small DataFrame using the actual dataset schema."""

    return pd.DataFrame({
        "Invoice": ["489434", "489435", "C489436", "489437"],
        "StockCode": ["85048", "79323P", "85048", "22086"],
        "Description": [
            "Item A",
            "Item B",
            "Item A",
            "Item D",
        ],
        "Quantity": [12, 5, -2, 0],
        "InvoiceDate": pd.to_datetime([
            "2009-12-01",
            "2009-12-01",
            "2009-12-02",
            "2009-12-03",
        ]),
        "Price": [6.95, 4.25, 6.95, 0.0],
        "Customer ID": [13085.0, None, 13085.0, 13085.0],
        "Country": [
            "United Kingdom",
            "France",
            "United Kingdom",
            "Germany",
        ],
    })


def test_required_columns_pass(valid_sales_data):
    """All expected columns should pass validation."""

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "required_columns"
    )

    assert check.status == "passed"
    assert check.critical is False


def test_missing_required_column_is_critical(valid_sales_data):
    """A missing required column must block the pipeline."""

    df = valid_sales_data.drop(columns=["Invoice"])

    report = DataValidator(df).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "required_columns"
    )

    assert check.status == "error"
    assert check.critical is True
    assert report.should_block_pipeline is True


def test_missing_customer_id_is_warning(valid_sales_data):
    """Missing customer IDs should not block the pipeline."""

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "missing_values"
    )

    assert check.status == "warning"
    assert check.details["missing_customer_id"] == 1
    assert report.should_block_pipeline is False


def test_missing_description_is_reported(valid_sales_data):
    """Missing descriptions should be reported without rejection."""

    valid_sales_data.loc[0, "Description"] = None

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "missing_values"
    )

    assert check.details["missing_description"] == 1
    assert check.status == "warning"


def test_negative_and_zero_quantities_are_reported(valid_sales_data):
    """Negative and zero quantities should be warnings."""

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "quantity_values"
    )

    assert check.status == "warning"
    assert check.details["negative_count"] == 1
    assert check.details["zero_count"] == 1


def test_negative_and_zero_prices_are_reported(valid_sales_data):
    """Negative and zero prices should be warnings."""

    valid_sales_data.loc[0, "Price"] = -2.5

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "price_values"
    )

    assert check.status == "warning"
    assert check.details["negative_count"] == 1
    assert check.details["zero_count"] == 1


def test_cancellation_invoice_prefix_is_identified(valid_sales_data):
    """Invoice numbers beginning with C should be identified."""

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "cancellation_invoice_prefix"
    )

    assert check.details["cancellation_invoice_row_count"] == 1


def test_cancellation_and_negative_quantity_relationship(valid_sales_data):
    """Cancellation prefixes and negative quantities must be compared."""

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "cancellation_quantity_relationship"
    )

    assert check.details[
        "cancellation_rows_with_negative_quantity"
    ] == 1

    assert check.details[
        "negative_quantity_rows_without_cancellation_prefix"
    ] == 0


def test_exact_duplicates_are_reported(valid_sales_data):
    """Exact duplicates should be counted, not removed."""

    df = pd.concat(
        [valid_sales_data, valid_sales_data.iloc[[0]]],
        ignore_index=True,
    )

    report = DataValidator(df).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "exact_duplicates"
    )

    assert check.status == "warning"
    assert check.details["duplicate_count"] == 1
    assert len(df) == 5


def test_empty_dataframe_is_critical():
    """An empty DataFrame should block the pipeline."""

    df = pd.DataFrame(columns=REQUIRED_COLUMNS)

    report = DataValidator(df).run_all_checks()

    assert report.should_block_pipeline is True


def test_invalid_numeric_values_are_critical(valid_sales_data):
    """Unparseable numeric values should be critical errors."""

    valid_sales_data["Quantity"] = (
        valid_sales_data["Quantity"].astype(object)
    )
    valid_sales_data.loc[0, "Quantity"] = "invalid"

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "numeric_parsing_Quantity"
    )

    assert check.status == "error"
    assert check.critical is True
    assert report.should_block_pipeline is True

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "numeric_parsing_Quantity"
    )

    assert check.status == "error"
    assert check.critical is True
    assert report.should_block_pipeline is True


def test_input_dataframe_is_not_modified(valid_sales_data):
    """Validation must not modify the original DataFrame."""

    original = valid_sales_data.copy(deep=True)

    DataValidator(valid_sales_data).run_all_checks()

    pd.testing.assert_frame_equal(
        valid_sales_data,
        original,
    )


def test_report_is_json_serializable(valid_sales_data):
    """The report should serialize into valid JSON."""

    result = validate_sales_data(valid_sales_data)

    json_string = json.dumps(result)
    parsed = json.loads(json_string)

    assert parsed["total_rows"] == 4
    assert "checks" in parsed
    assert "summary" in parsed
    assert "should_block_pipeline" in parsed


def test_date_range_is_reported(valid_sales_data):
    """The report should contain the invoice date range."""

    report = DataValidator(valid_sales_data).run_all_checks()

    check = next(
        check for check in report.checks
        if check.name == "invoice_date_range"
    )

    assert check.status == "passed"
    assert check.details["minimum_date"] == pd.Timestamp(
        "2009-12-01"
    )
    assert check.details["maximum_date"] == pd.Timestamp(
        "2009-12-03"
    )


def test_missing_optional_values_do_not_block_pipeline(valid_sales_data):
    """Known missing descriptive fields should not block validation."""

    valid_sales_data.loc[0, "Description"] = None
    valid_sales_data.loc[1, "Customer ID"] = None

    report = DataValidator(valid_sales_data).run_all_checks()

    assert report.should_block_pipeline is False
    assert len(report.warnings) > 0
