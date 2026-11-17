
"""Tests for sales data standardization."""

import pandas as pd
import pytest

from src.transformations.clean_data import standardize_sales_data


# =============================================================
# Test fixture
# =============================================================

@pytest.fixture
def sample_sales_data():
    """Return a representative Online Retail II sample."""

    return pd.DataFrame(
        {
            "Invoice": [
                489434.0,
                "C489435",
                "489436.0",
                "A506401",
            ],
            "StockCode": [
                85048,
                "00123",
                "B",
                "85049",
            ],
            "Description": [
                " WHITE HANGING HEART T-LIGHT HOLDER ",
                " RED WOOLLY HOTTIE WHITE HEART. ",
                " Adjust bad debt ",
                None,
            ],
            "Quantity": [
                12,
                -2,
                1,
                0,
            ],
            "InvoiceDate": [
                "2009-12-01 07:45:00",
                "2010-12-01 08:26:00",
                "2010-04-29 10:00:00",
                "2011-08-12 12:00:00",
            ],
            "Price": [
                2.55,
                3.75,
                -53594.36,
                0.0,
            ],
            "Customer ID": [
                13085.0,
                None,
                None,
                14646.0,
            ],
            "Country": [
                " United Kingdom ",
                " France ",
                " United Kingdom ",
                None,
            ],
        }
    )


# =============================================================
# Basic standardization
# =============================================================

def test_standardize_returns_dataframe(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert isinstance(result, pd.DataFrame)


def test_standardize_preserves_all_rows(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert len(result) == len(sample_sales_data)


def test_standardize_preserves_original_columns(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    for column in sample_sales_data.columns:
        assert column in result.columns


def test_standardize_does_not_modify_original(sample_sales_data):
    original = sample_sales_data.copy(deep=True)

    standardize_sales_data(sample_sales_data)

    pd.testing.assert_frame_equal(
        sample_sales_data,
        original,
    )


# =============================================================
# Identifier standardization
# =============================================================

def test_invoice_identifiers_are_standardized(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert str(result["Invoice"].iloc[0]) == "489434"
    assert result["Invoice"].iloc[1] == "C489435"
    assert result["Invoice"].iloc[2] == "489436"


def test_stock_codes_preserve_leading_zeros(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["StockCode"].iloc[1] == "00123"


def test_identifier_columns_use_string_dtype(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert isinstance(
        result["Invoice"].dtype,
        pd.StringDtype,
    )

    assert isinstance(
        result["StockCode"].dtype,
        pd.StringDtype,
    )


# =============================================================
# Text standardization
# =============================================================

def test_text_columns_are_trimmed(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert (
        result["Description"].iloc[0]
        == "WHITE HANGING HEART T-LIGHT HOLDER"
    )

    assert result["Country"].iloc[0] == "United Kingdom"


def test_missing_text_values_are_preserved(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert pd.isna(result["Description"].iloc[3])
    assert pd.isna(result["Country"].iloc[3])


# =============================================================
# Numeric standardization
# =============================================================

def test_quantity_uses_nullable_integer_dtype(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert str(result["Quantity"].dtype) == "Int64"


def test_customer_id_uses_nullable_integer_dtype(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert str(result["Customer ID"].dtype) == "Int64"


def test_price_uses_float_dtype(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert pd.api.types.is_float_dtype(
        result["Price"].dtype
    )


def test_missing_customer_ids_are_preserved(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert pd.isna(result["Customer ID"].iloc[1])
    assert pd.isna(result["Customer ID"].iloc[2])


def test_fractional_quantity_is_rejected(sample_sales_data):
    sample_sales_data["Quantity"] = (
        sample_sales_data["Quantity"].astype("object")
    )

    sample_sales_data.loc[0, "Quantity"] = 1.5

    with pytest.raises(ValueError, match="fractional"):
        standardize_sales_data(sample_sales_data)

def test_fractional_customer_id_is_rejected(sample_sales_data):
    sample_sales_data["Customer ID"] = (
        sample_sales_data["Customer ID"].astype("object")
    )

    sample_sales_data.loc[0, "Customer ID"] = 13085.5

    with pytest.raises(ValueError, match="fractional"):
        standardize_sales_data(sample_sales_data)


@pytest.mark.parametrize(
    "column,value",
    [
        ("Quantity", "invalid"),
        ("Price", "invalid"),
        ("Customer ID", "invalid"),
    ],
)
def test_invalid_numeric_values_are_rejected(
    sample_sales_data,
    column,
    value,
):
    sample_sales_data[column] = (
        sample_sales_data[column].astype("object")
    )

    sample_sales_data.loc[0, column] = value

    with pytest.raises(ValueError, match="invalid numeric values"):
        standardize_sales_data(sample_sales_data)


@pytest.mark.parametrize(
    "column",
    ["Quantity", "Price"],
)
@pytest.mark.parametrize(
    "value",
    [float("inf"), float("-inf")],
)
def test_infinite_numeric_values_are_rejected(
    sample_sales_data,
    column,
    value,
):
    sample_sales_data[column] = (
        sample_sales_data[column].astype("object")
    )

    sample_sales_data.loc[0, column] = value

    with pytest.raises(ValueError, match="invalid numeric values"):
        standardize_sales_data(sample_sales_data)


# =============================================================
# Date standardization
# =============================================================

def test_invoice_date_is_converted_to_datetime(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert pd.api.types.is_datetime64_any_dtype(
        result["InvoiceDate"].dtype
    )


def test_invalid_invoice_date_is_rejected(sample_sales_data):
    sample_sales_data.loc[0, "InvoiceDate"] = "not-a-date"

    with pytest.raises(ValueError, match="invalid date"):
        standardize_sales_data(sample_sales_data)


# =============================================================
# Business and data quality flags
# =============================================================

def test_cancellation_invoice_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_cancellation_invoice"].tolist() == [
        False,
        True,
        False,
        False,
    ]


def test_negative_quantity_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_negative_quantity"].tolist() == [
        False,
        True,
        False,
        False,
    ]


def test_zero_quantity_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_zero_quantity"].tolist() == [
        False,
        False,
        False,
        True,
    ]


def test_negative_price_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_negative_price"].tolist() == [
        False,
        False,
        True,
        False,
    ]


def test_zero_price_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_zero_price"].tolist() == [
        False,
        False,
        False,
        True,
    ]


def test_missing_customer_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_missing_customer"].tolist() == [
        False,
        True,
        True,
        False,
    ]


def test_missing_description_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_missing_description"].tolist() == [
        False,
        False,
        False,
        True,
    ]


def test_accounting_adjustment_flag(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

    assert result["is_accounting_adjustment"].tolist() == [
        False,
        False,
        True,
        False,
    ]


def test_all_business_flags_use_boolean_dtype(sample_sales_data):
    result = standardize_sales_data(sample_sales_data)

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

    for column in flag_columns:
        assert pd.api.types.is_bool_dtype(
            result[column].dtype
        )


# =============================================================
# Input validation and collision protection
# =============================================================

def test_missing_required_column_raises_error(sample_sales_data):
    sample_sales_data = sample_sales_data.drop(
        columns=["Price"]
    )

    with pytest.raises(ValueError, match="Missing required columns"):
        standardize_sales_data(sample_sales_data)


def test_non_dataframe_input_raises_error():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        standardize_sales_data(
            [{"Invoice": "489434"}]
        )


def test_existing_business_flag_raises_error(sample_sales_data):
    sample_sales_data["is_negative_price"] = False

    with pytest.raises(
        ValueError,
        match="Business flag columns already exist",
    ):
        standardize_sales_data(sample_sales_data)
