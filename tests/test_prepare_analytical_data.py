
import json

import pandas as pd
import pytest

from src.transformations.prepare_analytical_data import (
    classify_transactions,
    calculate_line_values,
    build_classification_summary,
    prepare_analytical_data,
)


@pytest.fixture
def transaction_data():
    return pd.DataFrame(
        {
            "Invoice": [
                "A100",
                "C101",
                "A102",
                "A103",
                "A104",
                "A105",
                "A106",
                "A107",
            ],
            "StockCode": [
                "10001",
                "10002",
                "10003",
                "10004",
                "10005",
                "10006",
                "B",
                "10008",
            ],
            "Description": [
                "Standard product",
                "Cancelled product",
                "Returned product",
                "Zero quantity product",
                "Negative price product",
                "Free product",
                "Adjust Bad Debt",
                "Unknown value product",
            ],
            "Quantity": pd.Series(
                [2, -1, -2, 0, 1, 1, 1, 1],
                dtype="Int64",
            ),
            "Price": [
                3.0,
                3.0,
                3.0,
                3.0,
                -2.0,
                0.0,
                -100.0,
                float("nan"),
            ],
        }
    )


def test_classification_returns_dataframe(transaction_data):
    result = classify_transactions(transaction_data)

    assert isinstance(result, pd.DataFrame)


def test_classification_preserves_all_rows(transaction_data):
    result = classify_transactions(transaction_data)

    assert len(result) == len(transaction_data)


def test_classification_does_not_modify_input(transaction_data):
    original = transaction_data.copy(deep=True)

    classify_transactions(transaction_data)

    pd.testing.assert_frame_equal(
        transaction_data,
        original,
    )


def test_transaction_categories(transaction_data):
    result = classify_transactions(transaction_data)

    expected = [
        "standard_sale",
        "cancellation_invoice",
        "negative_quantity_non_cancellation",
        "zero_quantity",
        "negative_price",
        "zero_price",
        "accounting_adjustment",
        "other_unclassified",
    ]

    assert result["transaction_category"].tolist() == expected


def test_cancellation_takes_precedence_over_negative_quantity(
    transaction_data,
):
    result = classify_transactions(transaction_data)

    assert (
        result.loc[1, "transaction_category"]
        == "cancellation_invoice"
    )


def test_accounting_adjustment_is_classified_separately(
    transaction_data,
):
    result = classify_transactions(transaction_data)

    assert (
        result.loc[6, "transaction_category"]
        == "accounting_adjustment"
    )


def test_standard_sale_flag(transaction_data):
    result = classify_transactions(transaction_data)

    assert result["is_standard_sale"].tolist() == [
        True,
        False,
        False,
        False,
        False,
        False,
        False,
        False,
    ]


def test_line_values_preserve_signed_values(transaction_data):
    classified = classify_transactions(transaction_data)
    result = calculate_line_values(classified)

    expected = [
        6.0,
        -3.0,
        -6.0,
        0.0,
        -2.0,
        0.0,
        -100.0,
        float("nan"),
    ]

    actual = result["line_value"].tolist()

    for actual_value, expected_value in zip(actual, expected):
        if pd.isna(expected_value):
            assert pd.isna(actual_value)
        else:
            assert actual_value == pytest.approx(expected_value)


def test_standard_sales_value_includes_only_standard_sales(
    transaction_data,
):
    result, _ = prepare_analytical_data(transaction_data)

    assert result["standard_sales_value"].tolist()[:7] == [
        6.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ]


def test_missing_values_are_not_mistaken_for_standard_sales(
    transaction_data,
):
    result, _ = prepare_analytical_data(transaction_data)

    assert (
        result.loc[7, "transaction_category"]
        == "other_unclassified"
    )

    assert pd.isna(result.loc[7, "line_value"])
    assert result.loc[7, "standard_sales_value"] == 0.0


def test_prepare_analytical_data_preserves_rows(transaction_data):
    result, _ = prepare_analytical_data(transaction_data)

    assert len(result) == len(transaction_data)


def test_prepare_analytical_data_does_not_modify_input(
    transaction_data,
):
    original = transaction_data.copy(deep=True)

    prepare_analytical_data(transaction_data)

    pd.testing.assert_frame_equal(
        transaction_data,
        original,
    )


def test_classification_summary_counts(transaction_data):
    result, summary = prepare_analytical_data(transaction_data)

    assert summary["total_rows"] == 8

    assert (
        summary["categories"]["standard_sale"]["row_count"]
        == 1
    )

    assert (
        summary["categories"]["cancellation_invoice"]["row_count"]
        == 1
    )

    assert (
        summary["categories"]["accounting_adjustment"]["row_count"]
        == 1
    )


def test_classification_summary_values(transaction_data):
    result, summary = prepare_analytical_data(transaction_data)

    assert summary["total_standard_sales_value"] == pytest.approx(6.0)
    assert summary["total_line_value"] == pytest.approx(-105.0)


def test_classification_summary_is_json_serializable(
    transaction_data,
):
    _, summary = prepare_analytical_data(transaction_data)

    serialized = json.dumps(summary)

    assert isinstance(serialized, str)


def test_missing_required_column_raises_error(transaction_data):
    invalid_df = transaction_data.drop(columns=["Price"])

    with pytest.raises(ValueError, match="Missing required columns"):
        classify_transactions(invalid_df)


def test_non_dataframe_input_raises_error():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        classify_transactions([1, 2, 3])


def test_existing_output_column_raises_error(transaction_data):
    transaction_data["transaction_category"] = "standard_sale"

    with pytest.raises(ValueError, match="already contains"):
        classify_transactions(transaction_data)


def test_non_numeric_quantity_raises_error(transaction_data):
    transaction_data["Quantity"] = (
        transaction_data["Quantity"].astype("string")
    )

    with pytest.raises(TypeError, match="must be numeric"):
        classify_transactions(transaction_data)
