import json

import pandas as pd
import pytest

from src.quality.profile_data import profile_sales_data


@pytest.fixture
def sample_retail_data():
    return pd.DataFrame(
        {
            "Invoice": ["10001", "C10002", "10003", "10003"],
            "StockCode": ["A1", "A2", "A3", "A3"],
            "Description": ["Product A", "Product B", None, None],
            "Quantity": [2, -1, -3, -3],
            "InvoiceDate": pd.to_datetime(
                [
                    "2010-01-01",
                    "2010-01-02",
                    "2010-01-03",
                    "2010-01-03",
                ]
            ),
            "Price": [10.0, 5.0, -2.0, -2.0],
            "Customer ID": [12345.0, None, 12346.0, 12346.0],
            "Country": ["United Kingdom"] * 4,
            "source_sheet": ["Year 2009-2010"] * 4,
            "source_year": ["2009-2010"] * 4,
        }
    )


def test_profile_returns_expected_dataset_counts(sample_retail_data):
    report = profile_sales_data(sample_retail_data)

    assert report["dataset"]["row_count"] == 4
    assert report["dataset"]["column_count"] == 10


def test_profile_reports_missing_values(sample_retail_data):
    report = profile_sales_data(sample_retail_data)

    missing = report["missing_values"]

    assert missing["overall"]["Description"]["missing_count"] == 2
    assert missing["overall"]["Customer ID"]["missing_count"] == 1
    assert missing["total_missing_cells"] == 3


def test_profile_distinguishes_duplicate_business_rows(
    sample_retail_data,
):
    report = profile_sales_data(sample_retail_data)

    duplicates = report["duplicates"]["business_columns"]

    assert duplicates["rows_in_duplicate_groups"] == 2
    assert duplicates["excess_duplicate_rows"] == 1
    assert duplicates["duplicate_groups"] == 1


def test_profile_identifies_quantity_cancellation_mismatches(
    sample_retail_data,
):
    report = profile_sales_data(sample_retail_data)

    result = report["quantity_and_cancellations"]

    assert result["negative_quantity_rows"] == 3
    assert result["cancellation_invoice_rows"] == 1
    assert result["cancellation_rows_with_negative_quantity"] == 1
    assert result["cancellation_rows_without_negative_quantity"] == 0
    assert result["negative_quantity_rows_without_cancellation_prefix"] == 2

def test_profile_identifies_negative_and_zero_prices(sample_retail_data):
    sample_retail_data.loc[0, "Price"] = 0.0

    report = profile_sales_data(sample_retail_data)
    result = report["prices"]

    assert result["negative_price_rows"] == 2
    assert result["zero_price_rows"] == 1
    assert result["positive_price_rows"] == 1


def test_profile_does_not_modify_original_dataframe(sample_retail_data):
    original = sample_retail_data.copy(deep=True)

    profile_sales_data(sample_retail_data)

    pd.testing.assert_frame_equal(sample_retail_data, original)


def test_profile_exports_json_report(sample_retail_data, tmp_path):
    output_file = tmp_path / "reports" / "profiling_report.json"

    profile_sales_data(
        sample_retail_data,
        output_path=str(output_file),
    )

    assert output_file.exists()

    with output_file.open("r", encoding="utf-8") as file:
        report = json.load(file)

    assert report["dataset"]["row_count"] == 4


def test_profile_rejects_missing_required_columns():
    df = pd.DataFrame({"Invoice": ["10001"]})

    with pytest.raises(ValueError, match="Missing required columns"):
        profile_sales_data(df)


def test_profile_rejects_negative_sample_limit(sample_retail_data):
    with pytest.raises(ValueError, match="sample_limit"):
        profile_sales_data(sample_retail_data, sample_limit=-1)