
"""Tests for UCI Online Retail II Excel ingestion."""

import pandas as pd
import pytest

from src.ingestion.load_data import (
    EXPECTED_COLUMNS,
    load_online_retail_data,
    list_worksheets,
)


@pytest.fixture
def sample_data():
    """Create a small dataset using the actual UCI source schema."""
    return pd.DataFrame(
        {
            "Invoice": ["489434", "489435"],
            "StockCode": ["85048", "79323P"],
            "Description": ["Item A", "Item B"],
            "Quantity": [12, 5],
            "InvoiceDate": pd.to_datetime(
                ["2009-12-01", "2009-12-02"]
            ),
            "Price": [6.95, 4.25],
            "Customer ID": [13085, None],
            "Country": ["United Kingdom", "United Kingdom"],
        }
    )


@pytest.fixture
def excel_workbook(tmp_path, sample_data):
    """Create a temporary workbook with two financial-year sheets."""
    file_path = tmp_path / "online_retail_II.xlsx"

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        sample_data.to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

        sample_data.to_excel(
            writer,
            sheet_name="Year 2010-2011",
            index=False,
        )

    return file_path


def test_list_worksheets(excel_workbook):
    sheets = list_worksheets(str(excel_workbook))

    assert sheets == ["Year 2009-2010", "Year 2010-2011"]


def test_missing_workbook_raises_error(tmp_path):
    missing_path = tmp_path / "missing.xlsx"

    with pytest.raises(FileNotFoundError):
        load_online_retail_data(str(missing_path))


def test_load_both_worksheets(excel_workbook):
    df, metadata = load_online_retail_data(str(excel_workbook))

    assert len(df) == 4
    assert df["source_sheet"].nunique() == 2
    assert metadata.total_rows == 4
    assert metadata.combined is True


def test_load_single_worksheet(excel_workbook):
    df, metadata = load_online_retail_data(
        str(excel_workbook),
        sheet_name="Year 2009-2010",
    )

    assert len(df) == 2
    assert df["source_sheet"].unique().tolist() == ["Year 2009-2010"]
    assert df["source_year"].unique().tolist() == ["2009-2010"]
    assert metadata.combined is False
    assert metadata.total_rows == 2


def test_invalid_worksheet_raises_error(excel_workbook):
    with pytest.raises(ValueError, match="not found"):
        load_online_retail_data(
            str(excel_workbook),
            sheet_name="Invalid Sheet",
        )


def test_missing_expected_column_is_recorded(tmp_path, sample_data):
    file_path = tmp_path / "missing_column.xlsx"

    modified_data = sample_data.drop(columns=["Country"])

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        modified_data.to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

    df, metadata = load_online_retail_data(str(file_path))

    assert "Country" not in df.columns
    assert "Country" in metadata.sheets[0]["missing_expected_columns"]


def test_unexpected_column_is_recorded(tmp_path, sample_data):
    file_path = tmp_path / "extra_column.xlsx"

    modified_data = sample_data.copy()
    modified_data["UnexpectedColumn"] = "extra"

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        modified_data.to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

    df, metadata = load_online_retail_data(str(file_path))

    assert "UnexpectedColumn" in df.columns
    assert (
        "UnexpectedColumn"
        in metadata.sheets[0]["unexpected_columns"]
    )


def test_provenance_columns_are_correct(excel_workbook):
    df, _ = load_online_retail_data(str(excel_workbook))

    first_year = df[df["source_sheet"] == "Year 2009-2010"]
    second_year = df[df["source_sheet"] == "Year 2010-2011"]

    assert len(first_year) == 2
    assert len(second_year) == 2

    assert first_year["source_year"].unique().tolist() == [
        "2009-2010"
    ]

    assert second_year["source_year"].unique().tolist() == [
        "2010-2011"
    ]


def test_source_values_are_preserved(excel_workbook):
    df, _ = load_online_retail_data(str(excel_workbook))

    assert str(df["Invoice"].iloc[0]) == "489434"   
    assert df["Quantity"].iloc[0] == 12
    assert df["Price"].iloc[0] == pytest.approx(6.95)

    # Missing Customer IDs must not be removed.
    assert df["Customer ID"].isna().sum() == 2


def test_expected_columns_configuration_validation(excel_workbook):
    with pytest.raises(ValueError, match="cannot be empty"):
        load_online_retail_data(
            str(excel_workbook),
            expected_columns=[],
        )

    with pytest.raises(ValueError, match="duplicate"):
        load_online_retail_data(
            str(excel_workbook),
            expected_columns=["Invoice", "Invoice"],
        )


def test_reserved_provenance_column_is_rejected(tmp_path, sample_data):
    file_path = tmp_path / "provenance_collision.xlsx"

    modified_data = sample_data.copy()
    modified_data["source_sheet"] = "original value"

    with pd.ExcelWriter(file_path, engine="openpyxl") as writer:
        modified_data.to_excel(
            writer,
            sheet_name="Year 2009-2010",
            index=False,
        )

    with pytest.raises(ValueError, match="reserved provenance"):
        load_online_retail_data(str(file_path))


def test_metadata_contains_file_information(excel_workbook):
    df, metadata = load_online_retail_data(str(excel_workbook))

    assert metadata.source_file == "online_retail_II.xlsx"
    assert len(metadata.source_file_sha256) == 64
    assert metadata.total_rows == len(df)
    assert metadata.total_columns == len(df.columns)
    assert len(metadata.sheets) == 2
