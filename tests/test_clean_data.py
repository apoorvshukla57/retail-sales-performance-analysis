"""Tests for evidence-based retail data transformations."""

import pandas as pd
import pytest

from src.transformations.clean_data import (
    flag_duplicate_records,
    resolve_source_overlap,
)


def make_row(
    invoice="489434",
    stock_code="85048",
    description="15CM CHRISTMAS GLASS BALL 20 LIGHTS",
    quantity=12,
    invoice_date="2010-12-02 10:00:00",
    price=6.95,
    customer_id=13085,
    country="United Kingdom",
    source_sheet="Year 2009-2010",
    source_year="2009-2010",
):
    """Create one synthetic row matching the actual source schema."""
    return {
        "Invoice": invoice,
        "StockCode": stock_code,
        "Description": description,
        "Quantity": quantity,
        "InvoiceDate": pd.Timestamp(invoice_date),
        "Price": price,
        "Customer ID": customer_id,
        "Country": country,
        "source_sheet": source_sheet,
        "source_year": source_year,
    }


def test_resolve_source_overlap_removes_secondary_copy():
    """Remove a matching record from the secondary worksheet."""
    shared_a = make_row()

    shared_b = make_row(
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    unique_b = make_row(
        invoice="500001",
        stock_code="85123A",
        description="WHITE HANGING HEART T-LIGHT HOLDER",
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    df = pd.DataFrame([shared_a, shared_b, unique_b])

    result, report = resolve_source_overlap(df)

    assert len(result) == 2
    assert result["source_sheet"].tolist() == [
        "Year 2009-2010",
        "Year 2010-2011",
    ]
    assert report["rows_removed"] == 1
    assert report["shared_business_record_groups"] == 1


def test_within_source_duplicates_are_retained():
    """Do not delete repeated records within the preferred worksheet."""
    row_a1 = make_row()
    row_a2 = make_row()

    row_b1 = make_row(
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )
    row_b2 = make_row(
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    df = pd.DataFrame([row_a1, row_a2, row_b1, row_b2])

    result, report = resolve_source_overlap(df)

    assert len(result) == 2
    assert (result["source_sheet"] == "Year 2009-2010").all()

    assert report["rows_removed"] == 2
    assert report["remaining_within_source_duplicate_excess"] == 1


def test_missing_values_are_matched_safely():
    """Matching records with missing business values are still resolved."""
    row_a = make_row(
        description=None,
        customer_id=None,
    )

    row_b = make_row(
        description=None,
        customer_id=None,
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    df = pd.DataFrame([row_a, row_b])

    result, report = resolve_source_overlap(df)

    assert len(result) == 1
    assert report["rows_removed"] == 1


def test_unequal_occurrence_counts_raise_error():
    """Do not silently remove records when occurrence counts differ."""
    row_a = make_row()

    row_b1 = make_row(
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )
    row_b2 = make_row(
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    df = pd.DataFrame([row_a, row_b1, row_b2])

    with pytest.raises(ValueError, match="unequal occurrence counts"):
        resolve_source_overlap(df)


def test_shared_records_outside_verified_window_raise_error():
    """Do not remove shared records outside the verified overlap period."""
    row_a = make_row(invoice_date="2010-11-30 10:00:00")

    row_b = make_row(
        invoice_date="2010-11-30 10:00:00",
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    df = pd.DataFrame([row_a, row_b])

    with pytest.raises(ValueError, match="outside the verified overlap"):
        resolve_source_overlap(df)


def test_input_dataframe_is_not_modified():
    """Overlap resolution must leave the original DataFrame unchanged."""
    row_a = make_row()

    row_b = make_row(
        source_sheet="Year 2010-2011",
        source_year="2010-2011",
    )

    df = pd.DataFrame([row_a, row_b])
    original = df.copy(deep=True)

    resolve_source_overlap(df)

    pd.testing.assert_frame_equal(df, original)


def test_single_source_dataframe_is_supported():
    """A dataset with one source worksheet needs no overlap resolution."""
    df = pd.DataFrame([make_row()])

    result, report = resolve_source_overlap(df)

    assert len(result) == 1
    assert report["rows_removed"] == 0
    assert report["excluded_source"] is None


def test_flag_duplicate_records_retains_all_rows():
    """Flag repeated records without deleting any rows."""
    row_a1 = make_row()
    row_a2 = make_row()

    unique_row = make_row(
        invoice="500001",
        stock_code="85123A",
        description="WHITE HANGING HEART T-LIGHT HOLDER",
    )

    df = pd.DataFrame([row_a1, row_a2, unique_row])

    result = flag_duplicate_records(df)

    assert len(result) == len(df)

    assert result["is_duplicate_within_source"].tolist() == [
        True,
        True,
        False,
    ]

    assert result["duplicate_occurrence_number"].tolist() == [
        1,
        2,
        0,
    ]


def test_duplicate_flagging_does_not_modify_input():
    """Flagging duplicates must not mutate the original DataFrame."""
    df = pd.DataFrame([make_row(), make_row()])
    original = df.copy(deep=True)

    flag_duplicate_records(df)

    pd.testing.assert_frame_equal(df, original)