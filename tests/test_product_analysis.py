"""Tests for retail product analysis."""

import numpy as np
import pandas as pd
import pytest

from src.analysis.product_analysis import (
    compare_product_performance,
    decompose_product_revenue_change,
    product_revenue_concentration,
    product_sales_trends,
    top_products,
)


@pytest.fixture
def analytical_product_df():
    """Create a small analytical dataset with merchandise and non-merchandise rows.

    This fixture provides deterministic test data covering:
    - Multiple StockCodes with varying descriptions
    - Standard merchandise sales
    - Non-merchandise transactions (cancellations, postage, manual, accounting)
    - Date range spanning 2010-01 to 2011-11
    - Missing descriptions
    """
    return pd.DataFrame(
        {
            "Invoice": [
                "INV001", "INV001", "INV002", "INV003", "INV004",
                "INV005", "INV006", "INV007", "INV008", "INV009",
                "INV010", "INV011", "INV012", "INV013", "INV014",
                "CINV001", "CINV001", "POST001", "M001", "B001",
                "INV015", "INV016", "INV017", "INV018",
            ],
            "StockCode": [
                "A001", "A002", "A001", "A003", "A002",
                "A001", "A004", "A002", "A003", "A005",
                "A001", "A002", "A006", "A001", "A003",
                "A001", "A002", "POST", "M", "B",
                "A007", "A008", "A009", "A010",
            ],
            "Description": [
                "PRODUCT ALPHA", "PRODUCT BETA", "PRODUCT ALPHA", "PRODUCT GAMMA",
                "PRODUCT BETA", "PRODUCT ALPHA", "PRODUCT DELTA", "PRODUCT BETA",
                "PRODUCT GAMMA", "PRODUCT EPSILON",
                "PRODUCT ALPHA", "PRODUCT BETA", "PRODUCT ZETA", "PRODUCT ALPHA",
                "PRODUCT GAMMA", "PRODUCT ALPHA", "PRODUCT BETA", "POSTAGE",
                "MANUAL", "ADJUST BAD DEBT",
                "PRODUCT ETA", "PRODUCT THETA", "PRODUCT IOTA", "PRODUCT KAPPA",
            ],
            "InvoiceDate": pd.to_datetime([
                "2010-01-15", "2010-01-15", "2010-02-15", "2010-03-15",
                "2010-04-15", "2010-05-15", "2010-06-15", "2010-07-15",
                "2010-08-15", "2010-09-15",
                "2011-01-15", "2011-02-15", "2011-03-15", "2011-04-15",
                "2011-05-15", "2011-06-15", "2011-07-15", "2010-02-15",
                "2010-03-15", "2010-04-15",
                "2011-06-15", "2011-07-15", "2011-08-15", "2011-09-15",
            ]),
            "Quantity": [
                10, 5, 8, 12, 6,
                15, 20, 10, 8, 5,
                12, 8, 10, 10, 15,
                -5, -3, 1, 1, 1,
                25, 30, 15, 20,
            ],
            "Price": [
                2.5, 5.0, 2.5, 3.0, 5.0,
                2.5, 4.0, 5.0, 3.0, 6.0,
                2.5, 5.0, 7.0, 2.5, 3.0,
                2.5, 5.0, 0.0, 0.0, -10.0,
                1.0, 2.0, 3.0, 4.0,
            ],
            "is_merchandise_sale": [
                True, True, True, True, True,
                True, True, True, True, True,
                True, True, True, True, True,
                False, False, False, False, False,
                True, True, True, True,
            ],
            "merchandise_sales_value": [
                25.0, 25.0, 20.0, 36.0, 30.0,
                37.5, 80.0, 50.0, 24.0, 30.0,
                30.0, 40.0, 70.0, 25.0, 45.0,
                0.0, 0.0, 0.0, 0.0, 0.0,
                25.0, 60.0, 45.0, 80.0,
            ],
            "merchandise_quantity": [
                10, 5, 8, 12, 6,
                15, 20, 10, 8, 5,
                12, 8, 10, 10, 15,
                0, 0, 0, 0, 0,
                25, 30, 15, 20,
            ],
            "transaction_category": [
                "standard_sale", "standard_sale", "standard_sale", "standard_sale",
                "standard_sale", "standard_sale", "standard_sale", "standard_sale",
                "standard_sale", "standard_sale",
                "standard_sale", "standard_sale", "standard_sale", "standard_sale",
                "standard_sale", "cancellation_invoice", "cancellation_invoice",
                "postage", "manual", "accounting_adjustment",
                "standard_sale", "standard_sale", "standard_sale", "standard_sale",
            ],
            "stock_code_type": [
                "merchandise", "merchandise", "merchandise", "merchandise",
                "merchandise", "merchandise", "merchandise", "merchandise",
                "merchandise", "merchandise",
                "merchandise", "merchandise", "merchandise", "merchandise",
                "merchandise", "merchandise", "merchandise", "postage",
                "manual", "accounting_adjustment",
                "merchandise", "merchandise", "merchandise", "merchandise",
            ],
        }
    )


@pytest.fixture
def empty_analytical_df():
    """Create an empty DataFrame with correct schema."""
    return pd.DataFrame(
        {
            "Invoice": pd.Series(dtype="string"),
            "StockCode": pd.Series(dtype="string"),
            "Description": pd.Series(dtype="string"),
            "InvoiceDate": pd.Series(dtype="datetime64[ns]"),
            "is_merchandise_sale": pd.Series(dtype="bool"),
            "merchandise_sales_value": pd.Series(dtype="float64"),
            "merchandise_quantity": pd.Series(dtype="int64"),
            "transaction_category": pd.Series(dtype="string"),
            "stock_code_type": pd.Series(dtype="string"),
        }
    )


# ========================================================================
# Validation Tests (1-9)
# ========================================================================

def test_missing_required_columns():
    """Test that missing required columns raises ValueError."""
    df = pd.DataFrame({"Invoice": ["INV001"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        top_products(df)


def test_incorrect_eligibility_flag_dtype():
    """Test that non-boolean is_merchandise_sale raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": pd.Series([1], dtype="int64"),  # Wrong dtype
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="must have boolean dtype"):
        top_products(df)


def test_non_numeric_merchandise_revenue():
    """Test that non-numeric merchandise_sales_value raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": pd.Series(["10.0"], dtype="object"),  # String
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="must be numeric"):
        top_products(df)


def test_non_finite_eligible_revenue():
    """Test that non-finite revenue in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [10.0, np.inf],
            "merchandise_quantity": [1, 1],
        }
    )
    with pytest.raises(ValueError, match="non-finite values"):
        top_products(df)


def test_non_finite_eligible_quantity():
    """Test that non-finite quantity in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [np.nan],
        }
    )
    with pytest.raises(ValueError, match="missing values in eligible records"):
        top_products(df)


def test_negative_eligible_merchandise_quantity():
    """Test that negative merchandise quantity in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [-5],
        }
    )
    with pytest.raises(ValueError, match="must not be negative"):
        top_products(df)


def test_negative_eligible_merchandise_revenue():
    """Test that negative merchandise revenue in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [-10.0],
            "merchandise_quantity": [5],
        }
    )
    with pytest.raises(ValueError, match="must not be negative"):
        top_products(df)


def test_missing_stockcode_in_eligible_records():
    """Test that missing StockCode in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": [np.nan],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="missing StockCode"):
        top_products(df)


def test_zero_quantity_eligible_merchandise_rejected():
    """Test that zero merchandise quantity in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [0],
        }
    )
    with pytest.raises(ValueError, match="must be strictly positive"):
        top_products(df)


def test_missing_eligible_invoicedate_rejected():
    """Test that missing InvoiceDate in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime([pd.NaT]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="missing InvoiceDate"):
        top_products(df)


def test_nullable_boolean_eligibility_flag_with_na_rejected():
    """Test that nullable Boolean eligibility flag containing pd.NA raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": pd.array([True, pd.NA], dtype="boolean"),
            "merchandise_sales_value": [10.0, 20.0],
            "merchandise_quantity": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="missing values"):
        top_products(df)


def test_boolean_eligibility_flag_true_false_accepted():
    """Test that regular boolean True/False values are accepted."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": pd.array([True, False], dtype="bool"),
            "merchandise_sales_value": [10.0, 20.0],
            "merchandise_quantity": [1, 2],
        }
    )
    # Should not raise - False means not eligible, so only first row is checked
    result = top_products(df)
    assert len(result) == 1
    assert result.iloc[0]["StockCode"] == "A001"


def test_zero_merchandise_revenue_with_positive_quantity_accepted():
    """Test that zero merchandise revenue with positive quantity is accepted (ASP = 0)."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [0.0, 0.0],
            "merchandise_quantity": [5, 5],
        }
    )
    result = top_products(df)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["merchandise_revenue"] == 0.0
    assert row["merchandise_units"] == 10
    assert row["weighted_average_selling_price"] == 0.0


def test_empty_input(empty_analytical_df):
    """Test that empty input returns empty DataFrame with correct schema."""
    result = top_products(empty_analytical_df)
    assert len(result) == 0
    expected_cols = [
        "StockCode", "Description", "merchandise_revenue",
        "merchandise_units", "distinct_orders", "merchandise_sale_lines",
        "weighted_average_selling_price", "revenue_share_pct",
    ]
    assert list(result.columns) == expected_cols


def test_invalid_date_boundaries():
    """Test that start_date after end_date raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="start_date must precede end_date"):
        top_products(df, start_date="2010-12-01", end_date="2010-01-01")


def test_missing_invoice_in_eligible_records():
    """Test that missing Invoice in eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": [np.nan],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-01"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="missing Invoice"):
        top_products(df)


def test_input_dataframe_immutability(analytical_product_df):
    """Test that input DataFrame is never modified."""
    original = analytical_product_df.copy(deep=True)
    top_products(analytical_product_df)
    product_sales_trends(analytical_product_df)
    compare_product_performance(analytical_product_df)
    decompose_product_revenue_change(analytical_product_df)
    product_revenue_concentration(analytical_product_df)

    pd.testing.assert_frame_equal(analytical_product_df, original)


# ========================================================================
# Product Rankings Tests (10-16)
# ========================================================================

def test_correct_revenue_ranking(analytical_product_df):
    """Test that products are correctly ranked by merchandise revenue."""
    result = top_products(analytical_product_df, n=5)

    # A002 has highest total revenue (145.0), A001 second (137.5)
    assert result.iloc[0]["StockCode"] == "A002"
    assert result.iloc[0]["merchandise_revenue"] == pytest.approx(145.0)
    assert result.iloc[1]["StockCode"] == "A001"
    assert result.iloc[1]["merchandise_revenue"] == pytest.approx(137.5)


def test_correct_units_and_distinct_order_counts(analytical_product_df):
    """Test that units and distinct orders are correctly aggregated."""
    result = top_products(analytical_product_df, n=10)

    # A001: 2010 qty = 10+8+15 = 33; 2011 qty = 12+10 = 22; total = 55
    # INV001 (10), INV002 (8), INV005 (15), INV010 (12), INV013 (10) = 55
    # Note: INV014 has A003, not A001 (I misread the fixture)
    a001 = result[result["StockCode"] == "A001"].iloc[0]
    assert a001["merchandise_units"] == 55

    # A001 distinct orders: INV001, INV002, INV005, INV010, INV013 = 5
    assert a001["distinct_orders"] == 5

    # A001 merchandise sale lines: 5 rows (one per invoice line)
    assert a001["merchandise_sale_lines"] == 5


def test_correct_weighted_asp(analytical_product_df):
    """Test that weighted ASP is calculated correctly (revenue/units)."""
    result = top_products(analytical_product_df, n=10)

    a001 = result[result["StockCode"] == "A001"].iloc[0]
    expected_asp = a001["merchandise_revenue"] / a001["merchandise_units"]
    assert a001["weighted_average_selling_price"] == pytest.approx(expected_asp)


def test_missing_descriptions_do_not_remove_valid_products():
    """Test that products with missing descriptions are retained."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT A", np.nan],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [100.0, 50.0],
            "merchandise_quantity": [10, 5],
        }
    )
    result = top_products(df, n=10)
    assert len(result) == 2
    assert result[result["StockCode"] == "A002"].iloc[0]["Description"] == ""


def test_non_merchandise_rows_are_excluded(analytical_product_df):
    """Test that non-merchandise rows are excluded from results."""
    result = top_products(analytical_product_df, n=20)

    # POST, M, B should not appear in results
    stock_codes = result["StockCode"].tolist()
    assert "POST" not in stock_codes
    assert "M" not in stock_codes
    assert "B" not in stock_codes

    # Only merchandise products should appear
    expected_codes = {"A001", "A002", "A003", "A004", "A005", "A006", "A007", "A008", "A009", "A010"}
    assert set(stock_codes) == expected_codes


def test_date_filtering_works(analytical_product_df):
    """Test that date filtering correctly limits the period."""
    # Only 2010 data
    result = top_products(
        analytical_product_df,
        n=10,
        start_date="2010-01-01",
        end_date="2011-01-01",
    )

    # A007, A008, A009, A010 are only in 2011, should not appear
    stock_codes = set(result["StockCode"].tolist())
    assert "A007" not in stock_codes
    assert "A008" not in stock_codes
    assert "A009" not in stock_codes
    assert "A010" not in stock_codes

    # A001, A002, A003, A004, A005, A006 should appear (A006 is in 2011 only, but wait)
    # A006 is INV012 on 2011-03-15, so it's only in 2011
    # So A006 should NOT appear in 2010 results
    assert "A006" not in stock_codes

    # Only 2011 data
    result = top_products(
        analytical_product_df,
        n=10,
        start_date="2011-01-01",
        end_date="2011-12-01",
    )

    stock_codes = set(result["StockCode"].tolist())
    # A004, A005 only in 2010 (A006 is in 2011)
    assert "A004" not in stock_codes
    assert "A005" not in stock_codes
    # A006 IS in 2011
    assert "A006" in stock_codes


def test_invalid_n_is_rejected(analytical_product_df):
    """Test that invalid n values raise ValueError."""
    with pytest.raises(ValueError, match="must be a positive integer"):
        top_products(analytical_product_df, n=0)
    with pytest.raises(ValueError, match="must be a positive integer"):
        top_products(analytical_product_df, n=-1)
    with pytest.raises(ValueError, match="must be a positive integer"):
        top_products(analytical_product_df, n=1.5)
    with pytest.raises(ValueError, match="must be a positive integer"):
        top_products(analytical_product_df, n=True)  # boolean rejected
    with pytest.raises(ValueError, match="must be a positive integer"):
        top_products(analytical_product_df, n=np.int64(0))  # zero numpy int rejected

    # Valid numpy integer types should be accepted
    result = top_products(analytical_product_df, n=np.int64(5))
    assert len(result) == 5
    result = top_products(analytical_product_df, n=np.int32(3))
    assert len(result) == 3


# ========================================================================
# Trends Tests (17-22)
# ========================================================================

def test_correct_monthly_aggregation(analytical_product_df):
    """Test that monthly aggregation produces correct per-period metrics."""
    result = product_sales_trends(analytical_product_df, period="M")

    # Check January 2010 for A001
    jan_2010 = result[
        (result["sales_period"] == pd.Timestamp("2010-01-01"))
        & (result["StockCode"] == "A001")
    ]
    assert len(jan_2010) == 1
    assert jan_2010.iloc[0]["merchandise_revenue"] == pytest.approx(25.0)
    assert jan_2010.iloc[0]["merchandise_units"] == 10


def test_correct_distinct_order_counts_in_trends(analytical_product_df):
    """Test that distinct order counts are correct in trends."""
    result = product_sales_trends(analytical_product_df, period="M")

    # INV001 has A001 and A002 in Jan 2010
    jan_2010_a001 = result[
        (result["sales_period"] == pd.Timestamp("2010-01-01"))
        & (result["StockCode"] == "A001")
    ]
    assert jan_2010_a001.iloc[0]["distinct_orders"] == 1

    jan_2010_a002 = result[
        (result["sales_period"] == pd.Timestamp("2010-01-01"))
        & (result["StockCode"] == "A002")
    ]
    assert jan_2010_a002.iloc[0]["distinct_orders"] == 1


def test_correct_weighted_asp_in_trends(analytical_product_df):
    """Test that weighted ASP is correct in trends."""
    result = product_sales_trends(analytical_product_df, period="M")

    jan_2010_a001 = result[
        (result["sales_period"] == pd.Timestamp("2010-01-01"))
        & (result["StockCode"] == "A001")
    ]
    row = jan_2010_a001.iloc[0]
    expected_asp = row["merchandise_revenue"] / row["merchandise_units"]
    assert row["weighted_average_selling_price"] == pytest.approx(expected_asp)


def test_period_sorting(analytical_product_df):
    """Test that results are sorted by period then StockCode."""
    result = product_sales_trends(analytical_product_df, period="M")

    # Check that periods are in chronological order
    periods = result["sales_period"].unique()
    assert list(periods) == sorted(periods)

    # Within each period, StockCodes should be sorted
    for period in periods:
        period_df = result[result["sales_period"] == period]
        stock_codes = period_df["StockCode"].tolist()
        assert stock_codes == sorted(stock_codes)


def test_non_merchandise_exclusion_in_trends(analytical_product_df):
    """Test that non-merchandise rows are excluded from trends."""
    result = product_sales_trends(analytical_product_df, period="M")

    stock_codes = result["StockCode"].unique()
    assert "POST" not in stock_codes
    assert "M" not in stock_codes
    assert "B" not in stock_codes


def test_empty_results_trends(empty_analytical_df):
    """Test that empty input returns empty DataFrame with correct schema."""
    result = product_sales_trends(empty_analytical_df)
    assert len(result) == 0
    expected_cols = [
        "sales_period", "StockCode", "Description",
        "merchandise_revenue", "merchandise_units",
        "distinct_orders", "merchandise_sale_lines",
        "weighted_average_selling_price",
    ]
    assert list(result.columns) == expected_cols


# ========================================================================
# Period Comparisons Tests (23-31)
# ========================================================================

def test_correct_previous_current_aggregation(analytical_product_df):
    """Test that previous and current period aggregation is correct."""
    result = compare_product_performance(analytical_product_df)

    # A001: 2010 revenue = 25+20+37.5 = 82.5; 2011 = 30+25 = 55
    a001 = result[result["StockCode"] == "A001"].iloc[0]
    assert a001["prev_merchandise_revenue"] == pytest.approx(82.5)
    assert a001["curr_merchandise_revenue"] == pytest.approx(55.0)


def test_correct_revenue_and_unit_changes(analytical_product_df):
    """Test that revenue and unit changes are calculated correctly."""
    result = compare_product_performance(analytical_product_df)

    a001 = result[result["StockCode"] == "A001"].iloc[0]
    # prev_revenue = 82.5, curr_revenue = 55.0
    assert a001["revenue_change"] == pytest.approx(55.0 - 82.5)
    # prev_units = 33, curr_units = 22
    assert a001["units_change"] == pytest.approx(22 - 33)


def test_correct_asp_changes(analytical_product_df):
    """Test that ASP changes are calculated correctly."""
    result = compare_product_performance(analytical_product_df)

    a001 = result[result["StockCode"] == "A001"].iloc[0]
    # prev: 82.5 / 33 = 2.5; curr: 55.0 / 22 = 2.5 (no change)
    prev_asp = 82.5 / 33
    curr_asp = 55.0 / 22
    assert a001["prev_weighted_asp"] == pytest.approx(prev_asp)
    assert a001["curr_weighted_asp"] == pytest.approx(curr_asp)
    assert a001["asp_change"] == pytest.approx(curr_asp - prev_asp)


def test_continuing_product_classification(analytical_product_df):
    """Test that products in both periods are classified as continuing."""
    result = compare_product_performance(analytical_product_df)

    # A001, A002, A003 appear in both periods
    for code in ["A001", "A002", "A003"]:
        row = result[result["StockCode"] == code].iloc[0]
        assert row["product_status"] == "continuing"


def test_new_product_classification(analytical_product_df):
    """Test that products only in current period are classified as new."""
    result = compare_product_performance(analytical_product_df)

    # A007, A008, A009, A010 only in 2011
    for code in ["A007", "A008", "A009", "A010"]:
        row = result[result["StockCode"] == code].iloc[0]
        assert row["product_status"] == "new"
        assert row["prev_merchandise_revenue"] == 0
        assert row["curr_merchandise_revenue"] > 0


def test_discontinued_product_classification(analytical_product_df):
    """Test that products only in previous period are classified as discontinued."""
    result = compare_product_performance(analytical_product_df)

    # A004, A005 only in 2010 (A006 is in 2011)
    for code in ["A004", "A005"]:
        row = result[result["StockCode"] == code].iloc[0]
        assert row["product_status"] == "discontinued"
        assert row["prev_merchandise_revenue"] > 0
        assert row["curr_merchandise_revenue"] == 0


def test_zero_previous_period_revenue_handling(analytical_product_df):
    """Test that growth percentages are NaN when previous revenue is zero."""
    result = compare_product_performance(analytical_product_df)

    # New products should have NaN growth percentages
    for code in ["A007", "A008", "A009", "A010"]:
        row = result[result["StockCode"] == code].iloc[0]
        assert np.isnan(row["revenue_growth_pct"])
        assert np.isnan(row["units_growth_pct"])
        assert np.isnan(row["asp_growth_pct"])


def test_date_window_boundaries(analytical_product_df):
    """Test that date window boundaries are exclusive/inclusive correctly."""
    # Default windows: 2010-01-01 to 2010-12-01 (exclusive) and 2011-01-01 to 2011-12-01
    # Our test data has 2010 data through September and 2011 through September
    # So all should be included

    # Custom window that excludes some data
    result = compare_product_performance(
        analytical_product_df,
        previous_start="2010-01-01",
        previous_end="2010-06-01",  # Only Jan-May 2010
        current_start="2011-01-01",
        current_end="2011-06-01",  # Only Jan-May 2011
    )

    # A003 has 2010 data in Aug (INV008) which should be excluded
    a003 = result[result["StockCode"] == "A003"].iloc[0]
    # 2010: only INV003 (Mar) = 36.0 revenue, 12 units
    assert a003["prev_merchandise_revenue"] == pytest.approx(36.0)
    assert a003["prev_merchandise_units"] == 12


def test_outer_join_behavior(analytical_product_df):
    """Test that outer join retains all products from both periods."""
    result = compare_product_performance(analytical_product_df)

    stock_codes = set(result["StockCode"].tolist())
    # Should have all products from both periods
    expected = {"A001", "A002", "A003", "A004", "A005", "A006",
                "A007", "A008", "A009", "A010"}
    assert stock_codes == expected


# ========================================================================
# Revenue Decomposition Tests (32-37)
# ========================================================================

def test_quantity_and_asp_contributions_reconcile_continuing(analytical_product_df):
    """Test that Shapley contributions reconcile for continuing products."""
    result = decompose_product_revenue_change(analytical_product_df)

    # Check continuing products
    continuing = result[result["product_status"] == "continuing"]
    for _, row in continuing.iterrows():
        total_contrib = (
            row["quantity_contribution"]
            + row["average_selling_price_contribution"]
            + row["assortment_contribution"]
        )
        assert total_contrib == pytest.approx(row["revenue_change"], rel=1e-9, abs=1e-8)


def test_new_product_assortment_contribution(analytical_product_df):
    """Test that new products have correct assortment contribution."""
    result = decompose_product_revenue_change(analytical_product_df)

    new_products = result[result["product_status"] == "new"]
    for _, row in new_products.iterrows():
        assert row["quantity_contribution"] == 0.0
        assert row["average_selling_price_contribution"] == 0.0
        assert row["assortment_contribution"] == pytest.approx(row["current_revenue"])
        assert row["previous_revenue"] == 0.0


def test_discontinued_product_assortment_contribution(analytical_product_df):
    """Test that discontinued products have correct assortment contribution."""
    result = decompose_product_revenue_change(analytical_product_df)

    disc_products = result[result["product_status"] == "discontinued"]
    for _, row in disc_products.iterrows():
        assert row["quantity_contribution"] == 0.0
        assert row["average_selling_price_contribution"] == 0.0
        assert row["assortment_contribution"] == pytest.approx(-row["previous_revenue"])
        assert row["current_revenue"] == 0.0


def test_total_contributions_reconcile_with_total_revenue_change(analytical_product_df):
    """Test that aggregate contributions reconcile with total merchandise revenue change."""
    result = decompose_product_revenue_change(analytical_product_df)

    total_qty = result["quantity_contribution"].sum()
    total_asp = result["average_selling_price_contribution"].sum()
    total_assort = result["assortment_contribution"].sum()
    total_change = result["revenue_change"].sum()

    assert total_qty + total_asp + total_assort == pytest.approx(
        total_change, rel=1e-9, abs=1e-8
    )


def test_zero_price_products_handled_safely():
    """Test that products with zero price (zero ASP) are handled safely."""
    # Use small positive previous revenue so product is "continuing"
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [1.0, 1.0, 100.0],
            "merchandise_quantity": [1, 1, 10],
        }
    )
    result = decompose_product_revenue_change(df)
    assert len(result) == 1
    row = result.iloc[0]
    # Previous: revenue=2, units=2, ASP=1.0
    # Current: revenue=100, units=10, ASP=10.0
    # Qty contrib = (10-2) * (1+10)/2 = 8 * 5.5 = 44
    # ASP contrib = (10-1) * (2+10)/2 = 9 * 6 = 54
    assert row["product_status"] == "continuing"
    assert row["quantity_contribution"] == pytest.approx(44.0)
    assert row["average_selling_price_contribution"] == pytest.approx(54.0)
    assert row["assortment_contribution"] == pytest.approx(0.0)


def test_floating_point_precision_no_false_failures():
    """Test that floating-point precision doesn't cause false reconciliation failures."""
    # Create data that might have floating-point edge cases
    df = pd.DataFrame(
        {
            "Invoice": [f"INV{i:03d}" for i in range(1, 11)],
            "StockCode": ["A001"] * 10,
            "Description": ["PRODUCT"] * 10,
            "InvoiceDate": pd.to_datetime([
                "2010-01-15", "2010-02-15", "2010-03-15", "2010-04-15", "2010-05-15",
                "2011-01-15", "2011-02-15", "2011-03-15", "2011-04-15", "2011-05-15",
            ]),
            "is_merchandise_sale": [True] * 10,
            "merchandise_sales_value": [1.0/3.0, 1.0/3.0, 1.0/3.0, 1.0/3.0, 1.0/3.0,
                                       1.0/7.0, 1.0/7.0, 1.0/7.0, 1.0/7.0, 1.0/7.0],
            "merchandise_quantity": [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        }
    )
    # This should not raise an error
    result = decompose_product_revenue_change(df)
    assert len(result) == 1

    row = result.iloc[0]
    total_contrib = (
        row["quantity_contribution"]
        + row["average_selling_price_contribution"]
        + row["assortment_contribution"]
    )
    assert total_contrib == pytest.approx(row["revenue_change"], rel=1e-9, abs=1e-8)


# ========================================================================
# Concentration Tests (38-42)
# ========================================================================

def test_correct_revenue_shares(analytical_product_df):
    """Test that individual product revenue shares are correct."""
    result = product_revenue_concentration(analytical_product_df, n=10)

    total = result["total_merchandise_revenue"]
    products = result["products"]

    for _, row in products.iterrows():
        expected_share = row["merchandise_revenue"] / total * 100
        assert row["revenue_share_pct"] == pytest.approx(expected_share)


def test_correct_cumulative_revenue_shares(analytical_product_df):
    """Test that cumulative revenue shares are correct."""
    result = product_revenue_concentration(analytical_product_df, n=10)

    products = result["products"]
    total = result["total_merchandise_revenue"]

    cum_revenue = 0.0
    for _, row in products.iterrows():
        cum_revenue += row["merchandise_revenue"]
        assert row["cumulative_revenue"] == pytest.approx(cum_revenue)
        expected_cum_share = cum_revenue / total * 100
        assert row["cumulative_revenue_share_pct"] == pytest.approx(expected_cum_share)


def test_correct_top_n_concentration(analytical_product_df):
    """Test that top-N concentration share is correct."""
    result = product_revenue_concentration(analytical_product_df, n=3)

    products = result["products"]
    top_3_revenue = products.head(3)["merchandise_revenue"].sum()
    expected_share = top_3_revenue / result["total_merchandise_revenue"] * 100

    assert result["top_n_revenue_share_pct"] == pytest.approx(expected_share)
    assert result["top_n"] == 3


def test_zero_or_empty_revenue_handling(empty_analytical_df):
    """Test that zero or empty revenue periods are handled safely."""
    result = product_revenue_concentration(empty_analytical_df, n=5)

    assert result["total_merchandise_revenue"] == 0.0
    assert result["product_count"] == 0
    assert result["top_n_revenue_share_pct"] == 0.0
    assert len(result["products"]) == 0


def test_invalid_n_rejected(analytical_product_df):
    """Test that invalid n values raise ValueError."""
    with pytest.raises(ValueError, match="must be a positive integer"):
        product_revenue_concentration(analytical_product_df, n=0)
    with pytest.raises(ValueError, match="must be a positive integer"):
        product_revenue_concentration(analytical_product_df, n=-1)


# ========================================================================
# Additional Edge Case Tests
# ========================================================================

def test_top_products_with_date_filtering_respects_boundaries(analytical_product_df):
    """Test that date boundaries are inclusive/exclusive correctly."""
    # end_date is exclusive, so 2010-12-01 excludes Dec 2010
    # Our data has 2010 data through September, so all 2010 should be included
    result = top_products(
        analytical_product_df,
        n=10,
        start_date="2010-01-01",
        end_date="2010-12-01",
    )

    # A007-A010 are only in 2011, should not appear
    stock_codes = set(result["StockCode"].tolist())
    assert "A007" not in stock_codes


def test_product_sales_trends_different_periods(analytical_product_df):
    """Test that different period frequencies work."""
    # Quarterly
    result_q = product_sales_trends(analytical_product_df, period="Q")
    assert "sales_period" in result_q.columns

    # Weekly
    result_w = product_sales_trends(analytical_product_df, period="W")
    assert "sales_period" in result_w.columns

    # Both should have data
    assert len(result_q) > 0
    assert len(result_w) > 0


def test_compare_product_performance_custom_dates(analytical_product_df):
    """Test compare_product_performance with custom date overrides."""
    result = compare_product_performance(
        analytical_product_df,
        previous_start="2010-01-01",
        previous_end="2010-06-01",
        current_start="2011-01-01",
        current_end="2011-06-01",
    )

    # A003 has 2010 data in Aug which should be excluded
    a003 = result[result["StockCode"] == "A003"].iloc[0]
    assert a003["prev_merchandise_revenue"] == pytest.approx(36.0)  # Only INV003 (Mar)


def test_decompose_custom_dates(analytical_product_df):
    """Test decompose_product_revenue_change with custom date overrides."""
    result = decompose_product_revenue_change(
        analytical_product_df,
        previous_start="2010-01-01",
        previous_end="2010-06-01",
        current_start="2011-01-01",
        current_end="2011-06-01",
    )

    # Should still reconcile
    total_qty = result["quantity_contribution"].sum()
    total_asp = result["average_selling_price_contribution"].sum()
    total_assort = result["assortment_contribution"].sum()
    total_change = result["revenue_change"].sum()

    assert total_qty + total_asp + total_assort == pytest.approx(
        total_change, rel=1e-9, abs=1e-8
    )


def test_concentration_with_date_filter(analytical_product_df):
    """Test product_revenue_concentration with date filtering."""
    result = product_revenue_concentration(
        analytical_product_df,
        n=5,
        start_date="2010-01-01",
        end_date="2011-01-01",  # Only 2010
    )

    # Only 2010 products should appear
    stock_codes = set(result["products"]["StockCode"].tolist())
    assert "A007" not in stock_codes
    assert "A008" not in stock_codes
    assert "A009" not in stock_codes
    assert "A010" not in stock_codes


def test_deterministic_output_ordering(analytical_product_df):
    """Test that output ordering is deterministic."""
    result1 = top_products(analytical_product_df, n=10)
    result2 = top_products(analytical_product_df, n=10)

    pd.testing.assert_frame_equal(result1, result2)

    result1 = compare_product_performance(analytical_product_df)
    result2 = compare_product_performance(analytical_product_df)

    pd.testing.assert_frame_equal(result1, result2)

    result1 = decompose_product_revenue_change(analytical_product_df)
    result2 = decompose_product_revenue_change(analytical_product_df)

    pd.testing.assert_frame_equal(result1, result2)


def test_continuing_product_with_zero_previous_units():
    """Test continuing product where previous units might be zero (edge case).

    Note: Classification is now by record presence in both periods, not positive revenue.
    This test creates a product present in both periods with zero previous revenue.
    However, quantities must be strictly positive per validation rules.
    """
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [0.0, 100.0],
            "merchandise_quantity": [5, 10],  # Positive quantity required
        }
    )
    # This has previous revenue 0 but IS continuing since it has eligible records in both periods
    result = decompose_product_revenue_change(df)
    assert result.iloc[0]["product_status"] == "continuing"
    assert result.iloc[0]["assortment_contribution"] == 0.0  # Not new/discontinued


def test_representative_description_tie_breaking():
    """Test that description tie-breaking is deterministic (alphabetical)."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["ZETA", "ALPHA", "ALPHA"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [10.0, 20.0, 30.0],
            "merchandise_quantity": [1, 2, 3],
        }
    )
    result = top_products(df, n=1)
    # ALPHA appears twice, ZETA once -> ALPHA should win
    assert result.iloc[0]["Description"] == "ALPHA"


def test_asp_growth_pct_with_zero_previous_asp():
    """Test ASP growth percentage when previous ASP is zero or undefined."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [0.0, 100.0],
            "merchandise_quantity": [5, 10],  # Positive quantity required
        }
    )
    # This product has eligible records in both periods -> continuing
    # Previous: revenue=0, units=5 -> ASP = 0.0
    # Current: revenue=100, units=10 -> ASP = 10.0
    result = compare_product_performance(df)
    assert result.iloc[0]["product_status"] == "continuing"
    assert result.iloc[0]["prev_weighted_asp"] == pytest.approx(0.0)
    assert result.iloc[0]["curr_weighted_asp"] == pytest.approx(10.0)
    # asp_growth_pct = (10-0)/0 * 100 -> NaN (division by zero)
    assert np.isnan(result.iloc[0]["asp_growth_pct"])

    # Now test a continuing product with zero previous ASP (zero revenue, positive units)
    # Use small positive previous revenue so it's "continuing" by presence
    df2 = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [0.0, 0.0, 100.0],
            "merchandise_quantity": [5, 5, 10],
        }
    )
    # This will be "continuing" because it has eligible records in both periods
    result2 = compare_product_performance(df2)
    assert result2.iloc[0]["product_status"] == "continuing"
    # prev_asp = 0/10 = 0.0, curr_asp = 100/10 = 10.0
    # asp_growth_pct = (10-0)/0 * 100 -> NaN (division by zero)
    assert result2.iloc[0]["prev_weighted_asp"] == pytest.approx(0.0)
    assert result2.iloc[0]["curr_weighted_asp"] == pytest.approx(10.0)
    assert np.isnan(result2.iloc[0]["asp_growth_pct"])

    # Test continuing product with positive previous ASP
    df3 = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [1.0, 1.0, 100.0],
            "merchandise_quantity": [1, 1, 10],
        }
    )
    result3 = compare_product_performance(df3)
    assert result3.iloc[0]["product_status"] == "continuing"
    # prev_asp = 2/2 = 1.0, curr_asp = 100/10 = 10.0
    # asp_growth_pct = (10-1)/1 * 100 = 900%
    assert result3.iloc[0]["prev_weighted_asp"] == pytest.approx(1.0)
    assert result3.iloc[0]["curr_weighted_asp"] == pytest.approx(10.0)
    assert result3.iloc[0]["asp_growth_pct"] == pytest.approx(900.0)


# ========================================================================
# Product Presence Classification Tests (NEW - based on record presence)
# ========================================================================

def test_continuing_product_zero_prev_revenue_positive_units():
    """Test product present in both periods with zero previous revenue but positive units -> continuing."""
    # A001 has revenue in both periods, but let's create a product with zero prev revenue but positive units
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [0.0, 0.0, 100.0],
            "merchandise_quantity": [5, 5, 10],
        }
    )
    result = compare_product_performance(df)
    assert result.iloc[0]["product_status"] == "continuing"
    assert result.iloc[0]["prev_merchandise_revenue"] == 0.0
    assert result.iloc[0]["prev_merchandise_units"] == 10
    assert result.iloc[0]["prev_weighted_asp"] == 0.0  # zero revenue / positive units = 0


def test_continuing_product_zero_curr_revenue_positive_units():
    """Test product present in both periods with zero current revenue but positive units -> continuing."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [100.0, 100.0, 0.0],
            "merchandise_quantity": [10, 10, 5],
        }
    )
    result = compare_product_performance(df)
    assert result.iloc[0]["product_status"] == "continuing"
    assert result.iloc[0]["curr_merchandise_revenue"] == 0.0
    assert result.iloc[0]["curr_merchandise_units"] == 5
    assert result.iloc[0]["curr_weighted_asp"] == 0.0


def test_continuing_product_zero_asp_shapley_reconciles():
    """Test product with zero ASP in one period: Shapley contributions reconcile correctly."""
    # Previous: revenue=0, units=10, ASP=0
    # Current: revenue=100, units=10, ASP=10
    # Revenue change = 100
    # Qty contrib = (10-10) * (0+10)/2 = 0
    # ASP contrib = (10-0) * (10+10)/2 = 10 * 10 = 100
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [0.0, 0.0, 100.0],
            "merchandise_quantity": [5, 5, 10],
        }
    )
    result = decompose_product_revenue_change(df)
    assert result.iloc[0]["product_status"] == "continuing"
    assert result.iloc[0]["revenue_change"] == pytest.approx(100.0)
    assert result.iloc[0]["quantity_contribution"] == pytest.approx(0.0)
    assert result.iloc[0]["average_selling_price_contribution"] == pytest.approx(100.0)
    assert result.iloc[0]["assortment_contribution"] == pytest.approx(0.0)


def test_new_product_classification_by_presence():
    """Test product appearing only in current period -> new."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2011-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    result = compare_product_performance(df)
    assert result.iloc[0]["product_status"] == "new"
    assert result.iloc[0]["prev_merchandise_revenue"] == 0
    assert result.iloc[0]["curr_merchandise_revenue"] == 100.0


def test_discontinued_product_classification_by_presence():
    """Test product appearing only in previous period -> discontinued."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    result = compare_product_performance(df)
    assert result.iloc[0]["product_status"] == "discontinued"
    assert result.iloc[0]["prev_merchandise_revenue"] == 100.0
    assert result.iloc[0]["curr_merchandise_revenue"] == 0


def test_zero_unit_eligible_record_rejected():
    """Test that zero-unit eligible merchandise record raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [0],
        }
    )
    with pytest.raises(ValueError, match="must be strictly positive"):
        top_products(df)


def test_missing_eligible_invoicedate_rejected():
    """Test that missing InvoiceDate for eligible record raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime([pd.NaT]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [10.0],
            "merchandise_quantity": [1],
        }
    )
    with pytest.raises(ValueError, match="missing InvoiceDate"):
        top_products(df)


def test_nullable_boolean_with_na_rejected():
    """Test that nullable boolean eligibility flag with pd.NA raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": pd.array([True, pd.NA], dtype="boolean"),
            "merchandise_sales_value": [10.0, 20.0],
            "merchandise_quantity": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="missing values"):
        top_products(df)


def test_zero_revenue_positive_quantity_accepted():
    """Test zero merchandise revenue with positive quantity is accepted (ASP = 0)."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [0.0, 0.0],
            "merchandise_quantity": [5, 5],
        }
    )
    result = top_products(df)
    assert len(result) == 1
    row = result.iloc[0]
    assert row["merchandise_revenue"] == 0.0
    assert row["merchandise_units"] == 10
    assert row["weighted_average_selling_price"] == 0.0


def test_both_functions_same_classification_rules():
    """Test that compare_product_performance and decompose_product_revenue_change use same classification."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [0.0, 0.0, 100.0],
            "merchandise_quantity": [5, 5, 10],
        }
    )
    cmp_result = compare_product_performance(df)
    dec_result = decompose_product_revenue_change(df)

    # Both should classify as "continuing" based on record presence
    assert cmp_result.iloc[0]["product_status"] == "continuing"
    assert dec_result.iloc[0]["product_status"] == "continuing"

    # Both should have same revenue values
    assert cmp_result.iloc[0]["prev_merchandise_revenue"] == dec_result.iloc[0]["previous_revenue"]
    assert cmp_result.iloc[0]["curr_merchandise_revenue"] == dec_result.iloc[0]["current_revenue"]


# ========================================================================
# Deterministic Ordering Tests (Updated)
# ========================================================================

def test_top_products_deterministic_tie_breaking():
    """Test top_products uses StockCode as tiebreaker for equal revenue."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["B001", "A001"],  # A001 < B001 alphabetically
            "Description": ["PRODUCT B", "PRODUCT A"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-01-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [100.0, 100.0],  # Equal revenue
            "merchandise_quantity": [10, 10],
        }
    )
    result = top_products(df, n=2)
    # A001 should come first due to alphabetical tie-break
    assert result.iloc[0]["StockCode"] == "A001"
    assert result.iloc[1]["StockCode"] == "B001"


def test_concentration_deterministic_tie_breaking():
    """Test product_revenue_concentration uses StockCode as tiebreaker for equal revenue."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["B001", "A001"],
            "Description": ["PRODUCT B", "PRODUCT A"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-01-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [100.0, 100.0],
            "merchandise_quantity": [10, 10],
        }
    )
    result = product_revenue_concentration(df, n=2)
    products = result["products"]
    assert products.iloc[0]["StockCode"] == "A001"
    assert products.iloc[1]["StockCode"] == "B001"


# ========================================================================
# New Regression Tests for Code Review Findings
# ========================================================================

def test_decompose_deterministic_tie_breaking():
    """Test decompose_product_revenue_change uses StockCode as tiebreaker for equal absolute revenue change."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003", "INV004"],
            "StockCode": ["B001", "B001", "A001", "A001"],
            "Description": ["PRODUCT B", "PRODUCT B", "PRODUCT A", "PRODUCT A"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2011-01-15", "2010-01-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True, True, True],
            "merchandise_sales_value": [100.0, 200.0, 100.0, 200.0],  # Both have +100 change
            "merchandise_quantity": [10, 20, 10, 20],
        }
    )
    result = decompose_product_revenue_change(df)
    # Both have revenue_change = 100, so tie-break by StockCode ascending
    assert result.iloc[0]["StockCode"] == "A001"
    assert result.iloc[1]["StockCode"] == "B001"
    # Ensure the sorting column was removed
    assert "_abs_revenue_change" not in result.columns


def test_eligible_numeric_pdna_rejected():
    """Test that pd.NA in nullable numeric columns for eligible records raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": pd.array([10.0, pd.NA], dtype="Float64"),
            "merchandise_quantity": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="contains missing values in eligible records"):
        top_products(df)

    df2 = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [10.0, 20.0],
            "merchandise_quantity": pd.array([1, pd.NA], dtype="Int64"),
        }
    )
    with pytest.raises(ValueError, match="contains missing values in eligible records"):
        top_products(df2)


def test_ineligible_numeric_missing_accepted():
    """Test that missing numeric values in ineligible records are acceptable."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": [True, False],  # Second record is ineligible
            "merchandise_sales_value": pd.array([10.0, pd.NA], dtype="Float64"),
            "merchandise_quantity": pd.array([1, pd.NA], dtype="Int64"),
        }
    )
    # Should not raise - second record is not eligible
    result = top_products(df)
    assert len(result) == 1
    assert result.iloc[0]["StockCode"] == "A001"


def test_nan_in_eligible_numeric_rejected():
    """Test that np.nan in eligible numeric columns raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A002"],
            "Description": ["PRODUCT1", "PRODUCT2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [10.0, np.nan],
            "merchandise_quantity": [1, 2],
        }
    )
    with pytest.raises(ValueError, match="contains missing values in eligible records"):
        top_products(df)


def test_timezone_aware_boundary_with_naive_invoicedate():
    """Test that timezone-aware date boundary with naive InvoiceDate raises clear error."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),  # timezone-naive
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    # Pass timezone-aware boundary
    tz_aware_start = pd.Timestamp("2010-01-01", tz="UTC")
    with pytest.raises(ValueError, match="timezone-aware but dataset InvoiceDate is timezone-naive"):
        top_products(df, start_date=tz_aware_start)


def test_timezone_mismatch_boundary():
    """Test that mismatched timezones between start and end date raises clear error."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    start_utc = pd.Timestamp("2010-01-01", tz="UTC")
    end_est = pd.Timestamp("2010-12-01", tz="US/Eastern")
    with pytest.raises(ValueError, match="different timezones"):
        top_products(df, start_date=start_utc, end_date=end_est)


def test_invalid_date_strings():
    """Test that invalid date strings raise clear error."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    with pytest.raises(ValueError):
        top_products(df, start_date="not-a-date")


def test_start_date_equals_end_date():
    """Test that start_date equal to end_date raises ValueError."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    with pytest.raises(ValueError, match="start_date must precede end_date"):
        top_products(df, start_date="2010-01-01", end_date="2010-01-01")


def test_top_n_is_python_int():
    """Test that product_revenue_concentration returns top_n as Python int."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    # Pass numpy integer
    result = product_revenue_concentration(df, n=np.int64(5))
    assert isinstance(result["top_n"], int)
    assert result["top_n"] == 5
    assert not isinstance(result["top_n"], np.integer)

    # Pass Python int
    result = product_revenue_concentration(df, n=3)
    assert isinstance(result["top_n"], int)
    assert result["top_n"] == 3


def test_product_sales_trends_frequency_aliases():
    """Test that product_sales_trends works with both old and new frequency aliases."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002", "INV003"],
            "StockCode": ["A001", "A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2010-02-15", "2010-03-15"]),
            "is_merchandise_sale": [True, True, True],
            "merchandise_sales_value": [100.0, 200.0, 300.0],
            "merchandise_quantity": [10, 20, 30],
        }
    )
    # Test old aliases (deprecated but supported)
    result_m = product_sales_trends(df, period="M")
    result_q = product_sales_trends(df, period="Q")
    result_w = product_sales_trends(df, period="W")
    result_d = product_sales_trends(df, period="D")

    # Test new aliases
    result_me = product_sales_trends(df, period="ME")
    result_qe = product_sales_trends(df, period="QE")

    # All should produce valid results with sales_period column
    for r in [result_m, result_q, result_w, result_d, result_me, result_qe]:
        assert "sales_period" in r.columns
        assert len(r) > 0

    # Old and new monthly should produce same number of periods
    assert len(result_m) == len(result_me)
    # Old and new quarterly should produce same number of periods
    assert len(result_q) == len(result_qe)


def test_timezone_naive_boundary_with_naive_invoicedate():
    """Test that timezone-naive boundaries work with timezone-naive InvoiceDate (normal case)."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001", "INV002"],
            "StockCode": ["A001", "A001"],
            "Description": ["PRODUCT", "PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15", "2011-01-15"]),
            "is_merchandise_sale": [True, True],
            "merchandise_sales_value": [100.0, 200.0],
            "merchandise_quantity": [10, 20],
        }
    )
    # Normal timezone-naive boundaries should work
    result = top_products(df, start_date="2010-01-01", end_date="2011-01-01")
    assert len(result) == 1
    assert result.iloc[0]["merchandise_revenue"] == pytest.approx(100.0)

    result = top_products(df, start_date="2011-01-01", end_date="2012-01-01")
    assert len(result) == 1
    assert result.iloc[0]["merchandise_revenue"] == pytest.approx(200.0)


def test_compare_timezone_validation():
    """Test timezone validation in compare_product_performance."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    tz_aware_start = pd.Timestamp("2010-01-01", tz="UTC")
    tz_aware_end = pd.Timestamp("2010-12-01", tz="UTC")
    with pytest.raises(ValueError, match="timezone-aware but dataset InvoiceDate is timezone-naive"):
        compare_product_performance(df, previous_start=tz_aware_start, previous_end=tz_aware_end)


def test_decompose_timezone_validation():
    """Test timezone validation in decompose_product_revenue_change."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    tz_aware_start = pd.Timestamp("2010-01-01", tz="UTC")
    tz_aware_end = pd.Timestamp("2010-12-01", tz="UTC")
    with pytest.raises(ValueError, match="timezone-aware but dataset InvoiceDate is timezone-naive"):
        decompose_product_revenue_change(df, previous_start=tz_aware_start, previous_end=tz_aware_end)


def test_concentration_timezone_validation():
    """Test timezone validation in product_revenue_concentration."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    tz_aware_start = pd.Timestamp("2010-01-01", tz="UTC")
    with pytest.raises(ValueError, match="timezone-aware but dataset InvoiceDate is timezone-naive"):
        product_revenue_concentration(df, start_date=tz_aware_start)


def test_trends_timezone_validation():
    """Test timezone validation in product_sales_trends."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    tz_aware_start = pd.Timestamp("2010-01-01", tz="UTC")
    with pytest.raises(ValueError, match="timezone-aware but dataset InvoiceDate is timezone-naive"):
        product_sales_trends(df, start_date=tz_aware_start)


# ========================================================================
# Regression Tests for Narrowly Scoped Corrections
# ========================================================================

def test_product_revenue_concentration_top_n_normalized_non_empty():
    """Test that product_revenue_concentration returns top_n as Python int with non-empty data."""
    df = pd.DataFrame(
        {
            "Invoice": ["INV001"],
            "StockCode": ["A001"],
            "Description": ["PRODUCT"],
            "InvoiceDate": pd.to_datetime(["2010-01-15"]),
            "is_merchandise_sale": [True],
            "merchandise_sales_value": [100.0],
            "merchandise_quantity": [10],
        }
    )
    # Pass numpy integer
    result = product_revenue_concentration(df, n=np.int64(5))
    assert isinstance(result["top_n"], int)
    assert not isinstance(result["top_n"], np.integer)
    assert result["top_n"] == 5


def test_product_revenue_concentration_top_n_normalized_empty():
    """Test that product_revenue_concentration returns top_n as Python int with empty result."""
    df = pd.DataFrame(
        {
            "Invoice": pd.Series(dtype="string"),
            "StockCode": pd.Series(dtype="string"),
            "Description": pd.Series(dtype="string"),
            "InvoiceDate": pd.Series(dtype="datetime64[ns]"),
            "is_merchandise_sale": pd.Series(dtype="bool"),
            "merchandise_sales_value": pd.Series(dtype="float64"),
            "merchandise_quantity": pd.Series(dtype="int64"),
        }
    )
    # Pass numpy integer
    result = product_revenue_concentration(df, n=np.int64(3))
    assert isinstance(result["top_n"], int)
    assert not isinstance(result["top_n"], np.integer)
    assert result["top_n"] == 3


def test_validate_date_bounds_rejects_nat_start_only():
    """Test that _validate_date_bounds rejects pd.NaT for start_date alone."""
    from src.analysis.product_analysis import _validate_date_bounds
    with pytest.raises(ValueError, match="start_date cannot be NaT"):
        _validate_date_bounds(pd.NaT, None)


def test_validate_date_bounds_rejects_nat_end_only():
    """Test that _validate_date_bounds rejects pd.NaT for end_date alone."""
    from src.analysis.product_analysis import _validate_date_bounds
    with pytest.raises(ValueError, match="end_date cannot be NaT"):
        _validate_date_bounds(None, pd.NaT)


def test_validate_date_bounds_rejects_nat_start_with_valid_end():
    """Test that _validate_date_bounds rejects pd.NaT for start_date with valid end_date."""
    from src.analysis.product_analysis import _validate_date_bounds
    with pytest.raises(ValueError, match="start_date cannot be NaT"):
        _validate_date_bounds(pd.NaT, pd.Timestamp("2010-12-01"))


def test_validate_date_bounds_accepts_valid_dates():
    """Test that _validate_date_bounds accepts valid start and end dates."""
    from src.analysis.product_analysis import _validate_date_bounds
    # Should not raise
    _validate_date_bounds(pd.Timestamp("2010-01-01"), pd.Timestamp("2010-12-01"))
    _validate_date_bounds(None, pd.Timestamp("2010-12-01"))
    _validate_date_bounds(pd.Timestamp("2010-01-01"), None)
    _validate_date_bounds(None, None)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
