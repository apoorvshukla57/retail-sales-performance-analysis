"""Regression tests for the Customer Analysis module."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

from src.analysis.customer_analysis import (
    compare_customer_performance,
    customer_cohort_analysis,
    customer_purchase_trends,
    customer_revenue_concentration,
    customer_summary,
    repeat_customer_analysis,
    top_customers,
)
from src.warehouse.duckdb_warehouse import (
    build_duckdb_warehouse,
    query_view,
)


@pytest.fixture
def synthetic_customer_df() -> pd.DataFrame:
    """Create a hand-verifiable synthetic analytical DataFrame.

    Customers:
      - 1001:
          - INV01 (2010-01-10): Line 1 (qty 2, price 10.0 -> 20.0), Line 2 (qty 1, price 5.0 -> 5.0).
            Total INV01: 25.0, 3 units.
          - INV02 (2010-02-15): Line 3 (qty 3, price 10.0 -> 30.0).
            Total INV02: 30.0, 3 units.
          Customer 1001 Totals: 2 distinct orders, 6 units, 55.0 revenue, AOV 27.5, ASP 55.0 / 6.
      - 1002:
          - INV03 (2010-01-20): Line 4 (qty 1, price 50.0 -> 50.0).
          Customer 1002 Totals: 1 distinct order, 1 unit, 50.0 revenue, AOV 50.0, ASP 50.0.
      - 1003:
          - INV04 (2010-03-05): Line 5 (qty 5, price 20.0 -> 100.0).
          Customer 1003 Totals: 1 distinct order, 5 units, 100.0 revenue.
      - Missing Customer ID:
          - INV05 (2010-01-25): Line 6 (qty 10, price 10.0 -> 100.0).
            Standard sale with missing Customer ID.
      - Non-standard transactions (Customer 1001):
          - CINV01 (2010-02-20): Line 7 (qty -1, price 10.0 -> -10.0, cancellation, is_standard_sale=False).
          - BAD01 (2010-02-28): Line 8 (qty 1, price -50.0 -> -50.0, adjustment, is_standard_sale=False).
    """
    df = pd.DataFrame(
        {
            "Invoice": [
                "INV01", "INV01", "INV02", "INV03", "INV04", "INV05", "CINV01", "BAD01"
            ],
            "StockCode": ["10001", "10002", "10001", "10003", "10001", "10001", "10001", "B"],
            "Description": ["A", "B", "A", "C", "A", "A", "A", "Adj"],
            "Quantity": [2, 1, 3, 1, 5, 10, -1, 1],
            "InvoiceDate": pd.to_datetime(
                [
                    "2010-01-10 10:00:00",
                    "2010-01-10 10:05:00",
                    "2010-02-15 11:00:00",
                    "2010-01-20 12:00:00",
                    "2010-03-05 14:00:00",
                    "2010-01-25 09:00:00",
                    "2010-02-20 16:00:00",
                    "2010-02-28 23:59:00",
                ]
            ),
            "Price": [10.0, 5.0, 10.0, 50.0, 20.0, 10.0, 10.0, -50.0],
            "Customer ID": pd.Series([1001, 1001, 1001, 1002, 1003, pd.NA, 1001, 1001], dtype="Int64"),
            "Country": ["United Kingdom"] * 8,
            "source_sheet": ["Year 2009-2010"] * 8,
            "source_year": ["2009-2010"] * 8,
            "is_cancellation_invoice": [False, False, False, False, False, False, True, False],
            "is_negative_quantity": [False, False, False, False, False, False, True, False],
            "is_zero_quantity": [False] * 8,
            "is_negative_price": [False, False, False, False, False, False, False, True],
            "is_zero_price": [False] * 8,
            "is_missing_customer": [False, False, False, False, False, True, False, False],
            "is_missing_description": [False] * 8,
            "is_duplicate_within_source": [False] * 8,
            "duplicate_occurrence_number": pd.Series([0] * 8, dtype="Int64"),
            "is_accounting_adjustment": [False, False, False, False, False, False, False, True],
            "transaction_category": [
                "standard_sale",
                "standard_sale",
                "standard_sale",
                "standard_sale",
                "standard_sale",
                "standard_sale",
                "cancellation_invoice",
                "accounting_adjustment",
            ],
            "is_standard_sale": [True, True, True, True, True, True, False, False],
            "stock_code_type": [
                "merchandise", "merchandise", "merchandise", "merchandise", "merchandise", "merchandise", "merchandise", "accounting_adjustment"
            ],
            "is_merchandise_sale": [True, True, True, True, True, True, False, False],
            "line_value": [20.0, 5.0, 30.0, 50.0, 100.0, 100.0, -10.0, -50.0],
            "standard_sales_value": [20.0, 5.0, 30.0, 50.0, 100.0, 100.0, 0.0, 0.0],
            "merchandise_quantity": [2, 1, 3, 1, 5, 10, 0, 0],
            "merchandise_sales_value": [20.0, 5.0, 30.0, 50.0, 100.0, 100.0, 0.0, 0.0],
        }
    )
    # DuckDB does not recognize pandas 'str' dtype; convert to object for registration
    for col in df.columns:
        if str(df[col].dtype) == "str":
            df[col] = df[col].astype(object)
    return df


def test_customer_summary_metrics(synthetic_customer_df):
    """Test metrics calculation: revenue, distinct orders, units, AOV, ASP, recency."""
    summary = customer_summary(synthetic_customer_df)

    # 3 identified customers with standard sales: 1003 (100.0), 1001 (55.0), 1002 (50.0)
    assert len(summary) == 3
    assert summary["customer_id"].tolist() == [1003, 1001, 1002]

    # Customer 1001: 2 distinct orders (INV01 with 2 lines, and INV02 with 1 line)
    c1001 = summary.loc[summary["customer_id"] == 1001].iloc[0]
    assert c1001["standard_sales_revenue"] == pytest.approx(55.0)
    assert c1001["standard_sales_order_count"] == 2
    assert c1001["standard_sales_units"] == 6
    assert c1001["average_order_value"] == pytest.approx(27.5)
    assert c1001["units_per_order"] == pytest.approx(3.0)
    assert c1001["average_selling_price"] == pytest.approx(55.0 / 6.0)
    assert c1001["first_purchase_date"] == pd.Timestamp("2010-01-10 10:00:00")
    assert c1001["last_purchase_date"] == pd.Timestamp("2010-02-15 11:00:00")

    # Latest eligible date is 2010-03-05 14:00:00 (Customer 1003)
    # Customer 1003 recency is 0 days
    c1003 = summary.loc[summary["customer_id"] == 1003].iloc[0]
    assert c1003["recency_days"] == 0
    assert c1001["recency_days"] == (pd.Timestamp("2010-03-05 14:00:00") - pd.Timestamp("2010-02-15 11:00:00")).days


def test_missing_customer_ids_are_excluded_from_customer_calculations(synthetic_customer_df):
    """Missing Customer IDs must be excluded from customer metrics but retained in underlying sales."""
    summary = customer_summary(synthetic_customer_df)
    assert summary["customer_id"].isna().sum() == 0
    assert 1001 in summary["customer_id"].values
    assert 1002 in summary["customer_id"].values
    assert 1003 in summary["customer_id"].values

    # Total identified revenue is 55 + 50 + 100 = 205.0 (the 100.0 missing customer sale is excluded)
    assert summary["standard_sales_revenue"].sum() == pytest.approx(205.0)


def test_top_customers_ranking_and_share(synthetic_customer_df):
    """Top customers ranked by revenue with deterministic sorting and revenue share."""
    top2 = top_customers(synthetic_customer_df, top_n=2)
    assert len(top2) == 2
    assert top2["rank"].tolist() == [1, 2]
    assert top2["customer_id"].tolist() == [1003, 1001]
    # Total identified revenue = 205.0
    assert top2.iloc[0]["revenue_share"] == pytest.approx(100.0 / 205.0)
    assert top2.iloc[1]["revenue_share"] == pytest.approx(55.0 / 205.0)
    assert top2.iloc[1]["cumulative_revenue_share"] == pytest.approx(155.0 / 205.0)


def test_top_customers_tie_breaking():
    """Ties in revenue must be broken deterministically by Customer ID ascending."""
    df = pd.DataFrame(
        {
            "Invoice": ["I1", "I2"],
            "InvoiceDate": pd.to_datetime(["2010-01-01", "2010-01-02"]),
            "Customer ID": pd.Series([2002, 1001], dtype="Int64"),
            "Quantity": [1, 1],
            "Price": [50.0, 50.0],
            "standard_sales_value": [50.0, 50.0],
            "is_standard_sale": [True, True],
        }
    )
    top = top_customers(df, top_n=2)
    assert top["customer_id"].tolist() == [1001, 2002]


def test_customer_purchase_trends_monthly(synthetic_customer_df):
    """Monthly customer purchase trends."""
    trends = customer_purchase_trends(synthetic_customer_df, period="M")
    # 2010-01: 1001 (25.0), 1002 (50.0)
    # 2010-02: 1001 (30.0)
    # 2010-03: 1003 (100.0)
    assert len(trends) == 4
    jan_1001 = trends[(trends["sales_period"] == "2010-01-01") & (trends["customer_id"] == 1001)].iloc[0]
    assert jan_1001["standard_sales_revenue"] == pytest.approx(25.0)
    assert jan_1001["standard_sales_order_count"] == 1
    assert jan_1001["standard_sales_units"] == 3


def test_repeat_customer_analysis(synthetic_customer_df):
    """Verify one-time vs repeat classification and distinct order counts."""
    repeat_data = repeat_customer_analysis(synthetic_customer_df)

    assert repeat_data["total_customers"] == 3
    # 1001 has 2 orders (repeat); 1002 and 1003 have 1 order each (one-time)
    assert repeat_data["repeat_customers"] == 1
    assert repeat_data["one_time_customers"] == 2
    assert repeat_data["repeat_customer_rate"] == pytest.approx(100.0 / 3.0)
    assert repeat_data["repeat_customer_revenue"] == pytest.approx(55.0)
    assert repeat_data["one_time_customer_revenue"] == pytest.approx(150.0)
    assert repeat_data["total_revenue"] == pytest.approx(205.0)
    assert repeat_data["order_frequency_distribution"] == {1: 2, 2: 1}


def test_cohort_analysis(synthetic_customer_df):
    """Cohort assignment and retention calculation across full calendar grid."""
    cohorts = customer_cohort_analysis(synthetic_customer_df)

    # Dataset standard sales span from 2010-01 to 2010-03 (INV04 on 2010-03-05).
    # Cohorts:
    # 2010-01 cohort: 1001 and 1002 (size 2)
    #   - 2010-01 (period 0): 2 active, 100%
    #   - 2010-02 (period 1): 1 active (1001), 50%
    #   - 2010-03 (period 2): 0 active (neither purchased in March), 0%
    # 2010-03 cohort: 1003 (size 1)
    #   - 2010-03 (period 0): 1 active, 100%
    # Total rows in complete cohort calendar: 3 + 1 = 4 rows
    assert len(cohorts) == 4

    jan_cohort_p0 = cohorts[(cohorts["cohort_month"] == "2010-01-01") & (cohorts["period_number"] == 0)].iloc[0]
    assert jan_cohort_p0["cohort_size"] == 2
    assert jan_cohort_p0["active_customers"] == 2
    assert jan_cohort_p0["retention_rate"] == pytest.approx(100.0)

    jan_cohort_p1 = cohorts[(cohorts["cohort_month"] == "2010-01-01") & (cohorts["period_number"] == 1)].iloc[0]
    assert jan_cohort_p1["cohort_size"] == 2
    assert jan_cohort_p1["active_customers"] == 1
    assert jan_cohort_p1["retention_rate"] == pytest.approx(50.0)

    jan_cohort_p2 = cohorts[(cohorts["cohort_month"] == "2010-01-01") & (cohorts["period_number"] == 2)].iloc[0]
    assert jan_cohort_p2["cohort_size"] == 2
    assert jan_cohort_p2["active_customers"] == 0
    assert jan_cohort_p2["retention_rate"] == pytest.approx(0.0)

    mar_cohort_p0 = cohorts[(cohorts["cohort_month"] == "2010-03-01") & (cohorts["period_number"] == 0)].iloc[0]
    assert mar_cohort_p0["cohort_size"] == 1
    assert mar_cohort_p0["active_customers"] == 1
    assert mar_cohort_p0["retention_rate"] == pytest.approx(100.0)


def test_revenue_concentration(synthetic_customer_df):
    """Customer revenue concentration analysis."""
    conc = customer_revenue_concentration(synthetic_customer_df, top_n_levels=[1, 2])
    assert conc["total_identified_customers"] == 3
    assert conc["total_identified_revenue"] == pytest.approx(205.0)

    # Top 1: customer 1003 with 100.0 revenue (100 / 205 * 100 %)
    top1 = conc["top_n_concentration"]["top_1"]
    assert top1["customer_count"] == 1
    assert top1["revenue"] == pytest.approx(100.0)
    assert top1["revenue_share"] == pytest.approx(100.0 / 205.0 * 100.0)


def test_compare_customer_performance():
    """Customer performance comparison between two date windows."""
    # Window 1: 2010-01-01 to 2010-06-01
    # Window 2: 2010-06-01 to 2010-12-01
    df = pd.DataFrame(
        {
            "Invoice": ["I1", "I2", "I3"],
            "InvoiceDate": pd.to_datetime(["2010-02-01", "2010-07-01", "2010-08-01"]),
            "Customer ID": pd.Series([1001, 1001, 1002], dtype="Int64"),
            "Quantity": [10, 15, 5],
            "Price": [10.0, 10.0, 20.0],
            "standard_sales_value": [100.0, 150.0, 100.0],
            "is_standard_sale": [True, True, True],
        }
    )

    comp = compare_customer_performance(
        df,
        previous_start=pd.Timestamp("2010-01-01"),
        previous_end=pd.Timestamp("2010-06-01"),
        current_start=pd.Timestamp("2010-06-01"),
        current_end=pd.Timestamp("2010-12-01"),
    )

    # 1001: continuing (previous: 100, current: 150 -> change +50)
    # 1002: new (previous: 0, current: 100 -> change +100)
    assert comp["transition_counts"]["continuing"] == 1
    assert comp["transition_counts"]["new"] == 1
    assert comp["transition_counts"]["inactive"] == 0

    c_df = comp["customer_comparison"]
    c1001 = c_df[c_df["customer_id"] == 1001].iloc[0]
    assert c1001["customer_status"] == "continuing"
    assert c1001["revenue_change"] == pytest.approx(50.0)
    assert c1001["revenue_growth_pct"] == pytest.approx(50.0)

    c1002 = c_df[c_df["customer_id"] == 1002].iloc[0]
    assert c1002["customer_status"] == "new"
    assert c1002["revenue_change"] == pytest.approx(100.0)
    assert np.isnan(c1002["revenue_growth_pct"])  # Zero previous revenue should give NaN, not inf


def test_input_immutability(synthetic_customer_df):
    """Input DataFrame must not be mutated by customer analysis functions."""
    copy_df = synthetic_customer_df.copy(deep=True)

    customer_summary(synthetic_customer_df)
    top_customers(synthetic_customer_df)
    customer_purchase_trends(synthetic_customer_df)
    repeat_customer_analysis(synthetic_customer_df)
    customer_cohort_analysis(synthetic_customer_df)
    customer_revenue_concentration(synthetic_customer_df)
    compare_customer_performance(synthetic_customer_df)

    pd.testing.assert_frame_equal(synthetic_customer_df, copy_df)


def test_empty_dataframe_handling():
    """All customer analysis functions must handle empty DataFrames safely."""
    empty_df = pd.DataFrame(
        columns=[
            "Invoice", "InvoiceDate", "Customer ID", "Quantity", "standard_sales_value", "is_standard_sale"
        ]
    )

    summary = customer_summary(empty_df)
    assert summary.empty

    top = top_customers(empty_df)
    assert top.empty

    trends = customer_purchase_trends(empty_df)
    assert trends.empty

    repeat = repeat_customer_analysis(empty_df)
    assert repeat["total_customers"] == 0
    assert repeat["repeat_customer_rate"] == 0.0

    cohorts = customer_cohort_analysis(empty_df)
    assert cohorts.empty

    conc = customer_revenue_concentration(empty_df)
    assert conc["total_identified_customers"] == 0

    comp = compare_customer_performance(empty_df)
    assert comp["transition_counts"]["new"] == 0
    assert comp["customer_comparison"].empty


def test_validation_errors(synthetic_customer_df):
    """Verify validation errors on invalid inputs."""
    # Non-dataframe
    with pytest.raises(TypeError, match="pandas DataFrame"):
        customer_summary({"a": 1})  # type: ignore

    # Missing column
    bad_df = synthetic_customer_df.drop(columns=["Customer ID"])
    with pytest.raises(ValueError, match="Missing required columns"):
        customer_summary(bad_df)

    # Invalid boolean dtype
    bad_bool = synthetic_customer_df.copy()
    bad_bool["is_standard_sale"] = "yes"
    with pytest.raises(ValueError, match="'is_standard_sale' must have boolean dtype"):
        customer_summary(bad_bool)

    # Non-finite numeric
    bad_num = synthetic_customer_df.copy()
    bad_num.loc[0, "standard_sales_value"] = float("inf")
    with pytest.raises(ValueError, match="contains non-finite values"):
        customer_summary(bad_num)

    # Invalid top_n
    with pytest.raises(ValueError, match="'top_n' must be a positive integer"):
        top_customers(synthetic_customer_df, top_n=0)
    with pytest.raises(ValueError, match="'top_n' must be a positive integer"):
        top_customers(synthetic_customer_df, top_n=-5)
    with pytest.raises(ValueError, match="'top_n' must be a positive integer"):
        top_customers(synthetic_customer_df, top_n=True)  # type: ignore


def test_python_duckdb_customer_reconciliation(synthetic_customer_df, tmp_path):
    """Python analytical results must match DuckDB customer views independently."""
    db_path = tmp_path / "recon.duckdb"
    build_duckdb_warehouse(synthetic_customer_df, db_path=db_path)

    # Python summary
    py_summary = customer_summary(synthetic_customer_df)
    # DuckDB customer view
    sql_cust = query_view("vw_customer_sales_performance", db_path=db_path)

    assert len(py_summary) == len(sql_cust)
    merged = py_summary.merge(sql_cust, on="customer_id", suffixes=("_python", "_sql"))
    assert len(merged) == len(py_summary)

    for metric in [
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
        "average_order_value",
        "units_per_order",
        "average_selling_price",
    ]:
        assert np.allclose(merged[f"{metric}_python"], merged[f"{metric}_sql"], rtol=1e-9, atol=1e-6)


def test_recency_with_latest_standard_sale_missing_customer_id():
    """Customer recency must be measured against the latest standard sale date, even if missing Customer ID."""
    df = pd.DataFrame(
        {
            "Invoice": ["I1", "I2"],
            "StockCode": ["10001", "10002"],
            "Description": ["A", "B"],
            "Quantity": [1, 2],
            "Price": [10.0, 20.0],
            "InvoiceDate": pd.to_datetime(["2010-01-01 10:00:00", "2010-01-15 10:00:00"]),
            "Customer ID": pd.Series([1001, pd.NA], dtype="Int64"),
            "standard_sales_value": [10.0, 40.0],
            "is_standard_sale": [True, True],
        }
    )

    summary = customer_summary(df)
    assert len(summary) == 1
    c1001 = summary.iloc[0]
    assert c1001["customer_id"] == 1001
    assert c1001["last_purchase_date"] == pd.Timestamp("2010-01-01 10:00:00")
    # Latest standard sale date in dataset is 2010-01-15 10:00:00 (which had missing customer ID)
    # Recency must be 14 days, not 0 days!
    assert c1001["recency_days"] == 14


def test_cohort_retention_calendar_zero_activity_and_intermediate_months():
    """Cohort analysis must explicitly generate zero-activity intermediate and later months."""
    # Customer 101 purchases in 2010-01 and 2010-03 (skips 2010-02)
    # Customer 102 purchases only in 2010-01 (skips 2010-02 and 2010-03)
    # Customer 103 purchases in 2010-02 (new cohort)
    df = pd.DataFrame(
        {
            "Invoice": ["I1", "I2", "I3", "I4"],
            "StockCode": ["10001"] * 4,
            "Description": ["Widget"] * 4,
            "Quantity": [1] * 4,
            "Price": [10.0] * 4,
            "InvoiceDate": pd.to_datetime([
                "2010-01-05 10:00:00",
                "2010-01-10 10:00:00",
                "2010-02-15 10:00:00",
                "2010-03-20 10:00:00",
            ]),
            "Customer ID": pd.Series([101, 102, 103, 101], dtype="Int64"),
            "standard_sales_value": [10.0] * 4,
            "is_standard_sale": [True] * 4,
        }
    )

    cohorts = customer_cohort_analysis(df)

    # 2010-01 cohort (size 2: 101, 102):
    #   Period 0 (2010-01): 2 active (100%)
    #   Period 1 (2010-02): 0 active (0%) -> intermediate zero-activity month
    #   Period 2 (2010-03): 1 active (101) -> 50%
    # 2010-02 cohort (size 1: 103):
    #   Period 0 (2010-02): 1 active (100%)
    #   Period 1 (2010-03): 0 active (0%) -> later zero-activity month
    assert len(cohorts) == 5

    c2010_01 = cohorts[cohorts["cohort_month"] == "2010-01-01"].reset_index(drop=True)
    assert c2010_01["cohort_size"].tolist() == [2, 2, 2]
    assert c2010_01["period_number"].tolist() == [0, 1, 2]
    assert c2010_01["active_customers"].tolist() == [2, 0, 1]
    assert c2010_01["retention_rate"].tolist() == pytest.approx([100.0, 0.0, 50.0])

    c2010_02 = cohorts[cohorts["cohort_month"] == "2010-02-01"].reset_index(drop=True)
    assert c2010_02["cohort_size"].tolist() == [1, 1]
    assert c2010_02["period_number"].tolist() == [0, 1]
    assert c2010_02["active_customers"].tolist() == [1, 0]
    assert c2010_02["retention_rate"].tolist() == pytest.approx([100.0, 0.0])
