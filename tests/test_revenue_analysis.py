
"""Tests for retail revenue analysis."""

import numpy as np
import pandas as pd
import pytest

from src.analysis.revenue_analysis import (
    analyze_revenue_over_time,
    decompose_revenue_change,
    revenue_summary,
)


@pytest.fixture
def analytical_sales_df():
    """Create a small analytical dataset with standard and non-standard rows."""
    return pd.DataFrame(
        {
            "Invoice": [
                "INV001",
                "INV001",
                "INV002",
                "INV003",
                "CINV001",
                "BAD001",
                "INV004",
            ],
            "InvoiceDate": pd.to_datetime(
                [
                    "2024-01-05",
                    "2024-01-05",
                    "2024-01-15",
                    "2024-02-05",
                    "2024-01-20",
                    "2024-02-10",
                    "2024-02-15",
                ]
            ),
            "Quantity": [2, 1, 4, 3, -2, 1, 2],
            "standard_sales_value": [
                10.0,
                8.0,
                20.0,
                24.0,
                0.0,
                0.0,
                10.0,
            ],
            "is_standard_sale": [
                True,
                True,
                True,
                True,
                False,
                False,
                True,
            ],
            "transaction_category": [
                "standard_sale",
                "standard_sale",
                "standard_sale",
                "standard_sale",
                "cancellation_invoice",
                "accounting_adjustment",
                "standard_sale",
            ],
        }
    )


def test_analyze_revenue_over_time_calculates_monthly_metrics(
    analytical_sales_df,
):
    result = analyze_revenue_over_time(analytical_sales_df)

    assert len(result) == 2

    january = result.iloc[0]
    february = result.iloc[1]

    assert january["standard_sales_revenue"] == pytest.approx(38.0)
    assert january["standard_sales_order_count"] == 2
    assert january["standard_sales_units"] == 7

    assert january["average_order_value"] == pytest.approx(19.0)
    assert january["units_per_order"] == pytest.approx(3.5)
    assert january["average_selling_price"] == pytest.approx(
        38.0 / 7
    )

    assert february["standard_sales_revenue"] == pytest.approx(34.0)
    assert february["standard_sales_order_count"] == 2
    assert february["standard_sales_units"] == 5

    assert february["average_order_value"] == pytest.approx(17.0)
    assert february["units_per_order"] == pytest.approx(2.5)
    assert february["average_selling_price"] == pytest.approx(6.8)


def test_monthly_revenue_growth_is_calculated_correctly(
    analytical_sales_df,
):
    result = analyze_revenue_over_time(analytical_sales_df)

    assert np.isnan(result.iloc[0]["revenue_growth_pct"])

    assert result.iloc[1]["revenue_growth_pct"] == pytest.approx(
        (34.0 / 38.0 - 1) * 100
    )


def test_non_standard_transactions_are_excluded_from_sales_metrics(
    analytical_sales_df,
):
    result = analyze_revenue_over_time(analytical_sales_df)

    total_revenue = result["standard_sales_revenue"].sum()
    total_units = result["standard_sales_units"].sum()

    assert total_revenue == pytest.approx(72.0)
    assert total_units == 12


def test_revenue_summary_calculates_overall_distinct_orders(
    analytical_sales_df,
):
    result = revenue_summary(analytical_sales_df)

    assert result["standard_sales_revenue"] == pytest.approx(72.0)
    assert result["standard_sales_order_count"] == 4
    assert result["standard_sales_units"] == 12

    assert result["average_order_value"] == pytest.approx(18.0)
    assert result["units_per_order"] == pytest.approx(3.0)
    assert result["average_selling_price"] == pytest.approx(6.0)


def test_revenue_analysis_does_not_modify_input(
    analytical_sales_df,
):
    original = analytical_sales_df.copy(deep=True)

    analyze_revenue_over_time(analytical_sales_df)
    revenue_summary(analytical_sales_df)

    pd.testing.assert_frame_equal(
        analytical_sales_df,
        original,
    )


def test_revenue_summary_handles_empty_dataframe():
    empty_df = pd.DataFrame(
        {
            "Invoice": pd.Series(dtype="string"),
            "InvoiceDate": pd.Series(dtype="datetime64[ns]"),
            "Quantity": pd.Series(dtype="int64"),
            "standard_sales_value": pd.Series(dtype="float64"),
            "is_standard_sale": pd.Series(dtype="bool"),
        }
    )

    result = revenue_summary(empty_df)

    assert result["standard_sales_revenue"] == 0.0
    assert result["standard_sales_order_count"] == 0
    assert result["standard_sales_units"] == 0

    assert np.isnan(result["average_order_value"])
    assert np.isnan(result["units_per_order"])
    assert np.isnan(result["average_selling_price"])


def test_decomposition_reconciles_to_actual_revenue_change():
    monthly_df = pd.DataFrame(
        {
            "sales_month": pd.to_datetime(
                ["2024-01-01", "2024-02-01"]
            ),
            "standard_sales_revenue": [100.0, 180.0],
            "standard_sales_order_count": [10, 12],
            "standard_sales_units": [20, 30],
        }
    )

    result = decompose_revenue_change(monthly_df)

    assert len(result) == 1

    row = result.iloc[0]

    assert row["revenue_change"] == pytest.approx(80.0)

    total_contribution = (
        row["order_volume_contribution"]
        + row["units_per_order_contribution"]
        + row["average_selling_price_contribution"]
    )

    assert total_contribution == pytest.approx(80.0)


def test_decomposition_contributions_are_order_independent():
    monthly_df = pd.DataFrame(
        {
            "sales_month": pd.to_datetime(
                ["2024-01-01", "2024-02-01"]
            ),
            "standard_sales_revenue": [100.0, 180.0],
            "standard_sales_order_count": [10, 12],
            "standard_sales_units": [20, 30],
        }
    )

    result = decompose_revenue_change(monthly_df)

    row = result.iloc[0]

    assert row["order_volume_contribution"] == pytest.approx(
        24.833333333333332
    )

    assert row["units_per_order_contribution"] == pytest.approx(
        30.333333333333332
    )

    assert row["average_selling_price_contribution"] == pytest.approx(
        24.833333333333332
    )


def test_decomposition_handles_zero_order_period():
    monthly_df = pd.DataFrame(
        {
            "sales_month": pd.to_datetime(
                ["2024-01-01", "2024-02-01"]
            ),
            "standard_sales_revenue": [0.0, 100.0],
            "standard_sales_order_count": [0, 10],
            "standard_sales_units": [0, 20],
        }
    )

    result = decompose_revenue_change(monthly_df)

    assert len(result) == 1

    assert result.iloc[0]["decomposition_status"] == (
        "not_comparable_zero_order_period"
    )

    assert pd.isna(
        result.iloc[0]["order_volume_contribution"]
    )
