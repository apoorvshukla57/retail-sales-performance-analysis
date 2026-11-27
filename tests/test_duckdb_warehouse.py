"""Tests for the DuckDB analytical warehouse."""

from __future__ import annotations

import json
from pathlib import Path

import duckdb
import pandas as pd
import pytest

from src.analysis.revenue_analysis import (
    analyze_revenue_over_time,
    decompose_revenue_change,
    revenue_summary,
)


def test_python_revenue_metrics_match_duckdb_monthly_view(
    tmp_path,
    realistic_analytical_df,
):
    """Python monthly metrics must reconcile with DuckDB reporting."""
    db_path = tmp_path / "revenue_integration.duckdb"

    build_duckdb_warehouse(
        realistic_analytical_df,
        db_path=db_path,
    )

    duckdb_monthly = query_view(
        "vw_monthly_sales_performance",
        db_path=db_path,
    )

    python_monthly = analyze_revenue_over_time(
        realistic_analytical_df,
    )

    comparison = duckdb_monthly.merge(
        python_monthly,
        left_on="sales_month",
        right_on="sales_period",
        suffixes=("_duckdb", "_python"),
        validate="one_to_one",
    )

    assert len(comparison) == 2

    for metric in [
        "standard_sales_revenue",
        "standard_sales_order_count",
        "standard_sales_units",
    ]:
        assert comparison[f"{metric}_duckdb"].tolist() == pytest.approx(
            comparison[f"{metric}_python"].tolist()
        )

    assert comparison["average_order_value_duckdb"].tolist() == pytest.approx(
        comparison["average_order_value_python"].tolist()
    )

    assert comparison["average_selling_price_duckdb"].tolist() == pytest.approx(
        comparison["average_selling_price_python"].tolist()
    )


def test_duckdb_monthly_revenue_matches_expected_values(
    tmp_path,
    realistic_analytical_df,
):
    """Verify monthly revenue metrics against known fixture values."""
    db_path = tmp_path / "monthly_revenue.duckdb"

    build_duckdb_warehouse(
        realistic_analytical_df,
        db_path=db_path,
    )

    monthly = query_view(
        "vw_monthly_sales_performance",
        db_path=db_path,
    ).sort_values("sales_month").reset_index(drop=True)

    assert monthly["standard_sales_revenue"].tolist() == pytest.approx(
        [38.0, 29.0]
    )

    assert monthly["standard_sales_order_count"].tolist() == [2, 2]

    assert monthly["standard_sales_units"].tolist() == pytest.approx(
        [7.0, 4.0]
    )

    assert monthly["average_order_value"].tolist() == pytest.approx(
        [19.0, 14.5]
    )

    assert monthly["average_selling_price"].tolist() == pytest.approx(
        [38.0 / 7.0, 29.0 / 4.0]
    )

    assert monthly["sales_month"].dt.strftime("%Y-%m").tolist() == [
        "2009-12",
        "2010-01",
    ]


def test_duckdb_revenue_change_decomposition_reconciles(
    tmp_path,
    realistic_analytical_df,
):
    """Shapley contributions must reconcile with warehouse revenue change."""
    db_path = tmp_path / "revenue_decomposition.duckdb"

    build_duckdb_warehouse(
        realistic_analytical_df,
        db_path=db_path,
    )

    monthly = query_view(
        "vw_monthly_sales_performance",
        db_path=db_path,
    )

    decomposition = decompose_revenue_change(monthly)

    assert len(decomposition) == 1

    result = decomposition.iloc[0]

    assert result["decomposition_status"] == "calculated"

    assert result["previous_revenue"] == pytest.approx(38.0)

    assert result["current_revenue"] == pytest.approx(29.0)

    assert result["revenue_change"] == pytest.approx(-9.0)

    assert (
        result["order_volume_contribution"]
        + result["units_per_order_contribution"]
        + result["average_selling_price_contribution"]
    ) == pytest.approx(-9.0)


def test_overall_distinct_orders_are_not_monthly_order_sum(
    tmp_path,
    realistic_analytical_df,
):
    """An invoice spanning two months must count once overall."""
    db_path = tmp_path / "cross_month_orders.duckdb"

    cross_month_row = realistic_analytical_df.loc[
        realistic_analytical_df["Invoice"].eq("INV001")
        & realistic_analytical_df["is_standard_sale"]
    ].iloc[[0]].copy()

    # Represent another line for the same invoice in the following month.
    cross_month_row["InvoiceDate"] = pd.Timestamp("2010-01-10 10:00:00")
    cross_month_row["Quantity"] = 1
    cross_month_row["Price"] = 5.0
    cross_month_row["line_value"] = 5.0
    cross_month_row["standard_sales_value"] = 5.0

    cross_month_row["merchandise_quantity"] = (
        cross_month_row["Quantity"]
        .where(cross_month_row["is_merchandise_sale"], 0)
    )

    cross_month_row["merchandise_sales_value"] = (
        cross_month_row["line_value"]
        .where(cross_month_row["is_merchandise_sale"], 0.0)
    )

    extended_df = pd.concat(
        [realistic_analytical_df, cross_month_row],
        ignore_index=True,
    )

    build_duckdb_warehouse(
        extended_df,
        db_path=db_path,
    )

    monthly = query_view(
        "vw_monthly_sales_performance",
        db_path=db_path,
    )

    overall = revenue_summary(extended_df)

    # INV001 appears in both December and January.
    assert monthly["standard_sales_order_count"].sum() == 5

    # It must only count once in the overall distinct invoice count.
    assert overall["standard_sales_order_count"] == 4

    assert overall["standard_sales_revenue"] == pytest.approx(72.0)

    assert overall["standard_sales_units"] == pytest.approx(12.0)

from src.transformations.prepare_analytical_data import prepare_analytical_data
from src.warehouse.duckdb_warehouse import (
    FACT_TABLE_NAME,
    VIEW_NAMES,
    build_duckdb_warehouse,
    query_view,
    validate_analytical_dataframe,
)


@pytest.fixture
def realistic_analytical_df() -> pd.DataFrame:
    """Create a small, realistic prepared analytical DataFrame.

    Months covered: 2009-12 and 2010-01.
    Countries: United Kingdom, France.
    StockCodes: 10001 (Widget A), 10002 (Widget B).

    Standard sales (is_standard_sale=True):
      - INV001: 2009-12-01, UK, 10001, qty 2, price 5.0 -> 10.0
      - INV001: 2009-12-01, UK, 10002, qty 1, price 8.0 ->  8.0
      - INV002: 2009-12-15, FR, 10001, qty 4, price 5.0 -> 20.0
      - INV003: 2010-01-05, UK, 10002, qty 3, price 8.0 -> 24.0
      - INV004: 2010-01-20, FR, 10001, qty 1, price 5.0 ->  5.0
    Standard sales total: 67.0, 5 orders, 11 units.

    Cancellation invoice: CINV001, 2009-12-10, UK, 10001, qty -2, -10.0
    Negative-qty non-cancel: INV005, 2010-01-12, UK, 10001, qty -1, -5.0
    Accounting adjustment: BAD001, 2009-12-31, UK, B, qty 1, -100.0
    Zero price (non-standard): INV006, 2010-01-15, UK, 10002, qty 2, 0.0
    """
    raw = pd.DataFrame(
        {
            "Invoice": pd.Series(
                [
                    "INV001",
                    "INV001",
                    "INV002",
                    "INV003",
                    "INV004",
                    "CINV001",
                    "INV005",
                    "BAD001",
                    "INV006",
                ],
                dtype="string",
            ),
            "StockCode": pd.Series(
                [
                    "10001",
                    "10002",
                    "10001",
                    "10002",
                    "10001",
                    "10001",
                    "10001",
                    "B",
                    "10002",
                ],
                dtype="string",
            ),
            "Description": pd.Series(
                [
                    "Widget A",
                    "Widget B",
                    "Widget A",
                    "Widget B",
                    "Widget A",
                    "Widget A",
                    "Widget A",
                    "Adjust bad debt",
                    "Widget B",
                ],
                dtype="string",
            ),
            "Quantity": pd.Series(
                [2, 1, 4, 3, 1, -2, -1, 1, 2], dtype="Int64"
            ),
            "InvoiceDate": pd.to_datetime(
                [
                    "2009-12-01 10:00:00",
                    "2009-12-01 10:05:00",
                    "2009-12-15 09:00:00",
                    "2010-01-05 11:00:00",
                    "2010-01-20 14:00:00",
                    "2009-12-10 16:00:00",
                    "2010-01-12 12:00:00",
                    "2009-12-31 23:59:00",
                    "2010-01-15 08:00:00",
                ]
            ),
            "Price": [
                5.0,
                8.0,
                5.0,
                8.0,
                5.0,
                5.0,
                5.0,
                -100.0,
                0.0,
            ],
            "Customer ID": pd.Series(
                [12345, 12345, 23456, 12345, 23456, 12345, 12345, pd.NA, 12345],
                dtype="Int64",
            ),
            "Country": pd.Series(
                [
                    "United Kingdom",
                    "United Kingdom",
                    "France",
                    "United Kingdom",
                    "France",
                    "United Kingdom",
                    "United Kingdom",
                    "United Kingdom",
                    "United Kingdom",
                ],
                dtype="string",
            ),
            "source_sheet": pd.Series(
                ["Year 2009-2010"] * 9, dtype="string"
            ),
            "source_year": pd.Series(
                ["2009-2010"] * 9, dtype="string"
            ),
            "is_cancellation_invoice": [
                False,
                False,
                False,
                False,
                False,
                True,
                False,
                False,
                False,
            ],
            "is_negative_quantity": [
                False,
                False,
                False,
                False,
                False,
                True,
                True,
                False,
                False,
            ],
            "is_zero_quantity": [False] * 9,
            "is_negative_price": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
            ],
            "is_zero_price": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
            ],
            "is_missing_customer": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
            ],
            "is_missing_description": [False] * 9,
            "is_duplicate_within_source": [False] * 9,
            "duplicate_occurrence_number": pd.Series(
                [0] * 9, dtype="Int64"
            ),
            "is_accounting_adjustment": [
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                True,
                False,
            ],
        }
    )

    analytical_df, _ = prepare_analytical_data(raw)
    return analytical_df


def test_successful_database_creation(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"

    report = build_duckdb_warehouse(
        realistic_analytical_df, db_path=db_path
    )

    assert db_path.exists()
    assert report["database_path"] == str(db_path)


def test_successful_fact_table_creation(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    report = build_duckdb_warehouse(
        realistic_analytical_df, db_path=db_path
    )

    assert report["fact_table_name"] == FACT_TABLE_NAME
    with duckdb.connect(str(db_path)) as conn:
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_name = ?",
            [FACT_TABLE_NAME],
        ).fetchall()
    assert len(tables) == 1


def test_correct_row_count(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    report = build_duckdb_warehouse(
        realistic_analytical_df, db_path=db_path
    )

    assert report["total_rows"] == len(realistic_analytical_df)


def test_preservation_of_all_input_rows(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    with duckdb.connect(str(db_path)) as conn:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}"
        ).fetchone()[0]
    assert count == 9
    assert count == len(realistic_analytical_df)


def test_preservation_of_analytical_columns(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    with duckdb.connect(str(db_path)) as conn:
        cols = [
            row[1]
            for row in conn.execute(
                f"PRAGMA table_info('{FACT_TABLE_NAME}')"
            ).fetchall()
        ]

    for expected in realistic_analytical_df.columns:
        assert expected in cols


def test_correct_monthly_performance_metrics(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    monthly["sales_month"] = pd.to_datetime(monthly["sales_month"])
    dec = monthly.loc[
        monthly["sales_month"] == pd.Timestamp("2009-12-01")
    ].iloc[0]
    jan = monthly.loc[
        monthly["sales_month"] == pd.Timestamp("2010-01-01")
    ].iloc[0]

    # December: INV001 (10+8) + INV002 (20) = 38, 2 orders, 7 units
    assert dec["standard_sales_revenue"] == pytest.approx(38.0)
    assert dec["standard_sales_order_count"] == 2
    assert dec["standard_sales_units"] == 7
    assert dec["average_order_value"] == pytest.approx(38.0 / 2)
    assert dec["average_selling_price"] == pytest.approx(38.0 / 7)

    # January: INV003 (24) + INV004 (5) = 29, 2 orders, 4 units
    assert jan["standard_sales_revenue"] == pytest.approx(29.0)
    assert jan["standard_sales_order_count"] == 2
    assert jan["standard_sales_units"] == 4
    assert jan["average_order_value"] == pytest.approx(29.0 / 2)
    assert jan["average_selling_price"] == pytest.approx(29.0 / 4)


def test_correct_country_level_metrics(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    country = query_view("vw_country_sales_performance", db_path=db_path)
    uk = country.loc[country["country"] == "United Kingdom"].iloc[0]
    fr = country.loc[country["country"] == "France"].iloc[0]

    # UK standard sales: INV001 (18) + INV003 (24) = 42, 2 orders, 6 units
    assert uk["standard_sales_revenue"] == pytest.approx(42.0)
    assert uk["standard_sales_order_count"] == 2
    assert uk["standard_sales_units"] == 6
    assert uk["average_order_value"] == pytest.approx(21.0)

    # FR standard sales: INV002 (20) + INV004 (5) = 25, 2 orders, 5 units
    assert fr["standard_sales_revenue"] == pytest.approx(25.0)
    assert fr["standard_sales_order_count"] == 2
    assert fr["standard_sales_units"] == 5
    assert fr["average_order_value"] == pytest.approx(12.5)


def test_correct_product_level_metrics(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    products = query_view("vw_product_sales_performance", db_path=db_path)
    p1 = products.loc[products["stock_code"] == "10001"].iloc[0]
    p2 = products.loc[products["stock_code"] == "10002"].iloc[0]

    # 10001: INV001 (10) + INV002 (20) + INV004 (5) = 35, 3 orders, 7 units
    assert p1["standard_sales_revenue"] == pytest.approx(35.0)
    assert p1["standard_sales_order_count"] == 3
    assert p1["standard_sales_units"] == 7
    assert p1["average_selling_price"] == pytest.approx(5.0)

    # 10002: INV001 (8) + INV003 (24) = 32, 2 orders, 4 units
    assert p2["standard_sales_revenue"] == pytest.approx(32.0)
    assert p2["standard_sales_order_count"] == 2
    assert p2["standard_sales_units"] == 4
    assert p2["average_selling_price"] == pytest.approx(8.0)


def test_correct_transaction_category_summary(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    summary = query_view(
        "vw_transaction_category_summary", db_path=db_path
    )
    by_cat = summary.set_index("transaction_category")

    assert by_cat.loc["standard_sale", "row_count"] == 5
    assert by_cat.loc["standard_sale", "standard_sales_value"] == pytest.approx(
        67.0
    )
    assert by_cat.loc["standard_sale", "signed_line_value"] == pytest.approx(
        67.0
    )

    assert by_cat.loc["cancellation_invoice", "row_count"] == 1
    assert by_cat.loc[
        "cancellation_invoice", "signed_line_value"
    ] == pytest.approx(-10.0)
    assert by_cat.loc[
        "cancellation_invoice", "standard_sales_value"
    ] == pytest.approx(0.0)

    assert by_cat.loc[
        "negative_quantity_non_cancellation", "row_count"
    ] == 1
    assert by_cat.loc[
        "negative_quantity_non_cancellation", "signed_line_value"
    ] == pytest.approx(-5.0)

    assert by_cat.loc["accounting_adjustment", "row_count"] == 1
    assert by_cat.loc[
        "accounting_adjustment", "signed_line_value"
    ] == pytest.approx(-100.0)

    assert by_cat.loc["zero_price", "row_count"] == 1
    assert by_cat.loc["zero_price", "signed_line_value"] == pytest.approx(0.0)


def test_correct_standard_sales_revenue(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    report = build_duckdb_warehouse(
        realistic_analytical_df, db_path=db_path
    )

    expected = float(realistic_analytical_df["standard_sales_value"].sum())
    assert report["standard_sales_value"] == pytest.approx(expected)
    assert report["standard_sales_value"] == pytest.approx(67.0)


def test_correct_order_counts(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    country = query_view("vw_country_sales_performance", db_path=db_path)
    total_orders = country["standard_sales_order_count"].sum()
    # UK: INV001, INV003 = 2; FR: INV002, INV004 = 2 => 4 distinct (invoice,country) combos
    assert total_orders == 4

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    assert monthly["standard_sales_order_count"].sum() == 4


def test_correct_units(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    assert monthly["standard_sales_units"].sum() == 11


def test_correct_aov(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    dec = monthly.loc[
        pd.to_datetime(monthly["sales_month"]) == pd.Timestamp("2009-12-01")
    ].iloc[0]
    assert dec["average_order_value"] == pytest.approx(19.0)


def test_correct_average_selling_price(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    products = query_view("vw_product_sales_performance", db_path=db_path)
    p1 = products.loc[products["stock_code"] == "10001"].iloc[0]
    assert p1["average_selling_price"] == pytest.approx(5.0)


def test_cancellation_separation(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    dec = monthly.loc[
        pd.to_datetime(monthly["sales_month"]) == pd.Timestamp("2009-12-01")
    ].iloc[0]
    # Cancellation is in December, must not be in standard revenue
    assert dec["cancellation_line_count"] == 1
    assert dec["cancellation_signed_line_value"] == pytest.approx(-10.0)
    assert dec["standard_sales_revenue"] == pytest.approx(38.0)


def test_accounting_adjustment_separation(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    dec = monthly.loc[
        pd.to_datetime(monthly["sales_month"]) == pd.Timestamp("2009-12-01")
    ].iloc[0]
    assert dec["accounting_adjustment_line_count"] == 1
    assert dec["accounting_adjustment_value"] == pytest.approx(-100.0)
    assert dec["standard_sales_revenue"] == pytest.approx(38.0)


def test_non_cancellation_negative_quantity_separation(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    monthly = query_view("vw_monthly_sales_performance", db_path=db_path)
    jan = monthly.loc[
        pd.to_datetime(monthly["sales_month"]) == pd.Timestamp("2010-01-01")
    ].iloc[0]
    assert jan["non_cancellation_negative_quantity_line_count"] == 1
    assert (
        jan["non_cancellation_negative_quantity_signed_line_value"]
        == pytest.approx(-5.0)
    )
    assert jan["standard_sales_revenue"] == pytest.approx(29.0)


def test_reconciliation_failure_handling(
    tmp_path, realistic_analytical_df, monkeypatch
):
    db_path = tmp_path / "warehouse.duckdb"

    import src.warehouse.duckdb_warehouse as warehouse_module

    original_compute = warehouse_module._compute_python_reconciliation

    def bad_expected(df):
        result = original_compute(df)
        result["total_rows"] = result["total_rows"] + 999
        return result

    monkeypatch.setattr(
        warehouse_module,
        "_compute_python_reconciliation",
        bad_expected,
    )

    with pytest.raises(ValueError, match="reconciliation failed"):
        build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)


def test_missing_required_columns(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    bad = realistic_analytical_df.drop(columns=["line_value"])

    with pytest.raises(ValueError, match="missing required columns"):
        build_duckdb_warehouse(bad, db_path=db_path)


def test_empty_dataframe_handling(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    empty = realistic_analytical_df.iloc[0:0].copy()

    with pytest.raises(ValueError, match="empty"):
        build_duckdb_warehouse(empty, db_path=db_path)


def test_duplicate_column_names(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    bad = realistic_analytical_df.copy()
    # Force duplicate column name
    bad.columns = list(bad.columns[:-1]) + [bad.columns[-2]]

    with pytest.raises(ValueError, match="duplicate column names"):
        build_duckdb_warehouse(bad, db_path=db_path)


def test_missing_transaction_categories(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    bad = realistic_analytical_df.copy()
    bad.loc[bad.index[0], "transaction_category"] = pd.NA

    with pytest.raises(ValueError, match="transaction_category"):
        build_duckdb_warehouse(bad, db_path=db_path)


def test_missing_invoice_dates(tmp_path, realistic_analytical_df):
    db_path = tmp_path / "warehouse.duckdb"
    bad = realistic_analytical_df.copy()
    bad.loc[bad.index[0], "InvoiceDate"] = pd.NaT

    with pytest.raises(ValueError, match="InvoiceDate"):
        build_duckdb_warehouse(bad, db_path=db_path)


def test_input_dataframe_remains_unchanged(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    original = realistic_analytical_df.copy(deep=True)

    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    pd.testing.assert_frame_equal(realistic_analytical_df, original)


def test_in_memory_database_behavior(realistic_analytical_df):
    report = build_duckdb_warehouse(
        realistic_analytical_df, db_path=":memory:"
    )

    assert report["database_path"] == ":memory:"
    assert report["total_rows"] == len(realistic_analytical_df)
    assert report["reconciled"] is True


def test_rebuilding_warehouse_does_not_create_duplicate_fact_rows(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"

    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    with duckdb.connect(str(db_path)) as conn:
        count = conn.execute(
            f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}"
        ).fetchone()[0]

    assert count == len(realistic_analytical_df)


def test_views_queryable_after_reopening_persistent_database(
    tmp_path, realistic_analytical_df
):
    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    # Reopen and query each view in a fresh connection
    for view_name in VIEW_NAMES:
        with duckdb.connect(str(db_path)) as conn:
            result = conn.execute(f"SELECT * FROM {view_name}").df()
        assert isinstance(result, pd.DataFrame)


def test_country_view_excludes_missing_country(
    tmp_path, realistic_analytical_df
):
    df = realistic_analytical_df.copy()
    # Mark one standard sale row as missing country
    standard_idx = df.index[df["is_standard_sale"]].tolist()[0]
    df.loc[standard_idx, "Country"] = pd.NA

    db_path = tmp_path / "warehouse.duckdb"
    build_duckdb_warehouse(df, db_path=db_path)

    # Fact table still contains the row
    with duckdb.connect(str(db_path)) as conn:
        total = conn.execute(
            f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}"
        ).fetchone()[0]
    assert total == len(df)

    country = query_view("vw_country_sales_performance", db_path=db_path)
    # The excluded row's revenue should not appear as a null-country bucket
    assert country["country"].isna().sum() == 0


def test_validate_analytical_dataframe_rejects_non_dataframe():
    with pytest.raises(TypeError, match="pandas DataFrame"):
        validate_analytical_dataframe([1, 2, 3])  # type: ignore[arg-type]


def test_accounting_adjustment_stock_code_validated_in_warehouse(
    tmp_path, realistic_analytical_df
):
    """Warehouse validation must accept accounting_adjustment stock code type."""
    db_path = tmp_path / "warehouse.duckdb"
    report = build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    # Verify stock_code_type_summary includes accounting_adjustment
    stock_type_summary = query_view(
        "vw_stock_code_type_summary", db_path=db_path
    )

    # Find the accounting_adjustment row
    acct_row = stock_type_summary.loc[
        stock_type_summary["stock_code_type"] == "accounting_adjustment"
    ]
    assert len(acct_row) == 1
    assert acct_row.iloc[0]["row_count"] == 1
    # B record has standard_sales_value of 0 (negative price, not standard sale)
    assert acct_row.iloc[0]["standard_sales_value"] == pytest.approx(0.0)
    assert acct_row.iloc[0]["merchandise_sales_value"] == pytest.approx(0.0)
    assert acct_row.iloc[0]["merchandise_quantity"] == pytest.approx(0.0)
    assert acct_row.iloc[0]["merchandise_sale_line_count"] == 0

    # Verify merchandise rows don't include B
    merch_row = stock_type_summary.loc[
        stock_type_summary["stock_code_type"] == "merchandise"
    ]
    assert len(merch_row) == 1
    # 5 standard sales all have merchandise stock codes (10001, 10002)
    assert merch_row.iloc[0]["merchandise_sale_line_count"] == 5


def test_customer_sales_performance_views(tmp_path, realistic_analytical_df):
    """Warehouse must register and populate customer sales performance views."""
    db_path = tmp_path / "customer_warehouse.duckdb"
    report = build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)

    assert "vw_customer_sales_performance" in report["views_created"]
    assert "vw_monthly_customer_sales_performance" in report["views_created"]

    cust_view = query_view("vw_customer_sales_performance", db_path=db_path)
    # realistic_analytical_df has standard sales with customer IDs 12345 and 23456
    assert set(cust_view["customer_id"].tolist()) == {12345, 23456}

    # Verify 12345: INV001 (10 + 8) + INV003 (24) = 42.0 revenue, 2 orders, 6 units
    c12345 = cust_view.loc[cust_view["customer_id"] == 12345].iloc[0]
    assert c12345["standard_sales_revenue"] == pytest.approx(42.0)
    assert c12345["standard_sales_order_count"] == 2
    assert c12345["standard_sales_units"] == 6
    assert c12345["average_order_value"] == pytest.approx(21.0)
    assert c12345["units_per_order"] == pytest.approx(3.0)
    assert c12345["average_selling_price"] == pytest.approx(7.0)

    # Verify monthly customer view
    monthly_cust_view = query_view("vw_monthly_customer_sales_performance", db_path=db_path)
    assert len(monthly_cust_view) > 0
    assert monthly_cust_view["customer_id"].isna().sum() == 0
    assert monthly_cust_view["standard_sales_revenue"].sum() == pytest.approx(67.0)


def test_customer_views_exclude_missing_customer_id(tmp_path, realistic_analytical_df):
    """Customer views must exclude missing Customer ID records without dropping them from fact table."""
    df = realistic_analytical_df.copy()
    # Mark one standard sale row as missing customer ID
    standard_idx = df.index[df["is_standard_sale"]].tolist()[0]
    df.loc[standard_idx, "Customer ID"] = pd.NA

    db_path = tmp_path / "missing_cust_warehouse.duckdb"
    report = build_duckdb_warehouse(df, db_path=db_path)

    # Fact table still has all rows
    with duckdb.connect(str(db_path)) as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM {FACT_TABLE_NAME}").fetchone()[0]
    assert total == len(df)

    # Customer view has no null customer_id
    cust_view = query_view("vw_customer_sales_performance", db_path=db_path)
    assert cust_view["customer_id"].isna().sum() == 0
    # Customer revenue in customer view is reduced by the 10.0 from that row
    assert cust_view["standard_sales_revenue"].sum() == pytest.approx(57.0)


def test_monthly_customer_reconciliation_detects_order_count_discrepancy(
    tmp_path, realistic_analytical_df, monkeypatch
):
    """Reconciliation must fail if monthly customer distinct-order count is corrupted."""
    import src.warehouse.duckdb_warehouse as warehouse_mod

    original_compute = warehouse_mod._compute_python_reconciliation

    def bad_compute(df):
        metrics = original_compute(df)
        if metrics.get("monthly_customer"):
            # Corrupt the first month's distinct order count
            metrics["monthly_customer"][0]["customer_orders"] += 999
        return metrics

    monkeypatch.setattr(warehouse_mod, "_compute_python_reconciliation", bad_compute)

    db_path = tmp_path / "order_discrepancy.duckdb"
    with pytest.raises(ValueError, match="reconciliation failed: monthly_customer.*customer_orders mismatch"):
        build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)


def test_monthly_customer_reconciliation_detects_month_set_mismatch(
    tmp_path, realistic_analytical_df, monkeypatch
):
    """Reconciliation must fail if monthly customer month coverage does not match."""
    import src.warehouse.duckdb_warehouse as warehouse_mod

    original_compute = warehouse_mod._compute_python_reconciliation

    def bad_compute(df):
        metrics = original_compute(df)
        if metrics.get("monthly_customer"):
            # Add an extra phantom month
            extra = dict(metrics["monthly_customer"][0])
            extra["sales_month"] = pd.Timestamp("2099-01-01")
            metrics["monthly_customer"].append(extra)
        return metrics

    monkeypatch.setattr(warehouse_mod, "_compute_python_reconciliation", bad_compute)

    db_path = tmp_path / "month_discrepancy.duckdb"
    with pytest.raises(ValueError, match="reconciliation failed: monthly customer view month sets differ"):
        build_duckdb_warehouse(realistic_analytical_df, db_path=db_path)
