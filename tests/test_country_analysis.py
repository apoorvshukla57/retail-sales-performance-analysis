"""Regression tests for country_analysis."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.analysis.country_analysis import (
    country_summary,
    top_countries,
    country_monthly_performance,
    compare_country_performance,
    decompose_country_revenue_change,
    country_revenue_concentration,
    country_transaction_diagnostics,
)

REQUIRED = [
    "Invoice", "InvoiceDate", "Country", "Quantity", "Price",
    "standard_sales_value", "merchandise_sales_value", "merchandise_quantity",
    "is_standard_sale", "is_merchandise_sale", "is_cancellation_invoice",
    "is_negative_quantity", "is_zero_quantity", "is_negative_price",
    "is_zero_price", "is_accounting_adjustment",
]


def make_df(rows):
    base = {
        "Invoice": [], "InvoiceDate": [], "Country": [], "Quantity": [], "Price": [],
        "standard_sales_value": [], "merchandise_sales_value": [], "merchandise_quantity": [],
        "is_standard_sale": [], "is_merchandise_sale": [], "is_cancellation_invoice": [],
        "is_negative_quantity": [], "is_zero_quantity": [], "is_negative_price": [],
        "is_zero_price": [], "is_accounting_adjustment": [],
    }
    for r in rows:
        for k in base:
            base[k].append(r[k])
    df = pd.DataFrame(base)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    for b in ["is_standard_sale", "is_merchandise_sale", "is_cancellation_invoice",
              "is_negative_quantity", "is_zero_quantity", "is_negative_price",
              "is_zero_price", "is_accounting_adjustment"]:
        df[b] = df[b].astype(bool)
    for n in ["Quantity", "Price", "standard_sales_value", "merchandise_sales_value", "merchandise_quantity"]:
        df[n] = pd.to_numeric(df[n])
    return df


def test_empty_df():
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in REQUIRED})
    for b in ["is_standard_sale", "is_merchandise_sale", "is_cancellation_invoice",
              "is_negative_quantity", "is_zero_quantity", "is_negative_price",
              "is_zero_price", "is_accounting_adjustment"]:
        df[b] = pd.Series(dtype=bool)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    for n in ["Quantity", "Price", "standard_sales_value", "merchandise_sales_value", "merchandise_quantity"]:
        df[n] = pd.to_numeric(df[n], errors="coerce")
    res = country_summary(df)
    assert isinstance(res, pd.DataFrame)


def test_normalization():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": None,
             "Quantity": 1, "Price": 10, "standard_sales_value": 10.0,
             "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
             "is_standard_sale": True, "is_merchandise_sale": False,
             "is_cancellation_invoice": False, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    res = country_summary(df)
    assert "Unknown" in set(res["country"])


def test_input_unchanged():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "UK",
             "Quantity": 1, "Price": 10, "standard_sales_value": 10.0,
             "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
             "is_standard_sale": True, "is_merchandise_sale": False,
             "is_cancellation_invoice": False, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    snap = df.copy()
    country_summary(df)
    pd.testing.assert_frame_equal(df, snap)


def test_top_countries_empty():
    df = make_df([])
    # build schema
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in REQUIRED})
    for b in ["is_standard_sale", "is_merchandise_sale", "is_cancellation_invoice",
              "is_negative_quantity", "is_zero_quantity", "is_negative_price",
              "is_zero_price", "is_accounting_adjustment"]:
        df[b] = pd.Series(dtype=bool)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    for n in ["Quantity", "Price", "standard_sales_value", "merchandise_sales_value", "merchandise_quantity"]:
        df[n] = pd.to_numeric(df[n], errors="coerce")
    res = top_countries(df, n=3)
    assert isinstance(res, pd.DataFrame)


def test_diagnostics_unknown():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "  ",
             "Quantity": 1, "Price": 10, "standard_sales_value": 10.0,
             "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
             "is_standard_sale": True, "is_merchandise_sale": False,
             "is_cancellation_invoice": False, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    res = country_transaction_diagnostics(df)
    assert "Unknown" in set(res["country"])
    assert int(res.loc[res["country"] == "Unknown", "transaction_lines"].iloc[0]) == 1


def test_comparison_empty():
    df = make_df([])
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in REQUIRED})
    for b in ["is_standard_sale", "is_merchandise_sale", "is_cancellation_invoice",
              "is_negative_quantity", "is_zero_quantity", "is_negative_price",
              "is_zero_price", "is_accounting_adjustment"]:
        df[b] = pd.Series(dtype=bool)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    for n in ["Quantity", "Price", "standard_sales_value", "merchandise_sales_value", "merchandise_quantity"]:
        df[n] = pd.to_numeric(df[n], errors="coerce")
    res = compare_country_performance(df)
    assert isinstance(res, dict)


def test_concentration_cumulative():
    rows = [
        {"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "A",
         "Quantity": 1, "Price": 10, "standard_sales_value": 100.0,
         "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
         "is_standard_sale": True, "is_merchandise_sale": False,
         "is_cancellation_invoice": False, "is_negative_quantity": False,
         "is_zero_quantity": False, "is_negative_price": False,
         "is_zero_price": False, "is_accounting_adjustment": False},
        {"Invoice": "I2", "InvoiceDate": "2010-01-01", "Country": "B",
         "Quantity": 1, "Price": 10, "standard_sales_value": 50.0,
         "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
         "is_standard_sale": True, "is_merchandise_sale": False,
         "is_cancellation_invoice": False, "is_negative_quantity": False,
         "is_zero_quantity": False, "is_negative_price": False,
         "is_zero_price": False, "is_accounting_adjustment": False},
    ]
    df = make_df(rows)
    res = country_revenue_concentration(df, top_n=1)
    assert "cumulative_revenue_share_pct" in res.columns


def test_decomposition_identity():
    rows = [
        {"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "A",
         "Quantity": 1, "Price": 10, "standard_sales_value": 100.0,
         "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
         "is_standard_sale": True, "is_merchandise_sale": False,
         "is_cancellation_invoice": False, "is_negative_quantity": False,
         "is_zero_quantity": False, "is_negative_price": False,
         "is_zero_price": False, "is_accounting_adjustment": False},
        {"Invoice": "I2", "InvoiceDate": "2011-01-01", "Country": "A",
         "Quantity": 1, "Price": 10, "standard_sales_value": 150.0,
         "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
         "is_standard_sale": True, "is_merchandise_sale": False,
         "is_cancellation_invoice": False, "is_negative_quantity": False,
         "is_zero_quantity": False, "is_negative_price": False,
         "is_zero_price": False, "is_accounting_adjustment": False},
    ]
    df = make_df(rows)
    comp = compare_country_performance(df)
    dec = decompose_country_revenue_change(comp)
    assert dec["verified"] is True


def test_validation_missing_column():
    df = pd.DataFrame({"Invoice": ["I1"]})
    with pytest.raises(ValueError):
        country_summary(df)


def test_validation_empty_typed():
    df = pd.DataFrame({c: pd.Series(dtype="object") for c in REQUIRED})
    for b in ["is_standard_sale", "is_merchandise_sale", "is_cancellation_invoice",
              "is_negative_quantity", "is_zero_quantity", "is_negative_price",
              "is_zero_price", "is_accounting_adjustment"]:
        df[b] = pd.Series(dtype=bool)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    for n in ["Quantity", "Price", "standard_sales_value", "merchandise_sales_value", "merchandise_quantity"]:
        df[n] = pd.to_numeric(df[n], errors="coerce")
    res = country_summary(df)
    assert isinstance(res, pd.DataFrame)


def test_validation_top_n():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "UK",
             "Quantity": 1, "Price": 10, "standard_sales_value": 10.0,
             "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
             "is_standard_sale": True, "is_merchandise_sale": False,
             "is_cancellation_invoice": False, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    with pytest.raises(ValueError):
        top_countries(df, n=0)


def test_std_merch_independent():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "UK",
             "Quantity": 1, "Price": 10, "standard_sales_value": 0.0,
             "merchandise_sales_value": 5.0, "merchandise_quantity": 1,
             "is_standard_sale": False, "is_merchandise_sale": True,
             "is_cancellation_invoice": False, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    res = country_summary(df)
    r = res[res["country"] == "UK"].iloc[0]
    assert r["standard_revenue"] == 0
    assert r["merchandise_revenue"] == 5.0


def test_transaction_only_country():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "X",
             "Quantity": 1, "Price": 10, "standard_sales_value": 0.0,
             "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
             "is_standard_sale": False, "is_merchandise_sale": False,
             "is_cancellation_invoice": True, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    res = country_summary(df)
    assert "X" in set(res["country"])


def test_diagnostics_line_value():
    rows = [{"Invoice": "I1", "InvoiceDate": "2010-01-01", "Country": "UK",
             "Quantity": 2, "Price": 10, "standard_sales_value": 20.0,
             "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
             "is_standard_sale": True, "is_merchandise_sale": False,
             "is_cancellation_invoice": False, "is_negative_quantity": False,
             "is_zero_quantity": False, "is_negative_price": False,
             "is_zero_price": False, "is_accounting_adjustment": False}]
    df = make_df(rows)
    df["line_value"] = 999.0
    res = country_transaction_diagnostics(df)
    r = res[res["country"] == "UK"].iloc[0]
    assert r["signed_line_value"] == 999.0


def test_diagnostics_cancellation_invoices():
    rows = [
        {"Invoice": "C1", "InvoiceDate": "2010-01-01", "Country": "UK",
         "Quantity": -1, "Price": 10, "standard_sales_value": 0.0,
         "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
         "is_standard_sale": False, "is_merchandise_sale": False,
         "is_cancellation_invoice": True, "is_negative_quantity": True,
         "is_zero_quantity": False, "is_negative_price": False,
         "is_zero_price": False, "is_accounting_adjustment": False},
        {"Invoice": "C1", "InvoiceDate": "2010-01-01", "Country": "UK",
         "Quantity": -1, "Price": 10, "standard_sales_value": 0.0,
         "merchandise_sales_value": 0.0, "merchandise_quantity": 0,
         "is_standard_sale": False, "is_merchandise_sale": False,
         "is_cancellation_invoice": True, "is_negative_quantity": True,
         "is_zero_quantity": False, "is_negative_price": False,
         "is_zero_price": False, "is_accounting_adjustment": False},
    ]
    df = make_df(rows)
    res = country_transaction_diagnostics(df)
    r = res[res["country"] == "UK"].iloc[0]
    assert r["cancellation_lines"] == 2
    assert r["cancellation_invoices"] == 1
