"""Tests for the Power BI export pipeline."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.export_powerbi_tables import (
    export_customer_cohort,
    export_customer_transition,
    export_product_decomposition,
    export_revenue_decomposition,
    validate_exports,
)


@pytest.fixture
def sample_df():
    import duckdb
    conn = duckdb.connect("warehouse.duckdb", read_only=True)
    df = conn.execute("SELECT * FROM fact_retail_transactions").df()
    conn.close()
    return df


def test_revenue_decomposition_schema(sample_df):
    rev = export_revenue_decomposition(sample_df)
    assert len(rev) == 1
    expected_cols = {"ComparisonPeriod", "PreviousPeriodStart", "PreviousPeriodEnd",
                     "CurrentPeriodStart", "CurrentPeriodEnd", "PreviousRevenue",
                     "CurrentRevenue", "RevenueChange", "OrderVolumeContribution",
                     "UnitsPerOrderContribution", "ASPContribution"}
    assert set(rev.columns) == expected_cols


def test_revenue_decomposition_reconciliation(sample_df):
    rev = export_revenue_decomposition(sample_df)
    s = rev["OrderVolumeContribution"].iloc[0] + rev["UnitsPerOrderContribution"].iloc[0] + rev["ASPContribution"].iloc[0]
    assert abs(s - rev["RevenueChange"].iloc[0]) < 1e-6


def test_product_decomposition_schema(sample_df):
    prod = export_product_decomposition(sample_df)
    expected_cols = {"StockCode", "ComparisonPeriod", "ProductStatus", "PreviousRevenue",
                     "CurrentRevenue", "RevenueChange", "QuantityContribution",
                     "ASPContribution", "AssortmentContribution"}
    assert set(prod.columns) == expected_cols


def test_product_decomposition_reconciliation(sample_df):
    prod = export_product_decomposition(sample_df)
    s = prod["QuantityContribution"] + prod["ASPContribution"] + prod["AssortmentContribution"]
    assert (abs(s - prod["RevenueChange"]) < 1e-6).all()


def test_product_discontinued_current_zero(sample_df):
    prod = export_product_decomposition(sample_df)
    disc = prod[prod["ProductStatus"] == "discontinued"]
    assert (disc["CurrentRevenue"] == 0).all()


def test_product_new_previous_zero(sample_df):
    prod = export_product_decomposition(sample_df)
    new = prod[prod["ProductStatus"] == "new"]
    assert (new["PreviousRevenue"] == 0).all()


def test_customer_transition_schema(sample_df):
    cust = export_customer_transition(sample_df)
    expected_cols = {"CustomerID", "ComparisonPeriod", "TransitionStatus",
                     "PreviousRevenue", "CurrentRevenue", "RevenueChange"}
    assert set(cust.columns) == expected_cols


def test_customer_transition_inactive_current_zero(sample_df):
    cust = export_customer_transition(sample_df)
    inactive = cust[cust["TransitionStatus"] == "inactive"]
    assert (inactive["CurrentRevenue"] == 0).all()


def test_customer_transition_new_previous_zero(sample_df):
    cust = export_customer_transition(sample_df)
    new = cust[cust["TransitionStatus"] == "new"]
    assert (new["PreviousRevenue"] == 0).all()


def test_customer_cohort_schema(sample_df):
    cohort = export_customer_cohort(sample_df)
    expected_cols = {"CohortMonth", "CohortSize", "ActivityMonth", "PeriodNumber",
                     "ActiveCustomers", "RetentionRate"}
    assert set(cohort.columns) == expected_cols


def test_customer_cohort_unique_grain(sample_df):
    cohort = export_customer_cohort(sample_df)
    assert cohort.duplicated(subset=["CohortMonth", "ActivityMonth"]).sum() == 0


def test_customer_transition_unique_grain(sample_df):
    cust = export_customer_transition(sample_df)
    assert cust.duplicated(subset=["CustomerID", "ComparisonPeriod"]).sum() == 0


def test_product_decomposition_unique_grain(sample_df):
    prod = export_product_decomposition(sample_df)
    assert prod.duplicated(subset=["StockCode", "ComparisonPeriod"]).sum() == 0


def test_revenue_decomposition_one_row(sample_df):
    rev = export_revenue_decomposition(sample_df)
    assert len(rev) == 1


def test_export_manifest_exists():
    manifest_path = Path("data/exports/powerbi/export_manifest.json")
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text())
    assert "files" in manifest
    assert "comparison_period" in manifest
    assert len(manifest["files"]) == 4


def test_input_not_modified(sample_df):
    original_len = len(sample_df)
    _ = export_revenue_decomposition(sample_df)
    _ = export_product_decomposition(sample_df)
    _ = export_customer_transition(sample_df)
    _ = export_customer_cohort(sample_df)
    assert len(sample_df) == original_len
