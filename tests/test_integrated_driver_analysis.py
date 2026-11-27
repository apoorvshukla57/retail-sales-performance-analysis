"""Regression tests for the Integrated Driver Analysis module."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.integrated_driver_analysis import (
    generate_findings,
    integrated_customer_analysis,
    integrated_product_analysis,
    integrated_revenue_decomposition,
    integrated_revenue_reconciliation,
    run_integrated_analysis,
)


@pytest.fixture
def sample_df():
    """Load real analytical data from warehouse."""
    import duckdb
    conn = duckdb.connect("warehouse.duckdb", read_only=True)
    df = conn.execute("SELECT * FROM fact_retail_transactions").df()
    conn.close()
    return df


def test_all_eight_findings_generated(sample_df):
    findings = generate_findings(sample_df)
    titles = [f["title"] for f in findings]
    assert len(findings) == 12
    assert "Total standard-sales revenue change" in titles
    assert "Revenue decomposition drivers" in titles
    assert "Merchandise revenue change" in titles
    assert "Largest positive product contributors" in titles
    assert "Largest negative product contributors" in titles
    assert "Customer revenue movement" in titles
    assert "Missing Customer ID revenue movement" in titles
    assert "Customer population transitions" in titles


def test_merchandise_finding_metrics(sample_df):
    findings = generate_findings(sample_df)
    merch = [f for f in findings if f["title"] == "Merchandise revenue change"][0]
    assert merch["previous_merchandise_revenue"] == 8652405.534
    assert merch["current_merchandise_revenue"] == 8885277.724
    assert abs(merch["absolute_change"] - 232872.19) < 1e-6
    assert abs(merch["quantity_contribution"] - (-1311974.095641)) < 1e-6
    assert abs(merch["asp_contribution"] - 177826.615641) < 1e-6
    assert abs(merch["assortment_contribution"] - 1367019.67) < 1e-6


def test_product_contributors_structured(sample_df):
    findings = generate_findings(sample_df)
    pos = [f for f in findings if f["title"] == "Largest positive product contributors"][0]
    neg = [f for f in findings if f["title"] == "Largest negative product contributors"][0]
    for c in pos["contributors"]:
        assert set(c.keys()) == {"stock_code", "description", "revenue_change", "product_status"}
    for c in neg["contributors"]:
        assert set(c.keys()) == {"stock_code", "description", "revenue_change", "product_status"}
    assert len(pos["contributors"]) > 0
    assert len(neg["contributors"]) > 0


def test_customer_revenue_movement(sample_df):
    findings = generate_findings(sample_df)
    cust = [f for f in findings if f["title"] == "Customer revenue movement"][0]
    assert "previous_identified_customer_revenue" in cust
    assert "current_identified_customer_revenue" in cust
    assert "new_customer_revenue" in cust
    assert "continuing_previous_revenue" in cust
    assert "continuing_current_revenue" in cust
    assert "continuing_revenue_change" in cust
    assert "inactive_previous_revenue" in cust
    assert "transition_reconciliation_verified" in cust


def test_missing_customer_revenue(sample_df):
    findings = generate_findings(sample_df)
    missing = [f for f in findings if f["title"] == "Missing Customer ID revenue movement"][0]
    assert "previous_missing_customer_revenue" in missing
    assert "current_missing_customer_revenue" in missing
    assert "absolute_change" in missing


def test_customer_transition_reconciliation(sample_df):
    cust = integrated_customer_analysis(sample_df)
    assert cust["customer_transition_reconciliation_verified"] is True
    assert cust["customer_transition_reconciliation_difference"] < 1e-6


def test_four_reconciliation_identities(sample_df):
    result = run_integrated_analysis(sample_df)
    # 1. Identified + missing = total
    prev = result["revenue_reconciliation"]["previous_period"]
    assert abs(prev["identified_customer_revenue"] + prev["missing_customer_revenue"] - prev["total_standard_sales_revenue"]) < 1e-6
    # 2. Revenue decomposition
    rd = result["revenue_decomposition"]
    s = rd["order_volume_contribution"] + rd["units_per_order_contribution"] + rd["asp_contribution"]
    assert abs(s - rd["revenue_change"]) < 1e-6
    # 3. Product decomposition
    pa = result["product_analysis"]
    s2 = pa["quantity_contribution"] + pa["asp_contribution"] + pa["assortment_contribution"]
    assert abs(s2 - pa["merchandise_revenue_change"]) < 1e-6
    # 4. Customer transition
    ca = result["customer_analysis"]
    assert ca["customer_transition_reconciliation_verified"] is True


def test_findings_deterministic(sample_df):
    f1 = generate_findings(sample_df)
    f2 = generate_findings(sample_df)
    assert json.dumps(f1, default=str, sort_keys=True) == json.dumps(f2, default=str, sort_keys=True)


def test_json_serializable(sample_df):
    result = run_integrated_analysis(sample_df)
    json.dumps(result, default=str, allow_nan=False)


def test_no_series_as_string(sample_df):
    result = run_integrated_analysis(sample_df)
    serialized = json.dumps(result, default=str)
    assert "Series" not in serialized
    assert "DataFrame" not in serialized


def test_input_not_modified(sample_df):
    original_len = len(sample_df)
    _ = run_integrated_analysis(sample_df)
    assert len(sample_df) == original_len


def test_product_revenue_change_is_scalar(sample_df):
    pa = integrated_product_analysis(sample_df)
    assert isinstance(pa["merchandise_revenue_change"], (int, float, np.integer, np.floating))
    assert not isinstance(pa["merchandise_revenue_change"], (pd.Series, pd.DataFrame))


def test_product_lifecycle_counts(sample_df):
    pa = integrated_product_analysis(sample_df)
    assert pa["lifecycle_counts"]["continuing"] == 3145
    assert pa["lifecycle_counts"]["new"] == 676
    assert pa["lifecycle_counts"]["discontinued"] == 942


def test_integrated_country_analysis_basic(sample_df):
    from src.analysis.integrated_driver_analysis import integrated_country_analysis
    res = integrated_country_analysis(sample_df)
    assert "country_comparison" in res
    assert "country_decomposition" in res
    assert "country_concentration" in res
    assert "country_diagnostics" in res
    assert res["country_decomposition"]["verified"] is True
