"""Regression and integrity tests for the Business Synthesis module."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.analysis.business_synthesis import (
    business_synthesis,
    run_business_synthesis,
    synthesize_business_drivers,
)
from src.analysis.integrated_driver_analysis import (
    integrated_country_analysis,
    run_integrated_analysis,
)


@pytest.fixture(scope="module")
def sample_df():
    """Load fact table from warehouse."""
    conn = duckdb.connect("warehouse.duckdb", read_only=True)
    df = conn.execute("SELECT * FROM fact_retail_transactions").df()
    conn.close()
    return df


@pytest.fixture(scope="module")
def integrated_analysis_data(sample_df):
    """Run integrated analysis once to provide fixture for fast testing."""
    res = run_integrated_analysis(sample_df)
    res["country_analysis"] = integrated_country_analysis(sample_df)
    return res


@pytest.fixture(scope="module")
def synthesis_result(integrated_analysis_data):
    """Run business synthesis once for the test module."""
    return run_business_synthesis(integrated_analysis=integrated_analysis_data)


def test_public_function_signatures(sample_df, integrated_analysis_data, synthesis_result):
    """Verify public entry points and signature compatibility."""
    res1 = synthesis_result
    res2 = synthesize_business_drivers(integrated_analysis=integrated_analysis_data)
    res3 = business_synthesis(integrated_analysis=integrated_analysis_data)

    assert isinstance(res1, dict)
    assert isinstance(res2, dict)
    assert isinstance(res3, dict)
    assert res1["executive_kpi_summary"]["revenue_change"] == res2["executive_kpi_summary"]["revenue_change"]
    assert res2["executive_kpi_summary"]["revenue_change"] == res3["executive_kpi_summary"]["revenue_change"]


def test_revenue_shapley_identity_preservation(synthesis_result):
    """Verify that the 3-factor Shapley decomposition sums exactly to total revenue change."""
    res = synthesis_result
    decomp = res["authoritative_revenue_decomposition"]

    rev_change = decomp["total_revenue_change"]
    order_vol = decomp["order_volume_contribution"]
    upo = decomp["units_per_order_contribution"]
    asp = decomp["asp_contribution"]

    assert decomp["reconciliation_verified"] is True
    assert decomp["reconciliation_difference"] < 1e-6
    assert abs((order_vol + upo + asp) - rev_change) < 1e-6

    # Verify exact known numbers
    assert abs(rev_change - 151730.05) < 0.1
    assert abs(order_vol - (-432773.70)) < 0.1
    assert abs(upo - (-123714.97)) < 0.1
    assert abs(asp - 708218.72) < 0.1


def test_separation_of_perspectives_no_double_counting(synthesis_result):
    """Verify that product assortment, customer transition, and country changes are not added to Shapley."""
    res = synthesis_result
    decomp = res["authoritative_revenue_decomposition"]

    # Shapley must only contain the 3 factors
    factor_keys = set(decomp["factors"].keys())
    assert factor_keys == {"order_volume", "units_per_order", "average_selling_price"}

    # Must contain the explicit non-additive guardrail
    assert "non_additive_guardrail" in decomp
    assert "MUST NOT be added" in decomp["non_additive_guardrail"]


def test_correct_comparison_period_handling(synthesis_result):
    """Verify comparison windows strictly follow Jan-Nov 2010 vs Jan-Nov 2011."""
    res = synthesis_result
    periods = res["comparison_periods"]

    assert periods["previous"]["start"] == "2010-01-01"
    assert periods["previous"]["end"] == "2010-12-01"
    assert periods["current"]["start"] == "2011-01-01"
    assert periods["current"]["end"] == "2011-12-01"


def test_customer_interpretation_guardrails(synthesis_result):
    """Verify customer interpretation guardrails and unidentified customer terminology."""
    res = synthesis_result
    cust = res["customer_performance_and_lifecycle"]

    # Check guardrails string
    guardrails = cust["guardrails"]
    assert "unidentified customers" in guardrails
    assert "must not be automatically assumed to be guest checkout" in guardrails
    assert "inactive within the observed comparison windows, not permanently churned" in guardrails

    # Check reconciliation
    assert cust["transition_reconciliation_verified"] is True

    # Check unidentified customer analysis is present
    unid = cust["unidentified_customer_analysis"]
    assert unid["previous_unidentified_revenue"] > 1000000
    assert unid["current_unidentified_revenue"] > 1000000
    assert unid["unidentified_revenue_change"] > 0
    assert unid["current_share_of_total_pct"] > 14.0


def test_country_interpretation_guardrails(synthesis_result):
    """Verify country performance is descriptive, non-causal, and separates concentration from changes."""
    res = synthesis_result
    geo = res["geographic_performance_and_concentration"]

    guardrails = geo["guardrails"]
    assert "descriptive and non-causal" in guardrails
    assert "not commercial market expansion" in guardrails
    assert "do not imply formal market entry or exit" in guardrails

    # Concentration check
    assert len(geo["top_revenue_countries"]) > 0
    assert geo["top_revenue_countries"][0]["country"] == "United Kingdom"

    # Increases and decreases check
    assert len(geo["largest_revenue_increases"]) > 0
    assert len(geo["largest_revenue_decreases"]) > 0


def test_cancellation_diagnostics_guardrails(synthesis_result):
    """Verify cancellations are isolated from standard sales decomposition."""
    res = synthesis_result
    cancel = res["cancellation_and_transaction_diagnostics"]

    guardrails = cancel["guardrails"]
    assert "strictly excluded from standard-sales revenue decomposition" in guardrails
    assert "do not infer physical product returns" in guardrails
    assert "must not be described as cancellation rates without an explicit and verified transaction volume denominator" in guardrails

    assert len(cancel["top_cancellation_countries"]) > 0


def test_recommendation_framework_completeness(synthesis_result):
    """Verify every recommendation has all six required fields and links to evidence."""
    res = synthesis_result
    recs = res["recommendations"]

    assert len(recs) >= 4
    required_keys = {
        "recommendation_id",
        "title",
        "supporting_finding",
        "supporting_metric",
        "evidence_observation",
        "proposed_action",
        "target_kpi",
        "validation_guardrail",
        "additional_data_required",
    }

    for rec in recs:
        assert required_keys.issubset(set(rec.keys())), f"Missing keys in {rec.get('recommendation_id')}"
        assert rec["supporting_finding"]
        assert rec["supporting_metric"]
        assert rec["proposed_action"]
        assert rec["target_kpi"]
        assert rec["validation_guardrail"]
        assert rec["additional_data_required"]
        # Ensure proposed action is framed as a proposal / test
        assert any(word in rec["proposed_action"].lower() for word in ["propose", "test", "evaluat", "review", "pilot"])


def test_data_limitations_and_guardrails_presence(synthesis_result):
    """Verify required data limitation statements exist."""
    res = synthesis_result
    limits = res["data_limitations_and_interpretation_guardrails"]

    assert "no_promotional_or_marketing_data" in limits
    assert "no_demographic_or_persona_segmentation" in limits
    assert "no_comprehensive_product_hierarchy" in limits
    assert "non_additive_dimensional_attributions" in limits
    assert "unidentified_customer_records" in limits
    assert "observation_window_truncation" in limits
    assert "cancellations_vs_physical_returns" in limits


def test_missing_and_empty_inputs():
    """Verify error handling on invalid, missing, or empty inputs."""
    with pytest.raises(ValueError, match="Either an analytical DataFrame"):
        run_business_synthesis()

    with pytest.raises(ValueError, match="Input DataFrame is empty"):
        run_business_synthesis(pd.DataFrame())


def test_json_serializable(synthesis_result):
    """Verify full bundle is 100% JSON serializable with no NaN or infinities."""
    res = synthesis_result
    serialized = json.dumps(res, default=str, allow_nan=False)

    assert "NaN" not in serialized
    assert "Infinity" not in serialized
    assert "DataFrame" not in serialized
    assert "Series" not in serialized

    # Check deserialize back
    loaded = json.loads(serialized)
    assert loaded["comparison_periods"]["previous"]["start"] == "2010-01-01"


def test_input_dataframe_immutability(sample_df):
    """Verify the input DataFrame is never mutated during synthesis."""
    copy_df = sample_df.copy()
    original_cols = list(sample_df.columns)
    original_shape = sample_df.shape

    _ = run_business_synthesis(sample_df)

    assert sample_df.shape == original_shape
    assert list(sample_df.columns) == original_cols
    pd.testing.assert_frame_equal(sample_df, copy_df)


def test_deterministic_execution(integrated_analysis_data):
    """Verify synthesis result is deterministic."""
    res1 = run_business_synthesis(integrated_analysis=integrated_analysis_data)
    res2 = run_business_synthesis(integrated_analysis=integrated_analysis_data)
    s1 = json.dumps(res1, sort_keys=True)
    s2 = json.dumps(res2, sort_keys=True)
    assert s1 == s2
