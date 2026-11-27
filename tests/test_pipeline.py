
"""Integration tests for the Online Retail II processing pipeline."""

import json

import pandas as pd
import pytest

from src.pipelines import run_pipeline as pipeline_module


class FakeMetadata:
    """Minimal ingestion metadata for pipeline tests."""

    sheets_loaded = ["Year 2009-2010", "Year 2010-2011"]

    def to_dict(self):
        return {
            "file_name": "test_online_retail.xlsx",
            "sheets_loaded": self.sheets_loaded,
            "total_rows": 6,
        }


@pytest.fixture
def sample_sales_data():
    """Create data with verified cross-sheet overlap and within-sheet duplicates."""

    shared_record = {
        "Invoice": "489434",
        "StockCode": "85048",
        "Description": "Test product",
        "Quantity": 1,
        "InvoiceDate": pd.Timestamp("2010-12-02 10:00:00"),
        "Price": 2.55,
        "Customer ID": 13085.0,
        "Country": "United Kingdom",
    }

    def make_record(invoice, date, stock_code):
        return {
            "Invoice": invoice,
            "StockCode": stock_code,
            "Description": "Test product",
            "Quantity": 1,
            "InvoiceDate": pd.Timestamp(date),
            "Price": 2.55,
            "Customer ID": 13085.0,
            "Country": "United Kingdom",
        }

    rows = []

    # First worksheet: two occurrences of the shared record.
    for _ in range(2):
        rows.append({
            **shared_record,
            "source_sheet": "Year 2009-2010",
            "source_year": "2009-2010",
        })

    rows.append({
        **make_record("489435", "2010-12-03 10:00:00", "85049"),
        "source_sheet": "Year 2009-2010",
        "source_year": "2009-2010",
    })

    # Second worksheet: matching occurrences of the shared record.
    for _ in range(2):
        rows.append({
            **shared_record,
            "source_sheet": "Year 2010-2011",
            "source_year": "2010-2011",
        })

    rows.append({
        **make_record("489436", "2010-12-04 10:00:00", "85050"),
        "source_sheet": "Year 2010-2011",
        "source_year": "2010-2011",
    })

    return pd.DataFrame(rows)


@pytest.fixture
def successful_quality_report():
    return {
        "passed": True,
        "should_block_pipeline": False,
        "errors": [],
        "warnings": [],
    }



def configure_pipeline_mocks(
    monkeypatch,
    sample_sales_data,
    successful_quality_report,
):
    """Mock external inputs while retaining real transformation functions."""

    monkeypatch.setattr(
        pipeline_module,
        "load_online_retail_data",
        lambda file_path=None: (sample_sales_data.copy(), FakeMetadata()),
    )

    monkeypatch.setattr(
        pipeline_module,
        "validate_sales_data",
        lambda df: successful_quality_report,
    )

    def fake_profile_sales_data(df, output_path=None):
        """Simulate profiling and its JSON report export."""

        report = {
            "dataset": {"row_count": len(df)}
        }

        if output_path is not None:
            output_path = __import__("pathlib").Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            with output_path.open("w", encoding="utf-8") as file:
                json.dump(report, file, indent=4)

        return report

    monkeypatch.setattr(
        pipeline_module,
        "profile_sales_data",
        fake_profile_sales_data,
    )



def test_pipeline_completes_successfully(
    tmp_path,
    monkeypatch,
    sample_sales_data,
    successful_quality_report,
):
    """The pipeline should complete and return the transformed DataFrame."""

    configure_pipeline_mocks(
        monkeypatch,
        sample_sales_data,
        successful_quality_report,
    )

    result = pipeline_module.run_pipeline(
        reports_dir=tmp_path,
        warehouse_db_path=":memory:",
    )

    assert len(result["raw_df"]) == 6
    assert len(result["sales_df"]) == 4
    assert len(result["analytical_df"]) == 4
    assert "warehouse_report" in result

    assert result["transformation_report"]["rows_removed"] == 2
    assert result["transformation_report"]["rows_flagged_as_duplicates"] == 2
    assert result["transformation_report"]["remaining_duplicate_excess"] == 1

    assert result["quality_report"]["passed"] is True
    assert result["quality_report"]["should_block_pipeline"] is False


def test_pipeline_generates_all_json_reports(
    tmp_path,
    monkeypatch,
    sample_sales_data,
    successful_quality_report,
):
    """All audit and warehouse reports should be written to reports directory."""

    configure_pipeline_mocks(
        monkeypatch,
        sample_sales_data,
        successful_quality_report,
    )

    pipeline_module.run_pipeline(
        reports_dir=tmp_path,
        warehouse_db_path=":memory:",
    )

    expected_reports = [
        "ingestion_metadata.json",
        "validation_report.json",
        "profiling_report.json",
        "transformation_report.json",
        "transaction_classification_report.json",
        "warehouse_report.json",
    ]

    for report_name in expected_reports:
        report_path = tmp_path / report_name

        assert report_path.exists()
        assert report_path.stat().st_size > 0

        with report_path.open("r", encoding="utf-8") as file:
            report_content = json.load(file)

        assert isinstance(report_content, dict)


def test_pipeline_preserves_and_flags_remaining_duplicates(
    tmp_path,
    monkeypatch,
    sample_sales_data,
    successful_quality_report,
):
    """Within-sheet duplicates should be flagged, not deleted."""

    configure_pipeline_mocks(
        monkeypatch,
        sample_sales_data,
        successful_quality_report,
    )

    result = pipeline_module.run_pipeline(
        reports_dir=tmp_path,
        warehouse_db_path=":memory:",
    )

    sales_df = result["sales_df"]

    assert len(sales_df) == 4
    assert sales_df["is_duplicate_within_source"].sum() == 2

    # Both occurrences of the duplicate record remain in the output.
    duplicated_records = sales_df[
        sales_df["Invoice"] == "489434"
    ]

    assert len(duplicated_records) == 2


def test_pipeline_builds_warehouse_report(
    tmp_path,
    monkeypatch,
    sample_sales_data,
    successful_quality_report,
):
    """Pipeline should build the warehouse and expose its report."""

    configure_pipeline_mocks(
        monkeypatch,
        sample_sales_data,
        successful_quality_report,
    )

    result = pipeline_module.run_pipeline(
        reports_dir=tmp_path,
        warehouse_db_path=":memory:",
    )

    warehouse_report = result["warehouse_report"]

    assert warehouse_report["reconciled"] is True
    assert warehouse_report["fact_table_name"] == "fact_retail_transactions"
    assert warehouse_report["total_rows"] == len(result["analytical_df"])
    assert warehouse_report["database_path"] == ":memory:"
    assert set(warehouse_report["views_created"]) >= {
        "vw_monthly_sales_performance",
        "vw_country_sales_performance",
        "vw_product_sales_performance",
        "vw_transaction_category_summary",
        "vw_stock_code_type_summary",
    }


def test_pipeline_stops_when_critical_validation_fails(
    tmp_path,
    monkeypatch,
    sample_sales_data,
):
    """Critical validation failures should stop later pipeline stages."""

    monkeypatch.setattr(
        pipeline_module,
        "load_online_retail_data",
        lambda file_path=None: (sample_sales_data.copy(), FakeMetadata()),
    )

    blocking_report = {
        "passed": False,
        "should_block_pipeline": True,
        "errors": [{"message": "Critical schema validation failure."}],
        "warnings": [],
    }

    monkeypatch.setattr(
        pipeline_module,
        "validate_sales_data",
        lambda df: blocking_report,
    )

    def profiling_must_not_run(*args, **kwargs):
        pytest.fail("Profiling must not run after critical validation failure.")

    monkeypatch.setattr(
        pipeline_module,
        "profile_sales_data",
        profiling_must_not_run,
    )

    with pytest.raises(RuntimeError, match="critical data quality"):
        pipeline_module.run_pipeline(reports_dir=tmp_path)

    assert (tmp_path / "ingestion_metadata.json").exists()
    assert (tmp_path / "validation_report.json").exists()

    assert not (tmp_path / "profiling_report.json").exists()
    assert not (tmp_path / "transformation_report.json").exists()
    assert not (tmp_path / "transaction_classification_report.json").exists()
    assert not (tmp_path / "warehouse_report.json").exists()
