"""Audit business synthesis report artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REPORTS_DIR = PROJECT_ROOT / "reports"
JSON_PATH = REPORTS_DIR / "business_synthesis_report.json"
MD_PATH = REPORTS_DIR / "business_synthesis_report.md"
AUDIT_PATH = REPORTS_DIR / "business_synthesis_audit_report.json"


def main():
    report = {"audit_name": "Business Synthesis Audit", "audit_status": "passed",
              "total_checks": 0, "passed_checks": 0, "failed_checks": 0,
              "checks": [], "failures": [], "limitations": []}
    checks = []
    failures = []

    def check(name, ok):
        checks.append({"name": name, "passed": bool(ok)})
        if not ok:
            failures.append(name)

    check("json_exists", JSON_PATH.exists())
    check("md_exists", MD_PATH.exists())
    parsed = None
    if JSON_PATH.exists():
        try:
            parsed = json.loads(JSON_PATH.read_text(encoding="utf-8"))
            check("json_parses", True)
        except Exception:
            check("json_parses", False)
    else:
        check("json_parses", False)

    required = ["comparison_periods", "executive_kpi_summary", "authoritative_revenue_decomposition",
                "product_and_assortment_insights", "customer_performance_and_lifecycle",
                "geographic_performance_and_concentration", "cancellation_and_transaction_diagnostics",
                "evidence_backed_findings", "recommendations",
                "data_limitations_and_interpretation_guardrails"]
    if parsed:
        for s in required:
            check(f"section_{s}", s in parsed)

    report["checks"] = checks
    report["failures"] = failures
    report["total_checks"] = len(checks)
    report["passed_checks"] = len(checks) - len(failures)
    report["failed_checks"] = len(failures)
    report["audit_status"] = "passed" if not failures else "failed"

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    with AUDIT_PATH.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False, allow_nan=False)

    print("Audit complete. Failed:", failures)


if __name__ == "__main__":
    main()
