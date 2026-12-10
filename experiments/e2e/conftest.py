"""Collect live acceptance outcomes for the KRM 3.5 result table.

The table is written only on request — ``PETMIND_TABLE_3_5_REPORT=1`` (default path
experiments/results/table_3_5.csv) or ``PETMIND_TABLE_3_5_REPORT=<path.csv>`` — and only when at
least one end-to-end test of this directory ran. A plain ``pytest`` (or ``--collect-only``) from the
repository root therefore never overwrites the saved results.
"""

from __future__ import annotations

import csv
import os
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parents[1] / "results" / "table_3_5.csv"
_HERE = Path(__file__).resolve().parent


def report_path() -> Path | None:
    value = os.getenv("PETMIND_TABLE_3_5_REPORT", "").strip()
    if not value or value.lower() in {"0", "false", "no"}:
        return None
    return RESULTS if value.lower() in {"1", "true", "yes"} else Path(value)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.when == "call" or report.failed or report.skipped:
        item._table_3_5_result = report


def pytest_sessionfinish(session, exitstatus):
    target = report_path()
    items = [item for item in session.items if _HERE in Path(str(item.fspath)).resolve().parents]
    if target is None or not any(hasattr(item, "_table_3_5_result") for item in items):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for item in items:
        report = getattr(item, "_table_3_5_result", None)
        if report is None:
            result, evidence, duration = "SKIP", "No call phase completed", 0.0
        elif report.passed:
            result, evidence = "PASS", "HTTP assertions passed"
            duration = report.duration
        elif report.skipped:
            result, evidence = "SKIP", str(report.longreprtext).replace("\n", " ")[:1000]
            duration = report.duration
        else:
            result = "FAIL"
            evidence = str(report.longreprtext).replace("\n", " ")[:1000]
            duration = report.duration
        rows.append({"case": item.name, "result": result, "evidence": evidence,
                     "duration_seconds": f"{duration:.3f}"})
    with target.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "result", "evidence", "duration_seconds"])
        writer.writeheader()
        writer.writerows(rows)
