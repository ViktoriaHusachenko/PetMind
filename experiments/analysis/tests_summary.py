"""Run the whole test suite once and write experiments/results/tests_summary.json (item 11).

    .venv-1/Scripts/python.exe experiments/analysis/tests_summary.py
"""
from __future__ import annotations

import ast
import json
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    modules = sorted((ROOT / "tests").glob("test_*.py"))
    functions = sum(1 for path in modules for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith("test_"))
    with tempfile.TemporaryDirectory() as tmp:
        junit = Path(tmp) / "junit.xml"
        run = subprocess.run([sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider", f"--junitxml={junit}"],
                             cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
        suite = ET.parse(junit).getroot()
        suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
        cases = suite.findall("testcase")
        skipped = [f"{case.get('classname')}::{case.get('name')} — {case.find('skipped').get('message', '')[:160]}"
                   for case in cases if case.find("skipped") is not None]
        summary = {"modules": len(modules), "functions": functions, "cases": int(suite.get("tests")),
                   "failed": int(suite.get("failures")), "errors": int(suite.get("errors")),
                   "skipped": int(suite.get("skipped")), "time_s": round(float(suite.get("time")), 1),
                   "skipped_reasons": skipped, "pytest_tail": run.stdout.strip().splitlines()[-1]}
    summary["passed"] = summary["cases"] - summary["failed"] - summary["errors"] - summary["skipped"]
    (ROOT / "experiments" / "results" / "tests_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                                       encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
