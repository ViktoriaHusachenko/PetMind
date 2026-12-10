"""The KRM table 3.5 hook must not overwrite results during an ordinary pytest run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

CONFTEST = Path(__file__).resolve().parents[1] / "experiments" / "e2e" / "conftest.py"


def _hook():
    spec = importlib.util.spec_from_file_location("e2e_conftest_under_test", CONFTEST)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_report_is_written_only_on_request(monkeypatch, tmp_path):
    hook = _hook()
    monkeypatch.delenv("PETMIND_TABLE_3_5_REPORT", raising=False)
    assert hook.report_path() is None
    monkeypatch.setenv("PETMIND_TABLE_3_5_REPORT", "1")
    assert hook.report_path() == hook.RESULTS
    monkeypatch.setenv("PETMIND_TABLE_3_5_REPORT", str(tmp_path / "t.csv"))
    assert hook.report_path() == tmp_path / "t.csv"


def test_session_without_e2e_tests_leaves_the_table_alone(monkeypatch, tmp_path):
    hook = _hook()
    target = tmp_path / "t.csv"
    monkeypatch.setenv("PETMIND_TABLE_3_5_REPORT", str(target))
    unit_test = SimpleNamespace(fspath=__file__, name="test_x", _table_3_5_result=None)
    hook.pytest_sessionfinish(SimpleNamespace(items=[unit_test]), 0)
    assert not target.exists()


def test_session_with_e2e_tests_writes_the_table(monkeypatch, tmp_path):
    hook = _hook()
    target = tmp_path / "t.csv"
    monkeypatch.setenv("PETMIND_TABLE_3_5_REPORT", str(target))
    report = SimpleNamespace(passed=True, skipped=False, duration=1.25, longreprtext="")
    e2e_test = SimpleNamespace(fspath=str(CONFTEST.parent / "table_3_5_e2e.py"), name="test_y", _table_3_5_result=report)
    hook.pytest_sessionfinish(SimpleNamespace(items=[e2e_test]), 0)
    assert "test_y,PASS,HTTP assertions passed,1.250" in target.read_text(encoding="utf-8-sig")
