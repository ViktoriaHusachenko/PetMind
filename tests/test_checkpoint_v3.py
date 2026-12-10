"""v3 crash-safe runs: checkpoints (experiments/checkpoint.py), the E2 wait-and-retry rule and the queue."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

import checkpoint as cp  # noqa: E402

COLUMNS = ["user_id", "parent_asin", "score", "rank", "is_safe", "llm_used"]
USERS = [f"U{i:03d}" for i in range(60)]


def rows_for(user):
    number = int(user[1:])
    if number % 7 == 0:
        return []  # empty list: the user must still be recorded as finished
    return [{"user_id": user, "parent_asin": f"P{number}-{rank}", "score": 1 / (rank + number + 0.3), "rank": rank,
             "is_safe": True, "llm_used": False} for rank in range(1, 1 + number % 4)]


def reference():
    return pd.DataFrame([row for user in USERS for row in rows_for(user)], columns=COLUMNS)


def open_checkpoint(directory, fmt="parquet", params=None, code_hash="code-1", commit="commit-1"):
    return cp.TaskCheckpoint(directory, "task", USERS, params or {"a": 1}, columns=COLUMNS, fmt=fmt,
                             commit=commit, code_hash=code_hash)


def fill(checkpoint, count=None):
    for user in checkpoint.pending_users()[:count]:
        checkpoint.add(user, rows_for(user), {"compute_s": 0.5})


@pytest.mark.parametrize("fmt", ["parquet", "jsonl"])
def test_parts_assemble_to_the_uninterrupted_result(tmp_path, fmt):
    checkpoint = open_checkpoint(tmp_path, fmt)
    fill(checkpoint)
    assert checkpoint.complete and sorted(p.name for p in tmp_path.glob("part_*")) == [
        f"part_000{i}.{fmt}" for i in range(3)]
    pd.testing.assert_frame_equal(checkpoint.rows(), reference(), check_exact=True)
    assert checkpoint.timing()["compute_s"] == pytest.approx(30.0)
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("fmt,expected_next", [("parquet", 25), ("jsonl", 30)])
def test_crash_resumes_from_the_first_unfinished_user(tmp_path, fmt, expected_next):
    first = open_checkpoint(tmp_path, fmt)
    fill(first, 30)
    first.close()  # the process dies: the OS releases the lock, unsaved users are lost
    second = open_checkpoint(tmp_path, fmt)
    assert second.next_index == expected_next  # jsonl keeps every finished user in current.jsonl
    fill(second)
    pd.testing.assert_frame_equal(second.rows(), reference(), check_exact=True)
    assert second.timing()["resumes"] == 1
    assert any("resumed from part 1" in event["message"] for event in second.progress["events"])


def test_truncated_last_part_is_recomputed(tmp_path):
    first = open_checkpoint(tmp_path)
    fill(first, 50)
    first.close()
    part = tmp_path / "part_0001.parquet"
    part.write_bytes(part.read_bytes()[: len(part.read_bytes()) // 2])
    second = open_checkpoint(tmp_path)
    assert second.next_index == 25 and not part.exists()
    fill(second)
    pd.testing.assert_frame_equal(second.rows(), reference(), check_exact=True)


def test_part_with_wrong_users_is_rejected(tmp_path):
    first = open_checkpoint(tmp_path, "jsonl")
    fill(first, 50)
    first.close()
    part = tmp_path / "part_0001.jsonl"
    lines = part.read_text(encoding="utf-8").splitlines()
    part.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")  # one user missing
    second = open_checkpoint(tmp_path, "jsonl")
    assert second.next_index == 25


def test_torn_journal_line_is_dropped(tmp_path):
    first = open_checkpoint(tmp_path, "jsonl")
    fill(first, 28)
    first.close()
    with (tmp_path / "current.jsonl").open("a", encoding="utf-8") as stream:
        stream.write('{"user_id": "U028", "rows": [{"user_')  # power cut in the middle of a line
    second = open_checkpoint(tmp_path, "jsonl")
    assert second.next_index == 28
    fill(second)
    pd.testing.assert_frame_equal(second.rows(), reference(), check_exact=True)


def test_crash_between_part_and_progress_keeps_the_part(tmp_path):
    first = open_checkpoint(tmp_path, "jsonl")
    fill(first, 50)
    first.close()
    progress = json.loads((tmp_path / "progress.json").read_text(encoding="utf-8"))
    progress["parts"] = progress["parts"][:1]
    (tmp_path / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
    # the journal of the already written part is still there
    (tmp_path / "current.jsonl").write_text(
        "".join(json.dumps({"user_id": user, "rows": rows_for(user), "meta": {}}) + "\n" for user in USERS[25:50]),
        encoding="utf-8")
    second = open_checkpoint(tmp_path, "jsonl")
    assert second.next_index == 50


@pytest.mark.parametrize("change", [{"params": {"a": 2}}, {"code_hash": "code-2"}, {"commit": "commit-2"}])
def test_other_code_or_parameters_stop_instead_of_mixing(tmp_path, change):
    first = open_checkpoint(tmp_path)
    fill(first, 30)
    first.close()
    with pytest.raises(cp.CheckpointMismatch):
        open_checkpoint(tmp_path, **change)


def test_parts_without_progress_are_not_trusted(tmp_path):
    first = open_checkpoint(tmp_path)
    fill(first, 30)
    first.close()
    (tmp_path / "progress.json").unlink()
    with pytest.raises(cp.CheckpointMismatch):
        open_checkpoint(tmp_path)


def test_finish_records_output_hashes_for_the_queue(tmp_path):
    checkpoint = open_checkpoint(tmp_path / "task")
    fill(checkpoint)
    output = tmp_path / "recs.parquet"
    cp.atomic_write_parquet(checkpoint.rows(), output)
    checkpoint.finish([output])
    assert cp.verify_done(tmp_path / "task") == (True, "ok")
    output.write_bytes(b"changed")
    assert cp.verify_done(tmp_path / "task")[0] is False


def test_atomic_write_replaces_without_temporary_files(tmp_path):
    path = tmp_path / "a" / "file.json"
    cp.atomic_write_json(path, {"x": 1})
    cp.atomic_write_json(path, {"x": 2})
    assert json.loads(path.read_text(encoding="utf-8")) == {"x": 2}
    assert [p.name for p in path.parent.iterdir()] == ["file.json"]


# --- E2: network and quota errors wait, they are not a fallback -----------------------------------------

e2 = pytest.importorskip("run_e2_llm")


class FakeLLM:
    def __init__(self):
        self.records, self.current_user = [], None


class FakePipeline:
    """Each call takes the next scripted outcome: (errors of the LLM requests, llm_used, items)."""

    def __init__(self, script):
        self.llm_client, self.script, self.calls = FakeLLM(), list(script), 0

    def recommend(self, user, use_llm=True):
        errors, used, count = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        for error in errors:
            self.llm_client.records.append({"user_id": user, "error": error})
        return [SimpleNamespace(item_id=f"P{i}", match_percent=50, safe_badge=True, llm_used=used, reason=None)
                for i in range(count)]


def run_user(script, deadline_at=None, network=None, now=0.0):
    pipeline, sleeps = FakePipeline(script), []
    network = list(network or [])
    items, meta = e2.recommend_user(pipeline, "U1", True, deadline_at=deadline_at, sleep=sleeps.append,
                                    is_network_up=lambda: network.pop(0) if network else True, clock=lambda: now)
    return pipeline, sleeps, meta


def test_quota_error_waits_and_retries_the_same_user():
    pipeline, sleeps, meta = run_user([(["LLMQuotaExceeded"], False, 10), (["LLMQuotaExceeded"], False, 10),
                                       ([""], True, 10)])
    assert pipeline.calls == 3 and sleeps == [60.0, 120.0]
    assert meta["llm_used"] and meta["fallback_reason"] == "" and meta["tries"] == 3 and meta["wait_s"] == 180.0


def test_pause_grows_to_fifteen_minutes_at_most():
    _, sleeps, _ = run_user([(["LLMUnavailable"], False, 10)] * 8 + [([""], True, 10)])
    assert sleeps == [60.0, 120.0, 240.0, 480.0, 900.0, 900.0, 900.0, 900.0]


def test_no_network_keeps_waiting_before_the_next_try():
    _, sleeps, meta = run_user([(["LLMUnavailable"], False, 10), ([""], True, 10)], network=[False, False, True])
    assert sleeps == [60.0, 60.0, 60.0] and meta["wait_s"] == 180.0


def test_invalid_answers_fall_back_as_before():
    pipeline, sleeps, meta = run_user([(["", ""], False, 10)])
    assert pipeline.calls == 1 and sleeps == [] and meta["fallback_reason"] == "invalid_response"


def test_invalid_then_quota_is_retried_not_fallen_back():
    pipeline, _, meta = run_user([(["", "LLMQuotaExceeded"], False, 10), (["", ""], True, 10)])
    assert pipeline.calls == 2 and meta["llm_used"]


def test_past_the_deadline_the_user_falls_back_with_the_cause():
    _, sleeps, meta = run_user([(["LLMQuotaExceeded"], False, 10)], deadline_at=100.0, now=200.0)
    assert sleeps == [] and meta["fallback_reason"] == "quota" and not meta["llm_used"]
    _, _, meta = run_user([(["LLMUnavailable"], False, 10)], deadline_at=100.0, now=200.0)
    assert meta["fallback_reason"] == "network"


def test_empty_list_sends_no_request():
    _, _, meta = run_user([([], False, 0)])
    assert meta["fallback_reason"] == "empty_list"


def test_configuration_error_stops_the_task():
    with pytest.raises(RuntimeError):
        run_user([(["LLMConfigurationError"], False, 10)])


# --- queue ---------------------------------------------------------------------------------------------

import run_v3_queue as rq  # noqa: E402


def make_plan(tmp_path, scripts):
    jobs = []
    for name, (code, deps) in scripts.items():
        script = tmp_path / f"{name}.py"
        script.write_text(code, encoding="utf-8")
        jobs.append(rq.Job(name, [str(script)], outputs=[str(tmp_path / f"{name}.out")], deps=deps))
    return rq.Plan("test", tmp_path / "results", jobs)


def write_output(name):
    return f"from pathlib import Path\nPath(r'{{}}').write_text('ok')\n".format(name)


def test_queue_runs_in_order_skips_done_jobs_and_backs_up(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "ROOT", tmp_path)
    plan = make_plan(tmp_path, {"a": (write_output(tmp_path / "a.out"), []),
                                "b": (write_output(tmp_path / "b.out"), ["a"])})
    queue = rq.Queue(plan, [tmp_path / "backups"])
    assert queue.run() == 0
    state = json.loads(queue.state_path.read_text(encoding="utf-8"))
    assert [state["jobs"][name]["status"] for name in "ab"] == ["done", "done"] and state["finished_at"]
    backups = [path for path in (tmp_path / "backups").iterdir()]
    assert backups and all(not path.name.startswith(".") for path in backups) and len(backups) <= rq.BACKUPS_KEPT
    again = rq.Queue(plan, [])
    assert again.run() == 0
    assert all(len(entry["runs"]) == 1 for entry in again.state["jobs"].values())


def test_interrupted_job_is_resumed_without_counting_an_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "ROOT", tmp_path)
    plan = make_plan(tmp_path, {"a": (write_output(tmp_path / "a.out"), [])})
    queue = rq.Queue(plan, [])
    queue.state["jobs"]["a"] = {"status": "running", "attempts": 1, "runs": [{"started_at": "x", "attempt": 1}]}
    queue.save()
    assert rq.Queue(plan, []).run() == 0
    state = json.loads(queue.state_path.read_text(encoding="utf-8"))
    assert state["jobs"]["a"]["attempts"] == 1 and state["jobs"]["a"]["interruptions"] == 1
    assert "RESUME a" in queue.log_path.read_text(encoding="utf-8")


def test_failed_job_is_retried_then_left_failed(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "ROOT", tmp_path)
    monkeypatch.setattr(rq, "RETRY_PAUSE_S", 0)
    plan = make_plan(tmp_path, {"a": ("import sys\nsys.exit(1)\n", []), "b": (write_output(tmp_path / "b.out"), [])})
    queue = rq.Queue(plan, [])
    assert queue.run() == 1
    assert queue.state["jobs"]["a"]["attempts"] == rq.MAX_ATTEMPTS and queue.state["jobs"]["b"]["status"] == "done"


def test_checkpoint_of_another_code_version_is_not_retried(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "ROOT", tmp_path)
    monkeypatch.setattr(rq, "RETRY_PAUSE_S", 0)
    plan = make_plan(tmp_path, {"a": (f"import sys\nsys.exit({cp.MISMATCH_EXIT_CODE})\n", [])})
    queue = rq.Queue(plan, [])
    assert queue.run() == 1 and queue.state["jobs"]["a"]["attempts"] == 1


def test_backups_keep_the_last_five(tmp_path, monkeypatch):
    monkeypatch.setattr(rq, "ROOT", tmp_path)
    plan = make_plan(tmp_path, {})
    queue = rq.Queue(plan, [tmp_path / "backups"])
    stamps = iter(f"2026-12-1{i}_00-00-00" for i in range(8))

    class Clock:
        @staticmethod
        def now():
            return SimpleNamespace(strftime=lambda fmt: next(stamps))

    monkeypatch.setattr(rq, "datetime", Clock)
    monkeypatch.setattr(rq, "stamp", lambda: "t")
    monkeypatch.setattr(queue, "log", lambda message: None)
    for _ in range(8):
        queue.backup("test")
    names = sorted(path.name for path in (tmp_path / "backups").iterdir())
    assert names == [f"2026-12-1{i}_00-00-00" for i in range(3, 8)]
