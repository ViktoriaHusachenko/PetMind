"""Resume check of the v3 runs (task section 2.5), required before the main queue.

1. reference: the full method on the first 40 E1 users and E2 on the first 10 E2 users, uninterrupted;
2. killed: the same through experiments/resume_v3.ps1 (verify plan); the queue process tree is killed with
   ``taskkill /F /T`` once E1 has written its first part (25 of 40 users) and again once E2 has journaled
   5 of 10 LLM users; each time the queue is resumed with resume_v3.ps1;
3. truncated: as 2, but after each kill the last E1 part is cut in half and the last E2 journal line is
   torn, then resumed.

The final lists of 2 and 3 must equal the reference bit for bit (DataFrame values and file bytes). The
repeated runs read the LLM answers of the reference run from the answer cache. Writes
experiments/results/resume_check_v3.json.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from checkpoint import atomic_write_json, sha256_file  # noqa: E402

BASE = ROOT / "experiments" / "results_v3_verify"
PY = ROOT / ".venv" / "Scripts" / "python.exe"
MAIN = "Запропонований метод (без LLM-переранжування)"
FILES = ["recs/Запропонований_метод__без_LLM_переранжування__2000_42.parquet",
         "recs/E2_no_llm_200_42.parquet", "recs/E2_llm_200_42.parquet"]
ENV = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
       "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "backend")])}


def say(message: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {message}", flush=True)


def reference(out: Path) -> None:
    for args in (["experiments/run_e1.py", "--only", MAIN, "--limit-users", "40"],
                 ["experiments/run_e2_llm.py", "--limit-users", "10"]):
        with (out / "reference.log").open("a", encoding="utf-8") as log:
            subprocess.run([str(PY), *args, "--output-dir", str(out)], cwd=ROOT, env=ENV, stdout=log,
                           stderr=subprocess.STDOUT, check=True)


def resume(out: Path) -> None:
    subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File",
                    str(ROOT / "experiments" / "resume_v3.ps1"), "-Plan", "verify", "-Results", str(out)],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def state(out: Path) -> dict:
    path = out / "run_v3" / "queue_state.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def wait_for(condition, what: str, timeout: float = 3600) -> None:
    started = time.time()
    while not condition():
        if time.time() - started > timeout:
            raise TimeoutError(what)
        time.sleep(0.5)


def kill_queue(out: Path) -> int:
    pid = state(out)["starts"][-1]["pid"]
    subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    time.sleep(3)  # the OS releases the locks of the killed processes
    return pid


def journal_lines(out: Path) -> int:
    path = out / "checkpoints" / "e2_llm" / "current.jsonl"
    return len(path.read_text(encoding="utf-8").splitlines()) if path.exists() else 0


def interrupted_run(out: Path, damage: bool) -> list[dict]:
    events = []
    resume(out)
    part = out / "checkpoints" / "e1_main" / "part_0000.parquet"
    wait_for(part.exists, "E1 part 0")
    pid = kill_queue(out)
    events.append({"at": datetime.now().isoformat(timespec="seconds"), "task": "e1_main", "killed_pid": pid,
                   "state": "part 0 written (25/40 users)"})
    say(f"{out.name}: killed queue {pid} after E1 part 0")
    if damage:
        data = part.read_bytes()
        part.write_bytes(data[: len(data) // 2])
        events[-1]["damage"] = f"part_0000.parquet cut from {len(data)} to {len(data) // 2} bytes"
    resume(out)
    wait_for(lambda: journal_lines(out) >= 5, "E2 journal 5 users")
    pid = kill_queue(out)
    lines = journal_lines(out)
    events.append({"at": datetime.now().isoformat(timespec="seconds"), "task": "e2_llm", "killed_pid": pid,
                   "state": f"{lines}/10 LLM users journaled"})
    say(f"{out.name}: killed queue {pid} with {lines} E2 users journaled")
    if damage:
        journal = out / "checkpoints" / "e2_llm" / "current.jsonl"
        text = journal.read_text(encoding="utf-8")
        last = text.rstrip("\n").rfind("\n") + 1
        torn = text[: last + (len(text) - last) // 2]
        journal.write_text(torn, encoding="utf-8")
        events[-1]["damage"] = f"last journal line torn ({len(text)} -> {len(torn)} characters)"
    resume(out)
    wait_for(lambda: bool(state(out).get("finished_at")), "queue finished")
    return events


def compare(reference_dir: Path, other: Path) -> dict:
    result = {}
    for name in FILES:
        left, right = reference_dir / name, other / name
        frames_equal = pd.read_parquet(left).equals(pd.read_parquet(right))
        try:
            pd.testing.assert_frame_equal(pd.read_parquet(left), pd.read_parquet(right), check_exact=True)
        except AssertionError:
            frames_equal = False
        result[name] = {"values_identical": bool(frames_equal),
                        "bytes_identical": sha256_file(left) == sha256_file(right),
                        "rows": int(len(pd.read_parquet(right)))}
    return result


def progress_summary(out: Path) -> dict:
    summary = {}
    for task in ("e1_main", "e2_no_llm", "e2_llm"):
        progress = json.loads((out / "checkpoints" / task / "progress.json").read_text(encoding="utf-8"))
        summary[task] = {"runs": len(progress["runs"]), "resumes": progress["timing"]["resumes"],
                         "events": [event["message"] for event in progress.get("events", [])],
                         "from_user": [run["from_user"] for run in progress["runs"]]}
    return summary


def main() -> None:
    if BASE.exists():
        shutil.rmtree(BASE)
    report = {"started_at": datetime.now().isoformat(timespec="seconds")}
    ref = BASE / "reference"
    ref.mkdir(parents=True)
    say("reference run (uninterrupted)")
    started = time.time()
    reference(ref)
    report["reference_s"] = round(time.time() - started)
    for name, damage in (("resumed", False), ("truncated", True)):
        out = BASE / name
        say(f"{name}: queue with kills{' and damaged checkpoints' if damage else ''}")
        events = interrupted_run(out, damage)
        report[name] = {"kills": events, "comparison": compare(ref, out), "checkpoints": progress_summary(out),
                        "queue": {job: {"status": entry["status"], "attempts": entry["attempts"],
                                        "interruptions": entry.get("interruptions", 0)}
                                  for job, entry in state(out)["jobs"].items()}}
    report["all_identical"] = all(item["values_identical"] and item["bytes_identical"]
                                  for name in ("resumed", "truncated") for item in report[name]["comparison"].values())
    report["finished_at"] = datetime.now().isoformat(timespec="seconds")
    atomic_write_json(ROOT / "experiments" / "results" / "resume_check_v3.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    sys.exit(0 if report["all_identical"] else 1)


if __name__ == "__main__":
    main()
