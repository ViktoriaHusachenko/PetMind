"""v3 experiment queue that survives power and network failures (2026-12).

    .venv/Scripts/python.exe experiments/run_v3_queue.py                 # main plan, resumes by itself
    .venv/Scripts/python.exe experiments/run_v3_queue.py --plan verify   # resume check on 40 / 10 users
    .venv/Scripts/python.exe experiments/run_v3_queue.py --status        # print the state, run nothing

Normally started through experiments/resume_v3.ps1 as a detached Windows process.

* Jobs run one after another (times stay comparable); each job is a separate python process with its
  own log. The state (pending / running / done / failed, attempts, times) is kept in queue_state.json,
  written atomically.
* A job is ``done`` only after its exit code is 0 and its final files are verified (the hashes its
  checkpoint recorded, or the listed outputs exist and are newer than the job start).
* A new start skips ``done`` jobs and continues a ``running`` one from its checkpoint (the task itself
  resumes from its last complete part). A failed job is retried up to MAX_ATTEMPTS times; a checkpoint
  of another code version (exit code 3) is not retried.
* Only one queue runs at a time (queue.lock, released by the OS when the process dies).
* While the queue runs Windows is kept awake (SetThreadExecutionState, as experiments/keep_awake.ps1).
* Every 30 minutes and after every finished job the checkpoints, the state, the logs and the LLM
  answer cache are copied to ..\\petmind_backups\\v3\\<date-time>\\ (and to PETMIND_BACKUP_DIR2 if set),
  through a temporary folder renamed at the end; the last 5 copies are kept.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import (MISMATCH_EXIT_CODE, ROOT, TaskLock, atomic_write_json, code_fingerprint,  # noqa: E402
                        git_commit, verify_done)

PY = ROOT / ".venv" / "Scripts" / "python.exe"
MAX_ATTEMPTS = 3
RETRY_PAUSE_S = 60
BACKUP_EVERY_S = 30 * 60
BACKUPS_KEPT = 5
MAIN = "Запропонований метод (без LLM-переранжування)"
ABLATIONS = {"e1_lambda0": "λ = 0 (без часового згасання)", "e1_gamma2_0": "γ2 = 0 з фільтром",
             "e1_mu1": "μ = 1 (без MMR)"}
SENSITIVITY = (("t30", ["--t-half", "30"]), ("t90_default", []), ("t180", ["--t-half", "180"]),
               ("g70_30", ["--gamma1", "0.7", "--gamma2", "0.3"]), ("g50_50", ["--gamma1", "0.5", "--gamma2", "0.5"]),
               ("g30_70", ["--gamma1", "0.3", "--gamma2", "0.7"]))


@dataclass
class Job:
    name: str
    args: list[str]
    checkpoints: list[str] = field(default_factory=list)  # task directories verified with verify_done
    outputs: list[str] = field(default_factory=list)      # files that must be (re)written by the job
    deps: list[str] = field(default_factory=list)


@dataclass
class Plan:
    name: str
    results: Path      # experiments/results or the verify folder
    jobs: list[Job]

    @property
    def run_dir(self) -> Path:
        return self.results / "run_v3"

    @property
    def checkpoints(self) -> Path:
        return self.results / "checkpoints"


def main_plan(deadline_hours: float) -> Plan:
    results = ROOT / "experiments" / "results"
    rel = "experiments/results"
    e1_tables = [f"{rel}/E1_amazon_pet_supplies.csv", f"{rel}/E1_subsets.csv"]
    jobs = [Job("e1_main", ["experiments/run_e1.py", "--only", MAIN], ["e1_main"]),
            Job("e1_tables_main", ["experiments/run_e1.py", "--tables-only"], outputs=e1_tables, deps=["e1_main"])]
    jobs += [Job(task, ["experiments/run_e1.py", "--only", label], [task]) for task, label in ABLATIONS.items()]
    jobs.append(Job("e1_tables", ["experiments/run_e1.py", "--tables-only"], outputs=e1_tables,
                    deps=["e1_main", *ABLATIONS]))
    jobs += [Job(f"sens_{name}", ["experiments/run_sensitivity.py", "run", "--name", name, *extra], [f"sens_{name}"])
             for name, extra in SENSITIVITY]
    jobs.append(Job("sens_summarize", ["experiments/run_sensitivity.py", "summarize"],
                    outputs=[f"{rel}/sensitivity_t_half_gamma.csv", f"{rel}/sensitivity/per_user_ndcg.csv"],
                    deps=[f"sens_{name}" for name, _ in SENSITIVITY]))
    jobs.append(Job("e2", ["experiments/run_e2_llm.py", "--deadline-hours", f"{deadline_hours:g}"],
                    ["e2_no_llm", "e2_llm"]))
    jobs.append(Job("safety_manual_draft", ["experiments/analysis/safety_sample.py"],
                    outputs=[f"{rel}/safety_manual_check_draft.csv"], deps=["e1_main"]))
    jobs.append(Job("expert_form", ["experiments/prepare_expert_eval.py"],
                    outputs=[f"{rel}/expert_eval_items.csv", f"{rel}/expert_eval_form.xlsx"], deps=["e2"]))
    return Plan("main", results, jobs)


def verify_plan(deadline_hours: float, results: Path | None = None) -> Plan:
    """Resume check: the full method on the first 40 E1 users and E2 on the first 10 E2 users."""
    results = results or ROOT / "experiments" / "results_v3_verify" / "resumed"
    out = str(results)
    return Plan("verify", results, [
        Job("e1_main", ["experiments/run_e1.py", "--only", MAIN, "--limit-users", "40", "--output-dir", out],
            ["e1_main"]),
        Job("e2", ["experiments/run_e2_llm.py", "--limit-users", "10", "--output-dir", out,
                   "--deadline-hours", f"{deadline_hours:g}"], ["e2_no_llm", "e2_llm"]),
    ])


# --- state --------------------------------------------------------------------------------------------

def stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Queue:
    def __init__(self, plan: Plan, backup_dirs: list[Path]) -> None:
        self.plan, self.backup_dirs = plan, backup_dirs
        self.plan.run_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = plan.run_dir / "queue_state.json"
        self.log_path = plan.run_dir / "queue.log"
        self._lock = threading.Lock()
        self.state = self._load_state()

    def log(self, message: str) -> None:
        line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {message}"
        print(line, flush=True)
        with self._lock, self.log_path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _load_state(self) -> dict:
        if self.state_path.exists():
            state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            state = {"plan": self.plan.name, "created_at": stamp(), "jobs": {}, "starts": []}
        for job in self.plan.jobs:
            state["jobs"].setdefault(job.name, {"status": "pending", "attempts": 0, "runs": []})
        return state

    def save(self) -> None:
        with self._lock:
            atomic_write_json(self.state_path, self.state)

    # -- verification
    def verify(self, job: Job, started_at: float) -> tuple[bool, str]:
        for task in job.checkpoints:
            ok, why = verify_done(self.plan.checkpoints / task)
            if not ok:
                return False, f"{task}: {why}"
        for name in job.outputs:
            path = ROOT / name
            if not path.exists():
                return False, f"{name} missing"
            if path.stat().st_mtime < started_at - 1:
                return False, f"{name} was not rewritten by this job"
        return True, "ok"

    def resume_point(self, job: Job) -> str:
        parts = []
        for task in job.checkpoints:
            path = self.plan.checkpoints / task / "progress.json"
            if path.exists():
                progress = json.loads(path.read_text(encoding="utf-8"))
                done = sum(part["users"] for part in progress.get("parts", []))
                parts.append(f"{task}: {len(progress.get('parts', []))} parts, {done}/{progress.get('users')} users")
            else:
                parts.append(f"{task}: no checkpoint yet")
        return "; ".join(parts) or "no checkpoints (short job, rerun from the start)"

    # -- running
    def run_job(self, job: Job) -> str:
        entry = self.state["jobs"][job.name]
        entry["attempts"] += 1
        entry["status"] = "running"
        run = {"started_at": stamp(), "attempt": entry["attempts"], "resume_point": self.resume_point(job)}
        entry["runs"].append(run)
        self.save()
        log_path = self.plan.run_dir / "logs" / f"{job.name}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self.log(f"START {job.name} attempt {entry['attempts']} ({run['resume_point']})")
        started = time.time()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1",
               "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), str(ROOT / "backend")])}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(f"=== START {stamp()} attempt {entry['attempts']} ({run['resume_point']})\n")
            stream.flush()
            process = subprocess.Popen([str(PY), *job.args], cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       env=env)
            run["pid"] = process.pid
            self.save()
            rc = process.wait()
            stream.write(f"=== END {stamp()} rc={rc} wall_s={time.time() - started:.0f}\n")
        run.update(ended_at=stamp(), rc=rc, wall_s=round(time.time() - started, 1))
        if rc == 0:
            ok, why = self.verify(job, started)
            entry["status"] = "done" if ok else "failed"
            run["verify"] = why
        else:
            entry["status"] = "failed"
            run["verify"] = "checkpoint of another code version" if rc == MISMATCH_EXIT_CODE else f"exit code {rc}"
        self.save()
        self.log(f"END {job.name} rc={rc} status={entry['status']} ({run['verify']}) wall_s={run['wall_s']}")
        return entry["status"]

    def runnable(self, job: Job) -> bool:
        return all(self.state["jobs"][dep]["status"] == "done" for dep in job.deps)

    def run(self) -> int:
        interrupted = [name for name, entry in self.state["jobs"].items() if entry["status"] == "running"]
        self.state["starts"].append({"at": stamp(), "pid": os.getpid(), "commit": git_commit(),
                                     "code_hash": code_fingerprint(), "interrupted": interrupted})
        for name in interrupted:
            job = next(job for job in self.plan.jobs if job.name == name)
            last = self.state["jobs"][name]["runs"][-1] if self.state["jobs"][name]["runs"] else {}
            last.setdefault("ended_at", None)
            last["interrupted"] = True
            self.log(f"RESUME {name}: interrupted (power/session loss) during attempt "
                     f"{self.state['jobs'][name]['attempts']}; continuing from {self.resume_point(job)}")
            self.state["jobs"][name]["attempts"] -= 1  # an interruption is not a failed attempt
            self.state["jobs"][name]["interruptions"] = self.state["jobs"][name].get("interruptions", 0) + 1
        done = sum(entry["status"] == "done" for entry in self.state["jobs"].values())
        self.log(f"QUEUE START plan={self.plan.name} pid={os.getpid()} done {done}/{len(self.plan.jobs)}")
        self.save()
        self.backup("start")
        progress = True
        while progress:
            progress = False
            for job in self.plan.jobs:
                entry = self.state["jobs"][job.name]
                if entry["status"] == "done" or not self.runnable(job):
                    continue
                if entry["status"] == "failed":
                    last = entry["runs"][-1] if entry["runs"] else {}
                    if last.get("rc") == MISMATCH_EXIT_CODE or entry["attempts"] >= MAX_ATTEMPTS:
                        continue
                    self.log(f"retry {job.name} in {RETRY_PAUSE_S}s")
                    time.sleep(RETRY_PAUSE_S)
                status = self.run_job(job)
                if status == "done":
                    self.backup(f"after {job.name}")
                progress = True
                break  # re-scan from the top: order of the plan, dependencies first
        statuses = {name: entry["status"] for name, entry in self.state["jobs"].items()}
        finished = all(status == "done" for status in statuses.values())
        self.state["finished_at"] = stamp() if finished else None
        self.save()
        self.log(f"QUEUE {'END' if finished else 'STOPPED'} " + ", ".join(f"{k}={v}" for k, v in statuses.items()))
        self.backup("end")
        return 0 if finished else 1

    # -- backups
    def backup(self, reason: str) -> None:
        for base in self.backup_dirs:
            try:
                self._backup_to(base, reason)
            except Exception as exc:  # noqa: BLE001 - a failed copy must never stop the experiments
                self.log(f"backup to {base} failed: {type(exc).__name__}: {exc}")

    def _backup_to(self, base: Path, reason: str) -> None:
        base.mkdir(parents=True, exist_ok=True)
        name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        suffix = 1
        while (base / name).exists():  # two copies within one second
            suffix += 1
            name = f"{name.split('~')[0]}~{suffix}"
        temporary = base / f".{name}.tmp"
        shutil.rmtree(temporary, ignore_errors=True)
        ignore = shutil.ignore_patterns("*.tmp", "*.lock")
        sources = [(self.plan.checkpoints, "checkpoints"), (self.plan.run_dir, "run_v3"),
                   (ROOT / "experiments" / "results" / "logs", "logs")]
        try:
            temporary.mkdir()
            for source, target in sources:
                if source.exists():
                    shutil.copytree(source, temporary / target, ignore=ignore, dirs_exist_ok=True)
            cache = ROOT / ".cache" / "petmind_llm_cache.json"
            if cache.exists():
                shutil.copy2(cache, temporary / "petmind_llm_cache.json")
            (temporary / "BACKUP.txt").write_text(f"{stamp()} {reason}\nfrom {ROOT}\n", encoding="utf-8")
            os.replace(temporary, base / name)
        finally:
            shutil.rmtree(temporary, ignore_errors=True)
        copies = sorted(path for path in base.iterdir() if path.is_dir() and not path.name.startswith("."))
        for old in copies[:-BACKUPS_KEPT]:
            shutil.rmtree(old, ignore_errors=True)
        for stale in base.glob(".*.tmp"):
            shutil.rmtree(stale, ignore_errors=True)
        self.log(f"backup ({reason}) -> {base / name}")

    def backup_loop(self, stop: threading.Event) -> None:
        while not stop.wait(BACKUP_EVERY_S):
            self.backup("every 30 min")


def clear_v2_outputs(queue: Queue) -> bool:
    """First start of the main plan: remove the v2 lists that v3 rebuilds (a task skips an existing list).

    A file is removed only when experiments/results_v2 holds a byte-identical copy; otherwise the queue
    stops, so nothing that is not backed up can be lost. Baseline lists (not rebuilt) stay in place.
    """
    from checkpoint import sha256_file
    results, saved = ROOT / "experiments" / "results", ROOT / "experiments" / "results_v2"
    stems = [f"{''.join(ch if ch.isalnum() else '_' for ch in name)}_2000_42" for name in (MAIN, *ABLATIONS.values())]
    candidates = [results / "recs" / f"{stem}{suffix}" for stem in stems for suffix in (".parquet", ".time.json")]
    candidates += sorted((results / "recs").glob("E2_*"))
    candidates += [results / "sensitivity" / f"{name}_2000_42{suffix}" for name, _ in SENSITIVITY
                   for suffix in (".parquet", ".json")]
    candidates += [results / "sensitivity" / "per_user_ndcg.csv"]
    present = [path for path in candidates if path.exists()]
    for path in present:
        copy = saved / path.relative_to(results)
        if not copy.exists() or sha256_file(copy) != sha256_file(path):
            queue.log(f"STOP: {path.relative_to(ROOT)} has no identical copy in experiments/results_v2; "
                      "nothing was removed")
            return False
    for path in present:
        path.unlink()
    queue.log(f"removed {len(present)} v2 list files from experiments/results (copies kept in results_v2)")
    return True


def keep_awake(enable: bool) -> None:
    if sys.platform != "win32":
        return
    import ctypes
    flags = 0x80000000 | (0x00000001 if enable else 0)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def default_backup_dirs(plan: Plan) -> list[Path]:
    sub = "v3" if plan.name == "main" else "v3_verify"
    dirs = [ROOT.parent / "petmind_backups" / sub]
    if os.environ.get("PETMIND_BACKUP_DIR2"):
        dirs.append(Path(os.environ["PETMIND_BACKUP_DIR2"]) / sub)
    return dirs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plan", choices=("main", "verify"), default="main")
    parser.add_argument("--results", default=None, help="verify plan only: its results folder")
    parser.add_argument("--deadline-hours", type=float, default=36.0)
    parser.add_argument("--status", action="store_true")
    parser.add_argument("--detached", action="store_true",
                        help="started by resume_v3.ps1 without a console: write stdout/stderr to run_v3")
    args = parser.parse_args()
    plan = (main_plan(args.deadline_hours) if args.plan == "main"
            else verify_plan(args.deadline_hours, Path(args.results) if args.results else None))
    if args.detached:
        plan.run_dir.mkdir(parents=True, exist_ok=True)
        console = (plan.run_dir / f"queue_console_{datetime.now():%Y%m%d_%H%M%S}.log").open(
            "a", encoding="utf-8", buffering=1)
        sys.stdout = sys.stderr = console
    queue = Queue(plan, default_backup_dirs(plan))
    if args.status:
        for name, entry in queue.state["jobs"].items():
            print(f"{name:22s} {entry['status']:8s} attempts={entry['attempts']} "
                  f"interruptions={entry.get('interruptions', 0)}")
        return 0
    lock = TaskLock(plan.run_dir / "queue.lock", wait_s=0)
    try:
        if sys.platform == "win32":
            import msvcrt
            lock.path.parent.mkdir(parents=True, exist_ok=True)
            stream = lock.path.open("a+b")
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            lock._stream = stream
        else:
            lock.acquire()
    except OSError:
        queue.log("another queue process is already running; nothing to do")
        return 0
    if plan.name == "main" and not queue.state.get("v2_outputs_cleared"):
        if not clear_v2_outputs(queue):
            lock.release()
            return 2
        queue.state["v2_outputs_cleared"] = stamp()
        queue.save()
    keep_awake(True)
    stop = threading.Event()
    threading.Thread(target=queue.backup_loop, args=(stop,), daemon=True).start()
    try:
        return queue.run()
    finally:
        stop.set()
        keep_awake(False)
        lock.release()


if __name__ == "__main__":
    sys.exit(main())
