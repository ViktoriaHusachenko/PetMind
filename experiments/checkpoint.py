"""Crash-safe checkpoints for long experiment runs (v3, 2026-12).

A task (one E1 variant, one sensitivity configuration, one E2 pass) handles a fixed ordered list of
users. Every ``part_size`` users its rows are written as one part file; E2 additionally journals every
finished user (``current.jsonl``), so an accepted LLM answer is never requested again after a crash.

* Every write is atomic: ``*.tmp`` → flush + ``os.fsync`` → ``os.replace``.
* ``progress.json`` (also atomic) records the finished parts, the commit, the code fingerprint, the
  task parameters and the run history (starts, resumes, compute and wait time).
* On start every part is re-read and checked (readable, the expected user ids in the expected order);
  a damaged part and everything after it is discarded and recomputed, a torn journal line is dropped.
* A different commit, code fingerprint or parameter set stops the task (exit code 3) instead of mixing
  results of two code versions.
* A task holds ``task.lock`` while it runs; a second process for the same task waits for it.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PART_SIZE = 25
MISMATCH_EXIT_CODE = 3
# Files whose content defines the results: the core, the runners and the curated dictionaries.
CODE_FILES = ("src/petmind/*.py", "experiments/run_e1.py", "experiments/run_sensitivity.py",
              "experiments/run_e2_llm.py", "experiments/checkpoint.py", "data/ingredient_normalization.csv",
              "data/ingredient_patterns.csv")


class CheckpointMismatch(RuntimeError):
    """progress.json belongs to another commit, code version or parameter set."""


def now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def log(message: str) -> None:
    print(f"[checkpoint {datetime.now():%Y-%m-%d %H:%M:%S}] {message}", flush=True)


# --- atomic writes ------------------------------------------------------------------------------------

def replace_with_retry(source: Path, target: Path, attempts: int = 100, delay: float = 0.1) -> None:
    """os.replace that waits while a reader (backup copy, antivirus, indexer) holds the target open."""
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(delay)


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    replace_with_retry(temporary, path)


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"not JSON serializable: {type(value).__name__}")


def dumps(value: Any, **kwargs: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=_jsonable, **kwargs)


def atomic_write_json(path: Path, value: Any) -> None:
    atomic_write_bytes(path, dumps(value, indent=1).encode("utf-8"))


def atomic_write_text(path: Path, text: str, encoding: str = "utf-8") -> None:
    atomic_write_bytes(path, text.encode(encoding))


def atomic_write_parquet(frame: pd.DataFrame, path: Path, metadata: dict[str, Any] | None = None) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.Table.from_pandas(frame, preserve_index=False)
    if metadata is not None:
        table = table.replace_schema_metadata({**(table.schema.metadata or {}),
                                               b"petmind": dumps(metadata).encode("utf-8")})
    buffer = io.BytesIO()
    pq.write_table(table, buffer)
    atomic_write_bytes(path, buffer.getvalue())


def atomic_write_csv(frame: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    encoding = kwargs.pop("encoding", "utf-8")
    atomic_write_bytes(path, frame.to_csv(**kwargs).encode(encoding))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# --- code identity ------------------------------------------------------------------------------------

def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def code_fingerprint(patterns: Iterable[str] = CODE_FILES) -> str:
    digest = hashlib.sha256()
    for path in sorted({path for pattern in patterns for path in ROOT.glob(pattern)}):
        digest.update(path.relative_to(ROOT).as_posix().encode())
        # Line endings are normalized so a CRLF checkout of the same commit gives the same value.
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def users_fingerprint(users: list[Any]) -> str:
    return hashlib.sha256("\n".join(map(str, users)).encode("utf-8")).hexdigest()


# --- task lock ----------------------------------------------------------------------------------------

class TaskLock:
    """Exclusive lock released by the OS when the holder dies (power loss, taskkill)."""

    def __init__(self, path: Path, wait_s: float = 10.0) -> None:
        self.path, self.wait_s, self._stream = Path(path), wait_s, None

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.path.open("a+b")
        announced = False
        while True:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    stream.seek(0)
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError:
                if not announced:
                    log(f"{self.path.parent.name}: another process is still running this task; waiting")
                    announced = True
                time.sleep(self.wait_s)
        self._stream = stream

    def release(self) -> None:
        if self._stream is not None:
            try:
                if sys.platform == "win32":
                    import msvcrt
                    self._stream.seek(0)
                    msvcrt.locking(self._stream.fileno(), msvcrt.LK_UNLCK, 1)
            except OSError:
                pass
            self._stream.close()
            self._stream = None


# --- checkpoint ---------------------------------------------------------------------------------------

class TaskCheckpoint:
    """Parts of ``part_size`` users for one task; ``fmt`` is "parquet" or "jsonl" (+ per-user journal)."""

    def __init__(self, directory: Path, task: str, users: list[Any], params: dict[str, Any], *,
                 columns: list[str], part_size: int = PART_SIZE, fmt: str = "parquet",
                 commit: str | None = None, code_hash: str | None = None) -> None:
        if fmt not in ("parquet", "jsonl"):
            raise ValueError("fmt must be parquet or jsonl")
        self.directory, self.task, self.users = Path(directory), task, list(users)
        self.params, self.columns, self.part_size, self.fmt = params, list(columns), part_size, fmt
        self.commit = commit if commit is not None else git_commit()
        self.code_hash = code_hash if code_hash is not None else code_fingerprint()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = TaskLock(self.directory / "task.lock")
        self.lock.acquire()
        self.parts: list[list[dict[str, Any]]] = []  # per part: [{"user_id", "rows", "meta"}, ...]
        self._buffer: list[dict[str, Any]] = []
        self._load()

    # -- paths
    @property
    def progress_path(self) -> Path:
        return self.directory / "progress.json"

    @property
    def journal_path(self) -> Path:
        return self.directory / "current.jsonl"

    def part_path(self, index: int) -> Path:
        return self.directory / f"part_{index:04d}.{self.fmt}"

    def expected(self, index: int) -> list[str]:
        return [str(user) for user in self.users[index * self.part_size:(index + 1) * self.part_size]]

    @property
    def n_parts(self) -> int:
        return (len(self.users) + self.part_size - 1) // self.part_size

    # -- reading parts
    def _read_part(self, index: int) -> list[dict[str, Any]]:
        path = self.part_path(index)
        if self.fmt == "jsonl":
            entries = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            import pyarrow.parquet as pq
            table = pq.read_table(path)
            info = json.loads((table.schema.metadata or {})[b"petmind"].decode("utf-8"))
            rows = table.to_pandas().to_dict("records")
            by_user: dict[str, list[dict[str, Any]]] = {}
            for row in rows:
                by_user.setdefault(str(row["user_id"]), []).append(row)
            if set(by_user) - set(info["users"]):
                raise ValueError("rows of users outside the part")
            entries = [{"user_id": user, "rows": by_user.get(user, []), "meta": meta}
                       for user, meta in zip(info["users"], info["meta"])]
        if [str(entry["user_id"]) for entry in entries] != self.expected(index):
            raise ValueError("user ids differ from the expected users of this part")
        for entry in entries:
            if any(set(row) != set(self.columns) for row in entry["rows"]):
                raise ValueError("unexpected columns")
        return entries

    def _load(self) -> None:
        for stray in self.directory.glob("*.tmp"):
            stray.unlink(missing_ok=True)
        progress = None
        if self.progress_path.exists():
            progress = json.loads(self.progress_path.read_text(encoding="utf-8"))
            problems = []
            for key, current in (("commit", self.commit), ("code_hash", self.code_hash), ("params", self.params),
                                 ("users_hash", users_fingerprint(self.users)), ("part_size", self.part_size)):
                if json.loads(dumps(progress.get(key))) != json.loads(dumps(current)):
                    problems.append(f"{key}: saved {dumps(progress.get(key))[:200]} != current {dumps(current)[:200]}")
            if problems:
                self.lock.release()
                raise CheckpointMismatch(
                    f"{self.task}: {self.directory} was written by another code version or parameter set; "
                    "it is not resumed so that results are not mixed. Move it away to start anew.\n  "
                    + "\n  ".join(problems))
        elif any(self.directory.glob("part_*")):
            self.lock.release()
            raise CheckpointMismatch(f"{self.task}: parts exist in {self.directory} without progress.json; "
                                     "their code version cannot be checked. Move them away to start anew.")
        self.progress = progress or {
            "task": self.task, "commit": self.commit, "code_hash": self.code_hash, "params": self.params,
            "users_hash": users_fingerprint(self.users), "users": len(self.users), "part_size": self.part_size,
            "first_started_at": now(), "parts": [], "runs": [], "events": [], "done": False}
        recorded = {part["index"]: part for part in self.progress["parts"]}
        for index in range(self.n_parts):
            path = self.part_path(index)
            if not path.exists():
                break
            try:
                self.parts.append(self._read_part(index))
            except Exception as exc:  # noqa: BLE001 - any unreadable part is recomputed
                self._event(f"part {index} is damaged ({type(exc).__name__}: {str(exc)[:120]}); "
                            "it and every later part are recomputed")
                for later in range(index, self.n_parts):
                    self.part_path(later).unlink(missing_ok=True)
                break
        self.progress["parts"] = [recorded.get(index, {"index": index, "users": len(part), "compute_s": None,
                                                       "wait_s": None, "written_at": None})
                                  for index, part in enumerate(self.parts)]
        for index in range(len(self.parts), self.n_parts):  # parts deleted above or never written
            self.part_path(index).unlink(missing_ok=True)
        if self.fmt == "jsonl" and self.journal_path.exists():
            self._load_journal()
        resumed = bool(self.progress["runs"]) and not self.complete
        self.progress["runs"].append({"started_at": now(), "pid": os.getpid(), "resumed": resumed,
                                      "from_part": len(self.parts), "from_user": self.next_index})
        if resumed and not self.complete:
            self._event(f"resumed from part {len(self.parts)} (user {self.next_index + 1} of {len(self.users)})")
        self._save_progress()

    def _load_journal(self) -> None:
        expected = self.expected(len(self.parts))
        finished = {str(entry["user_id"]) for part in self.parts for entry in part}
        kept, dropped = [], 0
        for line in self.journal_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                entry = json.loads(line)
                if str(entry["user_id"]) in finished:
                    continue  # the crash came after the part was written, before the journal was removed
                ok = (len(kept) < len(expected) and str(entry["user_id"]) == expected[len(kept)]
                      and all(set(row) == set(self.columns) for row in entry["rows"]))
            except (ValueError, KeyError, TypeError):
                ok = False
            if not ok:
                dropped += 1
                break
            kept.append(entry)
        if dropped:
            self._event(f"journal: kept {len(kept)} users, dropped a damaged or unexpected line")
        self._buffer = kept
        atomic_write_text(self.journal_path, "".join(dumps(entry) + "\n" for entry in kept))

    # -- progress
    def _event(self, message: str) -> None:
        log(f"{self.task}: {message}")
        self.progress.setdefault("events", []).append({"at": now(), "message": message})

    def _save_progress(self) -> None:
        atomic_write_json(self.progress_path, self.progress)

    @property
    def next_index(self) -> int:
        return sum(len(part) for part in self.parts) + len(self._buffer)

    @property
    def complete(self) -> bool:
        return self.next_index >= len(self.users)

    def pending_users(self) -> list[Any]:
        return self.users[self.next_index:]

    def journal_entries(self) -> list[dict[str, Any]]:
        return [entry for part in self.parts for entry in part] + list(self._buffer)

    # -- writing
    def add(self, user: Any, rows: list[dict[str, Any]], meta: dict[str, Any] | None = None) -> None:
        if self.complete or str(user) != str(self.users[self.next_index]):
            raise ValueError(f"{self.task}: user {user!r} is not the next expected user")
        entry = {"user_id": str(user), "rows": [dict(row) for row in rows], "meta": meta or {}}
        for row in entry["rows"]:
            if set(row) != set(self.columns):
                raise ValueError(f"row columns {sorted(row)} differ from {sorted(self.columns)}")
        self._buffer.append(entry)
        if self.fmt == "jsonl":
            with self.journal_path.open("a", encoding="utf-8") as stream:
                stream.write(dumps(entry) + "\n")
                stream.flush()
                os.fsync(stream.fileno())
        if len(self._buffer) == self.part_size or self.complete:
            self._flush_part()

    def _flush_part(self) -> None:
        index = len(self.parts)
        entries = self._buffer
        if self.fmt == "jsonl":
            atomic_write_text(self.part_path(index), "".join(dumps(entry) + "\n" for entry in entries))
        else:
            rows = [row for entry in entries for row in entry["rows"]]
            frame = pd.DataFrame(rows, columns=self.columns)
            atomic_write_parquet(frame, self.part_path(index), {"users": [entry["user_id"] for entry in entries],
                                                                "meta": [entry["meta"] for entry in entries]})
        self.parts.append(entries)
        self._buffer = []
        metas = [entry["meta"] for entry in entries]
        self.progress["parts"].append({
            "index": index, "users": len(entries), "written_at": now(),
            "compute_s": sum(float(meta.get("compute_s", 0.0)) for meta in metas),
            "wait_s": sum(float(meta.get("wait_s", 0.0)) for meta in metas)})
        self._save_progress()
        if self.fmt == "jsonl":
            self.journal_path.unlink(missing_ok=True)
        log(f"{self.task}: part {index + 1}/{self.n_parts} written ({self.next_index}/{len(self.users)} users)")

    # -- results
    def rows(self) -> pd.DataFrame:
        if not self.complete:
            raise RuntimeError(f"{self.task}: {self.next_index}/{len(self.users)} users finished; not assembled")
        records = [row for entry in self.journal_entries() for row in entry["rows"]]
        frame = pd.DataFrame.from_records(records, columns=self.columns) if records else pd.DataFrame(columns=self.columns)
        return frame

    def metas(self) -> pd.DataFrame:
        return pd.DataFrame([{"user_id": entry["user_id"], **entry["meta"]} for entry in self.journal_entries()])

    def timing(self) -> dict[str, Any]:
        metas = [entry["meta"] for entry in self.journal_entries()]
        first = datetime.fromisoformat(self.progress["first_started_at"])
        return {"compute_s": sum(float(meta.get("compute_s", 0.0)) for meta in metas),
                "wait_s": sum(float(meta.get("wait_s", 0.0)) for meta in metas),
                "setup_s": [run.get("setup_s") for run in self.progress["runs"]],
                "wall_s": (datetime.now().astimezone() - first).total_seconds(),
                "first_started_at": self.progress["first_started_at"],
                "resumes": sum(1 for run in self.progress["runs"] if run.get("resumed")),
                "runs": len(self.progress["runs"])}

    def record_setup(self, seconds: float) -> None:
        self.progress["runs"][-1]["setup_s"] = seconds
        self._save_progress()

    def finish(self, outputs: Iterable[Path]) -> None:
        """Mark the task done once its final files are written; their hashes let the queue verify them."""
        self.progress["done"] = True
        self.progress["finished_at"] = now()
        self.progress["outputs"] = {str(Path(path).resolve().relative_to(ROOT).as_posix()
                                        if Path(path).resolve().is_relative_to(ROOT) else path): sha256_file(path)
                                    for path in outputs}
        self.progress["timing"] = self.timing()
        self._save_progress()
        self.lock.release()

    def close(self) -> None:
        self.lock.release()


def verify_done(directory: Path) -> tuple[bool, str]:
    """Queue check: progress says done and every final file still has the recorded hash."""
    path = Path(directory) / "progress.json"
    if not path.exists():
        return False, f"{path} missing"
    progress = json.loads(path.read_text(encoding="utf-8"))
    if not progress.get("done"):
        return False, "task not finished"
    for name, digest in progress.get("outputs", {}).items():
        output = ROOT / name if not Path(name).is_absolute() else Path(name)
        if not output.exists():
            return False, f"{name} missing"
        if sha256_file(output) != digest:
            return False, f"{name} changed after the task finished"
    return True, "ok"
