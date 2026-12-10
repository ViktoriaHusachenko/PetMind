"""Experiment E2: the proposed method with and without LLM rerank on the same users.

A fixed random subset of the E1 test users (default 200 of 2000) is scored twice by the
unchanged core pipeline: ``use_llm=False`` and ``use_llm=True``. The LLM is the application's
rerank client (backend settings and decorators: rate limit, retries, circuit breaker), and the
RAG index covers the whole catalog, so the prompt is the one the store sends. A user counts as
LLM-reranked only when the core accepted the model's JSON. Both variants are also scored on the
users whose held-out item has the pet's species (see run_e1.py).

Crash safety (v3): every finished user is journaled with its LLM requests and raw answers
(experiments/checkpoint.py), so after a power cut no accepted answer is requested again. Network
and quota errors (LLMUnavailable, LLMQuotaExceeded) are not a fallback: the user is retried after an
exponential pause (60 s doubling up to 15 min), also on the next day after the quota resets. A user
falls back to the deterministic score (``llm_used = False``) only when the answers stay invalid after
the core's one retry, when the list is empty (no request is sent), or when network/quota stay
unavailable past ``--deadline-hours`` from the first start of E2; the cause is kept per user.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import socket
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import petmind.pipeline as core_pipeline  # noqa: E402
from petmind.evaluate import evaluate  # noqa: E402
from petmind.pipeline import RecommendationPipeline  # noqa: E402
from petmind.profiles import ProductEmbedder  # noqa: E402
from petmind.rag import Embedder, RAGIndex  # noqa: E402
from run_e1 import METRICS, SPECIES, extend_embedding_cache, install_fast_helpers, load_data  # noqa: E402
from petmind.rerank import _parse_response  # noqa: E402
from checkpoint import (MISMATCH_EXIT_CODE, CheckpointMismatch, TaskCheckpoint, atomic_write_bytes,  # noqa: E402
                        atomic_write_csv, atomic_write_json, atomic_write_parquet)


def strip_fence(text: str) -> str:
    """Gemini 3.5 Flash-Lite wraps the JSON in a ```json block; the core accepts bare JSON only."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


class RecordingClient:
    """Outermost wrapper that logs every rerank request of this run (not the whole cache).

    The provider strips a markdown fence itself, so the raw answer is read from the innermost
    client's response cache, where the provider stores it unmodified.
    """

    def __init__(self, inner) -> None:
        self.inner, self.model, self.records, self.current_user = inner, getattr(inner, "model", ""), [], None

    def _innermost(self):
        client = self.inner
        while hasattr(client, "inner"):
            client = client.inner
        return client

    def complete(self, system: str, user: str) -> str:
        payload = {"system": system, "user": user}
        record = {"user_id": self.current_user, "retry": "Попередня відповідь була невалідною" in user,
                  "from_cache": bool(getattr(self.inner, "is_cached", lambda *a: False)("complete", payload))}
        started = time.perf_counter()
        try:
            answer = self.inner.complete(system, user)
            record["error"] = ""
        except Exception as exc:
            answer, record["error"] = None, type(exc).__name__
        record["latency_s"] = time.perf_counter() - started
        core = self._innermost()
        raw = core._cache.get(core._key("complete", payload)) if hasattr(core, "_cache") else None
        raw = raw if isinstance(raw, str) else answer
        record["raw"] = raw
        record["fenced"] = bool(raw is not None and raw.strip().startswith("```"))
        try:
            json.loads(strip_fence(raw or ""))
            record["json_valid"] = raw is not None
        except ValueError:
            record["json_valid"] = False
        try:
            candidates = json.JSONDecoder().raw_decode(user)[0]["candidates"]
            _parse_response(strip_fence(raw or ""), {str(item["id"]) for item in candidates})
            record["schema_and_ids_valid"] = raw is not None
            record["validation_error"] = ""
        except Exception as exc:
            record["schema_and_ids_valid"] = False
            record["validation_error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        self.records.append(record)
        if answer is None:
            raise RuntimeError(record["error"])
        return answer


class _RenamedPackageUnpickler(pickle.Unpickler):
    """Reads caches pickled before the core package was renamed petrec -> petmind (2026-11-13)."""

    def find_class(self, module: str, name: str):
        if module == "petrec" or module.startswith("petrec."):
            module = "petmind" + module[len("petrec"):]
        return super().find_class(module, name)


def load_pickle(path: Path):
    with Path(path).open("rb") as stream:
        return _RenamedPackageUnpickler(stream).load()


def rag_index(pipeline: RecommendationPipeline, path: Path) -> RAGIndex:
    index = RAGIndex(embedder=Embedder())
    if path.exists():
        index.store = load_pickle(path)
        # The catalog now also has the validation items: add only documents of missing products.
        indexed = {chunk_id.split(":", 1)[0] for chunk_id in index.store.ids}
        missing = [doc for doc in pipeline._rag_documents() if str(doc["item_id"]) not in indexed]
        if missing:
            started = time.perf_counter()
            index.embedder.model = pipeline.product_embedder._get_model()
            before = len(index.store.ids)
            index.add_documents(missing)
            atomic_write_bytes(path, pickle.dumps(index.store))
            print(f"  RAG index: +{len(index.store.ids) - before:,} chunks for {len(missing):,} products, "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
    else:
        started = time.perf_counter()
        index.embedder.model = pipeline.product_embedder._get_model()
        index.add_documents(pipeline._rag_documents())
        atomic_write_bytes(path, pickle.dumps(index.store))
        print(f"  RAG index: {len(index.store.ids):,} chunks, {time.perf_counter() - started:.0f}s", flush=True)
    index.embedder.model = pipeline.product_embedder._get_model()
    return index


E2_COLUMNS = ["user_id", "parent_asin", "score", "rank", "is_safe", "llm_used", "reason"]
# Network and quota failures are not a property of the model: the user is retried later, not fallen back.
TRANSIENT_ERRORS = {"LLMUnavailable", "LLMQuotaExceeded"}
FALLBACK_REASONS = {"invalid_response": "невалідна відповідь після повтору",
                    "network": "мережа недоступна довше за граничний строк",
                    "quota": "квота вичерпана довше за граничний строк",
                    "empty_list": "порожній список (запит до LLM не надсилався)"}


def network_up(host: str = "generativelanguage.googleapis.com", port: int = 443, timeout: float = 5.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _sleep(seconds: float) -> None:
    time.sleep(seconds)


def recommend_user(pipeline: RecommendationPipeline, user, use_llm: bool, *, deadline_at: float | None,
                   first_wait_s: float = 60.0, max_wait_s: float = 900.0,
                   sleep=_sleep, is_network_up=network_up, clock=time.time) -> tuple[list, dict]:
    """One user's list; quota/network failures wait (exponential pause up to 15 min) and retry the user.

    Returns (items, meta). ``meta["fallback_reason"]`` is "" when the LLM list was used, otherwise one of
    FALLBACK_REASONS. Any other LLM error (configuration, disabled provider) stops the task.
    """
    llm = pipeline.llm_client
    tries, compute_s, wait_s, requests = 0, 0.0, 0.0, []
    while True:
        tries += 1
        if hasattr(llm, "current_user"):
            llm.current_user = user
        first_record = len(llm.records) if hasattr(llm, "records") else 0
        started = time.perf_counter()
        items = pipeline.recommend(user, use_llm=use_llm)
        latency = time.perf_counter() - started
        compute_s += latency
        new = [dict(record, attempt=tries) for record in getattr(llm, "records", [])[first_record:]]
        requests.extend(new)
        used = any(item.llm_used for item in items)
        reason = ""
        if not use_llm or used:
            break
        if not items:
            reason = "empty_list"
            break
        errors = [record["error"] for record in new if record.get("error")]
        if not new or not errors:
            reason = "invalid_response"  # answers came back but stayed invalid after the core's one retry
            break
        unexpected = [error for error in errors if error not in TRANSIENT_ERRORS]
        if unexpected:
            raise RuntimeError(f"LLM error that waiting will not fix: {unexpected}")
        kind = "quota" if errors[-1] == "LLMQuotaExceeded" else "network"
        if deadline_at is not None and clock() >= deadline_at:
            reason = kind
            print(f"  {user}: {kind} still unavailable after the deadline; deterministic fallback", flush=True)
            break
        delay = min(max_wait_s, first_wait_s * 2 ** min(tries - 1, 10))
        print(f"  {user}: {errors[-1]}; try {tries} failed, waiting {delay:.0f}s", flush=True)
        sleep(delay)
        wait_s += delay
        while not is_network_up():
            if deadline_at is not None and clock() >= deadline_at:
                break
            sleep(60.0)
            wait_s += 60.0
    meta = {"compute_s": compute_s, "wait_s": wait_s, "latency_s": latency, "tries": tries,
            "llm_used": used, "fallback_reason": reason, "requests": requests}
    return items, meta


def item_rows(user, items) -> list[dict]:
    return [{"user_id": user, "parent_asin": item.item_id, "score": item.match_percent / 100, "rank": rank,
             "is_safe": item.safe_badge, "llm_used": item.llm_used, "reason": item.reason}
            for rank, item in enumerate(items, 1)]


def run_pass(pipeline: RecommendationPipeline, checkpoint: TaskCheckpoint, use_llm: bool,
             deadline_at: float | None, **kwargs) -> None:
    pending = checkpoint.pending_users()
    total = len(checkpoint.users)
    if len(pending) < total:
        print(f"  resuming {checkpoint.task}: {total - len(pending)}/{total} users already done", flush=True)
    for user in pending:
        items, meta = recommend_user(pipeline, user, use_llm, deadline_at=deadline_at, **kwargs)
        checkpoint.add(user, item_rows(user, items), meta)
        done = checkpoint.next_index
        if done % 25 == 0 or done == total:
            accepted = sum(entry["meta"]["llm_used"] for entry in checkpoint.journal_entries())
            print(f"  {done}/{total} users, LLM accepted for {accepted}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "results"))
    parser.add_argument("--checkpoint-dir", default=None, help="default: <output-dir>/checkpoints")
    parser.add_argument("--e1-users", type=int, default=2000, help="E1 sample the subset is drawn from")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-users", type=int, default=None, help="only the first N users (resume checks)")
    parser.add_argument("--deadline-hours", type=float, default=36.0,
                        help="after this many hours from the E2 start, users still blocked by network/quota "
                             "errors are finalized with the deterministic fallback")
    parser.add_argument("--max-wait", type=float, default=900.0, help="longest pause between tries, s")
    args = parser.parse_args()

    # Experiment budget only: the store's daily rerank cap would stop the run at 200 calls.
    os.environ.setdefault("LLM_RERANK_RPD", "1000")
    from app.config import get_settings
    from app.llm.base import Purpose
    from app.llm.factory import LLMClientFactory
    from app.llm.decorators import LLMClientDecorator

    class FenceStrippingClient(LLMClientDecorator):
        def complete(self, system: str, user: str) -> str:
            return strip_fence(self.inner.complete(system, user))

    llm = RecordingClient(FenceStrippingClient(LLMClientFactory(get_settings().llm).build(Purpose.RERANK)))
    print(f"LLM: {get_settings().llm.provider} / {llm.model}", flush=True)

    data = Path(args.data)
    train, _, test, products, profiles, users = load_data(data, args.seed, args.e1_users)
    users = sorted(np.random.default_rng(args.seed).choice(users, size=min(args.users, len(users)), replace=False).tolist(), key=str)
    if args.limit_users:
        users = users[:args.limit_users]
    test_users = test.loc[test.user_id.isin(users)].merge(profiles[["user_id", "allergen_groups", "pet_species"]],
                                                          on="user_id", how="left")
    pet_species = test_users.pet_species.map(SPECIES)
    item_species = test_users[["parent_asin"]].merge(products[["parent_asin", "species"]], on="parent_asin",
                                                     how="left").species.to_numpy()
    groups = {"Усі користувачі": test_users.user_id.notna(),
              "Вид товару збігається з видом тварини": pet_species.notna() & (pet_species.to_numpy() == item_species)}
    print(f"users={len(users)}; " + ", ".join(f"{name}: {int(mask.sum())}" for name, mask in groups.items()), flush=True)

    output = Path(args.output_dir)
    (output / "recs").mkdir(parents=True, exist_ok=True)
    checkpoints = Path(args.checkpoint_dir) if args.checkpoint_dir else output / "checkpoints"
    base_params = {"script": "run_e2_llm", "e1_users": args.e1_users, "n_users": args.users, "seed": args.seed,
                   "limit_users": args.limit_users, "catalog_items": int(len(products)),
                   "provider": get_settings().llm.provider, "model": llm.model, "temperature": 0}
    passes = []
    try:
        for name, use_llm in (("Без LLM-переранжування", False), ("З LLM-переранжуванням", True)):
            task = "e2_llm" if use_llm else "e2_no_llm"
            passes.append((name, use_llm, TaskCheckpoint(checkpoints / task, task, users,
                                                         {**base_params, "use_llm": use_llm},
                                                         columns=E2_COLUMNS, fmt="jsonl")))
    except CheckpointMismatch as exc:
        print(f"STOP: {exc}", flush=True)
        sys.exit(MISMATCH_EXIT_CODE)
    # The deadline counts from the first start of E2 (kept in the first pass's progress.json).
    e2_started = datetime.fromisoformat(passes[0][2].progress["first_started_at"]).timestamp()
    deadline_at = e2_started + args.deadline_hours * 3600
    print(f"E2 started {passes[0][2].progress['first_started_at']}; network/quota deadline "
          f"{datetime.fromtimestamp(deadline_at):%Y-%m-%d %H:%M} ({args.deadline_hours:g} h)", flush=True)

    pipeline = None
    if not all(checkpoint.complete for *_, checkpoint in passes):
        started = time.perf_counter()
        install_fast_helpers()
        embedder = ProductEmbedder(cache_path=data / "product_embeddings.npy")
        extend_embedding_cache(embedder, products)
        pipeline = RecommendationPipeline(train, products, profiles, llm_client=llm, product_embedder=embedder,
                                          build_rag_index=False)
        pipeline._product_embeddings()
        pipeline.rag_index = rag_index(pipeline, data / "rag_index.pkl")
        for *_, checkpoint in passes:
            if not checkpoint.complete:
                checkpoint.record_setup(time.perf_counter() - started)

    rows = []
    for name, use_llm, checkpoint in passes:
        if not checkpoint.complete:
            run_pass(pipeline, checkpoint, use_llm, deadline_at if use_llm else None, max_wait_s=args.max_wait)
        recs = checkpoint.rows()
        metas = checkpoint.metas()
        per_user = metas.drop(columns=["requests"])
        timing = checkpoint.timing()
        stem = f"E2_{'llm' if use_llm else 'no_llm'}_{args.users}_{args.seed}"
        outputs = [output / "recs" / f"{stem}.parquet", output / "recs" / f"{stem}_per_user.csv",
                   output / "recs" / f"{stem}.time.json"]
        atomic_write_parquet(recs, outputs[0])
        atomic_write_csv(per_user, outputs[1], index=False, encoding="utf-8-sig")
        atomic_write_json(outputs[2], {"model": name, "run_s": timing["compute_s"], **timing})
        if use_llm:
            requests = pd.DataFrame([request for value in metas.requests for request in value])
            outputs.append(output / "recs" / f"E2_llm_requests_{args.users}_{args.seed}.csv")
            atomic_write_csv(requests, outputs[-1], index=False, encoding="utf-8-sig")
        print(f"  {name}: {timing['compute_s']:.0f}s of computation, {timing['wait_s']:.0f}s waiting, "
              f"{timing['resumes']} resumes", flush=True)
        scored = recs.merge(products[["parent_asin", "ingredients_text", "categories"]], on="parent_asin", how="left")
        for group, mask in groups.items():
            group_users = test_users.loc[mask]
            ids = set(group_users.user_id)
            result = evaluate(scored.loc[scored.user_id.isin(ids)], group_users, k=10,
                              output_path=output / "_scratch.csv").iloc[0]
            group_stats = per_user.loc[per_user.user_id.isin(ids)]
            rows.append({"Підвибірка": group, "Користувачів": len(ids), "Модель": name,
                         **{key: float(result[key]) for key in METRICS},
                         "Алергічних користувачів": int(result["allergic_users"]),
                         "LLM success": float(group_stats.llm_used.mean()),
                         "Latency, s": float(group_stats.latency_s.median())})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
        checkpoint.outputs = outputs

    table = pd.DataFrame(rows)
    table_path = output / f"E2_llm_{args.users}.csv"
    atomic_write_csv(table, table_path, index=False, encoding="utf-8-sig")
    (output / "_scratch.csv").unlink(missing_ok=True)
    for *_, checkpoint in passes:
        checkpoint.finish([*checkpoint.outputs, table_path])
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
