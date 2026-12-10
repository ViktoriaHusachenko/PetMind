"""Experiment E2: the proposed method with and without LLM rerank on the same users.

A fixed random subset of the E1 test users (default 200 of 2000) is scored twice by the
unchanged core pipeline: ``use_llm=False`` and ``use_llm=True``. The LLM is the application's
rerank client (backend settings and decorators: rate limit, retries, circuit breaker), and the
RAG index covers the whole catalog, so the prompt is the one the store sends. A user counts as
LLM-reranked only when the core accepted the model's JSON; otherwise the core falls back to the
deterministic score and the user is reported in ``LLM success``. Both variants are also scored
on the users whose held-out item has the pet's species (see run_e1.py).

The RAG index is cached in data/processed/rag_index.pkl, LLM answers in the client cache, so a
rerun after a quota error only asks the model again for users that fell back.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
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
            path.write_bytes(pickle.dumps(index.store))
            print(f"  RAG index: +{len(index.store.ids) - before:,} chunks for {len(missing):,} products, "
                  f"{time.perf_counter() - started:.0f}s", flush=True)
    else:
        started = time.perf_counter()
        index.embedder.model = pipeline.product_embedder._get_model()
        index.add_documents(pipeline._rag_documents())
        path.write_bytes(pickle.dumps(index.store))
        print(f"  RAG index: {len(index.store.ids):,} chunks, {time.perf_counter() - started:.0f}s", flush=True)
    index.embedder.model = pipeline.product_embedder._get_model()
    return index


def recommend(pipeline: RecommendationPipeline, users: list, use_llm: bool,
              attempts: int = 1, wait_s: float = 0.0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, per_user = [], []
    for number, user in enumerate(users, 1):
        for attempt in range(attempts):
            started = time.perf_counter()
            if hasattr(pipeline.llm_client, "current_user"):
                pipeline.llm_client.current_user = user
            items = pipeline.recommend(user, use_llm=use_llm)
            # A per-minute quota error makes the core fall back; wait past the circuit-breaker
            # cooldown and ask again so the comparison measures the model, not the free tier.
            if not use_llm or any(item.llm_used for item in items) or attempt == attempts - 1:
                break
            time.sleep(wait_s)
        per_user.append({"user_id": user, "latency_s": time.perf_counter() - started,
                         "llm_used": any(item.llm_used for item in items)})
        for rank, item in enumerate(items, 1):
            rows.append({"user_id": user, "parent_asin": item.item_id, "score": item.match_percent / 100,
                         "rank": rank, "is_safe": item.safe_badge, "llm_used": item.llm_used,
                         "reason": item.reason})
        if number % 25 == 0:
            done = sum(row["llm_used"] for row in per_user)
            print(f"  {number}/{len(users)} users, LLM accepted for {done}", flush=True)
    return (pd.DataFrame(rows, columns=["user_id", "parent_asin", "score", "rank", "is_safe", "llm_used", "reason"]),
            pd.DataFrame(per_user))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "results"))
    parser.add_argument("--e1-users", type=int, default=2000, help="E1 sample the subset is drawn from")
    parser.add_argument("--users", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--llm-attempts", type=int, default=4, help="tries per user when the LLM falls back")
    parser.add_argument("--llm-wait", type=float, default=65.0, help="seconds between tries (> breaker cooldown)")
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
    test_users = test.loc[test.user_id.isin(users)].merge(profiles[["user_id", "allergen_groups", "pet_species"]],
                                                          on="user_id", how="left")
    pet_species = test_users.pet_species.map(SPECIES)
    item_species = test_users[["parent_asin"]].merge(products[["parent_asin", "species"]], on="parent_asin",
                                                     how="left").species.to_numpy()
    groups = {"Усі користувачі": test_users.user_id.notna(),
              "Вид товару збігається з видом тварини": pet_species.notna() & (pet_species.to_numpy() == item_species)}
    print(f"users={len(users)}; " + ", ".join(f"{name}: {int(mask.sum())}" for name, mask in groups.items()), flush=True)

    install_fast_helpers()
    embedder = ProductEmbedder(cache_path=data / "product_embeddings.npy")
    extend_embedding_cache(embedder, products)
    pipeline = RecommendationPipeline(train, products, profiles, llm_client=llm, product_embedder=embedder,
                                      build_rag_index=False)
    pipeline._product_embeddings()
    pipeline.rag_index = rag_index(pipeline, data / "rag_index.pkl")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "recs").mkdir(exist_ok=True)
    rows = []
    for name, use_llm in (("Без LLM-переранжування", False), ("З LLM-переранжуванням", True)):
        started = time.perf_counter()
        llm.records.clear()
        recs, per_user = recommend(pipeline, users, use_llm, attempts=args.llm_attempts if use_llm else 1,
                                   wait_s=args.llm_wait)
        elapsed = time.perf_counter() - started
        if use_llm:
            pd.DataFrame(llm.records).to_csv(output / "recs" / f"E2_llm_requests_{args.users}_{args.seed}.csv",
                                             index=False, encoding="utf-8-sig")
        print(f"  {name}: {elapsed:.0f}s", flush=True)
        # Lists are kept so paired tests (Wilcoxon) can be computed later.
        (output / "recs").mkdir(exist_ok=True)
        stem = f"E2_{'llm' if use_llm else 'no_llm'}_{args.users}_{args.seed}"
        recs.to_parquet(output / "recs" / f"{stem}.parquet", index=False)
        per_user.to_csv(output / "recs" / f"{stem}_per_user.csv", index=False, encoding="utf-8-sig")
        (output / "recs" / f"{stem}.time.json").write_text(json.dumps({"model": name, "run_s": elapsed}), encoding="utf-8")
        recs = recs.merge(products[["parent_asin", "ingredients_text", "categories"]], on="parent_asin", how="left")
        for group, mask in groups.items():
            group_users = test_users.loc[mask]
            ids = set(group_users.user_id)
            result = evaluate(recs.loc[recs.user_id.isin(ids)], group_users, k=10,
                              output_path=output / "_scratch.csv").iloc[0]
            group_stats = per_user.loc[per_user.user_id.isin(ids)]
            rows.append({"Підвибірка": group, "Користувачів": len(ids), "Модель": name,
                         **{key: float(result[key]) for key in METRICS},
                         "Алергічних користувачів": int(result["allergic_users"]),
                         "LLM success": float(group_stats.llm_used.mean()),
                         "Latency, s": float(group_stats.latency_s.median())})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(output / f"E2_llm_{args.users}.csv", index=False, encoding="utf-8-sig")
    (output / "_scratch.csv").unlink(missing_ok=True)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
