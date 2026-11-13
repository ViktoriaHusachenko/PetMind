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
from run_e1 import METRICS, SPECIES, FastCandidates, _cached_composition  # noqa: E402


def strip_fence(text: str) -> str:
    """Gemini 3.5 Flash-Lite wraps the JSON in a ```json block; the core accepts bare JSON only."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else ""
        text = text.rsplit("```", 1)[0]
    return text.strip()


def rag_index(pipeline: RecommendationPipeline, path: Path) -> RAGIndex:
    index = RAGIndex(embedder=Embedder())
    if path.exists():
        index.store = pickle.loads(path.read_bytes())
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
                         "rank": rank, "is_safe": item.safe_badge, "llm_used": item.llm_used})
        if number % 25 == 0:
            done = sum(row["llm_used"] for row in per_user)
            print(f"  {number}/{len(users)} users, LLM accepted for {done}", flush=True)
    return (pd.DataFrame(rows, columns=["user_id", "parent_asin", "score", "rank", "is_safe", "llm_used"]),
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

    llm = FenceStrippingClient(LLMClientFactory(get_settings().llm).build(Purpose.RERANK))
    print(f"LLM: {get_settings().llm.provider} / {llm.model}", flush=True)

    data = Path(args.data)
    train, test = pd.read_parquet(data / "train.parquet"), pd.read_parquet(data / "test.parquet")
    products, profiles = pd.read_parquet(data / "products.parquet"), pd.read_parquet(data / "profiles.parquet")
    products = products.loc[products.parent_asin.isin(set(train.parent_asin) | set(test.parent_asin))].reset_index(drop=True)
    products["categories"] = products.categories.map(lambda value: list(value) if value is not None else [])
    profiles["allergen_groups"] = profiles.allergen_groups.map(lambda value: list(value) if value is not None else [])
    users = sorted(set(test.user_id) & set(train.user_id), key=str)
    users = sorted(np.random.default_rng(args.seed).choice(users, size=min(args.e1_users, len(users)), replace=False).tolist(), key=str)
    users = sorted(np.random.default_rng(args.seed).choice(users, size=min(args.users, len(users)), replace=False).tolist(), key=str)
    test_users = test.loc[test.user_id.isin(users)].merge(profiles[["user_id", "allergen_groups", "pet_species"]],
                                                          on="user_id", how="left")
    pet_species = test_users.pet_species.map(SPECIES)
    item_species = test_users[["parent_asin"]].merge(products[["parent_asin", "species"]], on="parent_asin",
                                                     how="left").species.to_numpy()
    groups = {"Усі користувачі": test_users.user_id.notna(),
              "Вид товару збігається з видом тварини": pet_species.notna() & (pet_species.to_numpy() == item_species)}
    print(f"users={len(users)}; " + ", ".join(f"{name}: {int(mask.sum())}" for name, mask in groups.items()), flush=True)

    core_pipeline.generate_candidates = FastCandidates()
    core_pipeline.composition_score = _cached_composition()
    embedder = ProductEmbedder(cache_path=data / "product_embeddings.npy")
    pipeline = RecommendationPipeline(train, products, profiles, llm_client=llm, product_embedder=embedder,
                                      build_rag_index=False)
    pipeline._product_embeddings()
    pipeline.rag_index = rag_index(pipeline, data / "rag_index.pkl")

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, use_llm in (("Без LLM-переранжування", False), ("З LLM-переранжуванням", True)):
        started = time.perf_counter()
        recs, per_user = recommend(pipeline, users, use_llm, attempts=args.llm_attempts if use_llm else 1,
                                   wait_s=args.llm_wait)
        print(f"  {name}: {time.perf_counter() - started:.0f}s", flush=True)
        recs = recs.merge(products[["parent_asin", "ingredients_text", "categories"]], on="parent_asin", how="left")
        for group, mask in groups.items():
            group_users = test_users.loc[mask]
            ids = set(group_users.user_id)
            result = evaluate(recs.loc[recs.user_id.isin(ids)], group_users, k=10,
                              output_path=output / "_scratch.csv").iloc[0]
            group_stats = per_user.loc[per_user.user_id.isin(ids)]
            rows.append({"Підвибірка": group, "Користувачів": len(ids), "Модель": name,
                         **{key: float(result[key]) for key in METRICS},
                         "LLM success": float(group_stats.llm_used.mean()),
                         "Latency, s": float(group_stats.latency_s.median())})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(output / f"E2_llm_{args.users}.csv", index=False, encoding="utf-8-sig")
    (output / "_scratch.csv").unlink(missing_ok=True)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
