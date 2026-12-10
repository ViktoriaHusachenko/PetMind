"""Experiment E1: proposed method vs. baselines on Amazon Reviews 2023 Pet Supplies (NDCG@10 etc.).

Uses data/processed/*.parquet from prepare_amazon.py. The recommendation pipeline is the
unchanged petmind core; two pure functions are swapped for numerically identical fast
versions so that thousands of users finish in reasonable time:

* candidate generation — the core rebuilds a dense item×item cosine matrix for every user;
  here the same similarities are computed from one sparse matrix (``--self-check`` verifies
  identical output against the core function on synthetic data);
* composition scoring — memoised, because it depends only on the product and the profile.

Besides the whole sample, every model is also scored on subsets (``E1_subsets.csv``): users
whose pet species is known, users whose held-out item has the same species as the pet, and
users with 3–5 or 6+ training purchases. Only held-out items of the pet's species can pass the
core species filter, so that subset shows quality without the items the method is designed
never to recommend. Recommendation lists are
kept in ``results/recs`` so the subsets can be recomputed without refitting.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import petmind.pipeline as core_pipeline  # noqa: E402
from petmind.baselines import BPRRecommender, ContentBased, ImplicitALS, ItemBasedCF, Popularity  # noqa: E402
from petmind.candidates import generate_candidates as core_generate_candidates  # noqa: E402
from petmind.composition import DEFAULT_UNKNOWN_COMPOSITION_POLICY  # noqa: E402
from petmind.evaluate import evaluate  # noqa: E402
from petmind.pipeline import PipelineOptions, RecommendationPipeline  # noqa: E402
from petmind.profiles import ProductEmbedder  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from checkpoint import (MISMATCH_EXIT_CODE, CheckpointMismatch, TaskCheckpoint, atomic_write_csv,  # noqa: E402
                        atomic_write_json, atomic_write_parquet)

METRICS = ("Precision@K", "Recall@K", "NDCG@K", "HR@K", "Safety@K", "Safety@K_strict", "Unknown@K",
           "Safety@K_allergic", "Safety@K_strict_allergic", "Unknown@K_allergic", "EmptyList@K", "ShortList@K", "MeanListLength", "Coverage", "Diversity")
MAIN = "Запропонований метод (без LLM-переранжування)"
# Table 4.7 ablations: λ = 0 (no time decay), γ2 = 0 with the safety filter kept, μ = 1 (no MMR).
ABLATIONS = (("λ = 0 (без часового згасання)", {"time_decay_half_life_days": None}),
             ("γ2 = 0 з фільтром", {"gamma2": 0.0}),
             ("μ = 1 (без MMR)", {"use_mmr": False}))
SPECIES = {"cats": "cat", "cat": "cat", "dogs": "dog", "dog": "dog"}
# Checkpoint directory (queue job) of every pipeline variant.
TASK_IDS = {MAIN: "e1_main", ABLATIONS[0][0]: "e1_lambda0", ABLATIONS[1][0]: "e1_gamma2_0", ABLATIONS[2][0]: "e1_mu1"}
REC_COLUMNS = ["user_id", "parent_asin", "score", "rank", "is_safe", "llm_used"]


class FastCandidates:
    """Same result as petmind.candidates.generate_candidates for a fixed interaction table."""

    def __init__(self) -> None:
        self._key: int | None = None

    def _prepare(self, interactions: pd.DataFrame) -> None:
        column = "item_id" if "item_id" in interactions else "parent_asin"
        users = pd.Index(interactions.user_id.unique())
        items = pd.Index(interactions[column].unique())
        pairs = interactions[["user_id", column]].drop_duplicates()
        matrix = csr_matrix((np.ones(len(pairs)), (users.get_indexer(pairs.user_id), items.get_indexer(pairs[column]))),
                            shape=(len(users), len(items)))
        norms = np.sqrt(np.asarray(matrix.power(2).sum(axis=0)).ravel())
        self.matrix_t = matrix.T.tocsr()
        self.norms = norms
        self.positions = {item: index for index, item in enumerate(items)}
        self.column = column
        self.histories = {user: group for user, group in interactions.groupby("user_id", sort=False)}
        self._key = self._fingerprint(interactions)

    @staticmethod
    def _fingerprint(interactions: pd.DataFrame) -> tuple:
        # The core passes a fresh renamed copy of the same table on every call, so id() never
        # matches; this cheap fingerprint identifies the (unchanged) table instead.
        column = "item_id" if "item_id" in interactions else "parent_asin"
        if interactions.empty:
            return (0, column)
        first, last = interactions.iloc[0], interactions.iloc[-1]
        stamp = float(pd.to_numeric(interactions["timestamp"], errors="coerce").sum()) if "timestamp" in interactions else 0.0
        return (len(interactions), column, first["user_id"], first[column], last["user_id"], last[column], stamp)

    def _cf(self, candidate_ids: list[Any], weights: dict[Any, float]) -> np.ndarray:
        seen = [(self.positions[item], weight) for item, weight in weights.items() if item in self.positions]
        denominator = sum(weight for _, weight in seen)
        if not seen or denominator <= 0:
            return np.zeros(len(candidate_ids))
        seen_pos = np.array([position for position, _ in seen])
        seen_w = np.array([weight for _, weight in seen])
        co = (self.matrix_t @ self.matrix_t[seen_pos].T).toarray()  # items × seen co-occurrence counts
        with np.errstate(divide="ignore", invalid="ignore"):
            similarity = co / np.outer(self.norms, self.norms[seen_pos])
        similarity = np.nan_to_num(similarity)
        scores_all = similarity @ seen_w / denominator
        return np.array([scores_all[self.positions[item]] if item in self.positions else 0.0 for item in candidate_ids])

    def __call__(self, user_id, interactions, candidate_items, item_embeddings, user_embedding, *, safe=None,
                 beta=0.5, top_n=50, time_decay_half_life_days=None, **unused) -> pd.DataFrame:
        if unused.get("purchases") is not None:
            raise NotImplementedError("purchases are not used by the pipeline")
        if self._key != self._fingerprint(interactions):
            self._prepare(interactions)
        history = self.histories.get(user_id, interactions.iloc[0:0])
        candidate_ids = (candidate_items["item_id" if "item_id" in candidate_items else "parent_asin"].tolist()
                         if isinstance(candidate_items, pd.DataFrame) else list(candidate_items))
        candidate_ids = list(dict.fromkeys(candidate_ids))
        candidate_ids = [item for item in candidate_ids
                         if bool(safe(item) if callable(safe) else safe.get(item, False) if safe is not None else False)]
        reference = float(pd.to_numeric(history.timestamp, errors="coerce").max()) if "timestamp" in history and not history.empty else None
        weights: dict[Any, float] = {}
        for row in history.to_dict("records"):  # same accumulation order and decay as the core
            value = row.get("weight", row.get("rating", 1.0))
            try:
                weights[row[self.column]] = weights.get(row[self.column], 0.0) + max(0.0, float(value))
            except (TypeError, ValueError):
                weights[row[self.column]] = weights.get(row[self.column], 0.0) + 1.0
            if time_decay_half_life_days is not None and reference is not None and row.get("timestamp") is not None:
                age = max(0.0, reference - float(row["timestamp"]))
                weights[row[self.column]] *= 0.5 ** (age / time_decay_half_life_days)
        effective_beta = beta if len(set(history[self.column])) >= 3 else 0.0
        if not candidate_ids:
            return pd.DataFrame(columns=["item_id", "s_cf", "s_content", "s_cand", "safe"])
        user = np.asarray(user_embedding, dtype=float).ravel()
        user_norm = np.linalg.norm(user)
        content = np.zeros(len(candidate_ids))
        for index, item in enumerate(candidate_ids):
            vector = item_embeddings.get(item)
            if vector is not None:
                vector = np.asarray(vector, dtype=float).ravel()
                denominator = np.linalg.norm(vector) * user_norm
                if vector.shape == user.shape and denominator > 0:
                    content[index] = float(vector @ user / denominator)
        cf = self._cf(candidate_ids, weights)
        minmax = core_pipeline_minmax
        result = pd.DataFrame({"item_id": candidate_ids, "s_cf": cf, "s_content": content, "safe": True})
        result["s_cand"] = effective_beta * minmax(cf) + (1.0 - effective_beta) * minmax(content)
        result = result.sort_values(["s_cand", "item_id"], ascending=[False, True],
                                    key=lambda col: col.map(str) if col.name == "item_id" else col, kind="stable")
        return result.head(top_n).reset_index(drop=True)[["item_id", "s_cf", "s_content", "s_cand", "safe"]]


from petmind.candidates import _minmax as core_pipeline_minmax  # noqa: E402
import petmind.rerank as core_rerank  # noqa: E402


def fast_cosine_similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """sklearn.metrics.pairwise.cosine_similarity for dense float rows, without input validation.

    Same arithmetic as sklearn (row norms via einsum, zero norms left as 1, then a dot product), so
    the result is bit-identical; MMR in the core calls it ~1 500 times per user.
    """
    def normalize(matrix: np.ndarray) -> np.ndarray:
        matrix = np.asarray(matrix, dtype=np.float64)
        norms = np.sqrt(np.einsum("ij,ij->i", matrix, matrix))
        norms[norms == 0.0] = 1.0
        return matrix / norms[:, np.newaxis]
    return normalize(left) @ normalize(right).T


def install_fast_helpers() -> None:
    """Swap the slow pure helpers of the core for the numerically identical fast versions."""
    core_pipeline.generate_candidates = FastCandidates()
    core_pipeline.composition_score = _cached_composition()
    core_rerank.cosine_similarity = fast_cosine_similarity


def _cached_composition():
    original = core_pipeline.composition_score

    @functools.lru_cache(maxsize=2_000_000)
    def cached(text, allergens, nutrients, moisture, species, eta, decay, policy):
        return original(text, allergens=list(allergens), nutrients=dict(nutrients) if nutrients is not None else None,
                        moisture=moisture, species=species, eta=eta, decay=decay,
                        unknown_composition_policy=policy)

    def wrapper(text, *, allergens=(), nutrients=None, moisture=None, species=None, eta=0.5, decay=0.85,
                unknown_composition_policy=DEFAULT_UNKNOWN_COMPOSITION_POLICY):
        key_nutrients = tuple(sorted(nutrients.items())) if nutrients is not None else None
        return cached(text, tuple(allergens), key_nutrients, moisture, species, eta, decay, unknown_composition_policy)

    return wrapper


def self_check() -> None:
    from petmind.data_prep import generate_synthetic_data
    reviews, _, _ = generate_synthetic_data(n_users=30, n_items=25, interactions_per_user=7)
    interactions = reviews.rename(columns={"parent_asin": "item_id"})
    rng = np.random.default_rng(0)
    items = interactions.item_id.unique().tolist() + ["unseen_item"]
    embeddings = {item: rng.normal(size=8) for item in items[:-3]}
    fast = FastCandidates()
    for user in interactions.user_id.unique()[:10]:
        vector = rng.normal(size=8)
        for half_life in (None, 30.0):
            args = (user, interactions, items, embeddings, vector)
            kwargs = dict(safe={item: True for item in items}, beta=0.5, top_n=12, time_decay_half_life_days=half_life)
            expected, actual = core_generate_candidates(*args, **kwargs), fast(*args, **kwargs)
            assert expected.item_id.tolist() == actual.item_id.tolist(), (user, half_life)
            assert np.allclose(expected[["s_cf", "s_content", "s_cand"]], actual[["s_cf", "s_content", "s_cand"]])
    print("self-check: fast candidate generation matches the core function")
    from sklearn.metrics.pairwise import cosine_similarity
    vectors = np.vstack([rng.normal(size=(200, 384)), np.zeros((1, 384))])
    for left in range(0, 201, 7):
        for right in range(0, 201, 11):
            a, b = vectors[left:left + 1], vectors[right:right + 1]
            assert np.array_equal(cosine_similarity(a, b), fast_cosine_similarity(a, b)), (left, right)
    print("self-check: fast cosine similarity is bit-identical to sklearn")


def load_data(data: Path, seed: int = 42, n_users: int = 2000):
    """Splits, profiles, the candidate catalog and the evaluated users shared by E1, sensitivity and E2.

    The catalog is every product of the sample (train ∪ val ∪ test, 34 833 items, all of
    products.parquet): a store knows its assortment in advance, only interactions are split by time.
    """
    train, val, test = (pd.read_parquet(data / f"{name}.parquet") for name in ("train", "val", "test"))
    products, profiles = pd.read_parquet(data / "products.parquet"), pd.read_parquet(data / "profiles.parquet")
    sample_items = set(train.parent_asin) | set(val.parent_asin) | set(test.parent_asin)
    products = products.loc[products.parent_asin.isin(sample_items)].reset_index(drop=True)
    # Parquet returns list columns as numpy arrays; the core expects plain lists.
    products["categories"] = products.categories.map(lambda value: list(value) if value is not None else [])
    profiles["allergen_groups"] = profiles.allergen_groups.map(lambda value: list(value) if value is not None else [])
    users = sorted(set(test.user_id) & set(train.user_id), key=str)
    users = sorted(np.random.default_rng(seed).choice(users, size=min(n_users, len(users)), replace=False).tolist(), key=str)
    return train, val, test, products, profiles, users


def extend_embedding_cache(embedder: ProductEmbedder, products: pd.DataFrame) -> None:
    """Reuse cached product vectors and encode only products missing from the cache (same model).

    ProductEmbedder accepts a cache only for the exact item order and document fingerprints, so the
    order/fingerprints are taken from the embedder itself and the merged cache is written back.
    """
    captured = {}

    class Probe(ProductEmbedder):
        def _read_cache(self, item_ids, fingerprints):
            captured.update(item_ids=item_ids, fingerprints=fingerprints)
            raise StopIteration

    try:
        Probe(model_name=embedder.model_name, cache_path=None).embed_products(products)
    except StopIteration:
        pass
    if embedder._read_cache(captured["item_ids"], captured["fingerprints"]) is not None:
        return
    manifest_path = embedder.cache_path.with_suffix(".json")
    old_vectors, old = None, {}
    if embedder.cache_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("model_name") == embedder.model_name:
            old_vectors = np.load(embedder.cache_path, allow_pickle=False)
            old = {(item, fp): index for index, (item, fp) in enumerate(zip(manifest["item_ids"], manifest["fingerprints"]))}
    keys = list(zip(map(str, captured["item_ids"]), captured["fingerprints"]))
    missing = [index for index, key in enumerate(keys) if key not in old]
    started = time.perf_counter()
    fresh = ProductEmbedder(model_name=embedder.model_name, cache_path=None, model=embedder._get_model()).embed_products(
        products.set_index(products.parent_asin.astype(str)).loc[[keys[index][0] for index in missing]].reset_index(drop=True))
    vectors = np.zeros((len(keys), old_vectors.shape[1] if old_vectors is not None else 384), dtype=np.float32)
    for index, key in enumerate(keys):
        vectors[index] = old_vectors[old[key]] if key in old else fresh[captured["item_ids"][index]]
    embedder._write_cache(captured["item_ids"], captured["fingerprints"], vectors)
    print(f"  embedding cache: reused {len(keys) - len(missing):,}, encoded {len(missing):,} "
          f"in {time.perf_counter() - started:.0f}s", flush=True)


def _user_rows(pipeline: RecommendationPipeline, user: Any, options: PipelineOptions | None,
               use_llm: bool) -> list[dict[str, Any]]:
    return [{"user_id": user, "parent_asin": item.item_id, "score": item.match_percent / 100, "rank": rank,
             "is_safe": item.safe_badge, "llm_used": item.llm_used}
            for rank, item in enumerate(pipeline.recommend(user, use_llm=use_llm, options=options), 1)]


def _pipeline_recs(pipeline: RecommendationPipeline, users: list[Any], options: PipelineOptions | None,
                   use_llm: bool, checkpoint: TaskCheckpoint | None = None) -> pd.DataFrame:
    """Lists of ``users``; with a checkpoint only unfinished users are computed, 25 per part file."""
    if checkpoint is not None:
        pending = checkpoint.pending_users()
        if len(pending) < len(users):
            print(f"  resuming: {len(users) - len(pending)}/{len(users)} users already in checkpoints", flush=True)
        for user in pending:
            started = time.perf_counter()
            rows = _user_rows(pipeline, user, options, use_llm)
            checkpoint.add(user, rows, {"compute_s": time.perf_counter() - started})
        return checkpoint.rows()
    rows = []
    for number, user in enumerate(users, 1):
        rows.extend(_user_rows(pipeline, user, options, use_llm))
        if number % 250 == 0:
            print(f"  {number}/{len(users)} users", flush=True)
    return pd.DataFrame(rows, columns=REC_COLUMNS)


def task_params(script: str, name: str, options: PipelineOptions | None, args: argparse.Namespace,
                products: pd.DataFrame, **extra: Any) -> dict[str, Any]:
    """Everything that defines a task's lists; a checkpoint is resumed only with identical values."""
    return {"script": script, "name": name, "options": dataclasses.asdict(options or PipelineOptions()),
            "n_users": args.users, "seed": args.seed, "limit_users": args.limit_users,
            "catalog_items": int(len(products)), **extra}


def checkpointed_recs(directory: Path, task: str, users: list[Any], params: dict[str, Any], setup,
                      options: PipelineOptions | None, outputs: list[Path], write) -> pd.DataFrame:
    """Build (or resume) one pipeline task; ``write(recs, timing)`` writes its final files atomically."""
    try:
        checkpoint = TaskCheckpoint(directory, task, users, params, columns=REC_COLUMNS)
    except CheckpointMismatch as exc:
        print(f"STOP: {exc}", flush=True)
        sys.exit(MISMATCH_EXIT_CODE)
    if checkpoint.complete:
        print(f"  {task}: all {len(users)} users already in checkpoints; assembling", flush=True)
        pipeline = None
    else:
        started = time.perf_counter()
        pipeline = setup()
        checkpoint.record_setup(time.perf_counter() - started)
    recs = _pipeline_recs(pipeline, users, options, use_llm=False, checkpoint=checkpoint)
    write(recs, checkpoint.timing())
    checkpoint.finish(outputs)
    return recs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "results"))
    parser.add_argument("--users", type=int, default=2000, help="evaluated test users (fixed random sample)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--only", default=None, help="build (and cache) the lists of this one model, then exit;"
                        " a later run without --only reads every cached list and writes the tables")
    parser.add_argument("--tables-only", action="store_true",
                        help="write the tables from the lists that already exist; build nothing")
    parser.add_argument("--checkpoint-dir", default=None, help="default: <output-dir>/checkpoints")
    parser.add_argument("--limit-users", type=int, default=None,
                        help="only the first N users of the sample (resume checks)")
    args = parser.parse_args()
    self_check()
    if args.self_check:
        return

    data = Path(args.data)
    train, _, test, products, profiles, users = load_data(data, args.seed, args.users)
    if args.limit_users:
        users = users[:args.limit_users]
    test_users = test.loc[test.user_id.isin(users)].merge(profiles[["user_id", "allergen_groups", "pet_species"]],
                                                          on="user_id", how="left")
    pet_species = test_users.pet_species.map(SPECIES)
    item_species = test_users[["parent_asin"]].merge(products[["parent_asin", "species"]], on="parent_asin",
                                                     how="left").species.to_numpy()
    groups = {"Усі користувачі": test_users.user_id.notna(), "Вид тварини визначений": pet_species.notna(),
              "Вид товару збігається з видом тварини": pet_species.notna() & (pet_species.to_numpy() == item_species)}
    history_length = test_users.user_id.map(train.groupby("user_id").size())
    groups["Історія 3–5 покупок"] = history_length.between(3, 5)
    groups["Історія 6+ покупок"] = history_length.ge(6)
    print(f"train={len(train):,} test users={len(users):,} products={len(products):,}", flush=True)
    for group, mask in groups.items():
        print(f"  {group}: {int(mask.sum()):,} users", flush=True)

    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    checkpoints = Path(args.checkpoint_dir) if args.checkpoint_dir else output / "checkpoints"

    recs_dir = output / "recs"  # same users and data -> same lists
    recs_dir.mkdir(exist_ok=True)
    subset_rows = []

    def measure(name: str, recs: pd.DataFrame) -> dict[str, Any]:
        recs = recs.merge(products[["parent_asin", "ingredients_text", "categories"]], on="parent_asin", how="left")
        for group, mask in groups.items():
            group_users = test_users.loc[mask]
            result = evaluate(recs.loc[recs.user_id.isin(set(group_users.user_id))], group_users, k=10,
                              output_path=output / "_scratch.csv").iloc[0]
            row = {"Модель": name, **{key: float(result[key]) for key in METRICS},
                   "Алергічних користувачів": int(result["allergic_users"])}
            subset_rows.append({"Підвибірка": group, "Користувачів": int(mask.sum()), **row})
        print(json.dumps(subset_rows[-len(groups)], ensure_ascii=False), flush=True)
        return subset_rows[-len(groups)]

    def recs_path(name: str) -> Path:
        return recs_dir / f"{''.join(ch if ch.isalnum() else '_' for ch in name)}_{args.users}_{args.seed}.parquet"

    def cached_recs(name: str, build) -> pd.DataFrame | None:
        path = recs_path(name)
        if path.exists():
            return pd.read_parquet(path)
        if args.tables_only:
            print(f"  {name}: no lists yet ({path.name}); left out of the tables", flush=True)
            return None
        started = time.perf_counter()
        recs = build()
        recs.to_parquet(path, index=False)
        elapsed = time.perf_counter() - started
        path.with_suffix(".time.json").write_text(json.dumps({"model": name, "build_s": elapsed}, ensure_ascii=False),
                                                  encoding="utf-8")
        print(f"  {name}: {elapsed:.0f}s", flush=True)
        return recs

    def wanted(name: str) -> bool:
        return args.only is None or args.only == name

    rows = []
    for name, model in (("Popularity", Popularity()), ("ItemKNN", ItemBasedCF()), ("ALS", ImplicitALS()),
                        ("BPR", BPRRecommender()), ("Content (TF-IDF)", ContentBased())):
        if not wanted(name):
            continue
        def build(model=model):
            fitted = model.fit(train, products) if isinstance(model, ContentBased) else model.fit(train)
            return fitted.recommend(users, k=10)
        recs = cached_recs(name, build)
        if args.only:
            return
        if recs is None:
            continue
        row = measure(name, recs)
        rows.append({key: value for key, value in row.items() if key not in ("Підвибірка", "Користувачів")})

    install_fast_helpers()

    def setup() -> RecommendationPipeline:
        started = time.perf_counter()
        # RAG passages only enter the LLM prompt (petmind.rerank), so without the LLM the index does
        # not change any score; skipping it saves hours of CPU encoding. Product vectors are cached.
        embedder = ProductEmbedder(cache_path=data / "product_embeddings.npy")
        extend_embedding_cache(embedder, products)
        pipeline = RecommendationPipeline(train, products, profiles, llm_client=None, product_embedder=embedder,
                                          build_rag_index=False)
        pipeline._product_embeddings()
        print(f"  embeddings: {time.perf_counter() - started:.0f}s", flush=True)
        return pipeline

    for name, options in ((MAIN, None), *((label, PipelineOptions(**change)) for label, change in ABLATIONS)):
        if not wanted(name):
            continue
        path = recs_path(name)
        if path.exists() or args.tables_only:
            recs = cached_recs(name, None)
        else:
            def write(recs: pd.DataFrame, timing: dict[str, Any], name=name, path=path) -> None:
                atomic_write_parquet(recs, path)
                atomic_write_json(path.with_suffix(".time.json"),
                                  {"model": name, "build_s": timing["compute_s"], **timing})
                print(f"  {name}: {timing['compute_s']:.0f}s of computation, {timing['resumes']} resumes", flush=True)

            recs = checkpointed_recs(checkpoints / TASK_IDS[name], TASK_IDS[name], users,
                                     task_params("run_e1", name, options, args, products), setup, options,
                                     [path, path.with_suffix(".time.json")], write)
        if args.only:
            return
        if recs is None:
            continue
        row = measure(name, recs)
        rows.append({key: value for key, value in row.items() if key not in ("Підвибірка", "Користувачів")})

    table = pd.DataFrame(rows)
    atomic_write_csv(table, output / "E1_amazon_pet_supplies.csv", index=False, encoding="utf-8-sig")
    atomic_write_csv(pd.DataFrame(subset_rows), output / "E1_subsets.csv", index=False, encoding="utf-8-sig")
    (output / "_scratch.csv").unlink(missing_ok=True)
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
