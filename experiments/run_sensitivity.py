"""Sensitivity of the proposed method (no LLM) to the time-decay half-life T½ and to the weights γ1, γ2.

Same data, the same 2 000 users (seed 42), K = 10 and the same fast numerically identical helpers as
experiments/run_e1.py; the core defaults (PipelineOptions) are not changed — a configuration only
overrides the options given on the command line.

Recommendation lists depend only on train.parquet and the options, not on the evaluation split, so one
run per configuration is scored on both the validation split (penultimate interaction, val.parquet) and
the test split (last interaction, test.parquet).

    python experiments/run_sensitivity.py run --name t90_default
    python experiments/run_sensitivity.py run --name t30 --t-half 30
    python experiments/run_sensitivity.py run --name g70_30 --gamma1 0.7 --gamma2 0.3
    python experiments/run_sensitivity.py summarize
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_e1  # noqa: E402  (adds src/ to sys.path)
from run_e1 import (ROOT, checkpointed_recs, extend_embedding_cache, install_fast_helpers, load_data,  # noqa: E402
                    task_params)
from checkpoint import atomic_write_csv, atomic_write_json, atomic_write_parquet  # noqa: E402

import petmind.pipeline as core_pipeline  # noqa: E402
from petmind.evaluate import evaluate  # noqa: E402
from petmind.pipeline import PipelineOptions, RecommendationPipeline  # noqa: E402
from petmind.profiles import ProductEmbedder  # noqa: E402

BASELINE = "t90_default"
K = 10
# (name, series, T½, γ1, γ2): None keeps the PipelineOptions default.
CONFIGS = (
    ("t30", "A: T½", 30.0, None, None),
    (BASELINE, "A+B: поточна", None, None, None),
    ("t180", "A: T½", 180.0, None, None),
    ("g70_30", "B: γ", None, 0.7, 0.3),
    ("g50_50", "B: γ", None, 0.5, 0.5),
    ("g30_70", "B: γ", None, 0.3, 0.7),
)


def _load(data: Path, n_users: int, seed: int):
    # Exactly the data, catalog (train ∪ val ∪ test) and user sample of run_e1.py.
    train, val, test, products, profiles, users = load_data(data, seed, n_users)
    return train, {"validation": val, "test": test}, products, profiles, users


def _options(t_half: float | None, gamma1: float | None, gamma2: float | None) -> PipelineOptions:
    overrides: dict[str, Any] = {}
    if t_half is not None:
        overrides["time_decay_half_life_days"] = t_half
    if gamma1 is not None:
        overrides["gamma1"] = gamma1
    if gamma2 is not None:
        overrides["gamma2"] = gamma2
    return PipelineOptions(**overrides)


def run(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train, _, products, profiles, users = _load(Path(args.data), args.users, args.seed)
    if args.limit_users:
        users = users[:args.limit_users]
    options = _options(args.t_half, args.gamma1, args.gamma2)
    print(f"{args.name}: users={len(users)} options={options}", flush=True)
    install_fast_helpers()

    def setup() -> RecommendationPipeline:
        embedder = ProductEmbedder(cache_path=Path(args.data) / "product_embeddings.npy")
        extend_embedding_cache(embedder, products)
        pipeline = RecommendationPipeline(train, products, profiles, llm_client=None, product_embedder=embedder,
                                          build_rag_index=False)
        pipeline._product_embeddings()
        return pipeline

    path = out / f"{args.name}_{args.users}_{args.seed}.parquet"
    if path.exists():
        print(f"{path.name} already exists", flush=True)
        return
    total = options.gamma1 + options.gamma2

    def write(recs: pd.DataFrame, timing: dict[str, Any]) -> None:
        atomic_write_parquet(recs, path)
        # recommend_s is computation only (no downtime); wall_s spans resumes after failures.
        setup_s = next((value for value in timing["setup_s"] if value is not None), 0.0)
        meta = {"name": args.name, "t_half_days": options.time_decay_half_life_days,
                "gamma1": options.gamma1, "gamma2": options.gamma2,
                "gamma1_effective": options.gamma1 / total, "gamma2_effective": options.gamma2 / total,
                "users": len(users), "seed": args.seed, "setup_s": setup_s, "recommend_s": timing["compute_s"],
                **{key: value for key, value in timing.items() if key not in ("compute_s", "setup_s")},
                "setup_s_runs": timing["setup_s"]}
        atomic_write_json(path.with_suffix(".json"), meta)
        print(json.dumps(meta), flush=True)

    checkpointed_recs(Path(args.checkpoint_dir) / f"sens_{args.name}", f"sens_{args.name}", users,
                      task_params("run_sensitivity", args.name, options, args, products), setup, options,
                      [path, path.with_suffix(".json")], write)


def _per_user_ndcg(recs: pd.DataFrame, truth: pd.DataFrame, users: list[Any]) -> np.ndarray:
    """NDCG@K per user, same definition as petmind.evaluate (one held-out item per user)."""
    relevant = truth.groupby("user_id")["parent_asin"].agg(set).to_dict()
    ordered = recs.sort_values(["user_id", "rank"], kind="stable").drop_duplicates(["user_id", "parent_asin"])
    lists = {user: group.parent_asin.head(K).tolist() for user, group in ordered.groupby("user_id", sort=False)}
    values = []
    for user in users:
        rel = relevant[user]
        dcg = sum(1.0 / math.log2(pos + 2) for pos, item in enumerate(lists.get(user, [])) if item in rel)
        idcg = sum(1.0 / math.log2(pos + 2) for pos in range(min(len(rel), K)))
        values.append(dcg / idcg if idcg else 0.0)
    return np.array(values)


def summarize(args: argparse.Namespace) -> None:
    out = Path(args.output_dir)
    _, splits, products, profiles, users = _load(Path(args.data), args.users, args.seed)
    rows, per_user = [], {}
    for split_name, split in splits.items():
        truth = split.loc[split.user_id.isin(users)].merge(profiles[["user_id", "allergen_groups"]], on="user_id", how="left")
        split_users = sorted(truth.user_id.unique().tolist(), key=str)
        for name, series, *_ in CONFIGS:
            path = out / f"{name}_{args.users}_{args.seed}.parquet"
            if not path.exists():
                print(f"missing: {path.name}", flush=True)
                continue
            meta = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
            recs = pd.read_parquet(path).merge(products[["parent_asin", "ingredients_text", "categories"]],
                                               on="parent_asin", how="left")
            result = evaluate(recs, truth, k=K, output_path=out / "_scratch.csv").iloc[0]
            ndcg = _per_user_ndcg(recs, truth, split_users)
            assert abs(ndcg.mean() - result["NDCG@K"]) < 1e-12, (name, split_name)
            per_user[(split_name, name)] = ndcg
            rows.append({"Вибірка": split_name, "Серія": series, "Конфігурація": name,
                         "T½, діб": meta["t_half_days"],
                         "γ1": round(meta["gamma1_effective"], 3), "γ2": round(meta["gamma2_effective"], 3),
                         "Користувачів": int(result["users"]),
                         "NDCG@10": float(result["NDCG@K"]), "HR@10, %": 100 * float(result["HR@K"]),
                         "Recall@10": float(result["Recall@K"]),
                         "Влучань": int(round(float(result["HR@K"]) * int(result["users"]))),
                         "Safety@10, %": 100 * float(result["Safety@K"]),
                         "Safety@10_strict, %": 100 * float(result["Safety@K_strict"]),
                         "Unknown@10, %": 100 * float(result["Unknown@K"]),
                         "Порожніх списків, %": 100 * float(result["EmptyList@K"]),
                         "Коротких списків (< 10), %": 100 * float(result["ShortList@K"]),
                         "Coverage, %": 100 * float(result["Coverage"]),
                         "Diversity": float(result["Diversity"]),
                         "Час рекомендацій, с": round(meta["recommend_s"], 1),
                         "с/користувача": round(meta["recommend_s"] / meta["users"], 3),
                         "Час загалом, с": round(meta["setup_s"] + meta["recommend_s"], 1)})
    for row in rows:
        base = per_user.get((row["Вибірка"], BASELINE))
        own = per_user[(row["Вибірка"], row["Конфігурація"])]
        if row["Конфігурація"] == BASELINE or base is None:
            row["Wilcoxon p (NDCG@10 vs поточна)"] = None
            row["Wilcoxon p, точний"] = None
            row["Користувачів зі зміною NDCG"] = 0
            row["Покращ./погірш."] = ""
            continue
        diff = own - base
        changed = int(np.count_nonzero(diff))
        row["Користувачів зі зміною NDCG"] = changed
        row["Покращ./погірш."] = f"{int((diff > 0).sum())}/{int((diff < 0).sum())}"
        # Same test as subsection 4.3: two-sided Wilcoxon signed-rank test on paired per-user NDCG@10
        # (scipy default; zero differences dropped). With few non-zero pairs the exact p is also given.
        row["Wilcoxon p (NDCG@10 vs поточна)"] = float(wilcoxon(own, base).pvalue) if changed else 1.0
        row["Wilcoxon p, точний"] = float(wilcoxon(own, base, method="exact").pvalue) if changed else 1.0
    (out / "_scratch.csv").unlink(missing_ok=True)
    table = pd.DataFrame(rows)
    atomic_write_csv(table, Path(args.summary_csv), index=False, encoding="utf-8-sig")
    atomic_write_csv(pd.DataFrame({f"{split}|{name}": values for (split, name), values in per_user.items()
                                   if len(values) == len(users)}).assign(user_id=users),
                     out / "per_user_ndcg.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=("run", "summarize"))
    parser.add_argument("--name", default=BASELINE)
    parser.add_argument("--t-half", type=float, default=None, help="time-decay half-life, days (default: core 90)")
    parser.add_argument("--gamma1", type=float, default=None, help="γ1 (default: core 0.4)")
    parser.add_argument("--gamma2", type=float, default=None, help="γ2 (default: core 0.3)")
    parser.add_argument("--data", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--output-dir", default=str(ROOT / "experiments" / "results" / "sensitivity"))
    parser.add_argument("--users", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint-dir", default=str(ROOT / "experiments" / "results" / "checkpoints"))
    parser.add_argument("--summary-csv", default=str(ROOT / "experiments" / "results" / "sensitivity_t_half_gamma.csv"))
    parser.add_argument("--limit-users", type=int, default=None, help="only the first N users (resume checks)")
    args = parser.parse_args()
    run(args) if args.command == "run" else summarize(args)


if __name__ == "__main__":
    main()
