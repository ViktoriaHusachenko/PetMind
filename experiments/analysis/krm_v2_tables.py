"""Tables 4.5–4.7 of the thesis for v1 (experiments/results_v1) and v2 (experiments/results).

Reads the saved recommendation lists only (nothing is refitted) and writes
experiments/results/krm_tables_v2.json with, for each version: metrics of every model on all users
and on the subsets, δ of NDCG@10 and paired Wilcoxon tests against each baseline, history groups,
the "species matches" subset with the reasons a user falls outside it, ablations with C_k, and E2.

v1 lists are scored against the v1 profiles (experiments/results_v1/profiles_v1.parquet) with the new
safety measurement (petmind.evaluate.item_safety), next to the Safety@10 reported in v1
(results_v1/E1_amazon_pet_supplies.csv: the method's own is_safe flag / substring search for baselines).
"old_pvalues" reproduces the p-values first written in the thesis (zero_method="zsplit") on v1 lists.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from petmind.evaluate import evaluate  # noqa: E402

DATA = ROOT / "data" / "processed"
METRICS = ("Precision@K", "Recall@K", "NDCG@K", "HR@K", "Safety@K", "Safety@K_strict", "Unknown@K",
           "Safety@K_allergic", "Safety@K_strict_allergic", "Unknown@K_allergic", "allergic_users",
           "EmptyList@K", "ShortList@K", "MeanListLength", "Coverage", "Diversity")
K, USERS, SEED = 10, 2000, 42
SPECIES = {"cats": "cat", "cat": "cat", "dogs": "dog", "dog": "dog"}
BASELINES = ("Popularity", "ItemKNN", "Content (TF-IDF)", "ALS", "BPR")
MAIN = "Запропонований метод (без LLM-переранжування)"
VERSIONS = {
    "v1": {"results": ROOT / "experiments" / "results_v1", "profiles": ROOT / "experiments" / "results_v1" / "profiles_v1.parquet",
           "ablations": {"λ = 0 (без часового згасання)": "Без часового згасання",
                         "γ2 = 0 з фільтром": "Без складу", "μ = 1 (без MMR)": "Без MMR"}},
    "v2": {"results": ROOT / "experiments" / "results", "profiles": DATA / "profiles.parquet",
           "ablations": {"λ = 0 (без часового згасання)": "λ = 0 (без часового згасання)",
                         "γ2 = 0 з фільтром": "γ2 = 0 з фільтром", "μ = 1 (без MMR)": "μ = 1 (без MMR)"}},
}


def stem(name: str) -> str:
    return "".join(ch if ch.isalnum() else "_" for ch in name)


def load_common():
    sys.path.insert(0, str(ROOT / "experiments"))
    from run_e1 import load_data
    train, _, test, products, _, users = load_data(DATA, SEED, USERS)
    return train, test, products, users


def per_user_ndcg(recs: pd.DataFrame, truth: pd.DataFrame, users: list) -> np.ndarray:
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


def paired(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a - b
    changed = int(np.count_nonzero(diff))
    out = {"changed_users": changed, "better": int((diff > 0).sum()), "worse": int((diff < 0).sum())}
    if changed == 0:
        out.update(p_approx=1.0, p_exact=1.0)
    else:
        out.update(p_approx=float(wilcoxon(a, b).pvalue), p_exact=float(wilcoxon(a, b, method="exact").pvalue))
    return out


def analyse(version: str, train, test, products, users) -> dict:
    cfg = VERSIONS[version]
    profiles = pd.read_parquet(cfg["profiles"])
    profiles["allergen_groups"] = profiles.allergen_groups.map(lambda value: list(value) if value is not None else [])
    truth = test.loc[test.user_id.isin(users)].merge(profiles[["user_id", "allergen_groups", "pet_species"]],
                                                     on="user_id", how="left")
    truth = truth.set_index("user_id").loc[users].reset_index()
    pet = truth.pet_species.map(SPECIES)
    item = truth[["parent_asin"]].merge(products[["parent_asin", "species"]], on="parent_asin", how="left").species
    match = (pet.notna() & (pet.to_numpy() == item.to_numpy())).to_numpy()
    history = truth.user_id.map(train.groupby("user_id").size())
    groups = {"all": np.ones(len(users), bool), "species_match": match,
              "history_3_5": history.between(3, 5).to_numpy(), "history_6_plus": history.ge(6).to_numpy()}
    reasons = {"species_match": int(match.sum()), "pet_species_unknown": int(pet.isna().sum()),
               "item_species_differs": int((pet.notna() & item.notna() & (pet.to_numpy() != item.to_numpy())).sum()),
               "item_species_unknown": int((pet.notna() & item.isna()).sum())}
    reasons["outside_subset_total"] = int(len(users) - match.sum())

    models = {name: name for name in (*BASELINES, MAIN)}
    models.update({label: source for label, source in cfg["ablations"].items()})
    rec_dir = cfg["results"] / "recs"
    result: dict = {"users": len(users), "groups": {g: int(m.sum()) for g, m in groups.items()},
                    "group_share": {g: float(m.mean()) for g, m in groups.items()},
                    "species_match_reasons": reasons, "models": {}, "tests": {}, "ablations": {}}
    ndcg: dict[str, np.ndarray] = {}
    for label, source in models.items():
        path = rec_dir / f"{stem(source)}_{USERS}_{SEED}.parquet"
        if not path.exists():
            result["models"][label] = {"missing": str(path)}
            continue
        recs = pd.read_parquet(path).merge(products[["parent_asin", "ingredients_text", "categories"]],
                                           on="parent_asin", how="left")
        ndcg[label] = per_user_ndcg(recs, truth, users)
        rows = {}
        for group, mask in groups.items():
            ids = [user for user, keep in zip(users, mask) if keep]
            row = evaluate(recs.loc[recs.user_id.isin(set(ids))], truth.loc[mask], k=K,
                           output_path=ROOT / "experiments" / "results" / "_scratch.csv").iloc[0]
            rows[group] = {key: float(row[key]) for key in METRICS}
            rows[group]["hits"] = int(round(row["HR@K"] * int(mask.sum())))
            assert abs(ndcg[label][mask].mean() - row["NDCG@K"]) < 1e-12
        time_file = path.with_suffix(".time.json")
        if time_file.exists():
            rows["build_s"] = json.loads(time_file.read_text(encoding="utf-8")).get("build_s")
            rows["s_per_user"] = rows["build_s"] / len(users) if rows["build_s"] else None
        result["models"][label] = rows
    (ROOT / "experiments" / "results" / "_scratch.csv").unlink(missing_ok=True)

    if MAIN in ndcg:
        main = result["models"][MAIN]["all"]["NDCG@K"]
        for base in BASELINES:
            if base in ndcg:
                base_value = result["models"][base]["all"]["NDCG@K"]
                result["tests"][base] = {"delta_percent": (main - base_value) / base_value * 100 if base_value else None,
                                         **paired(ndcg[MAIN], ndcg[base])}
                for group in ("species_match", "history_3_5", "history_6_plus"):
                    mask = groups[group]
                    result["tests"][base][group] = paired(ndcg[MAIN][mask], ndcg[base][mask])
        for label in cfg["ablations"]:
            if label in ndcg:
                entry = {}
                for group in groups:
                    full = result["models"][MAIN][group]["NDCG@K"]
                    minus = result["models"][label][group]["NDCG@K"]
                    entry[group] = {"NDCG": minus, "C_k_percent": (full - minus) / full * 100 if full else None}
                entry["wilcoxon_vs_full"] = paired(ndcg[MAIN], ndcg[label])
                result["ablations"][label] = entry
    if version == "v1":
        reported = pd.read_csv(cfg["results"] / "E1_amazon_pet_supplies.csv", encoding="utf-8-sig")
        result["reported_in_v1"] = reported.to_dict(orient="records")
        if MAIN in ndcg:
            result["old_pvalues"] = {
                base: {"zsplit (as first written)": float(wilcoxon(ndcg[MAIN], ndcg[base], zero_method="zsplit").pvalue),
                       "wilcox, approximate (zeros dropped)": float(wilcoxon(ndcg[MAIN], ndcg[base]).pvalue),
                       "pratt": float(wilcoxon(ndcg[MAIN], ndcg[base], zero_method="pratt").pvalue),
                       "zero_differences": int((ndcg[MAIN] == ndcg[base]).sum())}
                for base in BASELINES if base in ndcg}
    return result


def llm_requests(path: Path) -> dict | None:
    """Item 8: rerank requests of this E2 run only (the recorder logs every call of the run)."""
    if not path.exists():
        return None
    log = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    for column in ("retry", "from_cache", "fenced", "json_valid", "schema_and_ids_valid"):
        log[column] = log[column].astype(str).eq("True")
    answered = log.loc[log.error.eq("")]
    called = answered.loc[~answered.from_cache, "latency_s"].astype(float)
    quota_users = set(log.loc[log.error.str.contains("Quota", na=False), "user_id"])
    return {"answer_latency_median_s": float(called.median()) if len(called) else None,
            "answer_latency_mean_s": float(called.mean()) if len(called) else None,
            "users_with_quota_error": len(quota_users),
            "first_quota_error_request": int(log.index[log.error.str.contains("Quota", na=False)][0]) + 1
            if len(quota_users) else None,"requests": int(len(log)), "first_attempts": int((~log.retry).sum()), "retries": int(log.retry.sum()),
            "served_from_cache": int(log.from_cache.sum()), "errors": int((log.error != "").sum()),
            "error_types": log.loc[log.error != "", "error"].value_counts().to_dict(),
            "answers": int(len(answered)), "wrapped_in_markdown": int(answered.fenced.sum()),
            "valid_json_after_unwrap": int(answered.json_valid.sum()),
            "schema_and_candidate_ids_valid": int(answered.schema_and_ids_valid.sum()),
            "validation_errors": answered.loc[~answered.schema_and_ids_valid, "validation_error"].value_counts().to_dict(),
            "users_with_requests": int(log.user_id.nunique())}


def e2(version: str) -> dict | None:
    path = VERSIONS[version]["results"] / "E2_llm_200.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, encoding="utf-8-sig")
    out = {"rows": table.to_dict(orient="records")}
    rec_dir = VERSIONS[version]["results"] / "recs"
    llm, base = rec_dir / "E2_llm_200_42.parquet", rec_dir / "E2_no_llm_200_42.parquet"
    if llm.exists() and base.exists():
        train, test, products, users = load_common()
        users200 = sorted(np.random.default_rng(SEED).choice(users, size=200, replace=False).tolist(), key=str)
        truth = test.loc[test.user_id.isin(users200)]
        llm_recs, base_recs = pd.read_parquet(llm), pd.read_parquet(base)
        a = per_user_ndcg(llm_recs, truth, users200)
        b = per_user_ndcg(base_recs, truth, users200)
        out["wilcoxon_llm_vs_no_llm"] = paired(a, b)
        lists = lambda recs: {u: tuple(g.sort_values("rank").parent_asin) for u, g in recs.groupby("user_id")}
        la, lb = lists(llm_recs), lists(base_recs)
        out["users_with_changed_top10_list"] = int(sum(la.get(u) != lb.get(u) for u in users200))
        out["users_with_changed_top10_set"] = int(sum(set(la.get(u, ())) != set(lb.get(u, ())) for u in users200))
        per_user = rec_dir / "E2_llm_200_42_per_user.csv"
        if per_user.exists():
            # Users whose final list really came from the LLM (others fell back: quota, errors, invalid JSON).
            used = pd.read_csv(per_user, encoding="utf-8-sig")
            used_ids = set(used.loc[used.llm_used.astype(str).eq("True"), "user_id"].astype(str))
            mask = np.array([str(u) in used_ids for u in users200])
            out["llm_processed"] = {
                "users": int(mask.sum()), "fallback_users": int((~mask).sum()),
                "ndcg_llm": float(a[mask].mean()) if mask.any() else None,
                "ndcg_no_llm": float(b[mask].mean()) if mask.any() else None,
                "hits_llm": int((a[mask] > 0).sum()), "hits_no_llm": int((b[mask] > 0).sum()),
                "wilcoxon": paired(a[mask], b[mask]) if mask.any() else None,
                "changed_top10_list": int(sum(la.get(u) != lb.get(u) for u, m in zip(users200, mask) if m)),
                "changed_top10_set": int(sum(set(la.get(u, ())) != set(lb.get(u, ())) for u, m in zip(users200, mask) if m)),
            }
        out["llm_requests"] = llm_requests(rec_dir / "E2_llm_requests_200_42.csv")
        for stem_name in ("E2_no_llm_200_42", "E2_llm_200_42"):
            time_file = rec_dir / f"{stem_name}.time.json"
            if time_file.exists():
                out[f"{stem_name}_run_s"] = json.loads(time_file.read_text(encoding="utf-8"))["run_s"]
    return out


def main() -> None:
    train, test, products, users = load_common()
    report = {version: analyse(version, train, test, products, users) for version in VERSIONS}
    for version in VERSIONS:
        report[version]["E2"] = e2(version)
    path = ROOT / "experiments" / "results" / "krm_tables_v2.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"written {path}")


if __name__ == "__main__":
    main()
