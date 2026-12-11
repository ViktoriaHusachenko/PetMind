"""Tables of the v3 report (Safe before candidate selection): v2 (experiments/results_v2) vs v3 (experiments/results).

Reads saved lists, checkpoints and the queue state only (nothing is refitted) and writes
experiments/results/krm_tables_v3.json:

* every v2 table (krm_v2_tables.analyse / e2) for both versions — baselines are the same v2 lists;
* empty and short lists of the full method, all users and allergic users, v2 → v3;
* the safe candidate pool of every allergic user of the sample under the v3 core (min / median / max,
  users with a pool below 10), measured at the point where the core selects the candidates;
* E2 fallback causes (invalid answer / network / quota / empty list) and waiting time;
* per task: computation time without downtime, wall time, resumes after failures, the failure log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results"
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
import krm_v2_tables as base  # noqa: E402

DATA = base.DATA
MAIN = base.MAIN
ABL = {"λ = 0 (без часового згасання)": "λ = 0 (без часового згасання)", "γ2 = 0 з фільтром": "γ2 = 0 з фільтром",
       "μ = 1 (без MMR)": "μ = 1 (без MMR)"}
base.VERSIONS = {
    "v2": {"results": ROOT / "experiments" / "results_v2", "profiles": DATA / "profiles.parquet", "ablations": ABL},
    "v3": {"results": RES, "profiles": DATA / "profiles.parquet", "ablations": ABL},
}


def allergic_users() -> set:
    profiles = pd.read_parquet(DATA / "profiles.parquet")
    return set(profiles.loc[profiles.allergen_groups.map(lambda v: v is not None and len(v) > 0), "user_id"])


def list_lengths(users: list, allergic: set) -> dict:
    out = {}
    for version, cfg in base.VERSIONS.items():
        path = cfg["results"] / "recs" / f"{base.stem(MAIN)}_{base.USERS}_{base.SEED}.parquet"
        if not path.exists():
            continue
        lengths = pd.read_parquet(path).groupby("user_id").size()
        length = np.array([int(lengths.get(user, 0)) for user in users])
        mask = np.array([user in allergic for user in users])
        out[version] = {
            group: {"users": int(m.sum()), "empty": int((length[m] == 0).sum()),
                    "short_1_9": int(((length[m] > 0) & (length[m] < 10)).sum()),
                    "full_10": int((length[m] == 10).sum()), "mean_length": float(length[m].mean())}
            for group, m in (("all", np.ones(len(users), bool)), ("allergic", mask), ("not_allergic", ~mask))}
    return out


def safe_pool(users: list, allergic: set) -> dict:
    """Safe candidate pool of each allergic user where the v3 core selects the top-N candidates."""
    import petmind.pipeline as core
    from petmind.pipeline import RecommendationPipeline
    from petmind.profiles import ProductEmbedder
    import run_e1

    train, _, _, products, profiles, _ = run_e1.load_data(DATA, base.SEED, base.USERS)
    run_e1.install_fast_helpers()

    class Stop(Exception):
        pass

    pool: dict = {}

    def probe(user_id, interactions, candidate_items, embeddings, vector, *, safe=None, **kwargs):
        ids = candidate_items["item_id"].tolist()
        pool[user_id] = {"safe": int(sum(bool(safe.get(item, False)) for item in ids)), "species_pool": len(ids)}
        raise Stop

    original = core.generate_candidates
    core.generate_candidates = probe
    try:
        embedder = ProductEmbedder(cache_path=DATA / "product_embeddings.npy")
        pipeline = RecommendationPipeline(train, products, profiles, llm_client=None, product_embedder=embedder,
                                          build_rag_index=False)
        pipeline._product_embeddings()
        targets = [user for user in users if user in allergic]
        for user in targets:
            try:
                pipeline.recommend(user, use_llm=False)
            except Stop:
                pass
            pool.setdefault(user, {"safe": 0, "species_pool": 0})  # no pool at all (filtered out before)
    finally:
        core.generate_candidates = original
    sizes = np.array([pool[user]["safe"] for user in targets])
    return {"allergic_users": len(targets), "min": int(sizes.min()), "median": float(np.median(sizes)),
            "max": int(sizes.max()), "mean": float(sizes.mean()),
            "below_10": int((sizes < 10).sum()), "zero": int((sizes == 0).sum()),
            "below_50": int((sizes < 50).sum()),
            "quantiles": {str(q): float(np.quantile(sizes, q)) for q in (0.1, 0.25, 0.75, 0.9)}}


def e2_causes() -> dict | None:
    path = RES / "recs" / "E2_llm_200_42_per_user.csv"
    if not path.exists():
        return None
    table = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)
    reasons = table.fallback_reason.replace("", "llm_used").value_counts().to_dict()
    return {"users": int(len(table)), "causes": {key: int(value) for key, value in reasons.items()},
            "users_waited": int((table.wait_s.astype(float) > 0).sum()),
            "wait_s_total": float(table.wait_s.astype(float).sum()),
            "tries_max": int(table.tries.astype(int).max()), "users_retried": int((table.tries.astype(int) > 1).sum())}


def run_log() -> dict:
    """Queue state + checkpoint progress of every task: times, resumes, the failure log."""
    out: dict = {"tasks": {}, "jobs": {}, "failures": [], "queue_log": []}
    for progress_path in sorted((RES / "checkpoints").glob("*/progress.json")):
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        timing = progress.get("timing") or {}
        out["tasks"][progress["task"]] = {
            "done": progress.get("done"), "users": progress.get("users"), "commit": progress.get("commit"),
            "compute_s": timing.get("compute_s"), "wait_s": timing.get("wait_s"), "wall_s": timing.get("wall_s"),
            "setup_s": timing.get("setup_s"), "resumes": timing.get("resumes"), "runs": progress.get("runs"),
            "first_started_at": progress.get("first_started_at"), "finished_at": progress.get("finished_at")}
        for event in progress.get("events", []):
            out["failures"].append({"at": event["at"], "task": progress["task"], "message": event["message"]})
    state_path = RES / "run_v3" / "queue_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        out["queue_created_at"], out["queue_finished_at"] = state.get("created_at"), state.get("finished_at")
        out["starts"] = state.get("starts", [])
        for name, entry in state["jobs"].items():
            out["jobs"][name] = {"status": entry["status"], "attempts": entry["attempts"],
                                 "interruptions": entry.get("interruptions", 0), "runs": entry["runs"],
                                 "wall_s": sum(run.get("wall_s") or 0 for run in entry["runs"])}
    log_path = RES / "run_v3" / "queue.log"
    if log_path.exists():
        out["queue_log"] = [line for line in log_path.read_text(encoding="utf-8").splitlines()
                            if " RESUME " in f" {line} " or "STOP" in line or "failed" in line or "QUEUE" in line]
    out["failures"].sort(key=lambda event: event["at"])
    return out


def main() -> None:
    train, test, products, users = base.load_common()
    report = {version: base.analyse(version, train, test, products, users) for version in base.VERSIONS}
    for version in base.VERSIONS:
        report[version]["E2"] = base.e2(version)
    allergic = allergic_users()
    report["lists"] = list_lengths(users, allergic)
    report["safe_pool_v3"] = safe_pool(users, allergic)
    report["e2_causes"] = e2_causes()
    report["run"] = run_log()
    path = RES / "krm_tables_v3.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, default=float), encoding="utf-8")
    print(f"written {path}")


if __name__ == "__main__":
    main()
