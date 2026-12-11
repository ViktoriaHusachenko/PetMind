"""Build experiments/results/krm_update_report_v3.md from the saved result files (no number is typed by hand).

Inputs: krm_tables_v3.json (krm_v3_tables.py), resume_check_v3.json (verify_resume_v3.py),
sensitivity_t_half_gamma.csv, results_v2/sensitivity_t_half_gamma.csv, run_v3/queue_state.json,
safety_manual_check_v3.csv, expert_eval_items.csv, tests_summary.json, report_summary_v3.md.

    python experiments/analysis/write_report_v3.py --code-commit <hash> --results-commit <hash>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import write_report as w  # noqa: E402
from write_report import (ABLATIONS, BASELINES, E1_HEADER, MAIN, RES, ROOT, SHORT, f6, p_fmt, pct,  # noqa: E402
                          table)

V2 = ROOT / "experiments" / "results_v2"
HERE = Path(__file__).resolve().parent


def load(name: str, base: Path = RES):
    path = base / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def hms(seconds) -> str:
    if seconds is None:
        return "—"
    seconds = int(round(float(seconds)))
    return f"{seconds // 3600} год {seconds % 3600 // 60:02d} хв" if seconds >= 3600 else f"{seconds // 60} хв {seconds % 60:02d} с"


def times(t: dict) -> dict:
    """Process wall time per job: baselines from the v2 queue (not rerun), the rest from the v3 queue."""
    out = {}
    v2_log = V2 / "logs" / "queue.log"
    if v2_log.exists():
        for line in v2_log.read_text(encoding="utf-8").splitlines():
            if " rc=" in line:
                name, rest = line.split(" ", 1)
                fields = dict(part.split("=", 1) for part in rest.split() if "=" in part)
                out[name] = {"rc": int(fields["rc"]), "wall_s": int(fields["wall_s"])}
    for name, job in t["run"]["jobs"].items():
        out[name] = {"wall_s": round(job["wall_s"])}
    return out


# --- sections -----------------------------------------------------------------------------------------

def section_lists(t: dict) -> str:
    lists, pool = t["lists"], t["safe_pool_v3"]
    rows = []
    for group, label in (("all", "Усі"), ("allergic", "Алергіки"), ("not_allergic", "Без алергенів")):
        a, b = lists["v2"][group], lists["v3"][group]
        rows.append([label, a["users"], f"{a['empty']} → {b['empty']}", f"{a['short_1_9']} → {b['short_1_9']}",
                     f"{a['full_10']} → {b['full_10']}", f"{a['mean_length']:.3f} → {b['mean_length']:.3f}"])
    out = table(["Користувачі", "Кількість", "Порожніх списків v2 → v3", "Коротких (1–9) v2 → v3",
                 "Повних (10) v2 → v3", "Середня довжина v2 → v3"], rows)
    q = pool["quantiles"]
    out += ("\n\nРозмір безпечного пулу кандидатів для алергіків (v3; кількість товарів виду тварини з Safe = 1 "
            "в точці, де ядро відбирає N = 50 кандидатів):\n\n")
    out += table(["Алергіків", "мін.", "10 %", "25 %", "медіана", "75 %", "90 %", "макс.", "пул = 0", "пул < 10", "пул < 50"],
                 [[pool["allergic_users"], pool["min"], f"{q['0.1']:g}", f"{q['0.25']:g}", f"{pool['median']:g}",
                   f"{q['0.75']:g}", f"{q['0.9']:g}", pool["max"], pool["zero"], pool["below_10"], pool["below_50"]]])
    return out


def section_resume_check() -> str:
    r = load("resume_check_v3.json")
    if not r:
        return "_resume_check_v3.json відсутній._"
    rows = []
    for name, label in (("resumed", "Примусове вбивство процесу"), ("truncated", "Вбивство + пошкоджені порції")):
        run = r[name]
        kills = "; ".join(f"{k['task']}: {k['state']}" + (f" ({k['damage']})" if k.get("damage") else "")
                          for k in run["kills"])
        same = all(c["values_identical"] and c["bytes_identical"] for c in run["comparison"].values())
        events = "; ".join(e for c in run["checkpoints"].values() for e in c["events"])
        rows.append([label, kills, events, "так" if same else "**НІ**"])
    out = table(["Сценарій", "Коли вбито (taskkill /F /T) і що пошкоджено", "Що зробило відновлення",
                 "Результат побітово = без переривання"], rows)
    files = ", ".join(f"`{Path(name).name}`" for name in r["resumed"]["comparison"])
    out += (f"\n\nПорівнювались фінальні файли {files}: значення DataFrame (`check_exact`) і байти файлів (SHA-256). "
            f"E1 — перші 40 користувачів вибірки, E2 — перші 10 користувачів E2 (відповіді LLM повторних прогонів "
            f"узято з кешу відповідей еталонного прогону). Перевірка {r['started_at']} – {r['finished_at']}.")
    return out


def method_row(m: dict) -> list:
    a = m["all"]
    return [f6(a["NDCG@K"]), pct(a["HR@K"], 4), f6(a["Safety@K"]), f6(a["Safety@K_strict"]), f6(a["Unknown@K"]),
            f6(a["EmptyList@K"]), f6(a["ShortList@K"]), f6(a["Coverage"]), f6(a["Diversity"]), a["hits"]]


def section_v2_v3(t: dict) -> str:
    v2, v3 = t["v2"], t["v3"]
    rows = []
    for name in (MAIN, *ABLATIONS):
        for version, data in (("v2", v2), ("v3", v3)):
            m = data["models"].get(name)
            if m and "all" in m:
                rows.append([SHORT.get(name, name), version, *method_row(m)])
    out = table(["Варіант", "Версія", "NDCG@10", "HR@10, %", "Safety@10", "Safety@10_strict", "Unknown@10",
                 "Порожніх списків", "Коротких списків", "Coverage", "Diversity", "Влучань"], rows)
    out += "\n\nМетод проти кожного базового (Вілкоксон, `zero_method=\"wilcox\"`; ненульові пари; краще / гірше):\n\n"
    rows = []
    for base in BASELINES:
        a, b = v2["tests"].get(base), v3["tests"].get(base)
        if a and b:
            rows.append([base, f"{a['delta_percent']:+.2f} → {b['delta_percent']:+.2f}",
                         f"{p_fmt(a['p_approx'])} → {p_fmt(b['p_approx'])}", f"{p_fmt(a['p_exact'])} → {p_fmt(b['p_exact'])}",
                         f"{a['changed_users']} → {b['changed_users']}",
                         f"{a['better']}/{a['worse']} → {b['better']}/{b['worse']}"])
    out += table(["Базовий", "δ NDCG@10, % (v2 → v3)", "p наближений", "p точний", "Ненульових пар", "краще/гірше"], rows)
    return out


def section_sensitivity_v2_v3() -> str:
    cur, old = RES / "sensitivity_t_half_gamma.csv", V2 / "sensitivity_t_half_gamma.csv"
    if not cur.exists() or not old.exists():
        return ""
    a, b = pd.read_csv(old, encoding="utf-8-sig"), pd.read_csv(cur, encoding="utf-8-sig")
    rows = []
    for _, r in b.iterrows():
        o = a.loc[(a["Вибірка"] == r["Вибірка"]) & (a["Конфігурація"] == r["Конфігурація"])]
        o = o.iloc[0] if len(o) else None
        rows.append([r["Вибірка"], r["Конфігурація"],
                     f"{f6(o['NDCG@10']) if o is not None else '—'} → {f6(r['NDCG@10'])}",
                     f"{p_fmt(o['Wilcoxon p (NDCG@10 vs поточна)']) if o is not None else '—'} → "
                     f"{p_fmt(r['Wilcoxon p (NDCG@10 vs поточна)'])}",
                     f"{o['Порожніх списків, %']:.2f} → {r['Порожніх списків, %']:.2f}" if o is not None else "—"])
    return "\n\nv2 → v3:\n\n" + table(["Вибірка", "Конфігурація", "NDCG@10", "p проти поточної (набл.)",
                                       "Порожніх списків, %"], rows)


def section_e2_v3(t: dict, tm: dict) -> str:
    e2 = t["v3"].get("E2")
    if not e2:
        return "_E2 v3 не виконано (немає E2_llm_200.csv)._"
    out = w.section_e2(t["v3"], {})
    # The v2 text about "up to 4 tries with a 65 s pause" does not apply to v3: drop that bullet.
    out = "\n".join(line for line in out.splitlines() if "до 4 спроб" not in line and "Решта" not in line)
    causes = t.get("e2_causes") or {}
    labels = {"llm_used": "список переранжовано LLM", "invalid_response": "fallback: невалідна відповідь після повтору",
              "network": "fallback: мережа недоступна довше за граничний строк",
              "quota": "fallback: квота вичерпана довше за граничний строк",
              "empty_list": "порожній список (запит до LLM не надсилався)"}
    out += "\n\nПричини, з якими користувачів фіналізовано в прогоні з LLM:\n\n" + table(
        ["Причина", "Користувачів"], [[labels[k], causes.get("causes", {}).get(k, 0)] for k in labels])
    if causes:
        out += (f"\n\nНа мережу чи квоту чекали {causes['users_waited']} користувачів, сумарно {hms(causes['wait_s_total'])} "
                f"очікування; найбільше спроб для одного користувача: {causes['tries_max']}. Граничний строк — 36 год від "
                "першого старту E2.")
    v2 = t["v2"].get("E2") or {}
    if v2.get("llm_processed") and e2.get("llm_processed"):
        a, b = v2["llm_processed"], e2["llm_processed"]
        out += (f"\n\nv2 → v3: користувачів, оброблених LLM, {a['users']} → {b['users']} із 200; NDCG@10 з LLM на всіх 200 "
                f"{f6(next(r['NDCG@K'] for r in v2['rows'] if r['Підвибірка'] == 'Усі користувачі' and 'З LLM' in r['Модель']))}"
                f" → {f6(next(r['NDCG@K'] for r in e2['rows'] if r['Підвибірка'] == 'Усі користувачі' and 'З LLM' in r['Модель']))}.")
    if "e2" in tm:
        out += f"\n\nЧас процесу E2 разом (усі запуски): {hms(tm['e2']['wall_s'])}."
    return out


def section_times(t: dict) -> str:
    run = t["run"]
    rows = []
    task_of = {"e2": ["e2_no_llm", "e2_llm"]}
    for name, job in run["jobs"].items():
        tasks = task_of.get(name, [name] if name in run["tasks"] else [])
        compute = sum(run["tasks"][x]["compute_s"] or 0 for x in tasks) if tasks else None
        wait = sum(run["tasks"][x]["wait_s"] or 0 for x in tasks) if tasks else None
        wall = None
        if tasks and all(run["tasks"][x].get("finished_at") for x in tasks):
            from datetime import datetime
            first = min(datetime.fromisoformat(run["tasks"][x]["first_started_at"]) for x in tasks)
            last = max(datetime.fromisoformat(run["tasks"][x]["finished_at"]) for x in tasks)
            wall = (last - first).total_seconds()
        resumes = sum(run["tasks"][x]["resumes"] or 0 for x in tasks) if tasks else 0
        rows.append([name, job["status"], hms(compute) if compute is not None else "—",
                     hms(wait) if wait else "—", hms(job["wall_s"]), hms(wall) if wall else hms(job["wall_s"]),
                     job["interruptions"], resumes, job["attempts"]])
    out = table(["Задача", "Стан", "«Чистий» час обчислень (без простоїв і завантаження)", "Очікування мережі/квоти",
                 "Час процесів (сума запусків)", "Фактичний час від першого старту до кінця", "Переривань черги",
                 "Відновлень з контрольної точки", "Спроб"], rows)
    out += (f"\n\nЧерга створена {run.get('queue_created_at')}, завершена {run.get('queue_finished_at') or '—'}; "
            f"стартів черги: {len(run.get('starts', []))}.")
    return out


def section_failures(t: dict) -> str:
    run = t["run"]
    lines = [line for line in run.get("queue_log", []) if "RESUME" in line or "STOP" in line or "failed" in line]
    if not lines and not run["failures"]:
        return "Збоїв не було: жодна задача не переривалась і не відновлювалась."
    out = ""
    if lines:
        out += "Журнал черги (`run_v3/queue.log`):\n\n" + "\n".join(f"- `{line}`" for line in lines) + "\n\n"
    if run["failures"]:
        out += "Події контрольних точок:\n\n" + table(["Коли", "Задача", "Подія"],
                                                     [[e["at"], e["task"], e["message"]] for e in run["failures"]])
    return out


def section_manual_v3() -> str:
    path = RES / "safety_manual_check_v3.csv"
    if not path.exists():
        return "_Ручну перевірку v3 ще не заповнено._"
    data = pd.read_csv(path, encoding="utf-8-sig")
    counts = data["Оцінка за текстом"].value_counts()
    rows = [[label, int(counts.get(label, 0))] for label in ("безпечно", "небезпечно", "неможливо перевірити")]
    return (table(["Оцінка за текстом складу", "Рекомендацій"], rows) +
            f"\n\nУсього {len(data)} рядків; Safe за кодом = 1 у {int(data['Safe за кодом'].sum())}; "
            f"різних алергічних користувачів: {data['user_id'].nunique()}.")


def section_expert() -> str:
    path = RES / "expert_eval_items.csv"
    if not path.exists():
        return "_Форму не згенеровано._"
    items = pd.read_csv(path, encoding="utf-8-sig")
    out = f"Згенеровано {len(items)} пояснень з E2 v3 (seed 42) у `expert_eval_items.csv` і `expert_eval_form.xlsx`."
    column = next((c for c in items.columns if "склад" in c.lower()), None)
    if column:
        missing = items[column].isna() | items[column].astype(str).str.strip().isin(["", "немає", "nan"])
        out += f" Без відомого складу: {int(missing.sum())}."
    return out + " Оцінок не виставлено — їх ставлять експерти."


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--results-commit", default="(цей коміт)")
    args = parser.parse_args()
    t = load("krm_tables_v3.json")
    tm = times(t)
    v3 = t["v3"]
    summary = HERE / "report_summary_v3.md"
    blocks = {
        "CODE_COMMIT": args.code_commit, "RESULTS_COMMIT": args.results_commit,
        "SUMMARY": summary.read_text(encoding="utf-8") if summary.exists() else "",
        "LISTS": section_lists(t), "RESUME": section_resume_check(),
        "E1": w.section_e1(v3, tm), "V2V3": section_v2_v3(t), "GROUPS": w.section_groups(v3),
        "SPECIES": (w.section_species(t["v2"], v3).replace("| v2 |", "| v3 |").replace("| v1 |", "| v2 |")
                    .replace("(v2):", "(v3):")),
        "ABLATIONS": w.section_ablations(v3, tm), "SENSITIVITY": w.section_sensitivity(tm) + section_sensitivity_v2_v3(),
        "E2": section_e2_v3(t, tm), "LLM": w.section_llm(v3), "TIMES": section_times(t),
        "FAILURES": section_failures(t), "MANUAL": section_manual_v3(), "EXPERT": section_expert(),
        "TESTS": w.section_tests(),
    }
    text = (HERE / "report_template_v3.md").read_text(encoding="utf-8")
    for key, value in blocks.items():
        text = text.replace("{{" + key + "}}", str(value))
    (RES / "krm_update_report_v3.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
