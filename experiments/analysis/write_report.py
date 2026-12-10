"""Build experiments/results/krm_update_report.md from the saved result files (no number is typed by hand).

Inputs: profiles_rebuild.json, composition_stats.json, composition_examples.json, krm_tables_v2.json,
sensitivity_t_half_gamma.csv, logs/queue.log, recs/*.time.json, mae_synthetic.csv,
safety_manual_check.csv, tests_summary.json, e2e_status.json.

    python experiments/analysis/write_report.py --commit <hash>
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "experiments" / "results"
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))

MAIN = "Запропонований метод (без LLM-переранжування)"
BASELINES = ("Popularity", "ItemKNN", "Content (TF-IDF)", "ALS", "BPR")
ABLATIONS = ("λ = 0 (без часового згасання)", "γ2 = 0 з фільтром", "μ = 1 (без MMR)")
SHORT = {MAIN: "Запропонований метод", "Content (TF-IDF)": "TF-IDF"}
JOB_OF = {"Popularity": "e1_popularity", "ItemKNN": "e1_itemknn", "ALS": "e1_als", "BPR": "e1_bpr",
          "Content (TF-IDF)": "e1_tfidf", MAIN: "e1_main", ABLATIONS[0]: "e1_lambda0", ABLATIONS[1]: "e1_gamma2_0",
          ABLATIONS[2]: "e1_mu1"}


def f6(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):.6f}"


def pct(value, digits=2) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{100 * float(value):.{digits}f}"


def p_fmt(value) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "—"
    return f"{float(value):.4g}"


def table(header: list[str], rows: list[list]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines)


def load_json(name: str):
    path = RES / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def queue_times() -> dict[str, dict]:
    path = RES / "logs" / "queue.log"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if " rc=" in line:
                name, rest = line.split(" ", 1)
                fields = dict(part.split("=", 1) for part in rest.split() if "=" in part)
                out[name] = {"rc": int(fields["rc"]), "wall_s": int(fields["wall_s"])}
    return out


def section_profiles() -> str:
    from run_e1 import load_data
    rebuild = load_json("profiles_rebuild.json") or {}
    _, _, _, _, v2, users = load_data(ROOT / "data" / "processed")
    v1 = pd.read_parquet(ROOT / "experiments" / "results_v1" / "profiles_v1.parquet")
    a = v1.set_index("user_id").loc[users]
    b = v2.set_index("user_id").loc[users]
    to_set = lambda value: frozenset(value) if value is not None else frozenset()
    species = (a.pet_species != b.pet_species)
    allergens = a.allergen_groups.map(to_set) != b.allergen_groups.map(to_set)
    age = a.age_group != b.age_group
    rows = [["Вид тварини змінився", int(species.sum()), rebuild.get("species_changed")],
            ["Набір алергенів змінився", int(allergens.sum()), rebuild.get("allergen_set_changed")],
            ["Вид **або** алергени", int((species | allergens).sum()), rebuild.get("species_or_allergens_changed")],
            ["Вікова група змінилася", int(age.sum()), rebuild.get("age_group_changed")],
            ["Користувачів з алергенами v1 → v2", f"{int(a.allergen_groups.map(len).gt(0).sum())} → "
             f"{int(b.allergen_groups.map(len).gt(0).sum())}",
             f"{rebuild.get('allergic_users_v1')} → {rebuild.get('allergic_users_v2')}"]]
    transitions = pd.crosstab(a.pet_species.rename("v1"), b.pet_species.rename("v2"))
    return (table(["Показник", "з 2 000 оцінюваних", "з 10 000 усіх"], rows) +
            "\n\nПереходи виду серед 2 000 (рядки — v1, стовпці — v2):\n\n" +
            table(["v1 \\ v2", *transitions.columns], [[idx, *map(int, row)] for idx, row in transitions.iterrows()]))


def section_composition() -> str:
    stats = load_json("composition_stats.json")
    if not stats:
        return "_composition_stats.json відсутній._"
    b, a = stats["before"], stats["after"]
    rows = [["Токенів у каталозі", b["tokens"], a["tokens"]],
            ["Розпізнаних токенів", b["recognized_tokens"], a["recognized_tokens"]],
            ["Частка розпізнаних токенів, %", pct(b["recognized_token_share"]), pct(a["recognized_token_share"])],
            ["Товарів із текстом складу", b["products_with_text"], a["products_with_text"]],
            ["Товарів з ≥ 1 розпізнаним інгредієнтом", b["products_with_at_least_one_recognized"],
             a["products_with_at_least_one_recognized"]],
            ["… частка від товарів із текстом, %", pct(b["share_of_products_with_text"]), pct(a["share_of_products_with_text"])]]
    out = table(["Показник (каталог 34 833 товари)", "До (v1)", "Після"], rows)
    groups = stats["allergen_key_groups"]
    unsafe = stats["unsafe_products_per_allergen"]
    out += "\n\nНебезпечні товари (Safe = 0) для тварини з одним алергеном, каталог 34 833:\n\n"
    out += table(["Ключ алергену", "Група словника", "До (v1)", "Після, allow", "Після, block_if_allergic"],
                 [[key, ", ".join(groups[key]), v["before (v1)"], v["after, allow"], v["after, block_if_allergic"]]
                  for key, v in unsafe.items()])
    return out


def ex_line(entry: dict) -> list[str]:
    ing = "; ".join(f"{i['variant']} → {i['canonical']} [{i['group'] or '—'}]" if "variant" in i else f"«{i['unrecognized']}» (не розпізнано)"
                    for i in entry["ingredients"])
    return [", ".join(f"«{t}»" for t in entry["tokens"]), ing, entry["Safe"], f6(entry["S_nutr"]), f6(entry["Q_ingr"]),
            f6(entry["S_comp"])]


def section_examples() -> str:
    ex = load_json("composition_examples.json")
    if not ex:
        return "_composition_examples.json відсутній._"
    out = []
    for key in ("PETMIND-DEMO-CAT-STERILIZED-CHICKEN", "PETMIND-DEMO-CAT-STERILIZED-SALMON"):
        e = ex[key]
        out.append(f"**{key}** — {e['title']}. Сирий склад: `{e['ingredients_text']}`; білок {e['nutrients']['protein']} %, "
                   f"жир {e['nutrients']['fat']} %, волога {e['moisture']} %. Профіль: {e['pet']}.\n")
        out.append(table(["Варіант", "Токени", "Канонічні інгредієнти [група]", "Safe", "S_nutr", "Q_ingr", "S_comp"],
                         [["Після змін, алергія на птицю", *ex_line(e["after"])],
                          ["Після змін, без алергії", *ex_line(e["after_without_allergy"])],
                          ["До змін (v1), алергія на птицю", *ex_line(e["before"])]]))
        out.append("")
    fig = ex["fig_2_5"]
    out.append(f"**Рис. 2.5** (склад реконструйовано з фрагментів КРМ, повного тексту в репозиторії немає): `{fig['text']}`, {fig['pet']}.\n")
    out.append(table(["Варіант", "Токени", "Канонічні інгредієнти [група]", "Safe", "S_nutr", "Q_ingr", "S_comp"],
                     [["До (v1)", *ex_line(fig["before"])], ["Після", *ex_line(fig["after"])],
                      ["Після, без алергії", *ex_line(fig["after_without_allergy"])]]))
    return "\n".join(out)


def e1_rows(models: dict, times: dict, group: str = "all") -> list[list]:
    rows = []
    for name in (*BASELINES, MAIN):
        m = models.get(name, {}).get(group)
        if not m:
            rows.append([name, *["—"] * 15])
            continue
        build = models[name].get("build_s")
        rows.append([SHORT.get(name, name), f6(m["Precision@K"]), f6(m["Recall@K"]), f6(m["NDCG@K"]), pct(m["HR@K"], 4),
                     f6(m["Safety@K"]), f6(m["Safety@K_strict"]), f6(m["Unknown@K"]), f6(m["Unknown@K_allergic"]),
                     f6(m["EmptyList@K"]), f6(m["Coverage"]), f6(m["Diversity"]), m["hits"],
                     f"{build:.0f}" if build else "—", f"{build / 2000:.3f}" if build else "—",
                     times.get(JOB_OF[name], {}).get("wall_s", "—")])
    return rows


E1_HEADER = ["Метод", "Precision@10", "Recall@10", "NDCG@10", "HR@10, %", "Safety@10", "Safety@10_strict", "Unknown@10",
             "Unknown@10 (алергіки)", "Порожніх списків", "Coverage", "Diversity", "Влучань", "Час побудови, с",
             "с/користувача", "Час процесу, с"]


def section_e1(v2: dict, times: dict) -> str:
    models = v2["models"]
    out = [table(E1_HEADER, e1_rows(models, times))]
    out.append("\nБезпечність лише для користувачів з алергенами "
               f"(з непорожнім списком; для порожнього списку безпечність не визначена):\n")
    out.append(table(["Метод", "Алергіків з непорожнім списком", "Safety@10", "Safety@10_strict", "Unknown@10"],
                     [[SHORT.get(n, n), int(models[n]["all"]["allergic_users"]), f6(models[n]["all"]["Safety@K_allergic"]),
                       f6(models[n]["all"]["Safety@K_strict_allergic"]), f6(models[n]["all"]["Unknown@K_allergic"])]
                      for n in (*BASELINES, MAIN) if n in models]))
    out.append("\nδ за NDCG@10 = (метод − базовий) / базовий · 100 %; двосторонній критерій Вілкоксона на парних "
               "NDCG@10 користувачів (scipy, `zero_method=\"wilcox\"`: нульові різниці відкидаються):\n")
    rows = []
    for base in BASELINES:
        t = v2["tests"].get(base)
        if t:
            rows.append([base, f"{t['delta_percent']:+.4f}", p_fmt(t["p_approx"]), p_fmt(t["p_exact"]), t["changed_users"],
                         f"{t['better']} / {t['worse']}"])
    out.append(table(["Базовий метод", "δ NDCG@10, %", "p (наближений)", "p (точний)", "Користувачів зі зміною NDCG",
                      "краще / гірше"], rows))
    return "\n".join(out)


def section_groups(v2: dict) -> str:
    models, groups, share = v2["models"], v2["groups"], v2["group_share"]
    rows = []
    for name in (*BASELINES, MAIN):
        if name in models:
            rows.append([SHORT.get(name, name), *(f6(models[name][g]["NDCG@K"]) for g in ("all", "history_3_5", "history_6_plus")),
                         *(models[name][g]["hits"] for g in ("history_3_5", "history_6_plus"))])
    head = ["Метод", "NDCG@10, усі", f"NDCG@10, історія 3–5 ({groups['history_3_5']}; {pct(share['history_3_5'], 1)} %)",
            f"NDCG@10, історія ≥ 6 ({groups['history_6_plus']}; {pct(share['history_6_plus'], 1)} %)",
            "Влучань 3–5", "Влучань ≥ 6"]
    out = table(head, rows)
    tests = v2["tests"]
    out += "\n\nВілкоксон «метод проти базового» у групах (p наближений / точний; змінених користувачів):\n\n"
    out += table(["Базовий", "Історія 3–5", "Історія ≥ 6"],
                 [[b, *(f"{p_fmt(tests[b][g]['p_approx'])} / {p_fmt(tests[b][g]['p_exact'])}; {tests[b][g]['changed_users']}"
                        for g in ("history_3_5", "history_6_plus"))] for b in BASELINES if b in tests])
    return out


def section_species(v1: dict, v2: dict) -> str:
    rows = []
    for label, r in (("v1", v1), ("v2", v2)):
        s = r["species_match_reasons"]
        rows.append([label, s["species_match"], s["pet_species_unknown"], s["item_species_unknown"], s["item_species_differs"],
                     s["species_match"] + s["pet_species_unknown"] + s["item_species_unknown"] + s["item_species_differs"]])
    out = table(["Профілі", "Вид збігається", "Вид тварини невизначений", "Вид товару невизначений", "Вид товару інший", "Разом"], rows)
    models = v2["models"]
    out += "\n\nNDCG@10 на підвибірці «вид збігається» (v2):\n\n"
    out += table(["Метод", "NDCG@10", "HR@10, %", "Влучань"],
                 [[SHORT.get(n, n), f6(models[n]["species_match"]["NDCG@K"]), pct(models[n]["species_match"]["HR@K"], 4),
                   models[n]["species_match"]["hits"]] for n in (*BASELINES, MAIN) if n in models])
    t = v2["tests"].get("ALS", {}).get("species_match")
    if t:
        out += (f"\n\nМетод проти ALS на цій підвибірці: p = {p_fmt(t['p_approx'])} (наближений), {p_fmt(t['p_exact'])} (точний), "
                f"змінених користувачів {t['changed_users']} (краще/гірше {t['better']}/{t['worse']}).")
    return out


def section_ablations(v2: dict, times: dict) -> str:
    models, ab = v2["models"], v2["ablations"]
    rows = []
    full = models.get(MAIN)
    if full:
        rows.append(["Повний метод", *(f6(full[g]["NDCG@K"]) for g in ("all", "species_match", "history_3_5", "history_6_plus")),
                     "—", "—", "—", f"{full['build_s']:.0f}" if full.get("build_s") else "—"])
    for label in ABLATIONS:
        if label not in ab:
            continue
        e = ab[label]
        w = e["wilcoxon_vs_full"]
        rows.append([label, *(f"{f6(e[g]['NDCG'])} (C_k {e[g]['C_k_percent']:+.2f} %)" if e[g]["C_k_percent"] is not None
                              else f6(e[g]["NDCG"]) for g in ("all", "species_match", "history_3_5", "history_6_plus")),
                     f"{p_fmt(w['p_approx'])} / {p_fmt(w['p_exact'])}", w["changed_users"], f"{w['better']}/{w['worse']}",
                     f"{models[label]['build_s']:.0f}" if models[label].get("build_s") else "—"])
    return ("C_k = (NDCG повного − NDCG без компонента) / NDCG повного · 100 %; додатне C_k — компонент допомагає.\n\n" +
            table(["Варіант", "NDCG@10 усі", "вид збігається", "історія 3–5", "історія ≥ 6",
                   "p Вілкоксона проти повного (набл. / точний)", "Змінених користувачів", "краще/гірше", "Час, с"], rows))


def section_sensitivity(times: dict) -> str:
    path = RES / "sensitivity_t_half_gamma.csv"
    if not path.exists():
        return "_sensitivity_t_half_gamma.csv відсутній._"
    t = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for _, r in t.iterrows():
        job = times.get(f"sens_{r['Конфігурація']}", {})
        rows.append([r["Вибірка"], r["Конфігурація"], r["T½, діб"], r["γ1"], r["γ2"], f6(r["NDCG@10"]), f"{r['HR@10, %']:.4f}",
                     int(r["Влучань"]), p_fmt(r["Wilcoxon p (NDCG@10 vs поточна)"]), p_fmt(r["Wilcoxon p, точний"]),
                     int(r["Користувачів зі зміною NDCG"]), r["Покращ./погірш."] if isinstance(r["Покращ./погірш."], str) else "",
                     f"{r['Safety@10, %']:.2f}", f"{r['Safety@10_strict, %']:.2f}", f"{r['Порожніх списків, %']:.2f}",
                     r["Час рекомендацій, с"], r["с/користувача"], job.get("wall_s", "—")])
    return table(["Вибірка", "Конфігурація", "T½", "γ1", "γ2", "NDCG@10", "HR@10, %", "Влучань", "p (набл.)", "p (точний)",
                  "Змінених корист.", "краще/гірше", "Safety@10, %", "Safety@10_strict, %", "Порожніх списків, %",
                  "Час рекомендацій, с", "с/користувача", "Час процесу, с"], rows)


def section_e2(v2: dict, times: dict) -> str:
    e2 = v2.get("E2")
    if not e2:
        return "_E2 не виконано (немає E2_llm_200.csv)._"
    rows = []
    for r in e2["rows"]:
        rows.append([r["Підвибірка"], r["Користувачів"], r["Модель"], f6(r["NDCG@K"]), pct(r["HR@K"], 4), f6(r["Safety@K"]),
                     f6(r["Safety@K_strict"]), f6(r["Unknown@K"]), f6(r["EmptyList@K"]), f6(r["Coverage"]), f6(r["Diversity"]),
                     f6(r["LLM success"]), f"{r['Latency, s']:.3f}"])
    out = table(["Підвибірка", "Користувачів", "Варіант", "NDCG@10", "HR@10, %", "Safety@10", "Safety@10_strict", "Unknown@10",
                 "Порожніх списків", "Coverage", "Diversity", "V (частка користувачів, для яких прийнято JSON LLM)",
                 "Медіанна затримка, с"], rows)
    w = e2.get("wilcoxon_llm_vs_no_llm")
    if w:
        out += (f"\n\nВілкоксон «з LLM проти без LLM» (200 користувачів): p = {p_fmt(w['p_approx'])} (наближений), "
                f"{p_fmt(w['p_exact'])} (точний); NDCG змінився в {w['changed_users']} користувачів "
                f"(краще/гірше {w['better']}/{w['worse']}). Список топ-10 змінився (порядок) у "
                f"{e2.get('users_with_changed_top10_list')} користувачів, склад топ-10 — у {e2.get('users_with_changed_top10_set')}.")
    p = e2.get("llm_processed")
    if p:
        out += (f"\n\n**Скільки оброблено LLM.** Фінальний список справді переранжував Gemini для **{p['users']} із 200** "
                f"користувачів. Решта {p['fallback_users']}: у "
                f"{200 - (e2.get('llm_requests') or {}).get('users_with_requests', 200)} порожній список кандидатів "
                "(запит до LLM не надсилався), для інших спрацював детермінований fallback (квота, недоступність або "
                "невалідна відповідь після повтору). Їхні списки збігаються з варіантом без LLM і в рядках «З LLM» "
                "нічим не підмінені, а позначені `llm_used = False` у `recs/E2_llm_200_42_per_user.csv`.")
        w2 = p.get("wilcoxon") or {}
        out += "\n\n" + table(
            ["Лише користувачі, оброблені LLM", "NDCG@10 без LLM", "NDCG@10 з LLM", "Влучань без / з LLM",
             "p (набл. / точний)", "NDCG змінився (краще/гірше)", "Змінився порядок / склад топ-10"],
            [[p["users"], f6(p["ndcg_no_llm"]), f6(p["ndcg_llm"]), f"{p['hits_no_llm']} / {p['hits_llm']}",
              f"{p_fmt(w2.get('p_approx'))} / {p_fmt(w2.get('p_exact'))}",
              f"{w2.get('changed_users')} ({w2.get('better')}/{w2.get('worse')})",
              f"{p['changed_top10_list']} / {p['changed_top10_set']}"]])
    stats = e2.get("llm_requests") or {}
    out += "\n"
    for stem_name, label in (("E2_no_llm_200_42", "без LLM"), ("E2_llm_200_42", "з LLM")):
        run_s = e2.get(f"{stem_name}_run_s")
        if run_s:
            out += f"\n- Час прогону {label}: {run_s:.0f} с ({run_s / 200:.3f} с/користувача)."
    if stats.get("answer_latency_median_s") is not None:
        out += (f"\n- Прогін з LLM здебільшого чекав квоту: до 4 спроб на користувача з паузою 65 с. Сама відповідь "
                f"Gemini займала медіанно {stats['answer_latency_median_s']:.2f} с (середнє "
                f"{stats['answer_latency_mean_s']:.2f} с) на запит; помилку квоти отримали "
                f"{stats['users_with_quota_error']} користувачів.")
    if "e2" in times:
        out += f"\n- Час процесу E2 разом (завантаження, RAG, обидва прогони): {times['e2']['wall_s']} с."
    return out


def section_llm(v2: dict) -> str:
    stats = (v2.get("E2") or {}).get("llm_requests")
    if not stats:
        return "_Журнал запитів LLM відсутній._"
    rows = [["Запитів переранжування в цьому запуску", stats["requests"]],
            ["… з них перших спроб / повторних (після помилки виклику або невалідної відповіді)", f"{stats['first_attempts']} / {stats['retries']}"],
            ["… взято з кешу клієнта (без звернення до API)", stats["served_from_cache"]],
            ["Помилок виклику (квота, мережа)", f"{stats['errors']} {stats['error_types'] or ''}"],
            ["Отримано відповідей", stats["answers"]],
            ["Відповідей, загорнутих у markdown (```)", stats["wrapped_in_markdown"]],
            ["Валідний JSON після зняття обгортки", stats["valid_json_after_unwrap"]],
            ["Пройшли схему й перевірку id кандидатів", stats["schema_and_candidate_ids_valid"]],
            ["Користувачів із запитами", stats["users_with_requests"]]]
    out = table(["Показник", "Значення"], rows)
    if stats["validation_errors"]:
        kinds: dict[str, int] = {}
        for message, count in stats["validation_errors"].items():
            text = " ".join(str(message).split())
            if "Field required" in text and "reason" in text:
                key = "ValidationError: у пункті немає поля reason"
            elif text.startswith("JSONDecodeError"):
                key = "JSONDecodeError: " + text.split(":", 2)[1].strip()
            else:
                key = text[:120]
            kinds[key] = kinds.get(key, 0) + int(count)
        out += "\n\nПричини, чому відповідь не пройшла схему або перевірку id:\n\n" + table(
            ["Причина", "Відповідей"], [[k, v] for k, v in sorted(kinds.items(), key=lambda kv: -kv[1])])
    return out


def section_v1_v2(v1: dict, v2: dict) -> str:
    rows = []
    reported = {r["Модель"]: r for r in v1.get("reported_in_v1", [])}
    for name in (*BASELINES, MAIN):
        a, b = v1["models"].get(name, {}).get("all"), v2["models"].get(name, {}).get("all")
        if not a or not b:
            continue
        rows.append([SHORT.get(name, name), f6(reported.get(name, {}).get("Safety@K")), f6(a["Safety@K"]), f6(b["Safety@K"]),
                     f6(a["Safety@K_strict"]), f6(b["Safety@K_strict"]), f6(a["Unknown@K"]), f6(b["Unknown@K"]),
                     f6(a["Coverage"]), f6(b["Coverage"]), f6(a["NDCG@K"]), f6(b["NDCG@K"])])
    out = table(["Метод", "Safety@10 v1 (як звітовано)", "Safety@10 v1 (нова метрика)", "Safety@10 v2",
                 "Safety@10_strict v1", "Safety@10_strict v2", "Unknown@10 v1", "Unknown@10 v2",
                 "Coverage v1", "Coverage v2", "NDCG@10 v1", "NDCG@10 v2"], rows)
    out += "\n\np-значення (метод проти базового, Вілкоксон наближений): v1 → v2\n\n"
    out += table(["Базовий", "v1", "v2"], [[b, p_fmt(v1["tests"][b]["p_approx"]), p_fmt(v2["tests"][b]["p_approx"])]
                                           for b in BASELINES if b in v1["tests"] and b in v2["tests"]])
    return out


def section_old_p(v1: dict) -> str:
    old = v1.get("old_pvalues") or {}
    return table(["Базовий", "zsplit (як у КРМ)", "wilcox (нулі відкинуто)", "pratt", "Нульових різниць з 2 000"],
                 [[b, p_fmt(v["zsplit (as first written)"]), p_fmt(v["wilcox, approximate (zeros dropped)"]), p_fmt(v["pratt"]),
                   v["zero_differences"]] for b, v in old.items()])


def section_manual() -> str:
    path = RES / "safety_manual_check.csv"
    if not path.exists():
        return "_Ручну перевірку ще не заповнено._"
    t = pd.read_csv(path, encoding="utf-8-sig")
    counts = t["Моя попередня оцінка"].value_counts()
    rows = [[label, int(counts.get(label, 0))] for label in ("безпечно", "небезпечно", "неможливо перевірити")]
    return table(["Оцінка за текстом складу", "Рекомендацій"], rows) + f"\n\nУсього {len(t)} рядків; Safe за кодом = 1 у {int(t['Safe за кодом'].sum())}."


def section_mae() -> str:
    path = RES / "mae_synthetic.csv"
    if not path.exists():
        return "_mae_synthetic.csv відсутній._"
    t = pd.read_csv(path, encoding="utf-8-sig")
    rows = []
    for _, r in t.iterrows():
        rows.append([r["Підвибірка"], int(r["Прогнозів"]), f"{r['Середній фактичний інтервал, діб']:.3f}",
                     f"{r['MAE Метод (3.11), діб']:.3f} ({r['MAE Метод (3.11), % від сер. інтервалу']:.2f} %)",
                     f"{r['MAE Останній інтервал, діб']:.3f} ({r['MAE Останній інтервал, % від сер. інтервалу']:.2f} %; N = {int(r['N Останній інтервал'])})",
                     f"{r['MAE Фіксовані 30 діб, діб']:.3f} ({r['MAE Фіксовані 30 діб, % від сер. інтервалу']:.2f} %)"])
    return table(["Підвибірка", "Прогнозів", "Сер. інтервал, діб", "MAE метод (3.11), діб (%)", "MAE «останній інтервал»",
                  "MAE «фіксовані 30 діб»"], rows)


def section_tests() -> str:
    t = load_json("tests_summary.json")
    if not t:
        return "_tests_summary.json відсутній._"
    rows = [["Тестових модулів (tests/)", t["modules"]], ["Тестових функцій", t["functions"]],
            ["Кейсів (з параметризацією)", t["cases"]], ["Пройдено", t["passed"]], ["Пропущено", t["skipped"]],
            ["Не пройдено / помилок", f"{t['failed']} / {t['errors']}"], ["Час, с", t["time_s"]]]
    out = table(["Показник", "Значення"], rows)
    if t.get("skipped_reasons"):
        out += "\n\nПропущені: " + "; ".join(t["skipped_reasons"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--commit", default="(не зафіксовано)")
    parser.add_argument("--template", default=str(Path(__file__).with_name("report_template.md")))
    args = parser.parse_args()
    tables = load_json("krm_tables_v2.json")
    v1, v2 = tables["v1"], tables["v2"]
    times = queue_times()
    blocks = {
        "COMMIT": args.commit,
        "SUMMARY": (Path(__file__).with_name("report_summary.md").read_text(encoding="utf-8")
                    if Path(__file__).with_name("report_summary.md").exists() else ""),
        "PROFILES": section_profiles(), "COMPOSITION": section_composition(), "EXAMPLES": section_examples(),
        "E1": section_e1(v2, times), "GROUPS": section_groups(v2), "SPECIES": section_species(v1, v2),
        "ABLATIONS": section_ablations(v2, times), "SENSITIVITY": section_sensitivity(times), "E2": section_e2(v2, times),
        "LLM": section_llm(v2), "V1V2": section_v1_v2(v1, v2), "OLDP": section_old_p(v1), "MANUAL": section_manual(),
        "MAE": section_mae(), "TESTS": section_tests(),
        "QUEUE": table(["Задача", "rc", "Час процесу, с"], [[k, v["rc"], v["wall_s"]] for k, v in times.items()]),
    }
    text = Path(args.template).read_text(encoding="utf-8")
    for key, value in blocks.items():
        text = text.replace("{{" + key + "}}", str(value))
    (RES / "krm_update_report.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
