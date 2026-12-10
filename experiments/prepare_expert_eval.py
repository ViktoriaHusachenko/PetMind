"""Prepare the expert evaluation of LLM explanations from experiment E2 (subsection 4.5).

Draws 50 explanations (seed 42) the model actually produced in E2 — recommendation rows with
``llm_used`` and a non-empty ``reason`` in results/recs/E2_llm_200_42.parquet — and writes
* experiments/results/expert_eval_items.csv  — the sample with its context;
* experiments/results/expert_eval_form.xlsx  — instruction sheet + one sheet per evaluator (3).
No ratings are created here; analyze_expert_eval.py reads the filled-in form.

Profiles contain no personal data: only species, age group and modeled allergens. The Amazon
profiles have no body mass, so the mass column says so instead of inventing a value.

    python experiments/prepare_expert_eval.py
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
CRITERIA = ("Змістовність", "Правильність", "Зрозумілість")
EVALUATORS = 3
SPECIES = {"cats": "кіт", "dogs": "собака", "unknown": "не визначено"}
AGE = {"kitten": "кошеня", "puppy": "цуценя", "adult": "доросла", "senior": "літня"}
ALLERGENS = {"chicken": "курятина/птиця", "beef": "яловичина", "fish": "риба", "dairy": "молочні продукти",
             "wheat": "пшениця", "soy": "соя", "egg": "яйця", "corn": "кукурудза"}
ITEM_COLUMNS = ("№", "Профіль тварини", "Назва товару", "Склад", "Пояснення моделі")
INSTRUCTION = [
    "Експертне оцінювання пояснень до рекомендацій PetMind (експеримент E2, підрозділ 4.5 КРМ)",
    "",
    "Кожен оцінювач працює на своєму аркуші («Оцінювач 1», «Оцінювач 2», «Оцінювач 3») самостійно,",
    "не бачачи оцінок інших. На кожному аркуші ті самі 50 пояснень у тому самому порядку.",
    "Для кожного рядка прочитайте профіль тварини, назву товару, склад і текст пояснення моделі,",
    "поставте три цілі оцінки від 1 до 5 і за потреби коментар.",
    "",
    "Критерії:",
    "Змістовність — чи пояснення пов'язує товар із потребами саме цієї тварини (вид, вік, алергени),",
    "    а не є загальною фразою.",
    "Правильність — чи всі твердження пояснення відповідають назві товару, складу і профілю;",
    "    вигадані інгредієнти, хибні твердження про безпечність чи медичні обіцянки знижують оцінку.",
    "    Якщо склад «немає», твердження про склад перевірити неможливо — це знижує оцінку правильності.",
    "Зрозумілість — чи текст граматично правильний, однозначний і зрозумілий власнику тварини.",
    "",
    "Шкала (для кожного критерію):",
    "1 — зовсім не відповідає критерію;",
    "2 — переважно не відповідає;",
    "3 — частково відповідає;",
    "4 — переважно відповідає, дрібні недоліки;",
    "5 — повністю відповідає.",
    "",
    "Не змінюйте колонки «№» і порядок рядків: за ними зводяться оцінки. Порожня клітинка = немає оцінки.",
    "Маса тварини в профілях експерименту не моделюється, тому в профілі вказано «маса: немає даних».",
]


def profile_text(row) -> str:
    allergens = [ALLERGENS.get(value, value) for value in row.allergen_groups]
    return (f"вид: {SPECIES.get(row.pet_species, row.pet_species)}; вікова група: {AGE.get(row.age_group, row.age_group)}; "
            f"маса: немає даних; алергени: {', '.join(allergens) if allergens else 'немає'}")


def sample(recs_path: Path, n: int, seed: int) -> pd.DataFrame:
    recs = pd.read_parquet(recs_path)
    recs = recs.loc[recs.llm_used.astype(bool) & recs.reason.fillna("").str.strip().ne("")]
    profiles = pd.read_parquet(DATA / "profiles.parquet")
    profiles["allergen_groups"] = profiles.allergen_groups.map(lambda value: list(value) if value is not None else [])
    products = pd.read_parquet(DATA / "products.parquet")[["parent_asin", "title", "ingredients_text"]]
    rows = recs.merge(profiles, on="user_id", how="left").merge(products, on="parent_asin", how="left")
    picked = rows.sample(n=n, random_state=seed).reset_index(drop=True)
    return pd.DataFrame({
        "№": range(1, len(picked) + 1),
        "Профіль тварини": [profile_text(row) for row in picked.itertuples(index=False)],
        "Назва товару": picked.title.fillna("").astype(str),
        "Склад": [text if isinstance(text, str) and text.strip() else "немає" for text in picked.ingredients_text],
        "Пояснення моделі": picked.reason.astype(str),
        "user_id": picked.user_id, "parent_asin": picked.parent_asin, "rank": picked["rank"],
    })


def write_form(items: pd.DataFrame, path: Path) -> None:
    book = Workbook()
    sheet = book.active
    sheet.title = "Інструкція"
    for number, line in enumerate(INSTRUCTION, 1):
        sheet.cell(row=number, column=1, value=line)
    sheet["A1"].font = Font(bold=True, size=13)
    sheet.column_dimensions["A"].width = 110
    header_fill = PatternFill("solid", fgColor="DDEBF7")
    widths = {"A": 5, "B": 45, "C": 45, "D": 60, "E": 70, "F": 15, "G": 15, "H": 15, "I": 40}
    for evaluator in range(1, EVALUATORS + 1):
        ws = book.create_sheet(f"Оцінювач {evaluator}")
        headers = [*ITEM_COLUMNS, *CRITERIA, "Коментар"]
        ws.append(headers)
        for cell in ws[1]:
            cell.font, cell.fill = Font(bold=True), header_fill
            cell.alignment = Alignment(wrap_text=True, vertical="top")
        for row in items[list(ITEM_COLUMNS)].itertuples(index=False):
            ws.append([*row, None, None, None, None])
        validation = DataValidation(type="whole", operator="between", formula1="1", formula2="5", allow_blank=True,
                                    showErrorMessage=True, errorTitle="Оцінка 1–5",
                                    error="Введіть ціле число від 1 до 5.")
        ws.add_data_validation(validation)
        validation.add(f"F2:H{len(items) + 1}")
        for column, width in widths.items():
            ws.column_dimensions[column].width = width
        for cells in ws.iter_rows(min_row=2):
            for cell in cells:
                cell.alignment = Alignment(wrap_text=True, vertical="top")
        ws.freeze_panes = "F2"
    book.save(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--recs", default=str(ROOT / "experiments" / "results" / "recs" / "E2_llm_200_42.parquet"))
    parser.add_argument("--n", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out = ROOT / "experiments" / "results"
    items = sample(Path(args.recs), args.n, args.seed)
    items.to_csv(out / "expert_eval_items.csv", index=False, encoding="utf-8-sig")
    write_form(items, out / "expert_eval_form.xlsx")
    print(f"{len(items)} explanations -> {out / 'expert_eval_form.xlsx'}; without composition: "
          f"{int(items['Склад'].eq('немає').sum())}")


if __name__ == "__main__":
    main()
