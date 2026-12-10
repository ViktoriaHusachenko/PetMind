"""Draw 50 recommendations (seed 42) of the full method in E1 (current lists) for pets with allergens.

Writes experiments/results/safety_manual_check_draft.csv with everything the code knows; the
manual columns ("Оцінка за текстом", "Коментар") are filled in by hand in safety_manual_check.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from petmind.composition import Ingredient, composition_score, ingredient_list  # noqa: E402
from petmind.evaluate import item_safety  # noqa: E402

DATA = ROOT / "data" / "processed"
RECS = ROOT / "experiments" / "results" / "recs" / "Запропонований_метод__без_LLM_переранжування__2000_42.parquet"


def main() -> None:
    recs = pd.read_parquet(RECS)
    profiles = pd.read_parquet(DATA / "profiles.parquet")
    profiles["allergen_groups"] = profiles.allergen_groups.map(lambda value: list(value) if value is not None else [])
    products = pd.read_parquet(DATA / "products.parquet")[["parent_asin", "title", "ingredients_text", "species"]]
    rows = recs.merge(profiles[["user_id", "pet_species", "allergen_groups"]], on="user_id", how="left")
    rows = rows.loc[rows.allergen_groups.map(len).gt(0)].merge(products, on="parent_asin", how="left")
    sample = rows.sample(n=50, random_state=42).reset_index(drop=True)
    out = []
    for row in sample.itertuples(index=False):
        text = row.ingredients_text if isinstance(row.ingredients_text, str) and row.ingredients_text.strip() else None
        items = ingredient_list(text or "")
        groups = sorted({item.allergen_group for item in items if isinstance(item, Ingredient) and item.allergen_group})
        safe = composition_score(text or "", allergens=list(row.allergen_groups))["safe"]
        out.append({"user_id": row.user_id, "Вид тварини": row.pet_species,
                    "Алергени тварини": ", ".join(row.allergen_groups), "parent_asin": row.parent_asin,
                    "Назва товару": row.title, "Сирий текст складу": text or "немає",
                    "Розпізнані групи алергенів": ", ".join(groups) or "—",
                    "Safe за кодом": int(bool(safe)), "is_safe у списку E1": int(bool(row.is_safe)),
                    "Safety@10_strict за метрикою": int(item_safety(text or "", tuple(sorted(row.allergen_groups)))[1]),
                    "Оцінка за текстом": "", "Коментар": ""})
    path = ROOT / "experiments" / "results" / "safety_manual_check_draft.csv"
    pd.DataFrame(out).to_csv(path, index=False, encoding="utf-8-sig")
    print(f"written {path}: {len(out)} rows, {rows.user_id.nunique()} allergic users, {len(rows)} candidate rows")


if __name__ == "__main__":
    main()
