"""Ingredient recognition before / after the KRM review fixes and the worked examples (items 2 and 10).

* before — the v1 core module (composition_v1.py = `git show main:src/petmind/composition.py`):
  exact dictionary match, old tokenizer;
* after — the current core: shared normalizer (petmind.normalizer), new tokenizer.

On the experiment catalog (train ∪ val ∪ test, 34 833 products): share of recognized tokens, products
with ≥ 1 recognized ingredient, and per allergen key the number of products whose Safe = 0 for a pet
with only that allergen (before; after with policy "allow"; after with "block_if_allergic").
Writes experiments/results/composition_stats.json and composition_examples.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "backend" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import composition_v1 as v1  # noqa: E402
from petmind import composition as v2  # noqa: E402
from petmind.normalizer import default_normalizer  # noqa: E402
from petmind.pipeline import PipelineOptions  # noqa: E402

DATA = ROOT / "data" / "processed"
OUT = ROOT / "experiments" / "results"
KEYS = ("chicken", "beef", "fish", "dairy", "wheat", "soy", "egg", "corn")


def catalog() -> pd.DataFrame:
    return pd.read_parquet(DATA / "products.parquet")  # = train ∪ val ∪ test items (34 833)


def recognition(items_of, is_item, texts: pd.Series) -> dict:
    total = recognized = with_one = with_tokens = 0
    for text in texts:
        items = items_of(text)
        known = sum(1 for item in items if is_item(item))
        total += len(items)
        recognized += known
        with_tokens += bool(items)
        with_one += known > 0
    return {"tokens": total, "recognized_tokens": recognized, "recognized_token_share": recognized / total,
            "products_with_text": with_tokens, "products_with_at_least_one_recognized": with_one,
            "share_of_products_with_text": with_one / with_tokens}


def main() -> None:
    texts = catalog().ingredients_text.fillna("").astype(str)
    d1 = v1.load_dictionary()
    before_items = {text: v1.ingredient_list(text, d1) for text in set(texts)}
    after_items = {text: v2.ingredient_list(text) for text in set(texts)}
    report = {"catalog_products": int(len(texts)),
              "before": recognition(lambda t: before_items[t], lambda i: isinstance(i, v1.Ingredient), texts),
              "after": recognition(lambda t: after_items[t], lambda i: isinstance(i, v2.Ingredient), texts),
              "unsafe_products_per_allergen": {}}
    normalizer = default_normalizer()
    report["allergen_key_groups"] = {key: normalizer.allergen_groups([key]) for key in KEYS}
    for key in KEYS:
        report["unsafe_products_per_allergen"][key] = {
            "before (v1)": int(sum(not v1.is_safe(before_items[t], [key]) for t in texts)),
            "after, allow": int(sum(not v2.is_safe(after_items[t], [key], unknown_composition_policy="allow") for t in texts)),
            "after, block_if_allergic": int(sum(not v2.is_safe(after_items[t], [key]) for t in texts)),
        }
    (OUT / "composition_stats.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))

    options = PipelineOptions()

    def describe(module, text, allergens, nutrients=None, moisture=None):
        dictionary = module.load_dictionary()
        tokens = (normalizer.tokens(text) if module is v2 else module.tokenize(text))
        items = module.ingredient_list(text) if module is v2 else module.ingredient_list(text, dictionary)
        result = module.composition_score(text, allergens=allergens, nutrients=nutrients, moisture=moisture,
                                          species="cat", eta=options.eta, decay=options.rho)
        return {"tokens": tokens,
                "ingredients": [{"variant": i.variant, "canonical": i.canonical_name, "group": i.allergen_group,
                                 "theta": i.theta} if isinstance(i, module.Ingredient) else {"unrecognized": i}
                                for i in items],
                "Safe": int(result["safe"]), "S_nutr": result["S_nutr"], "Q_ingr": result["Q_ingr"],
                "S_comp": result["S_comp"]}

    from demo_catalog import demo_catalog
    products = {item["id"]: item for item in demo_catalog()}
    examples = {}
    # Figure 2.5 (reconstructed from the fragments quoted in the thesis; the full text is not in the repo).
    fig = "meat and animal derivatives, chicken (14 %). chicken and turkey meal"
    examples["fig_2_5"] = {"text": fig, "pet": "кіт, алергія: птиця",
                           "before": describe(v1, fig, ["птиця"]), "after": describe(v2, fig, ["птиця"]),
                           "after_without_allergy": describe(v2, fig, [])}
    for product_id in ("PETMIND-DEMO-CAT-STERILIZED-CHICKEN", "PETMIND-DEMO-CAT-STERILIZED-SALMON"):
        product = products[product_id]
        nutrients = {"protein": product["protein"], "fat": product["fat"]}
        examples[product_id] = {
            "title": product["title"], "ingredients_text": product["ingredients_text"],
            "nutrients": nutrients, "moisture": product["moisture"],
            "pet": "Мурчик: кіт, adult, 4,5 кг, стерилізований, алергія: птиця",
            "after": describe(v2, product["ingredients_text"], ["птиця"], nutrients, product["moisture"]),
            "after_without_allergy": describe(v2, product["ingredients_text"], [], nutrients, product["moisture"]),
            "before": describe(v1, product["ingredients_text"], ["птиця"], nutrients, product["moisture"]),
        }
    (OUT / "composition_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(examples, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
