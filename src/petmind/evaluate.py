"""Unified offline recommendation metrics."""

from __future__ import annotations

import time
from collections.abc import Iterable
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import re

from .composition import Ingredient, allergen_groups, composition_unknown, ingredient_list


def evaluate(
    recs: pd.DataFrame,
    test: pd.DataFrame,
    k: int,
    output_path: str | Path = "evaluation_results.csv",
) -> pd.DataFrame:
    """Compute macro ranking and safety metrics, catalog coverage, diversity, and latency.

    ``recs`` must contain ``user_id`` and ``parent_asin`` and may include ``rank`` or
    descending ``score``. Safety metrics need per-user ``allergen_groups`` in ``test`` and
    recommendation ``ingredients_text``; they are computed for every method by the same function
    (``item_safety``) and never from a method's own ``is_safe`` flag:
    Safety@K — share of top-K items without a detected allergen of the pet; Safety@K_strict — the
    same, but an item of unknown composition is unsafe for a pet with allergens; Unknown@K — share
    of top-K items of unknown composition (no text or nothing recognized). ``*_allergic`` columns
    average only users with at least one allergen; users with an empty list do not enter the safety
    shares (nothing was recommended) and are counted by EmptyList@K (ShortList@K: fewer than K items).
    Without the data the metrics are NaN. Latency uses a
    supplied ``latency_ms`` column when present; otherwise it measures this evaluation
    call's wall-clock time. Coverage uses distinct relevant catalog items in ``test``.
    Diversity is average pairwise category Jaccard distance when ``categories`` are
    supplied, and otherwise the fraction of distinct items in the pooled top-K lists.
    The aggregate result is always saved to ``output_path`` as CSV.
    """
    if k < 1:
        raise ValueError("k must be positive")
    for frame_name, frame in (("recs", recs), ("test", test)):
        missing = {"user_id", "parent_asin"}.difference(frame.columns)
        if missing:
            raise ValueError(f"{frame_name} is missing required columns: {sorted(missing)}")

    started = time.perf_counter()
    recommendations = recs.copy()
    relevant_by_user = test.groupby("user_id")["parent_asin"].agg(set).to_dict()
    if "rank" in recommendations:
        recommendations = recommendations.sort_values(["user_id", "rank"], kind="stable")
    elif "score" in recommendations:
        recommendations = recommendations.sort_values(
            ["user_id", "score"], ascending=[True, False], kind="stable"
        )
    recommendations = recommendations.drop_duplicates(["user_id", "parent_asin"], keep="first")
    top_by_user = {
        user_id: group.head(k).copy()
        for user_id, group in recommendations.groupby("user_id", sort=False)
    }
    evaluated_users = list(relevant_by_user)
    if not evaluated_users:
        result = pd.DataFrame(
            [{
                "Precision@K": np.nan,
                "Recall@K": np.nan,
                "NDCG@K": np.nan,
                "HR@K": np.nan,
                **_safety_summary([]),
                "EmptyList@K": np.nan,
                "ShortList@K": np.nan,
                "MeanListLength": np.nan,
                "Coverage": 0.0,
                "Diversity": 0.0,
                "latency_ms": 0.0,
                "users": 0,
            }]
        )
        result.to_csv(output_path, index=False)
        return result

    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    hit_rates: list[float] = []
    safety_rows: list[dict[str, float]] = []
    all_recommended: list[Any] = []
    category_lists: list[list[set[str]]] = []
    list_lengths: list[int] = []

    for user_id in evaluated_users:
        relevant = relevant_by_user[user_id]
        user_recs = top_by_user.get(user_id, recommendations.iloc[0:0])
        items = user_recs["parent_asin"].tolist()
        hits = [item in relevant for item in items]
        hit_count = sum(hits)
        precisions.append(hit_count / k)
        recalls.append(hit_count / len(relevant) if relevant else 0.0)
        dcg = sum(1.0 / np.log2(position + 2) for position, is_hit in enumerate(hits) if is_hit)
        ideal_hits = min(len(relevant), k)
        idcg = sum(1.0 / np.log2(position + 2) for position in range(ideal_hits))
        ndcgs.append(dcg / idcg if idcg else 0.0)
        hit_rates.append(float(hit_count > 0))
        list_lengths.append(len(items))
        all_recommended.extend(items)

        user_categories: list[set[str]] = []
        if "categories" in user_recs:
            user_categories = [_as_category_set(value) for value in user_recs["categories"]]
        if user_categories:
            category_lists.append(user_categories)

        safety = _safety_for_user(user_recs, test, user_id)
        if safety is not None:
            safety_rows.append(safety)

    test_catalog = set(test["parent_asin"].dropna())
    coverage = len(set(all_recommended).intersection(test_catalog)) / len(test_catalog) if test_catalog else 0.0
    diversity = _diversity(category_lists) if category_lists else (
        len(set(all_recommended)) / len(all_recommended) if all_recommended else 0.0
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    if "latency_ms" in recs and recs["latency_ms"].notna().any():
        latency_ms = float(pd.to_numeric(recs["latency_ms"], errors="coerce").dropna().mean())
    else:
        latency_ms = elapsed_ms

    result = pd.DataFrame(
        [
            {
                "Precision@K": float(np.mean(precisions)),
                "Recall@K": float(np.mean(recalls)),
                "NDCG@K": float(np.mean(ndcgs)),
                "HR@K": float(np.mean(hit_rates)),
                **_safety_summary(safety_rows),
                "EmptyList@K": float(np.mean([length == 0 for length in list_lengths])),
                "ShortList@K": float(np.mean([length < k for length in list_lengths])),
                "MeanListLength": float(np.mean(list_lengths)),
                "Coverage": coverage,
                "Diversity": diversity,
                "latency_ms": latency_ms,
                "users": len(evaluated_users),
            }
        ]
    )
    result.to_csv(output_path, index=False)
    return result


# Whole-word allergen synonyms per allergen group: an independent check next to the normalizer, so a
# declaration word the dictionary/patterns miss still counts as the allergen.
ALLERGEN_SYNONYMS = {
    "птиця": r"chicken|poultry|turkey|duck|hen|fowl|goose|quail|курятин\w*|куряч\w*|курк\w*|птиц\w*|індич\w*|качк\w*",
    "яловичина": r"beef|bovine|veal|яловичин\w*|телятин\w*",
    "риба": r"fish|salmon|tuna|cod|trout|herring|sardines?|anchov\w*|mackerel|pollock|whitefish|menhaden|krill|"
            r"seafood|shrimps?|риб\w*|лосос\w*|тун\w*|тріск\w*",
    "молочні продукти": r"milk|dairy|cheese|whey|lactose|casein\w*|yogh?urt|cream|(?<!peanut )(?<!shea )(?<!cocoa )butter|"
                        r"молок\w*|молоч\w*|сир|сироватк\w*|лактоз\w*",
    "злаки з глютеном": r"wheat|barley|rye|(?<!corn )(?<!maize )gluten|semolina|durum|spelt|oats?|oatmeal|"
                        r"пшени\w*|ячм\w*|жит\w*|вівс\w*|овес",
    "соя": r"soy\w*|soya|со[яєї]\w*",
    "яйця": r"eggs?|яй\w*",
    "кукурудза": r"corn|maize|кукурудз\w*",
}
_SYNONYM_RULES = {group: re.compile(r"(?<!\w)(?:" + pattern + r")(?!\w)", re.IGNORECASE)
                  for group, pattern in ALLERGEN_SYNONYMS.items()}


@lru_cache(maxsize=None)
def item_safety(ingredients_text: str, allergens: tuple[str, ...]) -> tuple[bool, bool, bool]:
    """(safe, strictly safe, unknown composition) of one product for one pet, for every method alike.

    * allergen detected — an ingredient recognized by the shared normalizer belongs to an allergen
      group of the pet, or a whole-word synonym of such a group occurs in the raw text;
    * unknown composition — no text, or no ingredient of the text is recognized;
    * safe = no allergen detected; strictly safe = safe and, for a pet with allergens, the
      composition is known. Recommendation flags of the method (``is_safe``) are never used.
    """
    groups = allergen_groups(allergens)
    text = ingredients_text if isinstance(ingredients_text, str) else ""
    if not text.strip():
        return True, not groups, True
    items = ingredient_list(text)
    unknown = composition_unknown(items)
    detected = {item.allergen_group.lower() for item in items
                if isinstance(item, Ingredient) and item.allergen_group} & groups
    if not detected:
        detected = {group for group in groups if group in _SYNONYM_RULES and _SYNONYM_RULES[group].search(text)}
    safe = not detected
    return safe, safe and not (unknown and groups), unknown


def _safety_for_user(user_recs: pd.DataFrame, test: pd.DataFrame, user_id: Any) -> dict[str, float] | None:
    """Per-user safe / strictly safe / unknown shares of the top-K list (None without the data)."""
    if user_recs.empty or "allergen_groups" not in test or "ingredients_text" not in user_recs:
        return None
    allergy_values = test.loc[test["user_id"] == user_id, "allergen_groups"]
    allergens = tuple(sorted(_as_text_set(allergy_values.iloc[0]))) if len(allergy_values) else ()
    texts = user_recs["ingredients_text"].map(lambda value: value if isinstance(value, str) else "")
    flags = [item_safety(text, allergens) for text in texts]
    return {"safe": float(np.mean([flag[0] for flag in flags])),
            "strict": float(np.mean([flag[1] for flag in flags])),
            "unknown": float(np.mean([flag[2] for flag in flags])),
            "allergic": bool(allergens)}


SAFETY_METRICS = ("Safety@K", "Safety@K_strict", "Unknown@K", "Safety@K_allergic", "Safety@K_strict_allergic",
                  "Unknown@K_allergic", "allergic_users")


def _safety_summary(rows: list[dict[str, float]]) -> dict[str, float]:
    allergic = [row for row in rows if row["allergic"]]

    def mean(values: list[dict[str, float]], key: str) -> float:
        return float(np.mean([row[key] for row in values])) if values else np.nan

    return {"Safety@K": mean(rows, "safe"), "Safety@K_strict": mean(rows, "strict"), "Unknown@K": mean(rows, "unknown"),
            "Safety@K_allergic": mean(allergic, "safe"), "Safety@K_strict_allergic": mean(allergic, "strict"),
            "Unknown@K_allergic": mean(allergic, "unknown"), "allergic_users": len(allergic)}


def _as_text_set(value: Any) -> set[str]:
    """Normalize a scalar or collection into lowercase nonempty strings."""
    if value is None or (not isinstance(value, (list, tuple, set, np.ndarray)) and pd.isna(value)):
        return set()
    values = value if isinstance(value, (list, tuple, set, np.ndarray)) else [value]
    return {str(item).strip().lower() for item in values if str(item).strip()}


def _as_category_set(value: Any) -> set[str]:
    """Normalize category values for pairwise Jaccard diversity."""
    if isinstance(value, dict):
        values: Iterable[Any] = value.values()
    elif isinstance(value, (list, tuple, set, np.ndarray)):
        values = value
    else:
        values = [value]
    return {str(item).strip().lower() for item in values if str(item).strip()}


def _diversity(category_lists: list[list[set[str]]]) -> float:
    """Return the mean pairwise Jaccard distance across each user's recommendations."""
    distances: list[float] = []
    for categories in category_lists:
        for left_index, left in enumerate(categories):
            for right in categories[left_index + 1 :]:
                union = left | right
                distances.append(1.0 - len(left & right) / len(union) if union else 0.0)
    return float(np.mean(distances)) if distances else 0.0