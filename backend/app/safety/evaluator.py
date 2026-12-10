"""The single deterministic safety decision used by catalog, recommendations, cart and agent."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from petmind.composition import Ingredient, composition_score, ingredient_list, is_safe, safety_explanation

from .ingredients import IngredientNormalizer, default_normalizer

SPECIES_MISMATCH = "Товар призначений для іншого виду тварин."


@dataclass(frozen=True)
class SafetyDecision:
    safe: bool
    reason: str | None
    items: list[Ingredient | str]
    allergen_groups: list[str]


class SafetyEvaluator:
    """Normalizes inputs, then applies the unchanged core `Safe` equation. Never consults an LLM."""

    def __init__(self, normalizer: IngredientNormalizer | None = None) -> None:
        self.normalizer = normalizer or default_normalizer()

    def items(self, ingredients_text: str | None) -> list[Ingredient | str]:
        return ingredient_list(ingredients_text, normalizer=self.normalizer)

    def allergen_groups(self, allergens: Iterable[str] | None) -> list[str]:
        return self.normalizer.allergen_groups(allergens)

    def evaluate(self, ingredients_text: str | None, allergens: Iterable[str] | None, *,
                 pet_species: str | None = None, product_species: str | None = None) -> SafetyDecision:
        items = self.items(ingredients_text)
        groups = self.allergen_groups(allergens)
        if pet_species and product_species and pet_species != product_species:
            return SafetyDecision(False, SPECIES_MISMATCH, items, groups)
        safe = bool(is_safe(items, groups))
        reason = None if safe else (self._named_allergens(items, groups)
                                    or safety_explanation(items, groups, unknown_composition_policy="block_if_allergic")
                                    or "Склад не пройшов перевірку безпечності.")
        return SafetyDecision(safe, reason, items, groups)

    @staticmethod
    def _named_allergens(items: list[Ingredient | str], groups: list[str]) -> str | None:
        # A named allergen ("chicken") explains better than the generic unspecified-derivatives rule.
        wanted = {group.lower() for group in groups}
        found = sorted({item.allergen_group for item in items
                        if isinstance(item, Ingredient) and item.allergen_group.lower() in wanted})
        return "Склад містить групу алергенів: " + ", ".join(found) + "." if found else None

    def is_allergen(self, item: Ingredient | str, allergens: Iterable[str] | None) -> bool:
        return bool(safety_explanation([item], self.allergen_groups(allergens)))

    def composition(self, ingredients_text: str | None, allergens: Iterable[str] | None, **kwargs: Any) -> dict[str, Any]:
        return composition_score(self.items(ingredients_text), allergens=self.allergen_groups(allergens), **kwargs)


_default: SafetyEvaluator | None = None


def default_evaluator() -> SafetyEvaluator:
    global _default
    if _default is None:
        _default = SafetyEvaluator()
    return _default
