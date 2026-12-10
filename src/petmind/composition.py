"""Ingredient normalization and transparent pet-food composition scoring."""

from __future__ import annotations

import csv
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from . import config

DEFAULT_DICTIONARY = Path(__file__).resolve().parents[2] / "data" / "ingredient_normalization.csv"
UNSPECIFIED_RISK = "невизначена (ризик)"


@dataclass(frozen=True)
class Ingredient:
    variant: str
    canonical_name: str
    allergen_group: str
    theta: float


UNKNOWN_COMPOSITION_POLICIES = ("allow", "block_if_allergic")
DEFAULT_UNKNOWN_COMPOSITION_POLICY = "block_if_allergic"
_PERCENT = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?\s*%")
_PARENTHESIS = re.compile(r"[(\[]([^()\[\]]*)[)\]]")
_NUMBER = re.compile(r"(?<![\w.,])\d+(?:[.,]\d+)?(?![\w.,]*\w)")
_SEPARATORS = re.compile(r"[,;]|(?<!\d)\.|\.(?!\d)")
_CONJUNCTION = re.compile(r"\s+(?:and|&)\s+")
_STRIP = " \t\r\n.,;:-"


def _unwrap_parentheses(value: str) -> str:
    """Drop numbers inside (…)/[…] and turn the brackets into separators, keeping the names."""
    while True:
        unwrapped = _PARENTHESIS.sub(lambda match: ", " + _NUMBER.sub(" ", match.group(1)) + ", ", value)
        if unwrapped == value:
            return unwrapped
        value = unwrapped


def _split_conjunction(part: str, known: Mapping[str, Any] | None,
                       recognize: Callable[[str], bool] | None = None) -> list[str]:
    """Split "X and Y" into two ingredients unless the whole phrase is a dictionary variant."""
    if (known is None and recognize is None) or (known is not None and part in known) or not _CONJUNCTION.search(part):
        return [part]
    pieces = [piece.strip(_STRIP) for piece in _CONJUNCTION.split(part) if piece.strip(_STRIP)]
    test = recognize or (lambda piece: piece in known)
    # Only a split that yields at least one recognized ingredient is treated as two ingredients.
    return pieces if any(test(piece) for piece in pieces) else [part]


def tokenize(text: str | None, dictionary: Mapping[str, Any] | None = None, *,
             recognize: Callable[[str], bool] | None = None) -> list[str]:
    """Lowercase and split an ingredient declaration into ordered ingredient names.

    Percentages and numbers inside brackets are removed while the ingredient names next to them
    are kept ("chicken (14 %)" → "chicken"; "derivatives (4 % chicken)" → "derivatives", "chicken").
    Commas, semicolons, brackets and full stops (not decimal points) separate ingredients. When a
    dictionary (or a ``recognize`` predicate, see ``petmind.normalizer``) is given, "X and Y" is
    split into two ingredients unless the phrase itself is a dictionary variant ("meat and animal
    derivatives") or neither part is recognized.
    """
    if not text:
        return []
    value = str(text).lower()
    value = _PERCENT.sub(" ", value)
    value = _unwrap_parentheses(value)
    value = value.replace("(", ",").replace(")", ",").replace("[", ",").replace("]", ",")
    tokens: list[str] = []
    for part in _SEPARATORS.split(value):
        part = re.sub(r"\s+", " ", part).strip(_STRIP)
        if part:
            tokens.extend(_split_conjunction(part, dictionary, recognize))
    return tokens


def load_dictionary(path: str | Path = DEFAULT_DICTIONARY) -> dict[str, Ingredient]:
    """Read variant → canonical/group/theta mappings from a CSV file."""
    result: dict[str, Ingredient] = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            variant = row["variant"].strip().lower()
            theta = float(row["theta"])
            if not 0 <= theta <= 1:
                raise ValueError(f"theta must be between 0 and 1 for {variant!r}")
            result[variant] = Ingredient(
                variant, row["canonical_name"].strip(), row.get("allergen_group", "").strip(), theta
            )
    return result


def build_dictionary_from_counter(
    counts: Counter[str] | Mapping[str, int], output_path: str | Path,
    suggestions: Mapping[str, Ingredient] | None = None, limit: int = 100,
) -> list[str]:
    """Write the 60–100 most frequent ingredients with supplied reviewed mappings.

    Unmapped frequent terms are written with themselves as the provisional name,
    blank group, and neutral theta, making the generated CSV ready for review.
    """
    if not 60 <= limit <= 100:
        raise ValueError("limit must be between 60 and 100")
    selected = [term.strip().lower() for term, _ in Counter(counts).most_common(limit) if term.strip()]
    lookup = suggestions or {}
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["variant", "canonical_name", "allergen_group", "theta"])
        for term in selected:
            item = lookup.get(term)
            writer.writerow([term, item.canonical_name if item else term,
                             item.allergen_group if item else "", item.theta if item else 0.5])
    return selected


def ingredient_list(text: str | None, dictionary: Mapping[str, Ingredient] | None = None, *,
                    normalizer: Any = None) -> list[Ingredient | str]:
    """Return ordered I_i = N(T(c_i)); unknown terms remain visible as strings.

    N is the shared ``petmind.normalizer.IngredientNormalizer`` (whole-word dictionary variants and
    regex synonyms); with a custom ``dictionary`` only the patterns of its variants are used.
    """
    from .normalizer import normalizer_for
    return (normalizer or normalizer_for(dictionary)).items(text)


def allergen_groups(allergens: Iterable[str] = (), *, normalizer: Any = None) -> set[str]:
    """Profile allergens (keys such as "dairy", dictionary variants or group names) → lowercase groups."""
    from .normalizer import default_normalizer
    values = [str(value) for value in allergens if str(value).strip()]
    return {group.lower() for group in (normalizer or default_normalizer()).allergen_groups(values)}


def composition_unknown(items: Iterable[Ingredient | str]) -> bool:
    """True when no ingredient of the declaration is recognized (empty or unmatched text)."""
    return not any(isinstance(item, Ingredient) for item in items)


def suggest_canonical(variant: str, llm_client: Any) -> dict[str, Any]:
    """Ask an LLM for a proposed mapping and return it for manual review only."""
    prompt = ("Suggest a canonical pet-food ingredient mapping as JSON with keys "
              "canonical_name, allergen_group, theta (0..1). Do not infer safety. "
              f"Ingredient: {variant}")
    if hasattr(llm_client, "complete"):
        proposal = llm_client.complete(prompt)
    elif hasattr(llm_client, "generate"):
        proposal = llm_client.generate(prompt)
    else:
        raise TypeError("llm_client must provide complete(prompt) or generate(prompt)")
    if isinstance(proposal, str):
        import json
        proposal = json.loads(proposal)
    if not isinstance(proposal, Mapping):
        raise ValueError("LLM proposal must be a mapping")
    theta = float(proposal.get("theta", 0.5))
    if not 0 <= theta <= 1:
        raise ValueError("proposed theta must be between 0 and 1")
    return {"variant": variant.strip().lower(), "canonical_name": str(proposal.get("canonical_name", variant)).strip(),
            "allergen_group": str(proposal.get("allergen_group", "")).strip(), "theta": theta,
            "status": "pending_manual_review"}


def _groups(items: Iterable[Ingredient | str]) -> set[str]:
    result = set()
    for item in items:
        if isinstance(item, Ingredient) and item.allergen_group:
            result.add(item.allergen_group)
    return result


def safety_explanation(items: Iterable[Ingredient | str], allergens: Iterable[str] = (), *,
                       unknown_composition_policy: str = "allow") -> str | None:
    """Return a deterministic Ukrainian explanation when known data marks an item unsafe.

    The unknown-composition reason is given only for ``"block_if_allergic"``; the default keeps
    single-ingredient checks (an unrecognized term is not an allergen by itself) unchanged.
    """
    listed = list(items)
    groups = {group.lower() for group in _groups(listed)}
    allergy_groups = allergen_groups(allergens)
    if UNSPECIFIED_RISK.lower() in groups and allergy_groups:
        return "Склад містить невизначені тваринні похідні за наявності алергії."
    matches = groups & allergy_groups
    if matches:
        return "Склад містить групу алергенів: " + ", ".join(sorted(matches)) + "."
    if unknown_composition_policy == "block_if_allergic" and allergy_groups and composition_unknown(listed):
        return "Склад товару невідомий, тому його неможливо перевірити на алергени."
    return None


def is_safe(
    items: Iterable[Ingredient | str], allergens: Iterable[str] = (), *,
    species: str | None = None, supported_species: Iterable[str] | None = None,
    age_group: str | None = None, supported_age_groups: Iterable[str] | None = None,
    unknown_composition_policy: str = DEFAULT_UNKNOWN_COMPOSITION_POLICY,
) -> bool:
    """Apply allergy, species and age suitability indicators in the safety equation.

    ``unknown_composition_policy`` decides a declaration with no recognized ingredient:
    ``"allow"`` keeps it safe; ``"block_if_allergic"`` makes it unsafe for a pet with at least
    one allergen (it cannot be checked) and keeps it allowed for a pet without allergens.
    """
    if unknown_composition_policy not in UNKNOWN_COMPOSITION_POLICIES:
        raise ValueError(f"unknown_composition_policy must be one of {UNKNOWN_COMPOSITION_POLICIES}")
    listed = list(items)
    groups = {value.lower() for value in _groups(listed)}
    allergy_set = allergen_groups(allergens)
    if unknown_composition_policy == "block_if_allergic" and allergy_set and composition_unknown(listed):
        return False
    if UNSPECIFIED_RISK.lower() in groups and allergy_set:
        return False
    if groups & allergy_set:
        return False
    if species is not None and supported_species is not None and species not in supported_species:
        return False
    if age_group is not None and supported_age_groups is not None and age_group not in supported_age_groups:
        return False
    return True


def nutrient_score(
    nutrients: Mapping[str, float | None] | None, *, moisture: float | None = None,
    minimums: Mapping[str, float] | None = None,
) -> tuple[float, bool]:
    """Score protein/fat minimums on dry matter; return (score, missing-data flag)."""
    thresholds = dict(minimums or {
        "protein": config.FEDIAF_MIN_PROTEIN_DRY_MATTER,
        "fat": config.FEDIAF_MIN_FAT_DRY_MATTER,
    })
    nutrients = nutrients or {}
    if any(nutrients.get(key) is None for key in thresholds) or moisture is None:
        return 0.5, True
    water = float(moisture)
    if not 0 <= water < 100:
        raise ValueError("moisture must be in [0, 100)")
    scores = []
    for key, minimum in thresholds.items():
        dry = 100.0 * float(nutrients[key]) / (100.0 - water)
        scores.append(1.0 - min(1.0, max(0.0, float(minimum) - dry) / float(minimum)))
    return sum(scores) / len(scores), False


def ingredient_quality(items: Iterable[Ingredient | str], decay: float = config.COMPOSITION_DECAY) -> float:
    """Compute position-discounted Q_ingr from theta values."""
    if not 0 < decay <= 1:
        raise ValueError("decay must be in (0, 1]")
    values = list(items)
    if not values:
        return 0.0
    weights = [decay ** index for index in range(len(values))]
    scores = [item.theta if isinstance(item, Ingredient) else 0.0 for item in values]
    return sum(w * s for w, s in zip(weights, scores)) / sum(weights)


def composition_score(
    ingredients: str | Iterable[Ingredient | str], *, allergens: Iterable[str] = (),
    nutrients: Mapping[str, float | None] | None = None, moisture: float | None = None,
    species: str | None = None, supported_species: Iterable[str] | None = None,
    age_group: str | None = None, supported_age_groups: Iterable[str] | None = None,
    dictionary: Mapping[str, Ingredient] | None = None,
    minimums: Mapping[str, float] | None = None,
    eta: float = config.COMPOSITION_NUTRIENT_WEIGHT, decay: float = config.COMPOSITION_DECAY,
    unknown_composition_policy: str = DEFAULT_UNKNOWN_COMPOSITION_POLICY,
) -> dict[str, Any]:
    """Return Safe, S_nutr, Q_ingr and S_comp along with ordered normalized ingredients."""
    if not 0 <= eta <= 1:
        raise ValueError("eta must be between 0 and 1")
    items = ingredient_list(ingredients, dictionary) if isinstance(ingredients, str) else list(ingredients)
    safe = is_safe(items, allergens, species=species, supported_species=supported_species,
                   age_group=age_group, supported_age_groups=supported_age_groups,
                   unknown_composition_policy=unknown_composition_policy)
    species_minimums = minimums
    if species_minimums is None and species in config.FEDIAF_MINIMUMS_DRY_MATTER:
        species_minimums = config.FEDIAF_MINIMUMS_DRY_MATTER[species]
    nutr, missing = nutrient_score(nutrients, moisture=moisture, minimums=species_minimums)
    quality = ingredient_quality(items, decay)
    score = float(safe) * (eta * nutr + (1 - eta) * quality)
    return {"safe": safe, "S_nutr": nutr, "nutrient_data_missing": missing,
            "Q_ingr": quality, "S_comp": score, "ingredients": items,
            "composition_unknown": composition_unknown(items)}
