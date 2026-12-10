"""The single ingredient and allergen normalizer of PetMind (core, backend, experiments).

Before 2026-12 the core matched declaration tokens to ``data/ingredient_normalization.csv`` by exact
string only, while the web application put a regex normalizer in front of it
(``backend/app/safety/ingredients.py``). Both now use this class:

* every dictionary variant is also found as a whole phrase inside a longer token
  ("deboned chicken" → chicken, "dried egg product" → egg product);
* curated regex patterns (``data/ingredient_patterns.csv``) add synonyms and Ukrainian word forms
  ("fowl" → poultry, "курятина" → chicken, "lactose" → milk), each mapped to a dictionary variant;
* when a token names a specific allergen group, the generic "undetermined animal derivatives" match
  of the same token is dropped ("chicken by-product meal" → chicken, not chicken + unknown meat).

Tokenization is the core ``composition.tokenize`` (percentages, bracketed numbers, "X and Y",
full stops), so one declaration gives the same ingredients everywhere.
"""

from __future__ import annotations

import csv
import logging
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Mapping

from .composition import DEFAULT_DICTIONARY, UNSPECIFIED_RISK, Ingredient, load_dictionary, tokenize

logger = logging.getLogger("petmind.safety")
DEFAULT_PATTERNS = DEFAULT_DICTIONARY.parent / "ingredient_patterns.csv"
_APOSTROPHES = str.maketrans({"’": "'", "ʼ": "'", "`": "'", "´": "'"})
_PERCENT = re.compile(r"\b\d+(?:[.,]\d+)?\s*%")
_SPACES = re.compile(r"\s+")


@dataclass(frozen=True)
class _Match:
    start: int
    end: int
    variant: str


def _clean(text: str) -> str:
    value = text.lower().translate(_APOSTROPHES)
    value = _PERCENT.sub(" ", value)
    return _SPACES.sub(" ", value).strip(" \t\r\n.,;:-()[]")


def read_patterns(path: Path = DEFAULT_PATTERNS) -> list[tuple[str, str]]:
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return [(row["pattern"], row["variant"].strip().lower()) for row in csv.DictReader(stream)]


class IngredientNormalizer:
    """Maps declaration tokens and profile allergens to dictionary variants and allergen groups."""

    def __init__(self, dictionary: Mapping[str, Ingredient], patterns: Iterable[tuple[str, str]] = (), *,
                 skip_unknown_patterns: bool = False) -> None:
        self.dictionary = dict(dictionary)
        rules: list[tuple[re.Pattern[str], str]] = []
        # Every dictionary variant matches as a whole phrase, longest first.
        for variant in sorted(self.dictionary, key=len, reverse=True):
            rules.append((re.compile(r"(?<!\w)" + re.escape(variant) + r"(?!\w)"), variant))
        for pattern, variant in patterns:
            if variant not in self.dictionary:
                if skip_unknown_patterns:
                    continue
                raise ValueError(f"pattern {pattern!r} maps to unknown dictionary variant {variant!r}")
            rules.append((re.compile(pattern, re.IGNORECASE), variant))
        self._rules = rules
        self._variant_cache: dict[str, tuple[str, ...]] = {}
        self._allergen_cache: dict[tuple[str, ...], tuple[str, ...]] = {}
        self.groups = sorted({item.allergen_group for item in self.dictionary.values()
                              if item.allergen_group and item.allergen_group != UNSPECIFIED_RISK})

    @classmethod
    def from_files(cls, dictionary_path: Path = DEFAULT_DICTIONARY, patterns_path: Path = DEFAULT_PATTERNS
                   ) -> "IngredientNormalizer":
        return cls(load_dictionary(dictionary_path), read_patterns(patterns_path))

    @classmethod
    def for_dictionary(cls, dictionary: Mapping[str, Ingredient]) -> "IngredientNormalizer":
        """Normalizer over a custom dictionary: the default patterns whose variant it contains."""
        return cls(dictionary, read_patterns(), skip_unknown_patterns=True)

    def _group(self, variant: str) -> str:
        return self.dictionary[variant].allergen_group

    def variants_in(self, part: str) -> list[str]:
        """Dictionary variants found in one declaration part, in text order (longest match wins)."""
        text = _clean(part)
        if not text:
            return []
        cached = self._variant_cache.get(text)
        if cached is not None:
            return list(cached)
        if text in self.dictionary:
            variants = [text]
        else:
            found: list[_Match] = []
            for rule, variant in self._rules:
                for match in rule.finditer(text):
                    if not any(m.start < match.end() and match.start() < m.end for m in found):
                        found.append(_Match(match.start(), match.end(), variant))
            found.sort(key=lambda m: m.start)
            variants = list(dict.fromkeys(m.variant for m in found))
            specific = [v for v in variants if self._group(v) and self._group(v) != UNSPECIFIED_RISK]
            if specific:
                # "chicken by-product meal" names its source: the generic meat rule adds no risk flag.
                variants = [v for v in variants if self._group(v) != UNSPECIFIED_RISK]
        self._variant_cache[text] = tuple(variants)
        return variants

    def recognizes(self, part: str) -> bool:
        return bool(self.variants_in(part))

    def tokens(self, text: str | None) -> list[str]:
        """Core tokenization; "X and Y" is split when a part is recognized and the phrase is no variant."""
        if not text:
            return []
        return tokenize(str(text).translate(_APOSTROPHES), self.dictionary, recognize=self.recognizes)

    def items(self, text: str | None) -> list[Ingredient | str]:
        """Ordered ingredients I_i: recognized tokens become dictionary entries, others stay strings."""
        result: list[Ingredient | str] = []
        for token in self.tokens(text):
            variants = self.variants_in(token)
            if variants:
                result.extend(self.dictionary[variant] for variant in variants)
            else:
                result.append(token)
        return result

    def parts(self, text: str | None) -> list[str]:
        return self.tokens(text)

    def canonical_text(self, text: str | None) -> str:
        """Declaration rewritten with dictionary variants (unknown parts kept)."""
        values = [item.variant if isinstance(item, Ingredient) else _clean(item) for item in self.items(text)]
        return ", ".join(dict.fromkeys(value for value in values if value))

    def unknown_parts(self, text: str | None) -> list[str]:
        return [_clean(token) for token in self.tokens(text) if not self.variants_in(token)]

    def allergen_groups(self, allergens: Iterable[str] | None) -> list[str]:
        """Profile allergens ("курятина", "dairy", "chicken", "птиця") → canonical allergen groups."""
        key = tuple(str(value) for value in (allergens or []))
        cached = self._allergen_cache.get(key)
        if cached is not None:
            return list(cached)
        groups: list[str] = []
        for raw in key:
            value = _clean(raw)
            if not value:
                continue
            if value in self.groups:
                groups.append(value)
                continue
            matched = [self._group(v) for v in self.variants_in(value) if self._group(v)]
            matched = [g for g in matched if g != UNSPECIFIED_RISK]
            if matched:
                groups.extend(matched)
            else:
                # Keep the raw value so it is never silently dropped; it can still match a group name.
                logger.warning("Unknown allergen in pet profile: %r", raw)
                groups.append(value)
        result = tuple(dict.fromkeys(groups))
        self._allergen_cache[key] = result
        return list(result)


@lru_cache(maxsize=1)
def default_normalizer() -> IngredientNormalizer:
    return IngredientNormalizer.from_files()


def normalizer_for(dictionary: Mapping[str, Ingredient] | None) -> IngredientNormalizer:
    """The default normalizer, or one over a custom dictionary (tests, experiments)."""
    default = default_normalizer()
    if dictionary is None or dictionary is default.dictionary or dictionary == default.dictionary:
        return default
    return IngredientNormalizer.for_dictionary(dictionary)
