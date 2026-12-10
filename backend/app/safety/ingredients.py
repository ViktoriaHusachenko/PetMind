"""Ingredient and allergen normalization of the web application.

Since the KRM review (2026-12) the normalizer lives in the core (``petmind.normalizer``) so that the
store, the agent and the offline experiments E1/E2 recognize ingredients and allergens identically.
This module only re-exports it for the backend imports.
"""

from __future__ import annotations

from petmind.normalizer import DEFAULT_PATTERNS, IngredientNormalizer, default_normalizer

__all__ = ["DEFAULT_PATTERNS", "IngredientNormalizer", "default_normalizer"]
