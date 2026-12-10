"""The shared ingredient normalizer of the core, the web application and the experiments."""

import sys
from pathlib import Path

import pytest

from petmind.composition import Ingredient, allergen_groups, composition_score, ingredient_list, is_safe
from petmind.normalizer import IngredientNormalizer, default_normalizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from app.safety import SafetyEvaluator  # noqa: E402

ALLERGEN_KEYS = {"chicken": "птиця", "beef": "яловичина", "fish": "риба", "dairy": "молочні продукти",
                 "wheat": "злаки з глютеном", "soy": "соя", "egg": "яйця", "corn": "кукурудза"}


def _variants(text):
    return [item.variant if isinstance(item, Ingredient) else item for item in ingredient_list(text)]


@pytest.mark.parametrize("key,group", sorted(ALLERGEN_KEYS.items()))
def test_every_experiment_allergen_key_maps_to_a_dictionary_group(key, group):
    assert allergen_groups([key]) == {group}
    assert group in default_normalizer().groups


@pytest.mark.parametrize("token,variant", [
    ("dried egg", "egg"), ("dried egg product", "egg product"), ("deboned chicken", "chicken"),
    ("ground whole grain corn", "corn"), ("menhaden fish meal", "fish meal"), ("dried whey", "whey"),
    ("chicken by-product meal", "chicken"),
])
def test_word_variants_are_recognized_without_exact_string(token, variant):
    assert _variants(token) == [variant]


def test_and_split_uses_the_normalizer_and_keeps_dictionary_phrases():
    assert _variants("chicken and turkey meal, meat and animal derivatives") == [
        "chicken", "turkey", "meat and animal derivatives"]
    assert _variants("chicken (14 %). Salmon and potato") == ["chicken", "salmon", "potato"]


def test_plant_butters_are_not_dairy():
    assert _variants("peanut butter") == ["peanut butter"]
    assert _variants("butter") == ["milk"]


def test_core_and_backend_produce_the_same_ingredients():
    evaluator = SafetyEvaluator()
    for text in ("Deboned chicken, chicken meal (20%), brown rice, dried egg product, fish oil",
                 "М'ясо птиці 30 %, рис, кукурудза", "meat and animal derivatives (4% chicken), cereals", ""):
        assert evaluator.items(text) == ingredient_list(text)
        assert evaluator.composition(text, ["курятина"])["safe"] == composition_score(text, allergens=["курятина"])["safe"]


def test_is_safe_detects_word_variants_for_allergic_pets():
    assert not is_safe(ingredient_list("deboned turkey, rice"), ["chicken"])
    assert not is_safe(ingredient_list("rice, dried egg product"), ["egg"])
    assert is_safe(ingredient_list("salmon, rice"), ["chicken"])


def test_custom_dictionary_uses_only_patterns_of_its_variants():
    dictionary = {"chicken": Ingredient("chicken", "курятина", "птиця", 1.0)}
    normalizer = IngredientNormalizer.for_dictionary(dictionary)
    assert [item.variant for item in normalizer.items("deboned chicken, hen")] == ["chicken", "chicken"]
    assert ingredient_list("salmon", dictionary) == ["salmon"]
