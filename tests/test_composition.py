from petmind.composition import composition_score, ingredient_list, load_dictionary, tokenize


def test_tokenize_removes_percentages_and_numeric_parentheses():
    assert tokenize("Chicken (25%), wheat 10%; rice (12)") == ["chicken", "wheat", "rice"]


def test_cat_with_poultry_allergy_and_chicken_first_is_unsafe():
    result = composition_score(
        "chicken, rice", allergens=["птиця"], nutrients={"protein": 30, "fat": 15}, moisture=10
    )
    assert result["safe"] is False
    assert result["S_comp"] == 0


def test_unspecified_animal_derivatives_are_risky_for_any_allergy():
    result = composition_score(
        "meat and animal derivatives", allergens=["риба"], nutrients={"protein": 30, "fat": 15}
    )
    assert result["safe"] is False
    assert result["S_comp"] == 0


def test_missing_nutrients_are_flagged_and_unknown_term_retained():
    items = ingredient_list("unlisted ingredient", load_dictionary())
    assert items == ["unlisted ingredient"]
    result = composition_score("rice", nutrients=None)
    assert result["S_nutr"] == 0.5
    assert result["nutrient_data_missing"] is True


def test_tokenize_keeps_names_inside_parentheses_with_numbers():
    dictionary = load_dictionary()
    assert tokenize("rice, chicken (14 %), maize", dictionary) == ["rice", "chicken", "maize"]
    assert tokenize("meat and animal derivatives (4 % chicken), rice", dictionary) == [
        "meat and animal derivatives", "chicken", "rice"]
    assert tokenize("vitamins [vitamin d3 1,500 iu], salmon (4.5%)", dictionary) == [
        "vitamins", "vitamin d3 iu", "salmon"]


def test_tokenize_splits_two_ingredients_joined_by_and():
    dictionary = load_dictionary()
    assert tokenize("chicken and turkey meal, salmon & potato", dictionary) == [
        "chicken", "turkey meal", "salmon", "potato"]
    # A dictionary phrase stays whole; a phrase with no known part is not guessed apart.
    assert tokenize("meat and animal derivatives, fruits and vegetables", dictionary) == [
        "meat and animal derivatives", "fruits and vegetables"]


def test_tokenize_treats_full_stops_but_not_decimal_points_as_separators():
    dictionary = load_dictionary()
    assert tokenize("cereals. chicken and turkey meal. beef 4.5%, rice.", dictionary) == [
        "cereals", "chicken", "turkey meal", "beef", "rice"]
    assert tokenize("4.5 kg bag") == ["4.5 kg bag"]


def test_and_split_exposes_allergen_after_full_stop():
    items = ingredient_list("rice. chicken and turkey meal", load_dictionary())
    groups = [item.allergen_group for item in items if hasattr(item, "allergen_group")]
    assert "птиця" in groups
    assert composition_score("rice. chicken and turkey meal", allergens=["птиця"])["safe"] is False


def test_unknown_composition_policy_blocks_only_allergic_pets():
    for text in ("", "unlisted ingredient"):
        assert composition_score(text, allergens=["птиця"])["safe"] is False
        assert composition_score(text, allergens=["птиця"], unknown_composition_policy="allow")["safe"] is True
        assert composition_score(text, allergens=[])["safe"] is True
        assert composition_score(text)["composition_unknown"] is True
    # A recognized declaration without the allergen stays safe under the default policy.
    assert composition_score("rice, salmon", allergens=["птиця"])["safe"] is True


def test_unknown_composition_policy_rejects_unknown_values():
    import pytest
    with pytest.raises(ValueError):
        composition_score("rice", unknown_composition_policy="ignore")


def test_dairy_allergen_key_matches_dairy_group():
    assert composition_score("rice, milk", allergens=["dairy"])["safe"] is False
    assert composition_score("rice, salmon", allergens=["dairy"])["safe"] is True
