"""v3: Safe is applied before the top-N candidates are selected (src/petmind/pipeline.py).

Synthetic tests always run. The real-data tests compare against the v2 lists kept in
experiments/results_v2 and skip when the processed data or those lists are not on this machine.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import petmind.pipeline as pipeline_module
from petmind.composition import composition_score
from petmind.pipeline import PipelineOptions, RecommendationPipeline
from petmind.profiles import ProductEmbedder


class FakeModel:
    def encode(self, texts, **kwargs):
        return np.ones((len(texts), 384), dtype=np.float32)


def _toy_pipeline():
    # Equal embeddings and one purchase: every s_cand ties, so candidates are ordered by item_id and the
    # three "A*" (chicken) items fill a top-3 candidate set before the safe "Z*" (salmon) items.
    rows = [{"parent_asin": f"A{i}", "ingredients_text": "chicken, rice"} for i in range(5)]
    rows += [{"parent_asin": f"Z{i}", "ingredients_text": "salmon, rice"} for i in range(2)]
    rows += [{"parent_asin": "U0", "ingredients_text": ""}]  # unknown composition
    products = pd.DataFrame([{**row, "title": row["parent_asin"], "species": "cat", "price": 1.0} for row in rows])
    interactions = pd.DataFrame([{"user_id": "me", "parent_asin": "Z1", "rating": 5.0, "timestamp": 1.0},
                                 {"user_id": "free", "parent_asin": "A0", "rating": 5.0, "timestamp": 1.0}])
    profiles = pd.DataFrame([
        {"user_id": "me", "pet_species": "cat", "allergen_groups": ["птиця"], "preference_state": {}},
        {"user_id": "free", "pet_species": "cat", "allergen_groups": [], "preference_state": {}},
    ])
    vectors = {row["parent_asin"]: np.ones(384, dtype=np.float32) for row in rows}
    return RecommendationPipeline(interactions, products, profiles, item_embeddings=vectors,
                                  product_embedder=ProductEmbedder(model=FakeModel()), build_rag_index=False)


def _capture_candidates(monkeypatch):
    seen = []
    original = pipeline_module.generate_candidates

    def capture(*args, **kwargs):
        result = original(*args, **kwargs)
        seen.append(result.copy())
        return result

    monkeypatch.setattr(pipeline_module, "generate_candidates", capture)
    return seen


def test_allergic_pet_with_safe_products_gets_a_non_empty_list(monkeypatch):
    pipeline = _toy_pipeline()
    items = pipeline.recommend("me", use_llm=False, options=PipelineOptions(candidate_count=3))
    assert [item.item_id for item in items] and {item.item_id for item in items} <= {"Z0", "Z1"}
    assert all(item.safe_badge for item in items)


def test_v2_selection_would_have_left_the_allergic_pet_without_recommendations(monkeypatch):
    # The defect fixed in v3: the same toy case with the pre-v3 "all safe" candidate mask.
    pipeline = _toy_pipeline()
    monkeypatch.setattr(pipeline, "safety_mask", lambda *args: {item: True for item in pipeline.products.parent_asin})
    assert pipeline.recommend("me", use_llm=False, options=PipelineOptions(candidate_count=3)) == []


def test_no_candidate_is_unsafe_before_rerank(monkeypatch):
    seen = _capture_candidates(monkeypatch)
    pipeline = _toy_pipeline()
    pipeline.recommend("me", use_llm=False, options=PipelineOptions(candidate_count=50))
    candidates = seen[-1].item_id.tolist()
    texts = pipeline.products.set_index("parent_asin").ingredients_text
    assert candidates and all(composition_score(texts[item], allergens=["птиця"])["safe"] for item in candidates)
    assert "U0" not in candidates  # unknown composition is blocked for an allergic pet (block_if_allergic)


def test_pet_without_allergens_keeps_every_candidate(monkeypatch):
    seen = _capture_candidates(monkeypatch)
    pipeline = _toy_pipeline()
    pipeline.recommend("free", use_llm=False, options=PipelineOptions(candidate_count=50))
    assert set(seen[-1].item_id) == set(pipeline.products.parent_asin)


def test_safety_mask_is_cached_per_species_allergens_and_policy(monkeypatch):
    pipeline = _toy_pipeline()
    calls = []
    original = pipeline_module.ingredient_list
    monkeypatch.setattr(pipeline_module, "ingredient_list", lambda text: calls.append(text) or original(text))
    first = pipeline.safety_mask("cat", ["птиця"], "block_if_allergic")
    assert pipeline.safety_mask("cat", ["птиця"], "block_if_allergic") is first
    assert first == {"A0": False, "A1": False, "A2": False, "A3": False, "A4": False,
                     "Z0": True, "Z1": True, "U0": False}
    allow = pipeline.safety_mask("cat", ["птиця"], "allow")
    assert allow["U0"] is True and allow is not first
    # Each distinct declaration is parsed once per catalog, whatever the number of masks.
    assert sorted(calls) == sorted({"chicken, rice", "salmon, rice", ""})


def test_no_filter_option_keeps_v2_candidate_selection(monkeypatch):
    seen = _capture_candidates(monkeypatch)
    pipeline = _toy_pipeline()
    pipeline.recommend("me", use_llm=False, options=PipelineOptions(candidate_count=3, use_safety_filter=False))
    assert seen[-1].item_id.tolist() == ["A0", "A1", "A2"]


# --- real data: the 2 000-user E1 sample (seed 42) against the v2 lists ---------------------------------

DATA = ROOT / "data" / "processed"
V2_MAIN = (ROOT / "experiments" / "results_v2" / "recs"
           / "Запропонований_метод__без_LLM_переранжування__2000_42.parquet")


@pytest.fixture(scope="module")
def real():
    if not (DATA / "train.parquet").exists() or not (DATA / "product_embeddings.npy").exists() or not V2_MAIN.exists():
        pytest.skip("processed Amazon data or experiments/results_v2 lists are not available")
    sys.path.insert(0, str(ROOT / "experiments"))
    run_e1 = pytest.importorskip("run_e1")
    train, _, _, products, profiles, users = run_e1.load_data(DATA, 42, 2000)
    embedder = ProductEmbedder(cache_path=DATA / "product_embeddings.npy")
    pipeline = RecommendationPipeline(train, products, profiles, llm_client=None, product_embedder=embedder,
                                      build_rag_index=False)
    pipeline._product_embeddings()
    allergic = set(profiles.loc[profiles.allergen_groups.map(len) > 0, "user_id"])
    return run_e1, pipeline, users, allergic


def _fast_helpers(monkeypatch, run_e1):
    # The v2 lists were built with these bit-identical helpers (experiments/run_e1.py); use them too.
    monkeypatch.setattr(pipeline_module, "generate_candidates", run_e1.FastCandidates())
    monkeypatch.setattr(pipeline_module, "composition_score", run_e1._cached_composition())
    monkeypatch.setattr(run_e1.core_rerank, "cosine_similarity", run_e1.fast_cosine_similarity)


def test_real_users_without_allergens_match_v2_bit_for_bit(real, monkeypatch):
    run_e1, pipeline, users, allergic = real
    _fast_helpers(monkeypatch, run_e1)
    sample = [user for user in users if user not in allergic][:20]
    assert len(sample) == 20
    fast = pipeline_module.generate_candidates
    captured = []

    def both(user_id, interactions, products, embeddings, vector, *, safe=None, **kwargs):
        v3 = fast(user_id, interactions, products, embeddings, vector, safe=safe, **kwargs)
        v2 = fast(user_id, interactions, products, embeddings, vector, safe={item: True for item in safe}, **kwargs)
        captured.append((v2, v3))
        return v3

    monkeypatch.setattr(pipeline_module, "generate_candidates", both)
    v3 = run_e1._pipeline_recs(pipeline, sample, None, use_llm=False)
    for v2_candidates, v3_candidates in captured:
        pd.testing.assert_frame_equal(v2_candidates, v3_candidates, check_exact=True)
    v2 = pd.read_parquet(V2_MAIN)
    v2 = v2.loc[v2.user_id.isin(sample)].reset_index(drop=True)
    pd.testing.assert_frame_equal(v3.reset_index(drop=True), v2, check_exact=True)


def test_real_allergic_users_get_only_safe_candidates(real, monkeypatch):
    run_e1, pipeline, users, allergic = real
    _fast_helpers(monkeypatch, run_e1)
    seen = _capture_candidates(monkeypatch)
    sample = [user for user in users if user in allergic][:20]
    v2 = pd.read_parquet(V2_MAIN)
    v3_lists = []
    for user in sample:
        _, allergens, _ = pipeline._profile(user)
        before = len(seen)
        items = pipeline.recommend(user, use_llm=False)
        assert len(seen) == before + 1
        texts = pipeline.products.set_index("parent_asin").ingredients_text
        assert all(composition_score(str(texts[item] or ""), allergens=allergens)["safe"]
                   for item in seen[-1].item_id)
        assert all(item.safe_badge for item in items)
        v3_lists.append(len(items))
    # The fixed defect: in v2 most of these users had empty lists; with safe candidates far fewer do.
    v2_empty = sum(user not in set(v2.user_id) for user in sample)
    assert sum(length == 0 for length in v3_lists) <= v2_empty
