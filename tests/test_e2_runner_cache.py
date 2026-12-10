"""E2 runner reads caches pickled before the core package was renamed petrec -> petmind."""

import pickle
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
run_e2_llm = pytest.importorskip("run_e2_llm")

from petmind.composition import Ingredient  # noqa: E402


def test_old_package_name_in_pickle_is_mapped_to_petmind(tmp_path):
    item = Ingredient(variant="chicken", canonical_name="chicken", allergen_group="poultry", theta=1.0)
    data = pickle.dumps(item, protocol=2).replace(b"petmind.", b"petrec.")
    assert b"petrec.composition" in data
    with pytest.raises(ModuleNotFoundError):
        pickle.loads(data)
    path = tmp_path / "old.pkl"
    path.write_bytes(data)
    assert run_e2_llm.load_pickle(path) == item


def test_current_pickles_still_load(tmp_path):
    path = tmp_path / "new.pkl"
    path.write_bytes(pickle.dumps({"ids": ["a:0"]}))
    assert run_e2_llm.load_pickle(path) == {"ids": ["a:0"]}
