"""Rebuild data/processed/profiles.parquet from the training history only (no test leakage).

prepare_amazon.py built pet profiles (species, age group, modeled allergens "absent from the
history") from each user's whole history, including the validation and test interactions. This
script reuses the already prepared reviews/products (no re-download, no OPFF re-matching), checks
that the old function reproduces the saved profiles and that temporal_split reproduces the saved
splits, then writes train-only profiles and reports how many users changed.

    python experiments/rebuild_profiles.py            # writes profiles.parquet, keeps profiles_v1.parquet
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petmind.data_prep import build_pet_profiles, temporal_split  # noqa: E402


def _normalized(profiles: pd.DataFrame) -> pd.DataFrame:
    frame = profiles.copy()
    frame["allergen_groups"] = frame.allergen_groups.map(lambda value: tuple(sorted(value)) if value is not None else ())
    return frame.set_index("user_id").sort_index()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default=str(ROOT / "data" / "processed"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", default=str(ROOT / "experiments" / "results" / "profiles_rebuild.json"))
    args = parser.parse_args()
    data = Path(args.data)
    reviews, products = pd.read_parquet(data / "reviews.parquet"), pd.read_parquet(data / "products.parquet")
    # Parquet returns list columns as numpy arrays; prepare_amazon.py passed plain lists.
    products["categories"] = products.categories.map(lambda value: list(value) if value is not None else [])
    backup = data / "profiles_v1.parquet"
    if not backup.exists():
        shutil.copy2(data / "profiles.parquet", backup)
    saved = _normalized(pd.read_parquet(backup))

    splits = temporal_split(reviews)
    for name in ("train", "val", "test"):
        stored = pd.read_parquet(data / f"{name}.parquet")
        assert splits[name].reset_index(drop=True).equals(stored.reset_index(drop=True)), f"{name} split differs"
    old = _normalized(build_pet_profiles(reviews, products, random_state=args.seed, train_only=False))
    assert old.equals(saved), "the full-history function does not reproduce the saved profiles"

    new_raw = build_pet_profiles(reviews, products, random_state=args.seed, train_only=True)
    new = _normalized(new_raw)
    species = old.pet_species != new.pet_species
    age = old.age_group != new.age_group
    allergens = old.allergen_groups != new.allergen_groups
    report = {
        "users": int(len(new)),
        "species_changed": int(species.sum()),
        "species_transitions": {f"{a}->{b}": int(n) for (a, b), n in
                                pd.crosstab(old.pet_species[species], new.pet_species[species]).stack().items() if n},
        "age_group_changed": int(age.sum()),
        "allergen_set_changed": int(allergens.sum()),
        "allergic_users_v1": int(old.allergen_groups.map(len).gt(0).sum()),
        "allergic_users_v2": int(new.allergen_groups.map(len).gt(0).sum()),
        "species_or_allergens_changed": int((species | allergens).sum()),
        "any_field_changed": int((species | age | allergens).sum()),
        "species_v1": old.pet_species.value_counts().to_dict(),
        "species_v2": new.pet_species.value_counts().to_dict(),
        "age_group_v1": old.age_group.value_counts().to_dict(),
        "age_group_v2": new.age_group.value_counts().to_dict(),
    }
    new_raw.to_parquet(data / "profiles.parquet", index=False)
    Path(args.report).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
