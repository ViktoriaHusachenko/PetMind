"""MAE of the repeat-purchase forecast (KRM 3.7–3.11) on synthetic pet / dry-food pairs.

The reminder logic is used unchanged from petmind.reminders:
* estimate_food_stock_days  — formulas (3.7)–(3.10): RER = 70·m^0.75, lifestyle factor, kcal/kg, pack mass;
* predict_purchase_date     — formula (3.11): ω = 1 with < 3 purchases, else ω = 0.5; α = 0.3.

Assumptions (see the report): 200 pairs, species 50/50; mass U(3, 7) kg for cats, U(5, 40) kg for dogs;
lifestyle uniformly from the factors defined in reminders.ENERGY_FACTORS (cat: sterilized 1.2,
indoor 1.2, other 1.4; dog: sterilized 1.6, active 1.8, other 1.4); food 3 400–4 200 kcal/kg; one
fixed package per pair, U(0.4, 4) kg for cats and U(2, 15) kg for dogs. The true duration of each
package is the formula value times an independent U(0.8, 1.2) noise factor; the next purchase
happens exactly when a package runs out (no stock left, no delay), dates are whole days. The
forecast gets the noise-free formula value as stock_days (the pet and food data are known).

    python experiments/run_mae_synthetic.py
"""
from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from petmind.reminders import estimate_food_stock_days, predict_purchase_date  # noqa: E402

PAIRS, PURCHASES, SEED, NOISE, ALPHA, FIXED_DAYS = 200, 6, 42, 0.20, 0.3, 30
START = date(2026, 1, 1)
LIFESTYLES = {"cat": ("sterilized", "indoor", None), "dog": ("sterilized", "active", None)}
MASS = {"cat": (3.0, 7.0), "dog": (5.0, 40.0)}
PACK = {"cat": (0.4, 4.0), "dog": (2.0, 15.0)}


def generate(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs, purchases = [], []
    for pair in range(PAIRS):
        species = "cat" if rng.random() < 0.5 else "dog"
        mass = float(rng.uniform(*MASS[species]))
        lifestyle = LIFESTYLES[species][int(rng.integers(len(LIFESTYLES[species])))]
        energy = float(rng.uniform(3400, 4200))
        pack = float(rng.uniform(*PACK[species]))
        stock = estimate_food_stock_days(mass, species, energy, pack, lifestyle=lifestyle)
        pairs.append({"pair": pair, "species": species, "mass_kg": mass, "lifestyle": lifestyle or "звичайний",
                      "energy_kcal_per_kg": energy, "package_kg": pack, "stock_days_formula": stock})
        moment = 0.0
        for number in range(1, PURCHASES + 1):
            purchases.append({"pair": pair, "purchase": number,
                              "date": START + timedelta(days=int(round(moment)))})
            moment += stock * float(rng.uniform(1 - NOISE, 1 + NOISE))  # true duration of this package
    return pd.DataFrame(pairs), pd.DataFrame(purchases)


def forecasts(pairs: pd.DataFrame, purchases: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for pair in pairs.itertuples(index=False):
        dates = purchases.loc[purchases.pair == pair.pair].sort_values("purchase").date.tolist()
        for target in range(2, PURCHASES + 1):  # predict purchase `target` from the earlier ones
            history, actual = dates[:target - 1], dates[target - 1]
            predicted = predict_purchase_date(history, stock_days=pair.stock_days_formula, alpha=ALPHA)
            last_interval = (history[-1] - history[-2]).days if len(history) >= 2 else None
            rows.append({
                "pair": pair.pair, "species": pair.species, "previous_purchases": len(history),
                "omega": 1.0 if len(history) < 3 else 0.5,
                "actual_interval_days": (actual - history[-1]).days,
                "method_error_days": abs((predicted - actual).days),
                "last_interval_error_days": abs((history[-1] + timedelta(days=last_interval) - actual).days)
                if last_interval is not None else np.nan,
                "fixed_30_error_days": abs((history[-1] + timedelta(days=FIXED_DAYS) - actual).days),
            })
    return pd.DataFrame(rows)


def summarize(frame: pd.DataFrame) -> pd.DataFrame:
    subsets = {
        "Усі прогнози": frame,
        "1–2 попередні покупки (ω = 1)": frame.loc[frame.omega == 1.0],
        "≥ 3 попередні покупки (ω = 0,5)": frame.loc[frame.omega == 0.5],
        "≥ 2 попередні покупки (визначено «останній інтервал»)": frame.loc[frame.previous_purchases >= 2],
    }
    rows = []
    for name, part in subsets.items():
        mean_interval = part.actual_interval_days.mean()
        row = {"Підвибірка": name, "Прогнозів": len(part), "Середній фактичний інтервал, діб": mean_interval}
        for label, column in (("Метод (3.11)", "method_error_days"), ("Останній інтервал", "last_interval_error_days"),
                              ("Фіксовані 30 діб", "fixed_30_error_days")):
            values = part[column].dropna()
            row[f"MAE {label}, діб"] = values.mean() if len(values) else np.nan
            row[f"MAE {label}, % від сер. інтервалу"] = (values.mean() / part.loc[values.index].actual_interval_days.mean()
                                                        * 100 if len(values) else np.nan)
            row[f"N {label}"] = len(values)
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    rng = np.random.default_rng(SEED)
    pairs, purchases = generate(rng)
    frame = forecasts(pairs, purchases)
    table = summarize(frame)
    out = ROOT / "experiments" / "results"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "mae_synthetic.csv", index=False, encoding="utf-8-sig")
    frame.to_csv(out / "mae_synthetic_predictions.csv", index=False, encoding="utf-8-sig")
    pairs.to_csv(out / "mae_synthetic_pairs.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(pairs.groupby("species").agg(n=("pair", "size"), stock_mean=("stock_days_formula", "mean"),
                                       stock_min=("stock_days_formula", "min"), stock_max=("stock_days_formula", "max")))
    print(table.T.to_string())


if __name__ == "__main__":
    main()
