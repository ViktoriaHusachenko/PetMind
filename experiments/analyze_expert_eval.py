"""Summarize the filled-in expert evaluation form (experiments/results/expert_eval_form.xlsx).

For each criterion (Змістовність, Правильність, Зрозумілість): mean and standard deviation over
all ratings and per evaluator, the overall mean over the three criteria, and inter-rater
agreement — ICC(2,1) and ICC(2,k) (two-way random effects, absolute agreement, Shrout & Fleiss;
items rated by every evaluator only) and Krippendorff's alpha for interval and ordinal data
(all ratings, missing cells allowed). Writes expert_eval_summary.csv next to the form.

    python experiments/analyze_expert_eval.py [--form path.xlsx]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CRITERIA = ("Змістовність", "Правильність", "Зрозумілість")


def read_form(path: Path) -> pd.DataFrame:
    """Long table: item, evaluator, criterion, score (1–5 integers; empty cells dropped)."""
    sheets = pd.read_excel(path, sheet_name=None)
    frames = []
    for name, sheet in sheets.items():
        if not name.startswith("Оцінювач"):
            continue
        long = sheet.melt(id_vars=["№"], value_vars=list(CRITERIA), var_name="criterion", value_name="score")
        long["evaluator"] = name
        frames.append(long)
    if not frames:
        raise ValueError("no «Оцінювач N» sheets in the form")
    data = pd.concat(frames, ignore_index=True).dropna(subset=["score"])
    data["score"] = pd.to_numeric(data.score, errors="raise")
    bad = data.loc[~data.score.isin([1, 2, 3, 4, 5])]
    if not bad.empty:
        raise ValueError(f"scores must be integers 1–5; found {sorted(bad.score.unique())}")
    return data.rename(columns={"№": "item"})


def icc_2(matrix: np.ndarray) -> tuple[float, float]:
    """ICC(2,1) and ICC(2,k) for an items × raters matrix without missing values."""
    n, k = matrix.shape
    if n < 2 or k < 2:
        return float("nan"), float("nan")
    grand = matrix.mean()
    ss_rows = k * ((matrix.mean(axis=1) - grand) ** 2).sum()
    ss_cols = n * ((matrix.mean(axis=0) - grand) ** 2).sum()
    ss_error = ((matrix - grand) ** 2).sum() - ss_rows - ss_cols
    msr, msc, mse = ss_rows / (n - 1), ss_cols / (k - 1), ss_error / ((n - 1) * (k - 1))
    single_den = msr + (k - 1) * mse + k * (msc - mse) / n
    average_den = msr + (msc - mse) / n
    return ((msr - mse) / single_den if single_den else float("nan"),
            (msr - mse) / average_den if average_den else float("nan"))


def krippendorff_alpha(units: list[list[float]], level: str = "interval", values=(1, 2, 3, 4, 5)) -> float:
    """Krippendorff's alpha from the coincidence matrix; units with < 2 ratings are ignored."""
    index = {value: position for position, value in enumerate(values)}
    size = len(values)
    coincidence = np.zeros((size, size))
    for ratings in units:
        m = len(ratings)
        if m < 2:
            continue
        for a in range(m):
            for b in range(m):
                if a != b:
                    coincidence[index[ratings[a]], index[ratings[b]]] += 1.0 / (m - 1)
    totals = coincidence.sum(axis=1)
    n = totals.sum()
    if n <= 1:
        return float("nan")
    delta = np.zeros((size, size))
    for c in range(size):
        for k in range(size):
            if level == "interval":
                delta[c, k] = (values[c] - values[k]) ** 2
            elif level == "ordinal":
                low, high = min(c, k), max(c, k)
                delta[c, k] = (totals[low:high + 1].sum() - (totals[c] + totals[k]) / 2) ** 2
            else:
                raise ValueError("level must be 'interval' or 'ordinal'")
    observed = (coincidence * delta).sum() / n
    expected = (np.outer(totals, totals) * delta).sum() / (n * (n - 1))
    return float(1 - observed / expected) if expected else float("nan")


def summarize(data: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for criterion in (*CRITERIA, "Загалом (3 критерії)"):
        part = data if criterion.startswith("Загалом") else data.loc[data.criterion == criterion]
        row = {"Критерій": criterion, "Оцінок": len(part), "Середнє": part.score.mean(),
               "Ст. відхилення": part.score.std(ddof=1)}
        for evaluator, ratings in part.groupby("evaluator"):
            row[f"Середнє, {evaluator}"] = ratings.score.mean()
        if not criterion.startswith("Загалом"):
            wide = part.pivot_table(index="item", columns="evaluator", values="score")
            complete = wide.dropna()
            row["ICC(2,1)"], row["ICC(2,k)"] = icc_2(complete.to_numpy(dtype=float))
            row["ICC: об'єктів з усіма оцінками"] = len(complete)
            units = [group.score.tolist() for _, group in part.groupby("item")]
            row["α Криппендорфа (інтервальна)"] = krippendorff_alpha(units, "interval")
            row["α Криппендорфа (порядкова)"] = krippendorff_alpha(units, "ordinal")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--form", default=str(ROOT / "experiments" / "results" / "expert_eval_form.xlsx"))
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    data = read_form(Path(args.form))
    if data.empty:
        raise SystemExit("the form has no ratings yet")
    table = summarize(data)
    output = Path(args.output) if args.output else Path(args.form).with_name("expert_eval_summary.csv")
    table.to_csv(output, index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250)
    print(table.round(3).T.to_string())
    print(f"written {output}")


if __name__ == "__main__":
    main()
