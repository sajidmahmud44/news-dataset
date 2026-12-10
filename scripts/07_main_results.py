"""Main results table: TF-IDF, the from-scratch transformer and BanglaBERT side by
side on the five test sets.

Reads the latest scores in results/scores.csv (written by evaluate.py) for models
tfidf-lr, scratch_transformer and banglabert, all trained on train, and writes:

  results/main_results.csv
      one row per test set; for each model: macro-F1, its 95% bootstrap CI,
      accuracy, and the macro-F1 drop from test_2016_2017 (that set's macro-F1
      minus this set's, so a positive value is a fall; 0 for test_2016_2017).
      Column prefixes: tfidf_, scratch_transformer_, banglabert_
  results/scratch_transformer_per_category.csv
  results/banglabert_per_category.csv
      per-category F1 of each model, one row per category, one column per test set
      (same layout as results/tfidf_per_category.csv, which 03_baseline_tfidf.py writes)

Run after scoring the prediction files, e.g.
    python scripts/evaluate.py results/predictions/banglabert__train__test_2018.csv --model banglabert --train train --test test_2018
    python scripts/07_main_results.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
TEST_SETS = ["test_2016_2017", "test_2018", "test_2019", "test_2020", "test_2024_2026"]
BASE = TEST_SETS[0]
# name in scores.csv -> column prefix, in table order
MODELS = {"tfidf-lr": "tfidf", "scratch_transformer": "scratch_transformer", "banglabert": "banglabert"}
PER_CATEGORY = ["scratch_transformer", "banglabert"]   # models to write a per-category table for
TRAIN_SET = "train"


def model_scores(scores: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = scores[(scores["model"] == model) & (scores["train_set"] == TRAIN_SET)].set_index("test_set")
    missing = [t for t in TEST_SETS if t not in rows.index]
    if missing:
        raise SystemExit(f"results/scores.csv has no {model} scores for {missing}; run evaluate.py first")
    return rows.loc[TEST_SETS]


def main() -> None:
    scores = pd.read_csv(RESULTS / "scores.csv", encoding="utf-8-sig")

    table = pd.DataFrame({"test_set": TEST_SETS})
    for model, prefix in MODELS.items():
        s = model_scores(scores, model)
        table[f"{prefix}_macro_f1"] = s["macro_f1"].to_numpy()
        table[f"{prefix}_macro_f1_ci_low"] = s["macro_f1_ci_low"].to_numpy()
        table[f"{prefix}_macro_f1_ci_high"] = s["macro_f1_ci_high"].to_numpy()
        table[f"{prefix}_accuracy"] = s["accuracy"].to_numpy()
        table[f"{prefix}_macro_f1_drop"] = (s.loc[BASE, "macro_f1"] - s["macro_f1"]).round(4).to_numpy()
    table.to_csv(RESULTS / "main_results.csv", index=False, encoding="utf-8-sig")

    per_cat_tables = {}
    for model in PER_CATEGORY:
        s = model_scores(scores, model)
        f1_cols = sorted(c for c in s.columns if c.startswith("f1_") and s[c].notna().all())
        per_cat = pd.DataFrame({"category": [c[len("f1_"):] for c in f1_cols]})
        for test in TEST_SETS:
            per_cat[test] = s.loc[test, f1_cols].astype(float).to_numpy()
        per_cat.to_csv(RESULTS / f"{model}_per_category.csv", index=False, encoding="utf-8-sig")
        per_cat_tables[model] = per_cat

    with pd.option_context("display.width", 250, "display.max_columns", None):
        print("results/main_results.csv")
        print(table.to_string(index=False))
        for model, per_cat in per_cat_tables.items():
            print(f"\nresults/{model}_per_category.csv")
            print(per_cat.to_string(index=False))


if __name__ == "__main__":
    main()
