"""Step 18: keep the hand-explained error examples for the paper.

Reads results/error_examples_candidates.csv (from 13_error_analysis.py, with
my_explanation filled in by hand) and writes the rows with a non-blank
my_explanation to results/error_examples_final.csv:
    headline, date, true_category, tfidf_lr_pred, scratch_transformer_pred,
    banglabert_pred, my_explanation, english_gloss (empty, to fill in by hand)

Excel rewrites dates when it saves a CSV (2024-02-07 becomes 2/7/2024), so the
headline and date are taken from data/splits/test_2024_2026.csv by test_row, and
the script stops if a candidate's headline or category differs from the split.

Run from anywhere:  python scripts/18_error_examples_final.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "results" / "error_examples_candidates.csv"
SPLIT = ROOT / "data" / "splits" / "test_2024_2026.csv"
OUT = ROOT / "results" / "error_examples_final.csv"
PREDS = ["tfidf_lr_pred", "scratch_transformer_pred", "banglabert_pred"]


def main() -> None:
    cand = pd.read_csv(IN, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    split = pd.read_csv(SPLIT, usecols=["headline", "category", "date"], dtype=str,
                        keep_default_na=False, encoding="utf-8-sig")
    rows = split.iloc[cand["test_row"].astype(int)].reset_index(drop=True)
    if (rows["headline"] != cand["headline"]).any() or (rows["category"] != cand["true_category"]).any():
        raise SystemExit(f"{IN.name}: headline or true_category no longer matches {SPLIT.name} at test_row")

    keep = cand["my_explanation"].str.strip() != ""
    final = pd.DataFrame({
        "headline": rows["headline"], "date": rows["date"], "true_category": cand["true_category"],
        **{c: cand[c] for c in PREDS},
        "my_explanation": cand["my_explanation"].str.strip(), "english_gloss": "",
    })[keep]
    final.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"{int(keep.sum())} of {len(cand)} candidates have an explanation; saved {OUT}")
    print(final["true_category"].value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
