"""Step 17: score the three models on the 400 human-labeled 2024-2026 headlines.

The 400 headlines in data/labeling/ come from test_2024_2026, so every model
already has a prediction for each of them in
results/predictions/<model>__train__test_2024_2026.csv (matched by headline).

Each model is scored three ways:
  source,    all 400                  the source category as gold
  consensus, both labelers agree      the label the two labelers agree on as gold
  source,    both labelers agree      the source category on that same subset, so a
                                      change can be split into "which headlines" and
                                      "which labels"

Accuracy and macro-F1 use the same definitions as evaluate.py, each with a 95%
percentile bootstrap CI (1,000 resamples of the headlines, seed 42). Labels are
read with 10_kappa.py's parser; a headline either labeler left blank or
unrecognized is not counted as agreed.

Saves results/labeled_sample_scores.csv.
Run from anywhere:  python scripts/17_score_labeled.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from evaluate import _confusion, _scores  # noqa: E402

LABEL_DIR = ROOT / "data" / "labeling"
PRED_DIR = ROOT / "results" / "predictions"
OUT = ROOT / "results" / "labeled_sample_scores.csv"
MODELS = ["tfidf-lr", "scratch_transformer", "banglabert"]
N_BOOT = 1000
SEED = 42

_spec = importlib.util.spec_from_file_location("kappa", Path(__file__).with_name("10_kappa.py"))
_kappa = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_kappa)
CATEGORIES, parse_label, read_sheet = _kappa.CATEGORIES, _kappa.parse_label, _kappa.read_sheet


def score_with_ci(gold: np.ndarray, pred: np.ndarray) -> dict:
    index = {c: i for i, c in enumerate(CATEGORIES)}
    g, p = np.array([index[x] for x in gold]), np.array([index[x] for x in pred])
    k = len(CATEGORIES)
    accuracy, macro_f1 = _scores(_confusion(g, p, k))
    rng = np.random.default_rng(SEED)
    boot = np.empty((N_BOOT, 2))
    for i in range(N_BOOT):
        idx = rng.integers(0, len(g), size=len(g))
        boot[i] = _scores(_confusion(g[idx], p[idx], k))
    (acc_lo, f1_lo), (acc_hi, f1_hi) = np.nanpercentile(boot, [2.5, 97.5], axis=0)
    return {"accuracy": accuracy, "accuracy_ci_low": acc_lo, "accuracy_ci_high": acc_hi,
            "macro_f1": macro_f1, "macro_f1_ci_low": f1_lo, "macro_f1_ci_high": f1_hi}


def main() -> None:
    key = pd.read_csv(LABEL_DIR / "key.csv", dtype={"id": int, "category": str}, encoding="utf-8-sig").set_index("id")
    # Headline text for each id from the sheet 1 file, checked against test_2024_2026 below.
    text = pd.read_csv(LABEL_DIR / "sheet_labeler1.csv", dtype={"id": int, "headline": str},
                       usecols=["id", "headline"], keep_default_na=False, encoding="utf-8-sig").set_index("id")
    frame = key.join(text).rename(columns={"category": "source"})
    for n in (1, 2):
        frame[f"l{n}"] = read_sheet(LABEL_DIR / f"sheet_labeler{n}.csv")["label"].map(parse_label)
    agreed = frame["l1"].notna() & (frame["l1"] == frame["l2"])
    print(f"{len(frame)} labeled headlines; both labelers agree on {int(agreed.sum())}")

    rows = []
    for model in MODELS:
        preds = pd.read_csv(PRED_DIR / f"{model}__train__test_2024_2026.csv", usecols=["headline", "true", "pred"],
                            dtype=str, keep_default_na=False, encoding="utf-8-sig").set_index("headline")
        missing = ~frame["headline"].isin(preds.index)
        if missing.any():
            raise SystemExit(f"{model}: {int(missing.sum())} labeled headlines have no prediction")
        matched = preds.loc[frame["headline"]]
        if (matched["true"].to_numpy() != frame["source"].to_numpy()).any():
            raise SystemExit(f"{model}: the prediction file's true labels differ from key.csv")
        pred = matched["pred"].to_numpy()
        for gold, subset, mask in [("source", "all", np.ones(len(frame), bool)),
                                   ("consensus", "labelers agree", agreed.to_numpy()),
                                   ("source", "labelers agree", agreed.to_numpy())]:
            gold_col = "l1" if gold == "consensus" else "source"
            rows.append({"model": model, "gold": gold, "subset": subset, "n": int(mask.sum()),
                         **score_with_ci(frame[gold_col].to_numpy()[mask], pred[mask])})

    table = pd.DataFrame(rows)
    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    pd.set_option("display.width", 200)
    print(table.to_string(index=False))
    table.to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Saved {OUT}")

    on_agreed = frame[agreed]
    print(f"\nOn the {len(on_agreed)} agreed headlines, the labelers' label differs from the source "
          f"category on {int((on_agreed['l1'] != on_agreed['source']).sum())}.")


if __name__ == "__main__":
    main()
