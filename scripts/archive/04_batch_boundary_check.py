"""Step 04: check whether the drop at 2018 lines up with Potrika's file boundary.

Potrika's Jugantor headlines come from two files, 2016-2017 and 2018-2020, and
the TF-IDF baseline drops exactly at 2018. If the drop were plain drift over
time, a model trained on 2016 alone should already lose ground on 2017; if it
holds up on 2017 and falls at 2018, the drop coincides with the file change.

Trains the step 03 TF-IDF + logistic regression model on the 2016 rows of
train_jugantor.csv only, with the C chosen for train_jugantor in
results/tfidf_tuning.csv, and evaluates it with evaluate.py on:
  test_2016only   the 2016 rows of test_2016_2017.csv
  test_2017only   the 2017 rows of test_2016_2017.csv
  test_2018, test_2019, test_2020

Outputs:
  results/predictions/tfidf-lr__train_jugantor_2016only__<test>.csv
  results/scores.csv, results/figures/  (through evaluate.py)
  results/batch_boundary_check.csv

Run after 03:  python scripts/04_batch_boundary_check.py
"""
import importlib
from pathlib import Path

import pandas as pd

from evaluate import evaluate

baseline = importlib.import_module("03_baseline_tfidf")

TRAIN_NAME = "train_jugantor_2016only"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def main() -> None:
    tuning = pd.read_csv(baseline.TUNING_PATH, encoding="utf-8-sig")
    chosen = tuning[(tuning["train_set"] == "train_jugantor") & (tuning["chosen"].astype(str) == "True")]
    if len(chosen) != 1:
        raise SystemExit("Run 03_baseline_tfidf.py first: no chosen C for train_jugantor in tfidf_tuning.csv")
    C = float(chosen["C"].iloc[0])

    cols = ("headline", "category", "year")
    train = baseline.read_split("train_jugantor", cols)
    train = train[train["year"] == 2016]
    print(f"Training on {len(train):,} Jugantor 2016 headlines from train_jugantor.csv, C={C:g}")
    print(train["category"].value_counts().sort_index().to_string(), "\n")

    in_period = baseline.read_split("test_2016_2017", cols)
    tests = {"test_2016only": in_period[in_period["year"] == 2016],
             "test_2017only": in_period[in_period["year"] == 2017]}
    for name in ["test_2018", "test_2019", "test_2020"]:
        tests[name] = baseline.read_split(name, cols)

    features = baseline.make_features()
    clf = baseline.make_classifier(C).fit(features.fit_transform(train["headline"]), train["category"])

    rows = []
    for test_name, test in tests.items():
        preds = pd.DataFrame({"headline": test["headline"], "true": test["category"],
                              "pred": clf.predict(features.transform(test["headline"]))})
        path = baseline.PRED_DIR / f"{baseline.MODEL_NAME}__{TRAIN_NAME}__{test_name}.csv"
        preds.to_csv(path, index=False, encoding="utf-8-sig")
        r = evaluate(path, baseline.MODEL_NAME, TRAIN_NAME, test_name, verbose=False)
        per_cat = test["category"].value_counts()
        rows.append({"test_set": test_name, "n": r["n"],
                     "n_per_category": f"{per_cat.min()}-{per_cat.max()}",
                     "macro_f1": r["macro_f1"], "macro_f1_ci_low": r["macro_f1_ci_low"],
                     "macro_f1_ci_high": r["macro_f1_ci_high"], "accuracy": r["accuracy"]})

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "batch_boundary_check.csv", index=False, encoding="utf-8-sig")
    out["macro-F1 [95% CI]"] = out.apply(
        lambda r: f"{r.macro_f1:.3f} [{r.macro_f1_ci_low:.3f}, {r.macro_f1_ci_high:.3f}]", axis=1)
    print(f"{baseline.MODEL_NAME} trained on Jugantor 2016 only:\n")
    print(out[["test_set", "n", "n_per_category", "macro-F1 [95% CI]"]].to_string(index=False))


if __name__ == "__main__":
    main()
