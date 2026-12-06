"""Step 11: the final TF-IDF model, saved for reuse, and scored on test_2024_2026.

Trains the TF-IDF + logistic regression model of 03_baseline_tfidf.py on
train.csv with the settings of that script (its make_features and
make_classifier are imported, not copied) and the C chosen there, C=30, without
tuning again. Then:

  1. Saves the fitted pipeline (features + classifier) with joblib to
     models/tfidf_final.joblib, with its settings and a fingerprint of train.csv in
     models/tfidf_final.json. models/ is not in git. Reload with
         import joblib; model = joblib.load("models/tfidf_final.joblib")
         model.predict(list_of_cleaned_headlines)
     (use the same scikit-learn version, see the .json file).
  2. Checks that the model gives the same predictions as the earlier run on the
     four Potrika test sets (results/predictions/tfidf-lr__train__<test>.csv), and
     the same scores on test_2016_2017 as results/scores.csv. This check scores into
     a temporary folder, so scores.csv and the figures are not rewritten.
  3. Checks that the reloaded file predicts exactly as the model in memory.
  4. Predicts test_2024_2026, saves results/predictions/tfidf-lr__train__test_2024_2026.csv
     and scores it with evaluate.py (results/scores.csv, confusion matrix figure).

Run from anywhere:  python scripts/11_tfidf_final.py
"""
import hashlib
import importlib.util
import json
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from evaluate import evaluate

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_tfidf", Path(__file__).with_name("03_baseline_tfidf.py"))
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)

C = 30.0   # chosen on val.csv by 03_baseline_tfidf.py (results/tfidf_tuning.csv)
MODEL_NAME, TRAIN_SET = baseline.MODEL_NAME, baseline.TRAIN_SET
OLD_TESTS = baseline.TEST_SETS
NEW_TEST = "test_2024_2026"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "tfidf_final.joblib"
PRED_DIR = baseline.PRED_DIR
SCORES = ROOT / "results" / "scores.csv"
COMPARED = ["accuracy", "accuracy_ci_low", "accuracy_ci_high", "macro_f1", "macro_f1_ci_low", "macro_f1_ci_high"]


def predictions(model, test_name: str) -> pd.DataFrame:
    test = baseline.read_split(test_name)
    return pd.DataFrame({"headline": test["headline"], "true": test["category"],
                         "pred": model.predict(test["headline"])})


def main() -> None:
    tuning = pd.read_csv(ROOT / "results" / "tfidf_tuning.csv", encoding="utf-8-sig")
    chosen = tuning.loc[tuning["chosen"], "C"].tolist()
    if chosen != [C]:
        sys.exit(f"results/tfidf_tuning.csv chose C={chosen}, but this script uses C={C:g}")

    train = baseline.read_split(TRAIN_SET)
    print(f"Training on {TRAIN_SET}: {len(train):,} headlines, C={C:g}")
    t0 = time.time()
    model = Pipeline([("features", baseline.make_features()), ("classifier", baseline.make_classifier(C))])
    model.fit(train["headline"], train["category"])
    print(f"  done in {time.time() - t0:.0f}s, {model.named_steps['classifier'].n_iter_[0]} iterations")

    # stop_words_ lists the n-grams dropped by min_df: only for inspection, and very large.
    for _, vectorizer in model.named_steps["features"].transformer_list:
        vectorizer.stop_words_ = None
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH, compress=3)
    train_hash = hashlib.sha256("\n".join(train["headline"] + "\t" + train["category"]).encode("utf-8")).hexdigest()
    info = {"model": MODEL_NAME, "train_set": TRAIN_SET, "train_rows": len(train), "train_sha256": train_hash,
            "C": C, "settings": "make_features() and make_classifier() in scripts/03_baseline_tfidf.py",
            "n_features": int(model.named_steps["classifier"].coef_.shape[1]),
            "classes": model.classes_.tolist(), "scikit_learn": sklearn.__version__,
            "created": datetime.now().isoformat(timespec="seconds")}
    MODEL_PATH.with_suffix(".json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(f"Saved {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.0f} MB) and its .json")

    # Same as the earlier run?
    print("\nCheck against the earlier run (03_baseline_tfidf.py):")
    for test_name in OLD_TESTS:
        old = pd.read_csv(PRED_DIR / f"{MODEL_NAME}__{TRAIN_SET}__{test_name}.csv", dtype=str,
                          keep_default_na=False, encoding="utf-8-sig")
        new = predictions(model, test_name)
        same_rows = (old["headline"].to_numpy() == new["headline"].to_numpy()).all()
        differ = int((old["pred"].to_numpy() != new["pred"].to_numpy()).sum())
        print(f"  {test_name}: {'same rows' if same_rows else 'ROWS DIFFER'}, {differ} predictions differ")
        if test_name == OLD_TESTS[0]:
            check_new = new
    previous = pd.read_csv(SCORES, encoding="utf-8-sig").set_index(["model", "train_set", "test_set"])
    previous = previous.loc[(MODEL_NAME, TRAIN_SET, OLD_TESTS[0]), COMPARED]
    with tempfile.TemporaryDirectory() as tmp:
        rescored = evaluate(check_new, MODEL_NAME, TRAIN_SET, OLD_TESTS[0], scores_path=Path(tmp) / "scores.csv",
                            fig_dir=tmp, verbose=False)
    comparison = pd.DataFrame({"before": previous, "retrained": [rescored[c] for c in COMPARED]})
    comparison["same"] = (comparison["before"] - comparison["retrained"]).abs() < 1e-9
    print(f"\n  Scores on {OLD_TESTS[0]}:")
    print(comparison.to_string(float_format="{:.4f}".format))
    if not comparison["same"].all():
        sys.exit("  FAILED: the retrained model does not reproduce the earlier scores")
    print("  OK: identical to the earlier scores.")

    # The saved file predicts like the model in memory?
    reloaded = joblib.load(MODEL_PATH)
    new_preds = predictions(model, NEW_TEST)
    same = (reloaded.predict(new_preds["headline"]) == new_preds["pred"].to_numpy()).all()
    print(f"\nReloaded {MODEL_PATH.name}: predictions on {NEW_TEST} {'identical' if same else 'DIFFER'}")
    if not same:
        sys.exit("  FAILED: the saved model does not predict like the trained one")

    path = PRED_DIR / f"{MODEL_NAME}__{TRAIN_SET}__{NEW_TEST}.csv"
    new_preds.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved {path.relative_to(ROOT)}\n")
    evaluate(path, MODEL_NAME, TRAIN_SET, NEW_TEST)


if __name__ == "__main__":
    main()
