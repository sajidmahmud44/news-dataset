"""Step 03: TF-IDF + logistic regression baseline.

Features: TF-IDF on character 2-5-grams plus word 1-2-grams, joined side by side.
Classifier: logistic regression with class_weight="balanced".

Trained twice, on train.csv (all four papers) and on train_jugantor.csv. C is
tuned over 0.1, 1 and 10 on the matching validation file only (val.csv or
val_jugantor.csv); the model with the best validation macro-F1 is kept as is
(not refit on train + val). Each model then predicts the four test sets:

  results/predictions/tfidf-lr__<train>__<test>.csv   headline, true, pred
  results/scores.csv                                   one row per test set, from evaluate.py
  results/figures/confusion_tfidf-lr__<train>__<test>.png
  results/tfidf_tuning.csv                             validation macro-F1 for every C
  results/tfidf_macro_f1_table.csv                     test sets x training sets, macro-F1 [95% CI]

Word tokens: scikit-learn's default token pattern uses \\w, which does not match
Bangla vowel signs and so cuts words into fragments. TOKEN_PATTERN below keeps
whole words: runs of Bengali-block characters, zero-width (non-)joiners and \\w.

Run from anywhere:  python scripts/03_baseline_tfidf.py
"""
import time
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import FeatureUnion

from evaluate import evaluate

SEED = 42
MODEL_NAME = "tfidf-lr"
C_GRID = [0.1, 1, 10]
TRAIN_SETS = {"train": "val", "train_jugantor": "val_jugantor"}
TEST_SETS = ["test_2016_2017", "test_2018", "test_2019", "test_2020"]
TOKEN_PATTERN = r"[ঀ-৿‌‍\w]+"

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"


def read_split(name: str) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{name}.csv", usecols=["headline", "category"],
                       dtype=str, keep_default_na=False, encoding="utf-8-sig")


def make_features() -> FeatureUnion:
    # min_df=2 drops n-grams seen in only one training headline, which keeps the
    # vocabulary to a size logistic regression can fit in reasonable time.
    return FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=2, sublinear_tf=True)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2, sublinear_tf=True,
                                 token_pattern=TOKEN_PATTERN, lowercase=False)),
    ])


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    tests = {name: read_split(name) for name in TEST_SETS}
    tuning_rows, table = [], {}

    for train_name, val_name in TRAIN_SETS.items():
        train, val = read_split(train_name), read_split(val_name)
        print(f"\n=== {train_name}: {len(train):,} training headlines, {len(val):,} validation ===")

        t0 = time.time()
        features = make_features()
        X_train = features.fit_transform(train["headline"])
        X_val = features.transform(val["headline"])
        print(f"Features: {X_train.shape[1]:,} ({time.time() - t0:.0f}s)")

        best = None
        for C in C_GRID:
            t0 = time.time()
            clf = LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)
            clf.fit(X_train, train["category"])
            score = f1_score(val["category"], clf.predict(X_val), average="macro")
            print(f"  C={C:<4} validation macro-F1 {score:.4f}  ({time.time() - t0:.0f}s, {clf.n_iter_[0]} iterations)")
            tuning_rows.append({"train_set": train_name, "val_set": val_name, "C": C,
                                "val_macro_f1": round(score, 4), "iterations": int(clf.n_iter_[0])})
            if best is None or score > best[0]:
                best = (score, C, clf)
        _, best_C, clf = best
        print(f"Best C = {best_C}")
        for row in tuning_rows:
            if row["train_set"] == train_name:
                row["chosen"] = row["C"] == best_C

        for test_name, test in tests.items():
            preds = pd.DataFrame({"headline": test["headline"], "true": test["category"],
                                  "pred": clf.predict(features.transform(test["headline"]))})
            path = PRED_DIR / f"{MODEL_NAME}__{train_name}__{test_name}.csv"
            preds.to_csv(path, index=False, encoding="utf-8-sig")
            result = evaluate(path, MODEL_NAME, train_name, test_name, verbose=False)
            table.setdefault(test_name, {})[train_name] = (
                f"{result['macro_f1']:.3f} [{result['macro_f1_ci_low']:.3f}, {result['macro_f1_ci_high']:.3f}]")
            print(f"  {test_name}: macro-F1 {result['macro_f1']:.4f}, accuracy {result['accuracy']:.4f}")

    pd.DataFrame(tuning_rows).to_csv(RESULTS / "tfidf_tuning.csv", index=False, encoding="utf-8-sig")
    out = pd.DataFrame(table).T.reindex(TEST_SETS)[list(TRAIN_SETS)]
    out.index.name = "test_set"
    out.to_csv(RESULTS / "tfidf_macro_f1_table.csv", encoding="utf-8-sig")
    print(f"\nMacro-F1 [95% bootstrap CI], {MODEL_NAME}, by training set:\n")
    print(out.to_string())


if __name__ == "__main__":
    main()
