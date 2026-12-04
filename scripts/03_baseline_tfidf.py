"""Step 03: TF-IDF + logistic regression baseline.

Features: TF-IDF on character 2-5-grams plus word 1-2-grams, joined side by side.
Word tokens use the Bangla token pattern from text_clean.py.
Classifier: logistic regression with class_weight="balanced".

One model, trained on train.csv. C is tuned over 1, 10 and 30 on val.csv, and
the model with the best validation macro-F1 is kept as is (not refit on
train + val). It is evaluated with evaluate.py on the four test sets.

Outputs:
  results/predictions/tfidf-lr__train__<test>.csv   headline, true, pred
  results/scores.csv                                 latest row per model, training set, test set
  results/figures/confusion_tfidf-lr__train__<test>.png
  results/tfidf_tuning.csv                           validation macro-F1 for each C in this run
  results/tfidf_macro_f1_table.csv                   macro-F1 [95% CI] and accuracy per test set
  results/tfidf_per_category.csv                     per-category F1 on each test set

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
from text_clean import TOKEN_PATTERN

SEED = 42
MODEL_NAME = "tfidf-lr"
TRAIN_SET, VAL_SET = "train", "val"
C_GRID = [1.0, 10.0, 30.0]
TEST_SETS = ["test_2016_2017", "test_2018", "test_2019", "test_2020"]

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


def make_classifier(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=SEED)


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    train, val = read_split(TRAIN_SET), read_split(VAL_SET)
    print(f"{TRAIN_SET}: {len(train):,} headlines, {VAL_SET}: {len(val):,}")

    t0 = time.time()
    features = make_features()
    X_train = features.fit_transform(train["headline"])
    X_val = features.transform(val["headline"])
    print(f"Features: {X_train.shape[1]:,} ({time.time() - t0:.0f}s)")

    tuning, best = [], None
    for C in C_GRID:
        t0 = time.time()
        clf = make_classifier(C).fit(X_train, train["category"])
        score = f1_score(val["category"], clf.predict(X_val), average="macro")
        print(f"  C={C:<4g} validation macro-F1 {score:.4f}  ({time.time() - t0:.0f}s, {clf.n_iter_[0]} iterations)")
        tuning.append({"train_set": TRAIN_SET, "val_set": VAL_SET, "C": C,
                       "val_macro_f1": round(score, 4), "iterations": int(clf.n_iter_[0])})
        if best is None or score > best[0]:
            best = (score, C, clf)
    _, best_C, clf = best
    for row in tuning:
        row["chosen"] = row["C"] == best_C
    pd.DataFrame(tuning).to_csv(RESULTS / "tfidf_tuning.csv", index=False, encoding="utf-8-sig")
    print(f"Best C = {best_C:g}")

    results = {}
    for test_name in TEST_SETS:
        test = read_split(test_name)
        preds = pd.DataFrame({"headline": test["headline"], "true": test["category"],
                              "pred": clf.predict(features.transform(test["headline"]))})
        path = PRED_DIR / f"{MODEL_NAME}__{TRAIN_SET}__{test_name}.csv"
        preds.to_csv(path, index=False, encoding="utf-8-sig")
        results[test_name] = evaluate(path, MODEL_NAME, TRAIN_SET, test_name, verbose=False)

    table = pd.DataFrame({
        "macro_f1": [results[t]["macro_f1"] for t in TEST_SETS],
        "macro_f1_ci_low": [results[t]["macro_f1_ci_low"] for t in TEST_SETS],
        "macro_f1_ci_high": [results[t]["macro_f1_ci_high"] for t in TEST_SETS],
        "accuracy": [results[t]["accuracy"] for t in TEST_SETS],
    }, index=pd.Index(TEST_SETS, name="test_set"))
    table.to_csv(RESULTS / "tfidf_macro_f1_table.csv", encoding="utf-8-sig")
    shown = pd.DataFrame({
        "macro-F1 [95% CI]": [f"{r.macro_f1:.3f} [{r.macro_f1_ci_low:.3f}, {r.macro_f1_ci_high:.3f}]"
                              for r in table.itertuples()],
        "accuracy": table["accuracy"].map("{:.3f}".format)}, index=table.index)
    print(f"\n{MODEL_NAME} trained on {TRAIN_SET}, C={best_C:g}:\n")
    print(shown.to_string())

    categories = results[TEST_SETS[0]]["labels"]
    per_cat = pd.DataFrame({t: [results[t][f"f1_{c}"] for c in categories] for t in TEST_SETS},
                           index=pd.Index(categories, name="category"))
    per_cat.to_csv(RESULTS / "tfidf_per_category.csv", encoding="utf-8-sig")
    print("\nPer-category F1:\n")
    print(per_cat.to_string(float_format="{:.3f}".format))


if __name__ == "__main__":
    main()
