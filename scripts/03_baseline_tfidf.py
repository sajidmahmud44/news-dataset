"""Step 03: TF-IDF + logistic regression baseline.

Features: TF-IDF on character 2-5-grams plus word 1-2-grams, joined side by side.
Classifier: logistic regression with class_weight="balanced".

Trained twice, on train.csv (all four papers) and on train_jugantor.csv. C is
tuned on the matching validation file only (val.csv or val_jugantor.csv). This
run tries C_GRID; results/tfidf_tuning.csv keeps every C tried in earlier runs
too (a rerun of the same C replaces its row), and the best C across all of them
is used. The chosen model is not refit on train + val. Each model then predicts
the four test sets.

Outputs:
  results/predictions/tfidf-lr__<train>__<test>.csv   headline, true, pred
  results/scores.csv                                   latest row per model, training set, test set
  results/figures/confusion_tfidf-lr__<train>__<test>.png
  results/tfidf_tuning.csv                             validation macro-F1 for every C tried
  results/tfidf_macro_f1_table.csv                     test sets x training sets, macro-F1 [95% CI]
  results/tfidf_per_category.csv                       per-category F1 on every test set, and
                                                       the change from test_2016_2017 to test_2018
  results/model_comparison.csv                         paired bootstrap, train minus train_jugantor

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

from evaluate import evaluate, paired_bootstrap

SEED = 42
MODEL_NAME = "tfidf-lr"
C_GRID = [10.0, 30.0, 100.0]
TRAIN_SETS = {"train": "val", "train_jugantor": "val_jugantor"}
TEST_SETS = ["test_2016_2017", "test_2018", "test_2019", "test_2020"]
TOKEN_PATTERN = r"[ঀ-৿‌‍\w]+"

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
RESULTS = ROOT / "results"
PRED_DIR = RESULTS / "predictions"
TUNING_PATH = RESULTS / "tfidf_tuning.csv"


def read_split(name: str, columns=("headline", "category")) -> pd.DataFrame:
    return pd.read_csv(SPLITS / f"{name}.csv", usecols=list(columns),
                       dtype={"headline": str, "category": str}, keep_default_na=False,
                       encoding="utf-8-sig")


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


def prediction_path(train_name: str, test_name: str) -> Path:
    return PRED_DIR / f"{MODEL_NAME}__{train_name}__{test_name}.csv"


def main() -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    tests = {name: read_split(name) for name in TEST_SETS}
    tuning = (pd.read_csv(TUNING_PATH, encoding="utf-8-sig") if TUNING_PATH.exists()
              else pd.DataFrame(columns=["train_set", "val_set", "C", "val_macro_f1", "iterations", "chosen"]))
    results, table = {}, {}

    for train_name, val_name in TRAIN_SETS.items():
        train, val = read_split(train_name), read_split(val_name)
        print(f"\n=== {train_name}: {len(train):,} training headlines, {len(val):,} validation ===")

        t0 = time.time()
        features = make_features()
        X_train = features.fit_transform(train["headline"])
        X_val = features.transform(val["headline"])
        print(f"Features: {X_train.shape[1]:,} ({time.time() - t0:.0f}s)")

        fitted = {}
        for C in C_GRID:
            t0 = time.time()
            clf = make_classifier(C).fit(X_train, train["category"])
            score = f1_score(val["category"], clf.predict(X_val), average="macro")
            fitted[C] = clf
            print(f"  C={C:<5g} validation macro-F1 {score:.4f}  ({time.time() - t0:.0f}s, {clf.n_iter_[0]} iterations)")
            new = pd.DataFrame([{"train_set": train_name, "val_set": val_name, "C": C,
                                 "val_macro_f1": round(score, 4), "iterations": int(clf.n_iter_[0])}])
            tuning = pd.concat([tuning, new], ignore_index=True).drop_duplicates(["train_set", "C"], keep="last")

        # Best C over this run and every earlier run on this training set.
        mine = tuning[tuning["train_set"] == train_name]
        best_C = float(mine.loc[mine["val_macro_f1"].astype(float).idxmax(), "C"])
        tuning.loc[tuning["train_set"] == train_name, "chosen"] = tuning["C"].astype(float) == best_C
        if best_C not in fitted:
            print(f"  refitting the best C from an earlier run, C={best_C:g}")
            fitted[best_C] = make_classifier(best_C).fit(X_train, train["category"])
        clf = fitted[best_C]
        print(f"Best C = {best_C:g} (out of {sorted(mine['C'].astype(float))})")

        for test_name, test in tests.items():
            preds = pd.DataFrame({"headline": test["headline"], "true": test["category"],
                                  "pred": clf.predict(features.transform(test["headline"]))})
            path = prediction_path(train_name, test_name)
            preds.to_csv(path, index=False, encoding="utf-8-sig")
            result = evaluate(path, MODEL_NAME, train_name, test_name, verbose=False)
            results[(train_name, test_name)] = result
            table.setdefault(test_name, {})[train_name] = (
                f"{result['macro_f1']:.3f} [{result['macro_f1_ci_low']:.3f}, {result['macro_f1_ci_high']:.3f}]")
            print(f"  {test_name}: macro-F1 {result['macro_f1']:.4f}, accuracy {result['accuracy']:.4f}")

    tuning = tuning.sort_values(["train_set", "C"])
    tuning.to_csv(TUNING_PATH, index=False, encoding="utf-8-sig")

    out = pd.DataFrame(table).T.reindex(TEST_SETS)[list(TRAIN_SETS)]
    out.index.name = "test_set"
    out.to_csv(RESULTS / "tfidf_macro_f1_table.csv", encoding="utf-8-sig")
    print(f"\nMacro-F1 [95% bootstrap CI], {MODEL_NAME}, by training set:\n")
    print(out.to_string())

    # Per-category F1 on each test set, and its change from test_2016_2017 to test_2018.
    categories = results[(next(iter(TRAIN_SETS)), TEST_SETS[0])]["labels"]
    per_cat = pd.DataFrame(index=pd.Index(categories, name="category"))
    for train_name in TRAIN_SETS:
        for test_name in TEST_SETS:
            per_cat[f"{train_name}__{test_name}"] = [
                results[(train_name, test_name)][f"f1_{c}"] for c in categories]
        per_cat[f"{train_name}__change_2016_2017_to_2018"] = (
            per_cat[f"{train_name}__test_2018"] - per_cat[f"{train_name}__test_2016_2017"]).round(4)
    per_cat.to_csv(RESULTS / "tfidf_per_category.csv", encoding="utf-8-sig")
    print("\nPer-category F1 (change = test_2018 minus test_2016_2017):")
    for train_name in TRAIN_SETS:
        block = per_cat[[c for c in per_cat.columns if c.startswith(f"{train_name}__")]]
        block.columns = [c.split("__", 1)[1].replace("change_2016_2017_to_2018", "change") for c in block.columns]
        print(f"\n  trained on {train_name}")
        print(block.sort_values("change").to_string(float_format=lambda v: f"{v:+.3f}" if v < 0 else f"{v:.3f}"))

    # Paired bootstrap: same resampled test rows for both models.
    model_a, model_b = list(TRAIN_SETS)
    rows = []
    for test_name in TEST_SETS:
        r = paired_bootstrap(prediction_path(model_a, test_name), prediction_path(model_b, test_name))
        rows.append({"test_set": test_name, "model": MODEL_NAME, "train_a": model_a, "train_b": model_b, **r})
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "model_comparison.csv", index=False, encoding="utf-8-sig")
    print(f"\nPaired bootstrap, macro-F1 of {model_a} minus {model_b} (1,000 resamples, seed 42):\n")
    print(comparison[["test_set", "macro_f1_a", "macro_f1_b", "diff", "diff_ci_low", "diff_ci_high",
                      "share_resamples_a_not_better"]].to_string(index=False))


if __name__ == "__main__":
    main()
