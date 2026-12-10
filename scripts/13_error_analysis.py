"""Experiment 2: why did the models drop? Four error-analysis outputs.

1. results/per_category_all_models.csv
     per-category F1 of tfidf-lr, scratch_transformer and banglabert (all trained on
     train) on the five test sets, from results/scores.csv, plus each category's drop
     from test_2016_2017 to test_2024_2026 (2016-17 F1 minus 2024-26 F1; positive is a
     fall). One row per category and model.
2. results/top_confusions_2024_2026.csv
     for each model, the 5 most common mistakes (true -> predicted) on test_2024_2026,
     with the count and its share of that true category's headlines. Ties in count are
     broken by true, then predicted category name.
3. results/new_word_rate.csv, new columns median_pieces_per_headline and
     mean_pieces_per_headline: pieces per headline from the scratch transformer's
     SentencePiece tokenizer (models/scratch_tokenizer), counted before the [CLS]
     token and before truncation. Each row of the file is scored on the same headlines
     as its new-word rate, including the 4,000-headline subsample of test_2024_2026
     (500 per category, seed 42, as in 05_new_word_rate.py).
4. results/error_examples_candidates.csv
     headlines of test_2024_2026 that all three models got wrong, 5 per true category
     (pandas sample, seed 42), 40 in all, with date, true category, each model's
     prediction, the words not in the train.csv vocabulary (as in 05_new_word_rate.py),
     and an empty my_explanation column to fill in by hand. test_row is the row's
     0-based position in data/splits/test_2024_2026.csv.

Run after scoring all three models (evaluate.py) on the five test sets:
    python scripts/13_error_analysis.py
"""
import importlib
from pathlib import Path

import pandas as pd
import sentencepiece as spm

from evaluate import _load
from text_clean import tokenize

nwr = importlib.import_module("05_new_word_rate")   # read_headlines, as used for new_word_rate.csv

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SPLITS = ROOT / "data" / "splits"
PRED_DIR = RESULTS / "predictions"
TOKENIZER = ROOT / "models" / "scratch_tokenizer" / "spm.model"
TEST_SETS = ["test_2016_2017", "test_2018", "test_2019", "test_2020", "test_2024_2026"]
BASE, RECENT = TEST_SETS[0], TEST_SETS[-1]
MODELS = ["tfidf-lr", "scratch_transformer", "banglabert"]
TRAIN_SET = "train"
TOP_K = 5
PER_CATEGORY = 5
SEED = 42


def per_category_table() -> pd.DataFrame:
    scores = pd.read_csv(RESULTS / "scores.csv", encoding="utf-8-sig")
    frames = []
    for model in MODELS:
        s = scores[(scores["model"] == model) & (scores["train_set"] == TRAIN_SET)].set_index("test_set")
        missing = [t for t in TEST_SETS if t not in s.index]
        if missing:
            raise SystemExit(f"results/scores.csv has no {model} scores for {missing}; run evaluate.py first")
        s = s.loc[TEST_SETS]
        f1_cols = sorted(c for c in s.columns if c.startswith("f1_") and s[c].notna().all())
        t = s[f1_cols].T.astype(float)
        t.index = [c[len("f1_"):] for c in f1_cols]
        t.columns.name = None
        t.insert(0, "model", model)
        t["drop_2016_2017_to_2024_2026"] = (t[BASE] - t[RECENT]).round(4)
        frames.append(t.rename_axis("category").reset_index())
    table = pd.concat(frames, ignore_index=True)
    table["_m"] = table["model"].map(MODELS.index)
    return table.sort_values(["category", "_m"]).drop(columns="_m").reset_index(drop=True)


def load_recent() -> tuple:
    """test_2024_2026 with each model's prediction, checked against the split file row by row."""
    split = pd.read_csv(SPLITS / f"{RECENT}.csv", usecols=["headline", "category", "date"], dtype=str,
                        keep_default_na=False, encoding="utf-8-sig")
    preds = {}
    for model in MODELS:
        p, _ = _load(PRED_DIR / f"{model}__{TRAIN_SET}__{RECENT}.csv")
        if (len(p) != len(split) or not (p["headline"].to_numpy() == split["headline"].to_numpy()).all()
                or not (p["true"].to_numpy() == split["category"].to_numpy()).all()):
            raise ValueError(f"{model} predictions on {RECENT} do not match data/splits/{RECENT}.csv row by row")
        preds[model] = p["pred"].to_numpy()
    return split, preds


def top_confusions(split: pd.DataFrame, preds: dict) -> pd.DataFrame:
    support = split["category"].value_counts()
    rows = []
    for model in MODELS:
        df = pd.DataFrame({"true": split["category"], "pred": preds[model]})
        wrong = df[df["true"] != df["pred"]]
        counts = wrong.value_counts(["true", "pred"]).rename("count").reset_index()
        counts = counts.sort_values(["count", "true", "pred"], ascending=[False, True, True]).head(TOP_K)
        for rank, r in enumerate(counts.itertuples(index=False), start=1):
            rows.append({"model": model, "rank": rank, "true": r.true, "pred": r.pred, "count": r.count,
                         "true_category_n": support[r.true],
                         "share_of_true_category": round(r.count / support[r.true], 4)})
    return pd.DataFrame(rows)


def add_fragmentation() -> pd.DataFrame:
    sp = spm.SentencePieceProcessor(model_file=str(TOKENIZER))
    path = RESULTS / "new_word_rate.csv"
    table = pd.read_csv(path, encoding="utf-8-sig")
    medians, means = [], []
    for name in table["test_set"]:
        if name.endswith("_sub4000"):
            stem = name[: -len("_sub4000")]
            headlines = nwr.read_headlines(SPLITS / f"{stem}.csv", per_category=500, seed=SEED)
            if len(headlines) != 4000:
                raise ValueError(f"{name}: subsample has {len(headlines)} headlines, expected 4000")
        else:
            headlines = nwr.read_headlines(SPLITS / f"{name}.csv")
        if len(headlines) != table.loc[table["test_set"] == name, "headlines"].iloc[0]:
            raise ValueError(f"{name}: headline count differs from new_word_rate.csv")
        lengths = pd.Series([len(ids) for ids in sp.encode(list(headlines), out_type=int)])
        medians.append(float(lengths.median()))
        means.append(round(float(lengths.mean()), 4))
    table["median_pieces_per_headline"] = medians
    table["mean_pieces_per_headline"] = means
    table.to_csv(path, index=False, encoding="utf-8-sig")
    return table


def error_examples(split: pd.DataFrame, preds: dict) -> tuple:
    vocabulary = {tok for h in nwr.read_headlines(SPLITS / "train.csv") for tok in tokenize(h)}
    df = split.rename(columns={"category": "true_category"})
    df.insert(0, "test_row", range(len(df)))
    wrong_by_all = pd.Series(True, index=df.index)
    for model in MODELS:
        df[f"{model.replace('-', '_')}_pred"] = preds[model]
        wrong_by_all &= df[f"{model.replace('-', '_')}_pred"] != df["true_category"]
    all_wrong = df[wrong_by_all]
    available = all_wrong["true_category"].value_counts().sort_index()
    short = available[available < PER_CATEGORY]
    if len(short) or available.size != df["true_category"].nunique():
        raise ValueError(f"fewer than {PER_CATEGORY} all-wrong headlines in some category: {available.to_dict()}")
    sample = (all_wrong.groupby("true_category", group_keys=False)
              .sample(n=PER_CATEGORY, random_state=SEED)
              .sort_values(["true_category", "test_row"]))
    new_words = [[w for w in dict.fromkeys(tokenize(h)) if w not in vocabulary] for h in sample["headline"]]
    sample["new_words"] = [", ".join(ws) for ws in new_words]
    sample["n_new_words"] = [len(ws) for ws in new_words]
    sample["my_explanation"] = ""
    columns = ["test_row", "headline", "date", "true_category",
               *[f"{m.replace('-', '_')}_pred" for m in MODELS], "new_words", "n_new_words", "my_explanation"]
    return sample[columns].reset_index(drop=True), available


def main() -> None:
    show = lambda: pd.option_context("display.width", 250, "display.max_columns", None, "display.max_colwidth", 80)

    per_cat = per_category_table()
    per_cat.to_csv(RESULTS / "per_category_all_models.csv", index=False, encoding="utf-8-sig")
    with show():
        print("results/per_category_all_models.csv")
        print(per_cat.to_string(index=False))

    split, preds = load_recent()
    conf = top_confusions(split, preds)
    conf.to_csv(RESULTS / "top_confusions_2024_2026.csv", index=False, encoding="utf-8-sig")
    with show():
        print("\nresults/top_confusions_2024_2026.csv")
        print(conf.to_string(index=False))

    frag = add_fragmentation()
    with show():
        print("\nresults/new_word_rate.csv (with pieces per headline)")
        print(frag.to_string(index=False))

    examples, available = error_examples(split, preds)
    examples.to_csv(RESULTS / "error_examples_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"\nHeadlines of {RECENT} that all three models got wrong: {int(available.sum()):,} "
          f"of {len(split):,}; per true category: {available.to_dict()}")
    print(f"Saved results/error_examples_candidates.csv ({len(examples)} rows, {PER_CATEGORY} per category, "
          f"seed {SEED})")


if __name__ == "__main__":
    main()
