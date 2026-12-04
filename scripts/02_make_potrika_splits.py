"""Step 02: make the train, validation and test splits from potrika_headlines.csv.

Design: the model sees only the headline, the label is the category, and the
date is used only to split by year. Newspaper is not part of the study.

Rows come from Inqilab, Ittefaq, jugantor and kaler_kontho only. Somoyer_Alo and
jaijaidin are dropped because they don't appear in the training years. The four
papers are pooled. Seed 42 is used for every sample.

  test_2016_2017.csv   500 headlines per category from 2016-2017
  test_2018.csv, test_2019.csv, test_2020.csv   500 per category from that year
  train.csv, val.csv   the remaining 2016-2017 rows; 10% of each category to val

Split files hold only headline, category, date and year. data/splits/source_lookup.csv
maps each split headline to its newspaper, for describing the dataset in the
paper only, never for training.

Also deletes train_jugantor.csv, val_jugantor.csv and train_4papers_matched.csv
from data/splits/ if they exist, checks that no headline is in more than one
split, and saves rows per category and split to results/split_sizes.csv.

Run from anywhere:  python scripts/02_make_potrika_splits.py
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

SEED = 42
TEST_PER_CATEGORY = 500
VAL_FRACTION = 0.10
SOURCES = ["Inqilab", "Ittefaq", "jugantor", "kaler_kontho"]
IN_PERIOD_YEARS = [2016, 2017]
LATER_YEARS = [2018, 2019, 2020]
SPLIT_COLUMNS = ["headline", "category", "date", "year"]
OBSOLETE = ["train_jugantor.csv", "val_jugantor.csv", "train_4papers_matched.csv"]

ROOT = Path(__file__).resolve().parents[1]
IN_HEADLINES = ROOT / "data" / "processed" / "potrika_headlines.csv"
OUT_DIR = ROOT / "data" / "splits"
OUT_SIZES = ROOT / "results" / "split_sizes.csv"


def sample_per_category(df: pd.DataFrame, n: int, name: str, categories: list) -> pd.DataFrame:
    available = df["category"].value_counts()
    short = {c: int(available.get(c, 0)) for c in categories if available.get(c, 0) < n}
    if short:
        raise SystemExit(f"{name}: fewer than {n} headlines available for {short}")
    return df.groupby("category", group_keys=False).sample(n=n, random_state=SEED)


def main() -> None:
    df = pd.read_csv(IN_HEADLINES, usecols=SPLIT_COLUMNS + ["source"], encoding="utf-8-sig",
                     dtype={"headline": str, "category": str, "date": str, "source": str},
                     keep_default_na=False)
    # A fixed row order makes the seeded samples independent of how the input was written.
    df = df.sort_values(["category", "date", "source", "headline"], kind="stable").reset_index(drop=True)
    categories = sorted(df["category"].unique())
    print(f"Read {len(df):,} headlines, {len(categories)} categories.")

    kept = df["source"].isin(SOURCES)
    print(f"Dropped {(~kept).sum():,} rows from other papers "
          f"({', '.join(sorted(df.loc[~kept, 'source'].unique()))}).")
    df = df[kept]

    # Test sets, four papers pooled
    in_period = df[df["year"].isin(IN_PERIOD_YEARS)]
    splits = {"test_2016_2017": sample_per_category(in_period, TEST_PER_CATEGORY, "test_2016_2017", categories)}
    for year in LATER_YEARS:
        name = f"test_{year}"
        splits[name] = sample_per_category(df[df["year"] == year], TEST_PER_CATEGORY, name, categories)

    # Train and val: the 2016-2017 rows not in test_2016_2017
    pool = in_period.drop(index=splits["test_2016_2017"].index)
    val = pool.groupby("category", group_keys=False).sample(frac=VAL_FRACTION, random_state=SEED)
    splits = {"train": pool.drop(index=val.index), "val": val, **splits}
    print(f"2016-2017 rows: {len(in_period):,}; {len(splits['test_2016_2017']):,} to test_2016_2017, "
          f"{len(pool):,} left for train and val.")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in OBSOLETE:
        path = OUT_DIR / name
        if path.exists():
            path.unlink()
            print(f"Deleted {path.relative_to(ROOT)}")
    for name, part in splits.items():
        part.sort_values(["category", "date"], kind="stable")[SPLIT_COLUMNS].to_csv(
            OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    lookup = pd.concat(splits.values())[["headline", "source"]].sort_values("headline")
    lookup.to_csv(OUT_DIR / "source_lookup.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {', '.join(splits)} and source_lookup.csv ({len(lookup):,} rows) to {OUT_DIR.relative_to(ROOT)}")

    # Leakage check
    print("\nHeadline overlap check:")
    problems = 0
    for name, part in splits.items():
        dups = part["headline"].duplicated().sum()
        if dups:
            print(f"  {name}: {dups} headlines repeated within the file")
            problems += dups
    for a, b in combinations(splits, 2):
        shared = len(set(splits[a]["headline"]) & set(splits[b]["headline"]))
        if shared:
            print(f"  {a} and {b} share {shared} headlines")
            problems += shared
    if problems:
        raise SystemExit("  FAILED: headlines leak between splits.")
    print(f"  OK: no headline appears twice in, or in more than one of, {', '.join(splits)}.")

    # Rows per category and split
    sizes = pd.concat({name: part.groupby("category").size() for name, part in splits.items()},
                      axis=1).fillna(0).astype(int)
    sizes.loc["All"] = sizes.sum()
    sizes.index.name = "category"
    OUT_SIZES.parent.mkdir(parents=True, exist_ok=True)
    sizes.to_csv(OUT_SIZES, encoding="utf-8-sig")
    print(f"\nSaved split sizes to {OUT_SIZES.relative_to(ROOT)}\n")
    print(sizes.to_string())


if __name__ == "__main__":
    main()
