"""Step 02: make the train, validation and test splits from potrika_headlines.csv.

Somoyer_Alo and jaijaidin are excluded entirely. Seed 42 is used for every sample.

Test sets, Jugantor only, 250 headlines per category in each:
  test_2016_2017.csv   Jugantor 2016 and 2017 together (the in-period test set)
  test_2018.csv, test_2019.csv, test_2020.csv   one year each

Training pool: every 2016-2017 headline from Inqilab, Ittefaq, jugantor and
kaler_kontho, minus all test headlines. 10% of each category goes to val.csv,
the rest to train.csv. train_jugantor.csv and val_jugantor.csv are the same two
files filtered to source jugantor.

Everything is saved in data/splits/ with the columns of potrika_headlines.csv,
including source. The script checks that no headline is in more than one of
train, val and the test files, and saves the number of rows per category,
source and split to results/split_sizes.csv.

Run from anywhere:  python scripts/02_make_potrika_splits.py
"""
from itertools import combinations
from pathlib import Path

import pandas as pd

SEED = 42
TEST_PER_CATEGORY = 250
VAL_FRACTION = 0.10
TEST_SOURCE = "jugantor"
TRAIN_SOURCES = ["Inqilab", "Ittefaq", "jugantor", "kaler_kontho"]
EXCLUDED_SOURCES = ["Somoyer_Alo", "jaijaidin"]
IN_PERIOD_YEARS = [2016, 2017]
LATER_YEARS = [2018, 2019, 2020]

ROOT = Path(__file__).resolve().parents[1]
IN_HEADLINES = ROOT / "data" / "processed" / "potrika_headlines.csv"
OUT_DIR = ROOT / "data" / "splits"
OUT_SIZES = ROOT / "results" / "split_sizes.csv"
COLUMNS = ["headline", "category", "date", "year", "month", "source"]


def sample_per_category(df: pd.DataFrame, n: int, name: str, categories: list) -> pd.DataFrame:
    available = df["category"].value_counts()
    short = {c: int(available.get(c, 0)) for c in categories if available.get(c, 0) < n}
    if short:
        raise SystemExit(f"{name}: fewer than {n} headlines available for {short}")
    return df.groupby("category", group_keys=False).sample(n=n, random_state=SEED)


def main() -> None:
    df = pd.read_csv(IN_HEADLINES, usecols=COLUMNS, encoding="utf-8-sig",
                     dtype={"headline": str, "source": str}, keep_default_na=False)
    # A fixed row order makes the seeded samples independent of how the input was written.
    df = df.sort_values(["category", "date", "source", "headline"], kind="stable").reset_index(drop=True)
    categories = sorted(df["category"].unique())
    print(f"Read {len(df):,} headlines, {len(categories)} categories.")

    excluded = df["source"].isin(EXCLUDED_SOURCES)
    df = df[~excluded]
    print(f"Excluded {excluded.sum():,} rows from {', '.join(EXCLUDED_SOURCES)}.")

    # Test sets
    jug = df[df["source"] == TEST_SOURCE]
    tests = {"test_2016_2017": sample_per_category(
        jug[jug["year"].isin(IN_PERIOD_YEARS)], TEST_PER_CATEGORY, "test_2016_2017", categories)}
    for year in LATER_YEARS:
        name = f"test_{year}"
        tests[name] = sample_per_category(jug[jug["year"] == year], TEST_PER_CATEGORY, name, categories)

    # Training pool, minus every test headline
    pool = df[df["source"].isin(TRAIN_SOURCES) & df["year"].isin(IN_PERIOD_YEARS)]
    test_headlines = set(pd.concat(tests.values())["headline"])
    in_test = pool["headline"].isin(test_headlines)
    pool = pool[~in_test]
    print(f"Training pool (2016-2017, {', '.join(TRAIN_SOURCES)}): "
          f"{len(pool) + in_test.sum():,} rows, {in_test.sum():,} removed as test headlines, {len(pool):,} left.")

    val = pool.groupby("category", group_keys=False).sample(frac=VAL_FRACTION, random_state=SEED)
    train = pool.drop(index=val.index)

    splits = {"train": train, "val": val, **tests,
              "train_jugantor": train[train["source"] == TEST_SOURCE],
              "val_jugantor": val[val["source"] == TEST_SOURCE]}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, part in splits.items():
        part = part.sort_values(["category", "date"], kind="stable")[COLUMNS]
        part.to_csv(OUT_DIR / f"{name}.csv", index=False, encoding="utf-8-sig")
    print(f"Saved {len(splits)} files to {OUT_DIR.relative_to(ROOT)}")

    # Leakage check across train, val and the four test sets
    # (train_jugantor and val_jugantor are subsets of train and val).
    main_splits = ["train", "val", *tests]
    print("\nHeadline overlap check:")
    problems = 0
    for name in main_splits:
        dups = splits[name]["headline"].duplicated().sum()
        if dups:
            print(f"  {name}: {dups} headlines repeated within the file")
            problems += dups
    for a, b in combinations(main_splits, 2):
        shared = len(set(splits[a]["headline"]) & set(splits[b]["headline"]))
        if shared:
            print(f"  {a} and {b} share {shared} headlines")
            problems += shared
    if problems:
        raise SystemExit("  FAILED: headlines leak between splits.")
    print(f"  OK: no headline appears twice in, or in more than one of, {', '.join(main_splits)}.")

    # Rows per category, source and split
    sizes = pd.concat({name: part.groupby(["category", "source"]).size()
                       for name, part in splits.items()}, axis=1).fillna(0).astype(int)
    sizes.loc[("All", "All"), :] = sizes.sum()
    sizes = sizes.astype(int)
    OUT_SIZES.parent.mkdir(parents=True, exist_ok=True)
    sizes.reset_index().to_csv(OUT_SIZES, index=False, encoding="utf-8-sig")
    print(f"\nSaved split sizes to {OUT_SIZES.relative_to(ROOT)}\n")
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(sizes.to_string())


if __name__ == "__main__":
    main()
