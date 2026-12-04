"""Step 01: build one clean, deduplicated headline table from Potrika's RawDataset.

Reads only the Heading, Date and Source columns of every CSV under
RawDataset/<category>/ (the large News column is skipped), takes the category
from the folder name, cleans and deduplicates headlines, and writes:

  data/processed/potrika_headlines.csv
      headline, category, date (YYYY-MM-DD), year, month, source
  results/potrika_counts_category_source_year.csv
      headline counts per category and newspaper (rows) and year (columns)

Cleanup (see text_clean.py): Bangla normalizer, whitespace collapsed, and
headlines with no Bangla character dropped. Then deduplication, in this order:
  1. A headline that appears under more than one category is ambiguous as a
     label, so every copy of it is dropped.
  2. Of the remaining repeated headlines, only the earliest copy (by date) is kept.

Run from anywhere:  python scripts/01_trim_potrika.py
"""
from pathlib import Path

import pandas as pd

from text_clean import clean_headlines, has_bangla

ROOT = Path(__file__).resolve().parents[1]
RAW = (ROOT / "data" / "raw" / "potrika"
       / "Potrika Raw and Balanced Newspaper Datasets in the Bangla Language with Eight Topics and Five Attributes"
       / "RawDataset")
OUT_HEADLINES = ROOT / "data" / "processed" / "potrika_headlines.csv"
OUT_COUNTS = ROOT / "results" / "potrika_counts_category_source_year.csv"


def load_raw() -> pd.DataFrame:
    files = sorted(RAW.glob("*/*.csv"))
    if not files:
        raise SystemExit(f"No CSV files found under {RAW}")
    frames = []
    for path in files:
        # keep_default_na=False: a headline such as "NA" stays text, not a missing value
        df = pd.read_csv(path, usecols=["Heading", "Date", "Source"],
                         dtype=str, keep_default_na=False)
        df["category"] = path.parent.name
        frames.append(df)
        print(f"  read {path.parent.name}/{path.name}: {len(df):,} rows")
    print(f"Read {len(files)} files.")
    return pd.concat(frames, ignore_index=True)


def report(step: str, before: int, after: int) -> None:
    print(f"  {step:<58} removed {before - after:>8,}   rows left {after:>8,}")


def main() -> None:
    df = load_raw()
    n = len(df)
    print(f"\nRaw rows: {n:,}")
    print("Cleaning and deduplication:")

    print("  (normalizing headlines, this takes a few minutes)")
    df["headline"] = clean_headlines(df["Heading"])

    df["date"] = pd.to_datetime(df["Date"], format="%Y/%m/%d", errors="coerce")
    bad_date = df["date"].isna()
    if bad_date.any():
        print("  examples of unparseable dates:", df.loc[bad_date, "Date"].unique()[:5].tolist())
    df = df[~bad_date]
    report("date missing or not YYYY/MM/DD", n, len(df)); n = len(df)

    df = df[df["headline"] != ""]
    report("headline empty after cleanup", n, len(df)); n = len(df)

    no_bangla = ~df["headline"].map(has_bangla)
    if no_bangla.any():
        print("  examples with no Bangla character:", df.loc[no_bangla, "headline"].head(5).tolist())
    df = df[~no_bangla]
    report("no Bangla character (U+0980 to U+09FF)", n, len(df)); n = len(df)

    # Rule 1: drop every copy of a headline that appears under 2+ categories.
    n_categories = df.groupby("headline")["category"].transform("nunique")
    cross = n_categories > 1
    n_cross_headlines = df.loc[cross, "headline"].nunique()
    df = df[~cross]
    report(f"rule 1: same headline in 2+ categories ({n_cross_headlines:,} headlines)", n, len(df)); n = len(df)

    # Rule 2: keep only the earliest copy of each remaining duplicate headline.
    # A stable sort keeps file order (sorted by category, then file name) for same-day ties.
    df = df.sort_values("date", kind="stable").drop_duplicates("headline", keep="first")
    report("rule 2: repeated headline, earliest copy kept", n, len(df)); n = len(df)

    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["source"] = df["Source"]
    df = df.sort_values(["category", "date"], kind="stable")
    out = df[["headline", "category", "date", "year", "month", "source"]].copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d")

    OUT_HEADLINES.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT_HEADLINES, index=False, encoding="utf-8-sig")
    print(f"\nSaved {len(out):,} headlines to {OUT_HEADLINES.relative_to(ROOT)}")

    # Counts per category, newspaper and year, with row and column totals.
    counts = out.pivot_table(index=["category", "source"], columns="year",
                             values="headline", aggfunc="size", fill_value=0)
    counts.columns = [str(c) for c in counts.columns]
    counts["Total"] = counts.sum(axis=1)
    counts.loc[("All", "All"), :] = counts.sum()
    counts = counts.astype(int)

    OUT_COUNTS.parent.mkdir(parents=True, exist_ok=True)
    counts.reset_index().to_csv(OUT_COUNTS, index=False, encoding="utf-8-sig")
    print(f"Saved counts to {OUT_COUNTS.relative_to(ROOT)}\n")

    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(counts.to_string())


if __name__ == "__main__":
    main()
