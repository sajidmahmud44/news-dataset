"""Step 09: prepare the 2024-2026 headlines: clean, deduplicate, split, labeling sheets.

Input: data/scraped/prothomalo_raw.csv (headline, category, date, url), read but
never changed. The url column is not even loaded: no file written here holds URLs.

  1. Clean every headline with text_clean.py (Bangla normalizer, whitespace
     collapsed) and drop rows with no Bangla character.
  2. Drop repeated headlines within the scraped data, keeping the earliest copy.
  3. Drop every headline that is also in data/processed/potrika_headlines.csv.
  4. data/processed/recent_headlines.csv: headline, category, date, year.
  5. Split each category, stratified by month, seed 42:
       data/splits/test_2024_2026.csv  the same number per category: 40% of the
                                       smallest category after cleaning
       data/splits/adapt_pool.csv      the rest
     Each category's test headlines are spread over the months in proportion to
     that category's headlines per month (largest remainders round up), then drawn
     at random within each month. Then checks that no headline is in more than one
     split file, the Potrika splits included.
  6. Labeling sheets: 50 headlines per category from test_2024_2026.csv (seed 42),
     shuffled (seed 42) and numbered 1-400:
       data/labeling/sheet_labeler1.csv, sheet_labeler2.csv   id, headline, label (empty)
       data/labeling/key.csv                                  id, category
       data/labeling/instructions.txt                         the categories, for the labelers
     Both sheets list the same headlines in the same order.
  7. Checks that no output file has a url column or URL-like text.

Every CSV is written with utf-8-sig so Bangla displays correctly in Excel.
Run from anywhere:  python scripts/09_prepare_recent.py
"""
import re
from itertools import combinations
from pathlib import Path

import pandas as pd

from text_clean import clean_headlines, has_bangla

SEED = 42
TEST_FRACTION_OF_SMALLEST = 0.40
LABEL_PER_CATEGORY = 50
COLUMNS = ["headline", "category", "date", "year"]

ROOT = Path(__file__).resolve().parents[1]
IN_SCRAPED = ROOT / "data" / "scraped" / "prothomalo_raw.csv"
IN_POTRIKA = ROOT / "data" / "processed" / "potrika_headlines.csv"
OUT_RECENT = ROOT / "data" / "processed" / "recent_headlines.csv"
SPLIT_DIR = ROOT / "data" / "splits"
OUT_TEST = SPLIT_DIR / "test_2024_2026.csv"
OUT_POOL = SPLIT_DIR / "adapt_pool.csv"
POTRIKA_SPLITS = ["train", "val", "test_2016_2017", "test_2018", "test_2019", "test_2020"]
LABEL_DIR = ROOT / "data" / "labeling"
URL_LIKE = re.compile(r"https?://|www\.|\.com\b|prothomalo", re.I)

# Category descriptions for the labelers (the number may be typed instead of the name).
CATEGORY_GUIDE = [
    ("Economy", "অর্থনীতি", "business, markets and the share market, banking, trade, prices, budgets and companies"),
    ("Education", "শিক্ষা", "schools, colleges and universities, exams and results, admissions, scholarships, teachers and education policy"),
    ("Entertainment", "বিনোদন", "films, TV, drama, music, OTT and streaming, actors and other celebrities"),
    ("International", "আন্তর্জাতিক", "news about other countries and world affairs, not mainly about Bangladesh"),
    ("National", "জাতীয়", "news within Bangladesh that fits no other category: crime, courts, accidents, disasters, local and district news, administration, health, environment"),
    ("Politics", "রাজনীতি", "political parties and politicians, elections, party programmes, political protests and statements"),
    ("Science&Technology", "বিজ্ঞান ও প্রযুক্তি", "science, research and space, technology, the internet, phones and gadgets, apps, AI and cybersecurity"),
    ("Sports", "খেলা", "cricket, football and other sports: matches, players, teams and tournaments"),
]


def per_category(series: pd.Series, categories: list) -> str:
    counts = series.value_counts()
    return ", ".join(f"{c} {int(counts.get(c, 0))}" for c in categories)


def month_quotas(month_counts: pd.Series, n: int) -> pd.Series:
    """Spread n over the months in proportion to month_counts (largest remainder)."""
    exact = month_counts / month_counts.sum() * n
    quotas = exact.astype(int)
    leftover = n - int(quotas.sum())
    order = (exact - quotas).sort_values(ascending=False, kind="stable").index
    quotas[order[:leftover]] += 1
    return quotas


def stratified_test(df: pd.DataFrame, n: int) -> pd.Index:
    """Index of n rows of one category, stratified by month, seed 42."""
    months = df["date"].str[:7]
    quotas = month_quotas(months.value_counts().sort_index(), n)
    picked = [df[months == month].sample(n=int(q), random_state=SEED).index for month, q in quotas.items() if q]
    return picked[0].append(picked[1:])


def write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"Saved {path.relative_to(ROOT)} ({len(df):,} rows; columns {', '.join(df.columns)})")


def main() -> None:
    # Read only the needed columns: the url column never enters this script.
    df = pd.read_csv(IN_SCRAPED, usecols=["headline", "category", "date"], dtype=str,
                     keep_default_na=False, encoding="utf-8-sig")
    categories = sorted(df["category"].unique())
    # A fixed row order makes the seeded samples independent of the scrape order.
    df = df.sort_values(["category", "date", "headline"], kind="stable").reset_index(drop=True)
    print(f"Read {len(df):,} scraped headlines: {per_category(df['category'], categories)}")
    print(f"Dates {df['date'].min()} to {df['date'].max()}")

    print("\nRemoved, per category:")
    print("  (normalizing headlines)")
    df["headline"] = clean_headlines(df["headline"])
    no_bangla = ~df["headline"].map(has_bangla)   # covers headlines left empty
    print(f"  no Bangla character after cleaning: {int(no_bangla.sum()):>4}   ({per_category(df.loc[no_bangla, 'category'], categories)})")
    df = df[~no_bangla]

    cross = df.groupby("headline")["category"].transform("nunique") > 1
    df = df.sort_values("date", kind="stable")
    repeated = df["headline"].duplicated(keep="first")
    print(f"  repeated within the scraped data:   {int(repeated.sum()):>4}   ({per_category(df.loc[repeated, 'category'], categories)})")
    if cross.any():
        print(f"    note: {df.loc[cross, 'headline'].nunique()} of these headlines occur under 2+ categories; "
              "the earliest copy's category is kept")
    df = df[~repeated]

    potrika = set(pd.read_csv(IN_POTRIKA, usecols=["headline"], dtype=str, keep_default_na=False,
                              encoding="utf-8-sig")["headline"])
    in_potrika = df["headline"].isin(potrika)
    print(f"  also in potrika_headlines.csv:      {int(in_potrika.sum()):>4}   ({per_category(df.loc[in_potrika, 'category'], categories)})")
    df = df[~in_potrika]

    df = df.sort_values(["category", "date", "headline"], kind="stable").reset_index(drop=True)
    df["year"] = df["date"].str[:4].astype(int)
    df = df[COLUMNS]
    print(f"\nLeft: {len(df):,} ({per_category(df['category'], categories)})")
    write_csv(df, OUT_RECENT)

    # Splits
    sizes = df["category"].value_counts()
    n_test = int(TEST_FRACTION_OF_SMALLEST * sizes.min())
    print(f"\nSmallest category after cleaning: {sizes.idxmin()} ({sizes.min():,}); "
          f"test_2024_2026 gets {n_test} per category")
    test_index = pd.Index([], dtype=int)
    for category in categories:
        test_index = test_index.append(stratified_test(df[df["category"] == category], n_test))
    test = df.loc[test_index].sort_values(["category", "date"], kind="stable")
    pool = df.drop(index=test_index).sort_values(["category", "date"], kind="stable")
    write_csv(test, OUT_TEST)
    write_csv(pool, OUT_POOL)

    # Leakage check over every split file
    print("\nHeadline overlap check:")
    splits = {name: pd.read_csv(SPLIT_DIR / f"{name}.csv", usecols=["headline"], dtype=str,
                                keep_default_na=False, encoding="utf-8-sig")["headline"]
              for name in POTRIKA_SPLITS}
    splits["test_2024_2026"], splits["adapt_pool"] = test["headline"], pool["headline"]
    problems = 0
    for name, headlines in splits.items():
        if headlines.duplicated().any():
            print(f"  {name}: {int(headlines.duplicated().sum())} headlines repeated within the file")
            problems += 1
    for a, b in combinations(splits, 2):
        shared = len(set(splits[a]) & set(splits[b]))
        if shared:
            print(f"  {a} and {b} share {shared} headlines")
            problems += 1
    if problems:
        raise SystemExit("  FAILED: headlines leak between splits.")
    print(f"  OK: no headline appears twice in, or in more than one of, {', '.join(splits)}.")

    # Labeling sheets
    print()
    sample = (test.groupby("category", group_keys=False).sample(n=LABEL_PER_CATEGORY, random_state=SEED)
              .sample(frac=1, random_state=SEED).reset_index(drop=True))
    sample.insert(0, "id", range(1, len(sample) + 1))
    sheet = sample[["id", "headline"]].assign(label="")
    for name in ["sheet_labeler1.csv", "sheet_labeler2.csv"]:
        write_csv(sheet, LABEL_DIR / name)
    write_csv(sample[["id", "category"]], LABEL_DIR / "key.csv")
    write_instructions(LABEL_DIR / "instructions.txt", len(sheet))

    # No URLs anywhere
    outputs = [OUT_RECENT, OUT_TEST, OUT_POOL] + [LABEL_DIR / n for n in ["sheet_labeler1.csv", "sheet_labeler2.csv", "key.csv"]]
    print("\nURL check:")
    for path in outputs:
        written = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
        has_url_col = any("url" in c.lower() for c in written.columns)
        url_text = int(written.apply(lambda col: col.str.contains(URL_LIKE)).to_numpy().sum())
        print(f"  {path.relative_to(ROOT)}: columns {', '.join(written.columns)} | url column: "
              f"{'YES' if has_url_col else 'no'} | URL-like cells: {url_text}")
        if has_url_col or url_text:
            raise SystemExit(f"  FAILED: {path.name} contains URLs")
    print("  OK: no output file has a url column or URL-like text.")

    # Final sizes
    table = pd.DataFrame({"recent_headlines": df.groupby("category").size(),
                          "test_2024_2026": test.groupby("category").size(),
                          "adapt_pool": pool.groupby("category").size(),
                          "labeling_sample": sample.groupby("category").size()})
    table.loc["All"] = table.sum()
    print("\nFinal sizes per category:")
    print(table.to_string())


def write_instructions(path: Path, n: int) -> None:
    width = max(len(name) for name, _, _ in CATEGORY_GUIDE)
    lines = [
        "Headline labeling instructions",
        "",
        f"The sheet lists {n} Bangla news headlines. For each row, read the headline and",
        "type the one category that fits it best in the \"label\" column.",
        "",
        "Type the category name exactly as written below, or its number (1-8).",
        "Fill in every row; if you are unsure, choose the closest category.",
        "",
        "Categories",
    ]
    for i, (name, bangla, description) in enumerate(CATEGORY_GUIDE, 1):
        lines.append(f"  {i}  {name:<{width}}  ({bangla}): {description}")
    lines += [
        "",
        "Please:",
        "  - Use only the headline. Do not search for the article or look anything up.",
        "  - Work on your own; do not discuss the headlines with the other labeler.",
        "  - Do not change the id or headline columns or the order of the rows.",
        "  - Save the file as CSV (in Excel: \"CSV UTF-8\") under the same name.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8-sig")
    print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
