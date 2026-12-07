"""Step 05: how many words in each test set never occur in train.csv.

For each test file, using the same word tokenizer as the TF-IDF model
(text_clean.tokenize):
  new_token_share      share of word tokens (every occurrence) not in the train.csv vocabulary
  new_distinct_share   share of distinct words not in the train.csv vocabulary
The train.csv vocabulary is every word that occurs at least once in train.csv.

Results go to results/new_word_rate.csv, one row per test file, named by the
file name without .csv. With --per-category N, each test set is first cut to N
headlines per category (pandas sample, --seed, default 42), so test sets of
different sizes can be compared on the same footing; the row is then named
<file>_sub<total>, for example test_2024_2026_sub4000. A rerun replaces the rows for the files it scores and
keeps the others.

Command line:
    python scripts/05_new_word_rate.py                       # the four Potrika test sets
    python scripts/05_new_word_rate.py path/to/scraped.csv   # any CSV with a headline column
    python scripts/05_new_word_rate.py scraped.csv --clean   # apply text_clean cleanup first
    python scripts/05_new_word_rate.py data/splits/test_2024_2026.csv --per-category 500
                                                             # 4,000-headline subsample, seed 42
"""
import argparse
from pathlib import Path

import pandas as pd

from text_clean import clean_headlines, tokenize

ROOT = Path(__file__).resolve().parents[1]
SPLITS = ROOT / "data" / "splits"
DEFAULT_TESTS = [SPLITS / f"{name}.csv" for name in ["test_2016_2017", "test_2018", "test_2019", "test_2020"]]
OUT_PATH = ROOT / "results" / "new_word_rate.csv"


def read_headlines(path, clean: bool = False, per_category: int = None, seed: int = 42) -> pd.Series:
    cols = ["headline", "category"] if per_category else ["headline"]
    df = pd.read_csv(path, usecols=cols, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    if per_category:
        df = df.groupby("category", group_keys=False).sample(n=per_category, random_state=seed)
    headlines = df["headline"]
    return clean_headlines(headlines) if clean else headlines


def new_word_rate(test_headlines: pd.Series, vocabulary: set) -> dict:
    tokens = [tok for h in test_headlines for tok in tokenize(h)]
    distinct = set(tokens)
    new_tokens = sum(tok not in vocabulary for tok in tokens)
    new_distinct = len(distinct - vocabulary)
    return {"headlines": len(test_headlines), "tokens": len(tokens), "new_tokens": new_tokens,
            "new_token_share": round(new_tokens / len(tokens), 4) if tokens else float("nan"),
            "distinct_words": len(distinct), "new_distinct_words": new_distinct,
            "new_distinct_share": round(new_distinct / len(distinct), 4) if distinct else float("nan")}


def main() -> None:
    parser = argparse.ArgumentParser(description="Share of test words not in the train.csv vocabulary.")
    parser.add_argument("tests", nargs="*", default=DEFAULT_TESTS,
                        help="test CSVs with a headline column (default: the four Potrika test sets)")
    parser.add_argument("--train", default=SPLITS / "train.csv", help="training CSV (default: data/splits/train.csv)")
    parser.add_argument("--clean", action="store_true",
                        help="apply the text_clean.py cleanup to test headlines first (for raw scraped data)")
    parser.add_argument("--per-category", type=int, default=None,
                        help="score a subsample of this many headlines per category (needs a category column)")
    parser.add_argument("--seed", type=int, default=42, help="seed for --per-category (default: 42)")
    parser.add_argument("--out", default=OUT_PATH, help="output CSV (default: results/new_word_rate.csv)")
    args = parser.parse_args()

    vocabulary = {tok for h in read_headlines(args.train) for tok in tokenize(h)}
    print(f"train vocabulary: {len(vocabulary):,} distinct words from {args.train}")

    rows = []
    for p in args.tests:
        headlines = read_headlines(p, args.clean, args.per_category, args.seed)
        name = Path(p).stem + (f"_sub{len(headlines)}" if args.per_category else "")
        rows.append({"test_set": name, **new_word_rate(headlines, vocabulary)})
    new = pd.DataFrame(rows)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        new = pd.concat([pd.read_csv(out, encoding="utf-8-sig"), new], ignore_index=True)
        new = new.drop_duplicates("test_set", keep="last")
    new.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"Saved {out}\n")
    shown = pd.DataFrame(rows).set_index("test_set")
    print(shown.to_string(formatters={"new_token_share": "{:.2%}".format,
                                      "new_distinct_share": "{:.2%}".format}))


if __name__ == "__main__":
    main()
