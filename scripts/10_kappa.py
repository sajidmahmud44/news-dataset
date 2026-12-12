"""Step 10: agreement between the two human labelers, and with the source categories.

Reads the two filled sheets made by 09_prepare_recent.py (columns id, headline,
label) and data/labeling/key.csv (id, category), then reports for
labeler 1 vs labeler 2, labeler 1 vs source and labeler 2 vs source:
  n, observed agreement, Cohen's kappa with a 95% percentile bootstrap CI
  (1,000 resamples of the headlines, seed 42)
plus agreement per source category and the most frequent disagreements between
the labelers. Saved to results/:
  labeling_agreement.csv               the three summary rows
  labeling_agreement_per_category.csv  agreement within each source category
  labeling_disagreements.csv           labeler 1 / labeler 2 category pairs they split on, by count

A label may be the category name (case, spaces and "and" for "&" do not matter),
its number 1-8 from instructions.txt, or its Bangla name. Blank or unrecognized
labels are listed and that headline is left out of every comparison involving
that labeler.

Sheets can be CSV (as saved by Excel, any encoding: only id and label are used)
or .xlsx (needs openpyxl).

Run from anywhere:
    python scripts/10_kappa.py
    python scripts/10_kappa.py --sheet1 path/to/labeler1.csv --sheet2 path/to/labeler2.csv
"""
import argparse
import importlib.util
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
LABEL_DIR = ROOT / "data" / "labeling"
OUT = ROOT / "results" / "labeling_agreement.csv"
OUT_PER_CATEGORY = ROOT / "results" / "labeling_agreement_per_category.csv"
OUT_DISAGREE = ROOT / "results" / "labeling_disagreements.csv"
N_BOOT = 1000
SEED = 42

# The category list and numbering the labelers were given (one source of truth).
_spec = importlib.util.spec_from_file_location("prepare_recent", Path(__file__).with_name("09_prepare_recent.py"))
_prepare = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_prepare)
CATEGORY_GUIDE = _prepare.CATEGORY_GUIDE
CATEGORIES = [name for name, _, _ in CATEGORY_GUIDE]

EXTRA_ALIASES = {
    "scitech": "Science&Technology", "science": "Science&Technology", "technology": "Science&Technology",
    "tech": "Science&Technology", "sciencetech": "Science&Technology",
    "economics": "Economy", "business": "Economy", "sport": "Sports", "world": "International",
}


def _key(text: str) -> str:
    text = re.sub(r"\band\b", "", str(text).strip().lower())
    return re.sub(r"[\s&_.\-/]+", "", text)


ALIASES = {**EXTRA_ALIASES}
for number, (name, bangla, _) in enumerate(CATEGORY_GUIDE, 1):
    ALIASES[str(number)] = name
    ALIASES[_key(name)] = name
    ALIASES[_key(bangla)] = name


def parse_label(value):
    """The category for a label as typed, or None if blank or unrecognized."""
    text = str(value).strip()
    if re.fullmatch(r"\d+\.0+", text):   # Excel may turn 3 into 3.0
        text = text.split(".")[0]
    return ALIASES.get(_key(text))


def read_sheet(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path, dtype=str)
    else:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig", encoding_errors="replace")
    df.columns = [str(c).strip().lower() for c in df.columns]
    missing = [c for c in ("id", "label") if c not in df.columns]
    if missing:
        raise SystemExit(f"{path}: no {' or '.join(missing)} column (columns: {list(df.columns)})")
    df = df[["id", "label"]].fillna("")
    df["id"] = pd.to_numeric(df["id"].str.strip(), errors="coerce")
    if df["id"].isna().any() or df["id"].duplicated().any():
        raise SystemExit(f"{path}: the id column has blank, non-numeric or repeated values")
    return df.astype({"id": int}).set_index("id")


def kappa_with_ci(a: np.ndarray, b: np.ndarray) -> tuple:
    kappa = cohen_kappa_score(a, b, labels=CATEGORIES)
    rng = np.random.default_rng(SEED)
    boot = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(a), size=len(a))
        boot[i] = cohen_kappa_score(a[idx], b[idx], labels=CATEGORIES)
    low, high = np.nanpercentile(boot, [2.5, 97.5])
    return kappa, low, high


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sheet1", type=Path, default=LABEL_DIR / "sheet_labeler1.csv")
    ap.add_argument("--sheet2", type=Path, default=LABEL_DIR / "sheet_labeler2.csv")
    ap.add_argument("--key", type=Path, default=LABEL_DIR / "key.csv")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()

    key = pd.read_csv(args.key, dtype={"id": int, "category": str}, encoding="utf-8-sig").set_index("id")["category"]
    labels = {"source": key}
    for name, path in [("labeler1", args.sheet1), ("labeler2", args.sheet2)]:
        sheet = read_sheet(path)
        missing_ids, extra_ids = sorted(set(key.index) - set(sheet.index)), sorted(set(sheet.index) - set(key.index))
        if missing_ids or extra_ids:
            print(f"{name}: ids missing from the sheet {missing_ids[:10]}, ids not in the key {extra_ids[:10]}")
        sheet = sheet[sheet.index.isin(key.index)]
        parsed = sheet["label"].map(parse_label)
        blank = sheet["label"].str.strip() == ""
        if blank.all():
            raise SystemExit(f"{path}: the label column is empty; has this sheet been filled in?")
        unknown = parsed.isna() & ~blank
        print(f"{name} ({path.name}): {int(parsed.notna().sum())} labels used, {int(blank.sum())} blank, "
              f"{int(unknown.sum())} unrecognized")
        for i, value in sheet.loc[unknown, "label"].head(20).items():
            print(f"    id {i}: {value!r}")
        labels[name] = parsed.dropna()

    print()
    rows = []
    for a, b in [("labeler1", "labeler2"), ("labeler1", "source"), ("labeler2", "source")]:
        ids = labels[a].index.intersection(labels[b].index).sort_values()
        x, y = labels[a][ids].to_numpy(), labels[b][ids].to_numpy()
        kappa, low, high = kappa_with_ci(x, y)
        rows.append({"comparison": f"{a} vs {b}", "n": len(ids), "agreement": (x == y).mean(),
                     "kappa": kappa, "kappa_ci_low": low, "kappa_ci_high": high})
    table = pd.DataFrame(rows)
    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    print(table.to_string(index=False))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False, encoding="utf-8-sig")
    print(f"Saved {args.out}")

    # Agreement within each source category
    ids = labels["labeler1"].index.intersection(labels["labeler2"].index)
    frame = pd.DataFrame({"source": key[ids], "l1": labels["labeler1"][ids], "l2": labels["labeler2"][ids]})
    per_cat = pd.DataFrame({
        "n": frame.groupby("source").size(),
        "labeler1_vs_source": frame.assign(m=frame.l1 == frame.source).groupby("source")["m"].mean(),
        "labeler2_vs_source": frame.assign(m=frame.l2 == frame.source).groupby("source")["m"].mean(),
        "labeler1_vs_labeler2": frame.assign(m=frame.l1 == frame.l2).groupby("source")["m"].mean(),
    }).round(3)
    print("\nAgreement by source category (headlines both labelers labeled):")
    print(per_cat.to_string())
    per_cat.reset_index().to_csv(OUT_PER_CATEGORY, index=False, encoding="utf-8-sig")
    print(f"Saved {OUT_PER_CATEGORY}")

    disagree = frame[frame.l1 != frame.l2]
    if len(disagree):
        pairs = disagree.apply(lambda r: " / ".join(sorted([r.l1, r.l2])), axis=1).value_counts()
        print(f"\nMost frequent labeler disagreements ({len(disagree)} headlines):")
        for pair, count in pairs.head(8).items():
            print(f"  {count:>4}  {pair}")
        split = pairs.index.str.split(" / ")
        pd.DataFrame({"category_a": split.str[0], "category_b": split.str[1], "headlines": pairs.to_numpy()}) \
            .to_csv(OUT_DISAGREE, index=False, encoding="utf-8-sig")
        print(f"Saved {OUT_DISAGREE}")


if __name__ == "__main__":
    main()
