"""Experiment 3: save the adapt-pool slices as CSV files, so BanglaBERT trains on the same headlines as TF-IDF.

The slices are drawn by 14_exp3_tfidf_adapt.py's own functions (slice_orders() and slice_rows(),
imported from it, not copied): for each seed, each category's rows of data/splits/adapt_pool.csv
are shuffled once with np.random.default_rng(seed) and the first k are taken.
    k per category   13   31   62   125    250    1,156
    seeds           42, 43, 44    | 42 only
That is 12 slices, the same as the 12 slices of each TF-IDF condition in results/exp3_tfidf.csv.

Checks, any failure stops the script before or after writing:
  - each slice has k headlines of every category, no repeated pool rows, and the slices of one
    seed are nested (k=13 is the start of k=31, and so on)
  - n_new of every slice matches n_new of the TF-IDF fits in results/exp3_tfidf.csv for that seed and k
  - an independent re-draw (written here, not imported) gives the same pool rows
  - no slice headline is in train.csv, test_2024_2026.csv or test_2016_2017.csv
  - every saved file, read back, equals the pool rows in order (text, category) and its fingerprint

Outputs (data/adapt_slices/, not in git: data/ is ignored)
  slice_k{k:04d}_seed{seed}.csv   pool_row, headline, category; pool_row is the 0-based row of
                                  adapt_pool.csv; rows in the order 14 adds them to train.csv
  manifest.csv                    file, seed, k_per_category, n_new, fingerprint; the BanglaBERT
                                  notebook recomputes each fingerprint before training on a slice

Fingerprint: the first 16 hex digits of the SHA-256 of "\\n".join(headline + "\\t" + category), as in
banglabert_finetune.ipynb.

Run from the project folder (a few seconds):  python scripts/15_make_adapt_slices.py
"""
import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("exp3_tfidf", Path(__file__).with_name("14_exp3_tfidf_adapt.py"))
exp3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp3)

OUT_DIR = ROOT / "data" / "adapt_slices"
MANIFEST = OUT_DIR / "manifest.csv"
TFIDF_RUNS = ROOT / "results" / "exp3_tfidf.csv"


def fingerprint(df: pd.DataFrame) -> str:
    return hashlib.sha256("\n".join(df["headline"] + "\t" + df["category"]).encode("utf-8")).hexdigest()[:16]


def file_name(k: int, seed: int) -> str:
    return f"slice_k{k:04d}_seed{seed}.csv"


def redraw(pool: pd.DataFrame, seed: int, k: int) -> np.ndarray:
    """The sampling written out again, without 14's code, as a cross-check."""
    rng = np.random.default_rng(seed)
    cats = pool["category"].to_numpy()
    parts = []
    for cat in sorted(set(cats)):
        rows = np.flatnonzero(cats == cat)
        parts.append(rng.permutation(rows)[:k])
    return np.concatenate(parts)


def check(ok: bool, message: str) -> None:
    if not ok:
        sys.exit(f"STOP: {message}")


def main() -> None:
    data = exp3.read_data()
    pool = data["pool"]
    orders = exp3.slice_orders(pool)
    categories = sorted(pool["category"].unique())
    print(f"adapt_pool {len(pool):,} headlines, {len(categories)} categories, "
          f"smallest {pool['category'].value_counts().min():,}")

    tfidf = pd.read_csv(TFIDF_RUNS, encoding="utf-8-sig")
    tfidf = tfidf[tfidf["vectorizer"] == "full_refit"]
    others = set(data["train"]["headline"]) | set(data[exp3.NEW_TEST]["headline"]) | set(data[exp3.OLD_TEST]["headline"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for seed in exp3.SEEDS:
        previous = np.array([], dtype=int)
        for k, seeds in exp3.SCHEDULE:
            if seed not in seeds:
                continue
            rows = exp3.slice_rows(orders[seed], k)
            sl = pool.iloc[rows]
            name = f"k={k}, seed {seed}"
            check(len(rows) == len(set(rows)), f"{name}: repeated pool rows")
            check((sl["category"].value_counts().reindex(categories) == k).all(), f"{name}: not {k} per category")
            check(np.array_equal(np.sort(rows), np.sort(redraw(pool, seed, k))), f"{name}: the re-draw differs")
            check(set(previous) <= set(rows), f"{name}: does not contain the slice with fewer rows")
            check(not set(sl["headline"]) & others, f"{name}: a headline is also in train or a test set")
            fits = tfidf[(tfidf["seed"] == seed) & (tfidf["k_per_category"] == k)]
            check(len(fits) == len(exp3.CONDITIONS) and (fits["n_new"] == len(rows)).all(),
                  f"{name}: {TFIDF_RUNS.name} has no fit of each condition with n_new {len(rows)}")
            previous = rows

            out = pd.DataFrame({"pool_row": rows, "headline": sl["headline"].to_numpy(),
                                "category": sl["category"].to_numpy()})
            path = OUT_DIR / file_name(k, seed)
            out.to_csv(path, index=False, encoding="utf-8-sig")
            manifest.append({"file": path.name, "seed": seed, "k_per_category": k, "n_new": len(rows),
                             "fingerprint": fingerprint(out)})

    manifest = pd.DataFrame(manifest).sort_values(["k_per_category", "seed"]).reset_index(drop=True)
    manifest.to_csv(MANIFEST, index=False, encoding="utf-8-sig")

    # Read every file back and compare it with the pool rows.
    for m in manifest.itertuples():
        back = pd.read_csv(OUT_DIR / m.file, dtype={"headline": str, "category": str}, keep_default_na=False,
                           encoding="utf-8-sig")
        rows = exp3.slice_rows(orders[m.seed], m.k_per_category)
        check(list(back.columns) == ["pool_row", "headline", "category"], f"{m.file}: wrong columns")
        check(np.array_equal(back["pool_row"].to_numpy(), rows), f"{m.file}: pool_row differs from 14's slice")
        check((back["headline"].to_numpy() == pool["headline"].to_numpy()[rows]).all()
              and (back["category"].to_numpy() == pool["category"].to_numpy()[rows]).all(),
              f"{m.file}: text read back differs from adapt_pool.csv")
        check(fingerprint(back) == m.fingerprint, f"{m.file}: fingerprint differs after reading back")
    expected = sum(len(seeds) for _, seeds in exp3.SCHEDULE)
    check(len(manifest) == expected, f"{len(manifest)} slices, expected {expected}")

    print(manifest.to_string(index=False))
    print(f"\nAll {len(manifest)} slices checked: the same rows as 14_exp3_tfidf_adapt.py draws (and an independent "
          f"re-draw), the same n_new as {TFIDF_RUNS.name}, read back intact.\nSaved in {OUT_DIR}")


if __name__ == "__main__":
    main()
