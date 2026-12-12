"""Step 19: bootstrap CIs for each category's F1 drop from 2016-17 to 2024-26.

For each model (tfidf-lr, scratch_transformer, banglabert) and category:
    drop = F1 on test_2016_2017 - F1 on test_2024_2026   (positive is a fall)

Bootstrap exactly as in 08_drop_comparison.py: 1,000 resamples, seed 42; each
resample draws rows from test_2016_2017 and, independently, rows from
test_2024_2026, each with replacement and at its own size, and all three models
are scored on the same rows. With the same seed and draw order these are the very
resamples behind the 2024-26 macro-F1 drop CIs in results/drop_comparison.csv.
Whole rows are drawn (not rows within a category) because a category's F1 also
depends on other categories' headlines predicted as it. Per-category F1 is
computed as in evaluate.py. The CI is the 2.5th to 97.5th percentile.

Writes results/per_category_drop_ci.csv: category, model, f1_test_2016_2017,
f1_test_2024_2026, drop, drop_ci_low, drop_ci_high, n_base, n_later, n_boot, seed.
Checks that the point drops match results/per_category_all_models.csv.

Run from anywhere:  python scripts/19_category_drop_ci.py
"""
import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from evaluate import _confusion, _per_category_f1  # noqa: E402

drop_comparison = importlib.import_module("08_drop_comparison")   # load_test: same rows checks

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "per_category_drop_ci.csv"
CHECK = ROOT / "results" / "per_category_all_models.csv"
BASE, LATER = "test_2016_2017", "test_2024_2026"
MODELS = drop_comparison.MODELS
N_BOOT, SEED = drop_comparison.N_BOOT, drop_comparison.SEED


def main() -> None:
    data = {test: drop_comparison.load_test(test) for test in (BASE, LATER)}
    labels = sorted(set().union(*(set(t).union(*(set(p) for p in preds.values())) for t, preds in data.values())))
    index = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    (t0, p0), (t1, p1) = [(t.map(index).to_numpy(), {m: p.map(index).to_numpy() for m, p in preds.items()})
                          for t, preds in (data[BASE], data[LATER])]
    n0, n1 = len(t0), len(t1)

    def f1(t, p, idx):
        return _per_category_f1(_confusion(t[idx], p[idx], k))

    point = {m: (f1(t0, p0[m], np.arange(n0)), f1(t1, p1[m], np.arange(n1))) for m in MODELS}
    rng = np.random.default_rng(SEED)            # same seed and draw order as 08_drop_comparison.py
    boot = {m: np.empty((N_BOOT, k)) for m in MODELS}
    for i in range(N_BOOT):
        idx0 = rng.integers(0, n0, size=n0)
        idx1 = rng.integers(0, n1, size=n1)
        for m in MODELS:
            boot[m][i] = f1(t0, p0[m], idx0) - f1(t1, p1[m], idx1)

    rows = []
    for c, label in enumerate(labels):
        for m in MODELS:
            low, high = np.nanpercentile(boot[m][:, c], [2.5, 97.5])
            base, later = point[m][0][c], point[m][1][c]
            rows.append({"category": label, "model": m, "f1_test_2016_2017": base, "f1_test_2024_2026": later,
                         "drop": base - later, "drop_ci_low": low, "drop_ci_high": high,
                         "n_base": n0, "n_later": n1, "n_boot": N_BOOT, "seed": SEED})
    table = pd.DataFrame(rows)

    check = pd.read_csv(CHECK, encoding="utf-8-sig").merge(table, on=["category", "model"], validate="one_to_one")
    gap = (check["drop_2016_2017_to_2024_2026"] - check["drop"]).abs().max()
    if len(check) != len(table) or gap > 1e-3:
        raise SystemExit(f"point drops differ from {CHECK.name} (largest gap {gap:.4f})")

    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    table.to_csv(OUT, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200):
        print(table.drop(columns=["n_base", "n_later", "n_boot", "seed"]).to_string(index=False))
    print(f"\nPoint drops match {CHECK.name} (largest gap {gap:.4f}). Saved {OUT}")


if __name__ == "__main__":
    main()
