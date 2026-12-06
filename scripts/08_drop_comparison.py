"""Is BanglaBERT's drop smaller than TF-IDF's? Bootstrap of the difference in drops.

For each later test set (test_2018, test_2019, test_2020, test_2024_2026):
    drop(model)  = macro-F1 on test_2016_2017 - macro-F1 on the later set
    difference   = drop(tfidf-lr) - drop(banglabert)
A positive difference means BanglaBERT loses less than TF-IDF.

Bootstrap (1,000 resamples, seed 42): each resample draws rows from test_2016_2017
and, independently, rows from the later set, each with replacement and at its own
size. Both models are scored on the same drawn rows, so the comparison is paired
within each test set. The CI is the 2.5th to 97.5th percentile of the resampled
differences. The random generator is seeded afresh for each later set, so each
comparison can be reproduced on its own (all three use the same 2016-17 draws).
Macro-F1 is computed as in evaluate.py.

Reads results/predictions/<model>__train__<test>.csv; writes results/drop_comparison.csv.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import _confusion, _load, _scores

ROOT = Path(__file__).resolve().parents[1]
PRED_DIR = ROOT / "results" / "predictions"
OUT = ROOT / "results" / "drop_comparison.csv"
BASE = "test_2016_2017"
LATER = ["test_2018", "test_2019", "test_2020", "test_2024_2026"]
MODEL_A, MODEL_B = "tfidf-lr", "banglabert"   # difference = drop(A) - drop(B)
N_BOOT = 1000
SEED = 42


def load_pair(test: str) -> tuple:
    """Both models' predictions on one test set, checked to list the same rows."""
    a, _ = _load(PRED_DIR / f"{MODEL_A}__train__{test}.csv")
    b, _ = _load(PRED_DIR / f"{MODEL_B}__train__{test}.csv")
    if (len(a) != len(b) or not (a["headline"].to_numpy() == b["headline"].to_numpy()).all()
            or not (a["true"].to_numpy() == b["true"].to_numpy()).all()):
        raise ValueError(f"{test}: the two models' predictions do not list the same rows")
    return a["true"], a["pred"], b["pred"]


def macro_f1(t, p, idx, k):
    return _scores(_confusion(t[idx], p[idx], k))[1]


def main() -> None:
    data = {test: load_pair(test) for test in [BASE, *LATER]}
    labels = sorted(set().union(*(set(t) | set(pa) | set(pb) for t, pa, pb in data.values())))
    index = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    arrays = {test: tuple(s.map(index).to_numpy() for s in cols) for test, cols in data.items()}

    t0, a0, b0 = arrays[BASE]
    n0 = len(t0)
    full0 = np.arange(n0)
    rows = []
    for test in LATER:
        t1, a1, b1 = arrays[test]
        n1 = len(t1)
        full1 = np.arange(n1)
        drop_a = macro_f1(t0, a0, full0, k) - macro_f1(t1, a1, full1, k)
        drop_b = macro_f1(t0, b0, full0, k) - macro_f1(t1, b1, full1, k)

        rng = np.random.default_rng(SEED)
        boot = np.empty((N_BOOT, 2))   # resampled drop of A, of B
        for i in range(N_BOOT):
            idx0 = rng.integers(0, n0, size=n0)
            idx1 = rng.integers(0, n1, size=n1)
            boot[i, 0] = macro_f1(t0, a0, idx0, k) - macro_f1(t1, a1, idx1, k)
            boot[i, 1] = macro_f1(t0, b0, idx0, k) - macro_f1(t1, b1, idx1, k)
        diffs = boot[:, 0] - boot[:, 1]

        ci = lambda x: np.percentile(x, [2.5, 97.5])
        rows.append({
            "test_set": test,
            "tfidf_drop": drop_a, "tfidf_drop_ci_low": ci(boot[:, 0])[0], "tfidf_drop_ci_high": ci(boot[:, 0])[1],
            "banglabert_drop": drop_b, "banglabert_drop_ci_low": ci(boot[:, 1])[0],
            "banglabert_drop_ci_high": ci(boot[:, 1])[1],
            "diff_tfidf_minus_banglabert": drop_a - drop_b,
            "diff_ci_low": ci(diffs)[0], "diff_ci_high": ci(diffs)[1],
            "share_resamples_diff_le_0": (diffs <= 0).mean(),
            "n_base": n0, "n_later": n1, "n_boot": N_BOOT, "seed": SEED,
        })

    table = pd.DataFrame(rows)
    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    table.to_csv(OUT, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 220, "display.max_columns", None):
        print(table.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
