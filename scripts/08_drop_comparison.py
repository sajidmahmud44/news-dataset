"""Do the models' drops differ? Bootstrap of the difference in drops, for each pair of
TF-IDF (tfidf-lr), the from-scratch transformer (scratch_transformer) and BanglaBERT.

For each later test set (test_2018, test_2019, test_2020, test_2024_2026):
    drop(model)  = macro-F1 on test_2016_2017 - macro-F1 on the later set
    difference   = drop(model_a) - drop(model_b)
for the pairs (a, b):
    tfidf-lr             vs banglabert
    tfidf-lr             vs scratch_transformer
    scratch_transformer  vs banglabert
A positive difference means model_b loses less than model_a; a 95% CI that excludes 0
means the two drops differ.

Bootstrap (1,000 resamples, seed 42): each resample draws rows from test_2016_2017
and, independently, rows from the later set, each with replacement and at its own
size. All three models are scored on the same drawn rows, so every comparison is
paired within each test set. The CI is the 2.5th to 97.5th percentile of the
resampled differences. The random generator is seeded afresh for each later set, so
each later set can be reproduced on its own (all four use the same 2016-17 draws), and
adding a model does not change the draws. Macro-F1 is computed as in evaluate.py.
No correction for multiple comparisons is applied.

Reads results/predictions/<model>__train__<test>.csv; writes results/drop_comparison.csv,
one row per pair and later test set.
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
MODELS = ["tfidf-lr", "scratch_transformer", "banglabert"]
PAIRS = [("tfidf-lr", "banglabert"),                # difference = drop(a) - drop(b)
         ("tfidf-lr", "scratch_transformer"),
         ("scratch_transformer", "banglabert")]
N_BOOT = 1000
SEED = 42


def load_test(test: str) -> tuple:
    """True labels and each model's predictions on one test set, checked to list the same rows."""
    frames = {m: _load(PRED_DIR / f"{m}__train__{test}.csv")[0] for m in MODELS}
    first = frames[MODELS[0]]
    for m, df in frames.items():
        if (len(df) != len(first) or not (df["headline"].to_numpy() == first["headline"].to_numpy()).all()
                or not (df["true"].to_numpy() == first["true"].to_numpy()).all()):
            raise ValueError(f"{test}: {m} and {MODELS[0]} predictions do not list the same rows")
    return first["true"], {m: df["pred"] for m, df in frames.items()}


def macro_f1(t, p, idx, k):
    return _scores(_confusion(t[idx], p[idx], k))[1]


def ci(x):
    return np.percentile(x, [2.5, 97.5])


def main() -> None:
    data = {test: load_test(test) for test in [BASE, *LATER]}
    labels = sorted(set().union(*(set(t).union(*(set(p) for p in preds.values()))
                                  for t, preds in data.values())))
    index = {lab: i for i, lab in enumerate(labels)}
    k = len(labels)
    arrays = {test: (t.map(index).to_numpy(), {m: p.map(index).to_numpy() for m, p in preds.items()})
              for test, (t, preds) in data.items()}

    t0, p0 = arrays[BASE]
    n0 = len(t0)
    full0 = np.arange(n0)
    rows = {pair: [] for pair in PAIRS}
    for test in LATER:
        t1, p1 = arrays[test]
        n1 = len(t1)
        full1 = np.arange(n1)
        drop = {m: macro_f1(t0, p0[m], full0, k) - macro_f1(t1, p1[m], full1, k) for m in MODELS}

        rng = np.random.default_rng(SEED)
        boot = {m: np.empty(N_BOOT) for m in MODELS}   # resampled drop of each model
        for i in range(N_BOOT):
            idx0 = rng.integers(0, n0, size=n0)
            idx1 = rng.integers(0, n1, size=n1)
            for m in MODELS:
                boot[m][i] = macro_f1(t0, p0[m], idx0, k) - macro_f1(t1, p1[m], idx1, k)

        for a, b in PAIRS:
            diffs = boot[a] - boot[b]
            rows[(a, b)].append({
                "model_a": a, "model_b": b, "test_set": test,
                "drop_a": drop[a], "drop_a_ci_low": ci(boot[a])[0], "drop_a_ci_high": ci(boot[a])[1],
                "drop_b": drop[b], "drop_b_ci_low": ci(boot[b])[0], "drop_b_ci_high": ci(boot[b])[1],
                "diff_a_minus_b": drop[a] - drop[b],
                "diff_ci_low": ci(diffs)[0], "diff_ci_high": ci(diffs)[1],
                "share_resamples_diff_le_0": (diffs <= 0).mean(),
                "n_base": n0, "n_later": n1, "n_boot": N_BOOT, "seed": SEED,
            })

    table = pd.DataFrame([row for pair in PAIRS for row in rows[pair]])   # grouped by pair, then test set
    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    table.to_csv(OUT, index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(table.to_string(index=False))
    print(f"\nSaved {OUT}")


if __name__ == "__main__":
    main()
