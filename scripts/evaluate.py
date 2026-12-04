"""Score one model's predictions on one test set.

Input: a predictions CSV with columns headline, true, pred (true and pred are
category names), plus the model name, training set name and test set name.

Reports accuracy, macro-F1 and per-category F1. Accuracy and macro-F1 get 95%
percentile bootstrap confidence intervals (1,000 resamples of the test rows,
seed 42). Then:
  - adds one row per run to results/scores.csv, replacing any earlier row for the
    same model, training set and test set, so the file holds only the latest scores
  - saves a confusion matrix to results/figures/confusion_<model>__<train>__<test>.png
    (a rerun with the same three names overwrites the figure)

F1 follows scikit-learn's defaults: per-category F1 = 2TP / (2TP + FP + FN), and
macro-F1 is the unweighted mean over every category that appears in true or pred.
A category predicted but never true scores 0 and counts in the mean.

Command line:
    python scripts/evaluate.py preds.csv --model banglabert --train train --test test_2018

From Python (run from scripts/, or with scripts/ on sys.path):
    from evaluate import evaluate, paired_bootstrap
    result = evaluate("preds.csv", model="banglabert", train_set="train", test_set="test_2018")
    result = evaluate(df, ...)   # a DataFrame with columns headline, true, pred also works

paired_bootstrap(preds_a, preds_b) compares two models on the same test rows: each
resample draws one set of row indices and scores both models on it, and the 95% CI
is for the macro-F1 difference a - b.
"""
import argparse
import re
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SCORES_PATH = ROOT / "results" / "scores.csv"
FIG_DIR = ROOT / "results" / "figures"
N_BOOT = 1000
SEED = 42
REQUIRED = ["headline", "true", "pred"]

# Sequential blue ramp, light (low) to dark (high).
BLUE_RAMP = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
INK, INK_MUTED, INK_ON_DARK, SURFACE_ZERO = "#1f1f1f", "#8a8a8a", "#ffffff", "#f4f4f4"


def _confusion(true_idx: np.ndarray, pred_idx: np.ndarray, k: int) -> np.ndarray:
    """Rows are true categories, columns are predicted categories."""
    return np.bincount(true_idx * k + pred_idx, minlength=k * k).reshape(k, k)


def _per_category_f1(cm: np.ndarray) -> np.ndarray:
    """F1 per category; NaN for a category absent from both true and pred."""
    tp = np.diag(cm).astype(float)
    denom = cm.sum(axis=0) + cm.sum(axis=1)  # (TP + FP) + (TP + FN)
    f1 = np.full(len(tp), np.nan)
    present = denom > 0
    f1[present] = 2 * tp[present] / denom[present]
    return f1


def _scores(cm: np.ndarray) -> tuple:
    accuracy = np.trace(cm) / cm.sum()
    return accuracy, np.nanmean(_per_category_f1(cm))


def _load(predictions) -> tuple:
    if isinstance(predictions, pd.DataFrame):
        df, source = predictions, ""
    else:
        path = Path(predictions)
        df = pd.read_csv(path, usecols=REQUIRED, dtype=str,
                         keep_default_na=False, encoding="utf-8-sig")
        try:
            source = str(path.resolve().relative_to(ROOT))
        except ValueError:
            source = str(path)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"predictions are missing columns: {missing}")
    df = df[REQUIRED].copy()
    for col in ("true", "pred"):
        df[col] = df[col].astype(str).str.strip()
        empty = (df[col] == "") | (df[col].str.lower() == "nan")
        if empty.any():
            raise ValueError(f"{empty.sum()} rows have an empty '{col}' value")
    if df.empty:
        raise ValueError("predictions are empty")
    return df, source


def _safe(name: str) -> str:
    return re.sub(r"[^\w.-]+", "-", str(name)).strip("-")


def _plot_confusion(cm, labels, model, train_set, test_set, accuracy, acc_ci, macro_f1, f1_ci, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    k = len(labels)
    row_totals = cm.sum(axis=1, keepdims=True)
    share = np.divide(cm, row_totals, out=np.zeros(cm.shape, dtype=float), where=row_totals > 0)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    cmap.set_bad(SURFACE_ZERO)  # empty cells recede to a neutral surface

    fig, ax = plt.subplots(figsize=(2.2 + 0.95 * k, 1.9 + 0.8 * k), dpi=150)
    mesh = ax.pcolormesh(np.ma.masked_where(cm == 0, share), cmap=cmap, vmin=0, vmax=1,
                         edgecolors="white", linewidth=2)
    ax.set_xlim(0, k); ax.set_ylim(k, 0)  # first category at the top
    ax.set_aspect("equal")

    for i in range(k):
        for j in range(k):
            if cm[i, j] == 0:
                ax.text(j + 0.5, i + 0.5, "0", ha="center", va="center", fontsize=8, color=INK_MUTED)
                continue
            color = INK_ON_DARK if share[i, j] >= 0.45 else INK
            ax.text(j + 0.5, i + 0.43, f"{cm[i, j]:,}", ha="center", va="center",
                    fontsize=9, color=color, fontweight="bold" if i == j else "normal")
            ax.text(j + 0.5, i + 0.72, f"{share[i, j]:.0%}", ha="center", va="center",
                    fontsize=7, color=color)

    ax.set_xticks(np.arange(k) + 0.5)
    ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=9, color=INK)
    ax.set_yticks(np.arange(k) + 0.5)
    ax.set_yticklabels([f"{lab} (n={int(n):,})" for lab, n in zip(labels, row_totals.ravel())],
                       fontsize=9, color=INK)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlabel("Predicted category", fontsize=10, color=INK)
    ax.set_ylabel("True category", fontsize=10, color=INK)

    ax.set_title(f"{model}  ·  trained on {train_set}  ·  tested on {test_set}\n"
                 f"Accuracy {accuracy:.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]   "
                 f"Macro-F1 {macro_f1:.3f} [{f1_ci[0]:.3f}, {f1_ci[1]:.3f}]",
                 fontsize=10, color=INK, loc="left", pad=12)

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.04, pad=0.03)
    cbar.set_label("Share of the true category's headlines", fontsize=9, color=INK)
    cbar.ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    cbar.ax.tick_params(labelsize=8, length=0, colors=INK)
    cbar.outline.set_visible(False)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def evaluate(predictions, model: str, train_set: str, test_set: str, *,
             n_boot: int = N_BOOT, seed: int = SEED,
             scores_path=SCORES_PATH, fig_dir=FIG_DIR, verbose: bool = True) -> dict:
    """Score predictions, append a row to scores_path and save a confusion matrix PNG.

    predictions: path to a CSV, or a DataFrame, with columns headline, true, pred.
    Returns a dict with the scores, the confusion matrix and the figure path.
    """
    df, source = _load(predictions)
    labels = sorted(set(df["true"]) | set(df["pred"]))
    unknown = sorted(set(df["pred"]) - set(df["true"]))
    if unknown and verbose:
        print(f"Warning: predicted categories that never occur in 'true': {unknown}")

    index = {lab: i for i, lab in enumerate(labels)}
    t = df["true"].map(index).to_numpy()
    p = df["pred"].map(index).to_numpy()
    k, n = len(labels), len(df)

    cm = _confusion(t, p, k)
    accuracy, macro_f1 = _scores(cm)
    f1 = _per_category_f1(cm)

    rng = np.random.default_rng(seed)
    boot = np.empty((n_boot, 2))
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[b] = _scores(_confusion(t[idx], p[idx], k))
    acc_ci = tuple(np.percentile(boot[:, 0], [2.5, 97.5]))
    f1_ci = tuple(np.percentile(boot[:, 1], [2.5, 97.5]))

    fig_path = Path(fig_dir) / f"confusion_{_safe(model)}__{_safe(train_set)}__{_safe(test_set)}.png"
    _plot_confusion(cm, labels, model, train_set, test_set, accuracy, acc_ci, macro_f1, f1_ci, fig_path)

    row = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "model": model, "train_set": train_set, "test_set": test_set,
        "predictions_file": source, "n": n,
        "accuracy": accuracy, "accuracy_ci_low": acc_ci[0], "accuracy_ci_high": acc_ci[1],
        "macro_f1": macro_f1, "macro_f1_ci_low": f1_ci[0], "macro_f1_ci_high": f1_ci[1],
        **{f"f1_{lab}": (0.0 if np.isnan(v) else v) for lab, v in zip(labels, f1)},
    }
    row = {key: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v) for key, v in row.items()}

    # Read, concatenate and rewrite, so a run with a new category gets its own
    # column instead of shifting the existing ones. Only the latest row per
    # model, training set and test set is kept.
    scores_path = Path(scores_path)
    scores_path.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row])
    if scores_path.exists():
        new = pd.concat([pd.read_csv(scores_path, encoding="utf-8-sig"), new], ignore_index=True)
        new = new.drop_duplicates(["model", "train_set", "test_set"], keep="last")
    new.to_csv(scores_path, index=False, encoding="utf-8-sig")

    if verbose:
        print(f"Model {model} | trained on {train_set} | tested on {test_set} | n = {n:,}")
        print(f"  Accuracy  {accuracy:.4f}  95% CI [{acc_ci[0]:.4f}, {acc_ci[1]:.4f}]")
        print(f"  Macro-F1  {macro_f1:.4f}  95% CI [{f1_ci[0]:.4f}, {f1_ci[1]:.4f}]")
        print("  Per-category F1:")
        support = cm.sum(axis=1)
        width = max(len(lab) for lab in labels)
        for lab, v, s in zip(labels, f1, support):
            print(f"    {lab:<{width}}  {0.0 if np.isnan(v) else v:.4f}   (n = {s:,})")
        print(f"Appended to {scores_path}")
        print(f"Saved {fig_path}")

    return {**row, "labels": labels, "confusion_matrix": cm, "figure": str(fig_path)}


def paired_bootstrap(preds_a, preds_b, *, n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired bootstrap of the macro-F1 difference between two models (a - b).

    preds_a, preds_b: paths or DataFrames with columns headline, true, pred,
    listing the same test rows in the same order. Each resample uses one set of
    row indices for both models. Returns both macro-F1 scores, the difference,
    its 95% percentile CI, and the share of resamples where a did not beat b.
    """
    a, _ = _load(preds_a)
    b, _ = _load(preds_b)
    if (len(a) != len(b) or not (a["headline"].to_numpy() == b["headline"].to_numpy()).all()
            or not (a["true"].to_numpy() == b["true"].to_numpy()).all()):
        raise ValueError("the two prediction sets must list the same test rows in the same order")

    # One label index for both; a category absent from a model's true and pred
    # gives NaN and is left out of that model's macro-F1, as in evaluate().
    labels = sorted(set(a["true"]) | set(a["pred"]) | set(b["pred"]))
    index = {lab: i for i, lab in enumerate(labels)}
    t = a["true"].map(index).to_numpy()
    pa = a["pred"].map(index).to_numpy()
    pb = b["pred"].map(index).to_numpy()
    k, n = len(labels), len(a)

    f1_a = _scores(_confusion(t, pa, k))[1]
    f1_b = _scores(_confusion(t, pb, k))[1]
    rng = np.random.default_rng(seed)
    diffs = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        diffs[i] = _scores(_confusion(t[idx], pa[idx], k))[1] - _scores(_confusion(t[idx], pb[idx], k))[1]
    low, high = np.percentile(diffs, [2.5, 97.5])
    return {"n": n, "macro_f1_a": round(float(f1_a), 4), "macro_f1_b": round(float(f1_b), 4),
            "diff": round(float(f1_a - f1_b), 4), "diff_ci_low": round(float(low), 4),
            "diff_ci_high": round(float(high), 4),
            "share_resamples_a_not_better": round(float((diffs <= 0).mean()), 4)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("predictions", help="CSV with columns headline, true, pred")
    parser.add_argument("--model", required=True, help="model name, e.g. banglabert")
    parser.add_argument("--train", required=True, dest="train_set", help="training set name, e.g. train")
    parser.add_argument("--test", required=True, dest="test_set", help="test set name, e.g. test_2018")
    parser.add_argument("--n-boot", type=int, default=N_BOOT, help=f"bootstrap resamples (default {N_BOOT})")
    parser.add_argument("--seed", type=int, default=SEED, help=f"bootstrap seed (default {SEED})")
    parser.add_argument("--scores", default=SCORES_PATH, help="scores CSV to append to")
    parser.add_argument("--fig-dir", default=FIG_DIR, help="folder for the confusion matrix PNG")
    args = parser.parse_args()
    evaluate(args.predictions, args.model, args.train_set, args.test_set,
             n_boot=args.n_boot, seed=args.seed, scores_path=args.scores, fig_dir=args.fig_dir)


if __name__ == "__main__":
    main()
