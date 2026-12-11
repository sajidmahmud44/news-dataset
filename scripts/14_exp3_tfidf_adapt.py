"""Experiment 3 (TF-IDF): how many new 2024-26 headlines does it take to recover performance?

The TF-IDF + logistic regression model of 03_baseline_tfidf.py (make_features(),
make_classifier(C=30), as in 11_tfidf_final.py) is refitted in full, features and
classifier, on train.csv plus a slice of data/splits/adapt_pool.csv, and scored on
test_2024_2026 (the locked test set) and on test_2016_2017 (to check for forgetting).

Slices: balanced per category. For each seed, each category's pool rows are shuffled
once with np.random.default_rng(seed) and the first k are taken, so the slices of one
seed are nested.
    k per category   13   31   62   125    250    1,156 (smallest pool category)
    headlines       104  248  496  1,000  2,000  9,248
    seeds           42, 43, 44    | 42 only
Size 0 is the saved models/tfidf_final.joblib (a full refit on train.csv reproduces it,
see 11_tfidf_final.py).

Two conditions:
  unweighted     every headline has weight 1
  era_weighted   the slice carries 50% of the total training weight: old headlines get
                 weight 0.5 N / n_old, new ones 0.5 N / n_new, N = n_old + n_new, so the
                 weights still sum to N and C=30 regularizes as much as in the unweighted
                 fit. class_weight="balanced" (from the category counts) multiplies these
                 weights, as scikit-learn does.

24 fits, WORKERS (3) at a time in separate processes. One fit took about 22 minutes on
its own on the laptop. The main process writes each finished run to
results/exp3_tfidf.csv at once, with its prediction files; a restart skips the runs that
have both, so the script can be stopped (Ctrl+C) and started again. A run in the CSV
without its prediction files (the CSV was made before the script saved predictions) is
fitted again for them, and must give the CSV's scores and feature count, or the script
stops and saves nothing for it; the CSV keeps its row. While it runs it projects the total
time of this session from the fits so far (a fit still running counts at least its time
so far); if the projection goes over MAX_HOURS (5) it stops the workers and says so. Runs
finished before the stop stay in the CSV.

Outputs
  results/exp3_tfidf.csv            one row per fit: condition, seed, k per category, n_new,
                                    macro-F1 and accuracy on both test sets, features,
                                    iterations, converged, seconds, C, new_share, finished
  results/exp3_tfidf/predictions/   tfidf-lr__<condition>__<run>__<test>.csv for both test sets,
                                    columns headline, true, pred, rows in test-file order;
                                    <run> is k0013_seed42 and so on, size 0 is none__k0000
                                    (the saved model)
  results/exp3_tfidf_summary.csv    per condition and size: number of seeds, mean, SD, min,
                                    max of macro-F1 on both test sets, mean accuracy; share
                                    of the drop recovered on test_2024_2026 =
                                    (F1_n - F1_0) / (F1_0 on test_2016_2017 - F1_0 on test_2024_2026);
                                    change on test_2016_2017 = F1_n - F1_0
  results/figures/exp3_tfidf_recovery.png

Commands (from the project folder):
    python scripts/14_exp3_tfidf_adapt.py                  # run, or resume, the fits
    python scripts/14_exp3_tfidf_adapt.py --summary-only   # summary CSV and figure, after all 24 fits
"""
import argparse
import importlib.util
import multiprocessing as mp
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from evaluate import _confusion, _scores

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("baseline_tfidf", Path(__file__).with_name("03_baseline_tfidf.py"))
baseline = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(baseline)

C = 30.0
RESULTS = ROOT / "results"
OUT_RUNS = RESULTS / "exp3_tfidf.csv"
OUT_SUMMARY = RESULTS / "exp3_tfidf_summary.csv"
OUT_FIG = RESULTS / "figures" / "exp3_tfidf_recovery.png"
PRED_DIR = RESULTS / "exp3_tfidf" / "predictions"
SAVED_MODEL = ROOT / "models" / "tfidf_final.joblib"
SAVED_PREDS = RESULTS / "predictions" / "tfidf-lr__train__test_2024_2026.csv"
NEW_TEST, OLD_TEST = "test_2024_2026", "test_2016_2017"
SCHEDULE = [(13, [42, 43, 44]), (31, [42, 43, 44]), (62, [42, 43, 44]),
            (125, [42]), (250, [42]), (1156, [42])]          # (k per category, seeds)
SEEDS = sorted({s for _, seeds in SCHEDULE for s in seeds})
CONDITIONS = ["unweighted", "era_weighted"]
NEW_SHARE = 0.5
WORKERS = 3
MAX_HOURS = 5.0
POLL_SECONDS = 10
TRAIN_LIMIT = None   # testing only: use the first N rows of train.csv

# The plan, in the order the fits are started: both conditions of one slice side by side,
# so the first batch has an era-weighted fit in it.
PLAN = [(condition, seed, k) for k, seeds in SCHEDULE for seed in seeds for condition in CONDITIONS]


# ---------- data and one fit (runs in the worker processes) ----------

def read_data(train_limit=None) -> dict:
    train = baseline.read_split("train")
    if train_limit:
        train = train.iloc[:train_limit]
    return {"train": train, "pool": baseline.read_split("adapt_pool"),
            NEW_TEST: baseline.read_split(NEW_TEST), OLD_TEST: baseline.read_split(OLD_TEST)}


def slice_orders(pool: pd.DataFrame) -> dict:
    """seed -> {category: pool row positions in shuffled order}; the first k give the slice."""
    cats = pool["category"].to_numpy()
    orders = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        orders[seed] = {cat: rng.permutation(np.flatnonzero(cats == cat)) for cat in sorted(set(cats))}
    return orders


def slice_rows(order: dict, k: int) -> np.ndarray:
    return np.concatenate([rows[:k] for rows in order.values()])


def weights(n_old: int, n_new: int, condition: str):
    if condition == "unweighted" or n_new == 0:
        return None
    n = n_old + n_new
    return np.concatenate([np.full(n_old, (1 - NEW_SHARE) * n / n_old), np.full(n_new, NEW_SHARE * n / n_new)])


def score(true, pred) -> tuple:
    labels = sorted(set(true) | set(pred))
    index = {lab: i for i, lab in enumerate(labels)}
    cm = _confusion(np.array([index[x] for x in true]), np.array([index[x] for x in pred]), len(labels))
    accuracy, macro_f1 = _scores(cm)
    return round(float(macro_f1), 4), round(float(accuracy), 4)


def scores_row(preds_new, preds_old, data) -> dict:
    f1_new, acc_new = score(data[NEW_TEST]["category"], preds_new)
    f1_old, acc_old = score(data[OLD_TEST]["category"], preds_old)
    return {f"macro_f1_{NEW_TEST}": f1_new, f"accuracy_{NEW_TEST}": acc_new,
            f"macro_f1_{OLD_TEST}": f1_old, f"accuracy_{OLD_TEST}": acc_old}


_DATA = {}


def init_worker(train_limit) -> None:
    _DATA.update(read_data(train_limit))
    _DATA["orders"] = slice_orders(_DATA["pool"])


def run_one(condition: str, seed: int, k: int) -> tuple:
    """One fit: its results row, and its predictions on both test sets."""
    train, pool = _DATA["train"], _DATA["pool"]
    rows = slice_rows(_DATA["orders"][seed], k)
    texts = pd.concat([train["headline"], pool["headline"].iloc[rows]], ignore_index=True)
    y = np.concatenate([train["category"].to_numpy(), pool["category"].to_numpy()[rows]])
    model = Pipeline([("features", baseline.make_features()), ("classifier", baseline.make_classifier(C))])
    t0 = time.time()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(texts, y, classifier__sample_weight=weights(len(train), len(rows), condition))
    fit_seconds = time.time() - t0
    clf = model.named_steps["classifier"]
    n_iter = int(clf.n_iter_[0])
    preds = {test: model.predict(_DATA[test]["headline"]) for test in (NEW_TEST, OLD_TEST)}
    row = {"condition": condition, "vectorizer": "full_refit", "seed": seed, "k_per_category": k,
           "n_new": len(rows), **scores_row(preds[NEW_TEST], preds[OLD_TEST], _DATA),
           "n_features": int(clf.coef_.shape[1]), "iterations": n_iter, "converged": n_iter < clf.max_iter,
           "fit_seconds": round(fit_seconds, 1), "run_seconds": round(time.time() - t0, 1),
           "C": C, "new_share": NEW_SHARE if condition == "era_weighted" else None,
           "finished": datetime.now().isoformat(timespec="seconds")}
    return row, preds


# ---------- the results file ----------

COLUMNS = ["condition", "vectorizer", "seed", "k_per_category", "n_new",
           f"macro_f1_{NEW_TEST}", f"accuracy_{NEW_TEST}", f"macro_f1_{OLD_TEST}", f"accuracy_{OLD_TEST}",
           "n_features", "iterations", "converged", "fit_seconds", "run_seconds", "C", "new_share", "finished"]


def read_runs() -> pd.DataFrame:
    if not OUT_RUNS.exists():
        return pd.DataFrame(columns=COLUMNS)
    runs = pd.read_csv(OUT_RUNS, encoding="utf-8-sig")
    if list(runs.columns) != COLUMNS:
        sys.exit(f"STOP: {OUT_RUNS} does not have this script's columns. Move it away and start again.")
    era = runs["condition"] == "era_weighted"
    if (set(runs["vectorizer"]) - {"saved_model", "full_refit"} or (runs["C"] != C).any()
            or (runs.loc[era, "new_share"] != NEW_SHARE).any()):
        sys.exit(f"STOP: {OUT_RUNS} has rows from other settings (another vectorizer, C or new_share). "
                 f"Move it away and start again.")
    return runs


def append_run(row: dict) -> None:
    """Rewrite the whole file through a temporary copy, so a stop never leaves half a row."""
    old = read_runs()
    new = pd.DataFrame([row]).reindex(columns=COLUMNS)
    runs = new if old.empty else pd.concat([old, new], ignore_index=True)
    for col in ("seed", "k_per_category", "n_new", "n_features", "iterations"):
        runs[col] = runs[col].astype("Int64")
    runs["converged"] = runs["converged"].astype("boolean")
    tmp = OUT_RUNS.with_suffix(".tmp")
    runs.to_csv(tmp, index=False, encoding="utf-8-sig")
    os.replace(tmp, OUT_RUNS)


def done_keys(runs: pd.DataFrame) -> set:
    if runs.empty:
        return set()
    fits = runs[runs["vectorizer"] == "full_refit"]
    return {(c, int(s), int(k)) for c, s, k in zip(fits["condition"], fits["seed"], fits["k_per_category"])}


# ---------- prediction files ----------

def pred_path(condition: str, seed, k: int, test: str) -> Path:
    """results/exp3_tfidf/predictions/tfidf-lr__<condition>__<run>__<test>.csv; size 0 is none__k0000."""
    run = "k0000" if k == 0 else f"k{k:04d}_seed{int(seed)}"
    return PRED_DIR / f"tfidf-lr__{condition}__{run}__{test}.csv"


def has_predictions(condition: str, seed, k: int) -> bool:
    return all(pred_path(condition, seed, k, test).exists() for test in (NEW_TEST, OLD_TEST))


def save_predictions(condition: str, seed, k: int, preds: dict, data: dict) -> None:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for test in (NEW_TEST, OLD_TEST):
        path = pred_path(condition, seed, k, test)
        out = pd.DataFrame({"headline": data[test]["headline"].to_numpy(), "true": data[test]["category"].to_numpy(),
                            "pred": preds[test]})
        tmp = path.with_suffix(".tmp")
        out.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, path)


def check_reproduced(row: dict, saved: pd.Series) -> None:
    """A run fitted again only for its predictions must give the CSV's scores and feature count."""
    columns = ["n_new", f"macro_f1_{NEW_TEST}", f"accuracy_{NEW_TEST}", f"macro_f1_{OLD_TEST}", f"accuracy_{OLD_TEST}"]
    if row["vectorizer"] == "full_refit":
        columns.append("n_features")
    differ = {c: (float(saved[c]), float(row[c])) for c in columns if abs(float(saved[c]) - float(row[c])) > 1e-9}
    if differ:
        sys.exit(f"\nSTOP: fitted again, {row['condition']} seed {row['seed']} k {row['k_per_category']} does not "
                 f"reproduce its row in {OUT_RUNS.name} (column: CSV, now): {differ}. Its predictions were not "
                 f"saved, since they would not be the predictions behind the CSV's scores.")
    if row["vectorizer"] == "full_refit" and int(saved["iterations"]) != row["iterations"]:
        print(f"  note: same scores, but {row['iterations']} iterations now and {int(saved['iterations'])} in the CSV",
              flush=True)


# ---------- run ----------

def saved_model_row(data: dict) -> tuple:
    """Size 0: the saved model's results row and its predictions on both test sets."""
    import joblib
    saved = joblib.load(SAVED_MODEL)
    preds = {test: saved.predict(data[test]["headline"]) for test in (NEW_TEST, OLD_TEST)}
    saved_preds = pd.read_csv(SAVED_PREDS, dtype=str, keep_default_na=False, encoding="utf-8-sig")["pred"]
    if not (saved_preds.to_numpy() == preds[NEW_TEST]).all():
        sys.exit(f"STOP: {SAVED_MODEL.name} does not reproduce {SAVED_PREDS.name}")
    row = {"condition": "none", "vectorizer": "saved_model", "seed": None, "k_per_category": 0, "n_new": 0,
           **scores_row(preds[NEW_TEST], preds[OLD_TEST], data), "C": C,
           "finished": datetime.now().isoformat(timespec="seconds")}
    return row, preds


def saved_row(runs: pd.DataFrame, condition: str, seed, k: int) -> pd.Series:
    if k == 0:
        return runs[runs["vectorizer"] == "saved_model"].iloc[0]
    fits = runs[runs["vectorizer"] == "full_refit"]
    return fits[(fits["condition"] == condition) & (fits["seed"] == seed) & (fits["k_per_category"] == k)].iloc[0]


def projected_hours(start, durations, running, n_pending) -> float:
    """Elapsed time plus the work left, spread over the workers. A condition with no
    finished fit is estimated by the longest finished or running fit so far."""
    now = time.time()
    longest_running = max((now - t0 for _, t0 in running.values()), default=0.0)
    known = [d for ds in durations.values() for d in ds]
    fallback = max(max(known, default=0.0), longest_running)
    est = {c: (np.mean(durations[c]) if durations[c] else fallback) for c in CONDITIONS}
    left = sum(max(est[c] - (now - t0), 0.0) for (c, _, _), (_, t0) in running.items())
    left += sum(est[c] for c, _, _ in n_pending)
    return (now - start + left / WORKERS) / 3600


def run_all(train_limit=TRAIN_LIMIT) -> None:
    start = time.time()
    data = read_data(train_limit)
    pool, train = data["pool"], data["train"]
    overlap = {name: len(set(pool["headline"]) & set(data[name]["headline"])) for name in ("train", NEW_TEST, OLD_TEST)}
    print(f"train {len(train):,} | adapt_pool {len(pool):,} | {NEW_TEST} {len(data[NEW_TEST]):,} | "
          f"{OLD_TEST} {len(data[OLD_TEST]):,}")
    if any(overlap.values()):
        sys.exit(f"STOP: the adapt pool overlaps other data: {overlap}")
    if pool["category"].value_counts().min() != SCHEDULE[-1][0]:
        sys.exit(f"STOP: the smallest pool category is not {SCHEDULE[-1][0]}")

    runs = read_runs()
    has_size_zero = not runs.empty and (runs["vectorizer"] == "saved_model").any()
    if not has_size_zero or not has_predictions("none", None, 0):
        row, preds = saved_model_row(data)
        if has_size_zero:
            check_reproduced(row, saved_row(runs, "none", None, 0))
        save_predictions("none", None, 0, preds, data)
        if not has_size_zero:
            append_run(row)
        print(f"Size 0 (saved model): {NEW_TEST} {row[f'macro_f1_{NEW_TEST}']:.4f}, "
              f"{OLD_TEST} {row[f'macro_f1_{OLD_TEST}']:.4f}, predictions saved in {PRED_DIR.relative_to(ROOT)}")
    runs = read_runs()
    done = done_keys(runs) & set(PLAN)
    pending = [p for p in PLAN if p not in done or not has_predictions(*p)]
    refits = {p for p in pending if p in done}
    print(f"{len(PLAN)} fits in the plan, {len(done)} already in {OUT_RUNS.name}, {len(pending)} to run, "
          f"{WORKERS} at a time. Stops if the projected total goes over {MAX_HOURS:g} h.", flush=True)
    if refits:
        print(f"Of these, {len(refits)} are already in {OUT_RUNS.name} but have no prediction files: they are fitted "
              f"again only for those, and must reproduce their rows.", flush=True)
    if not pending:
        print("Nothing to run. Next: python scripts/14_exp3_tfidf_adapt.py --summary-only")
        return
    n_pending, n_finished = len(pending), 0

    durations = {c: [] for c in CONDITIONS}
    running = {}
    last_report = time.time()
    ctx = mp.get_context("spawn")
    pool_ = ctx.Pool(processes=WORKERS, initializer=init_worker, initargs=(train_limit,))
    try:
        while pending or running:
            while pending and len(running) < WORKERS:
                key = pending.pop(0)
                running[key] = (pool_.apply_async(run_one, key), time.time())
                print(f"  started  {key[0]:<12} seed {key[1]} k {key[2]:>4}  "
                      f"({datetime.now():%H:%M})", flush=True)
            time.sleep(POLL_SECONDS)
            for key, (res, t0) in list(running.items()):
                if res.ready():
                    row, preds = res.get()          # re-raises a worker's error
                    if key in refits:
                        check_reproduced(row, saved_row(runs, *key))
                    save_predictions(*key, preds, data)
                    if key not in refits:
                        append_run(row)
                    durations[key[0]].append(time.time() - t0)
                    del running[key]
                    n_finished += 1
                    print(f"  finished {key[0]:<12} seed {key[1]} k {key[2]:>4}: "
                          f"{NEW_TEST} {row[f'macro_f1_{NEW_TEST}']:.4f}  {OLD_TEST} {row[f'macro_f1_{OLD_TEST}']:.4f}  "
                          f"{row['run_seconds'] / 60:.0f} min, {row['iterations']} it"
                          f"{', same as the CSV' if key in refits else ''}  [{n_finished}/{n_pending} this session]",
                          flush=True)
            hours = projected_hours(start, durations, running, pending)
            if time.time() - last_report > 600:
                print(f"  ... {(time.time() - start) / 3600:.1f} h elapsed, projected total {hours:.1f} h", flush=True)
                last_report = time.time()
            if hours > MAX_HOURS:
                pool_.terminate()
                saved = done_keys(read_runs()) & set(PLAN)
                n_done = sum(has_predictions(*p) for p in saved)
                sys.exit(f"\nSTOP: the projected total is {hours:.1f} h, over {MAX_HOURS:g} h. The fits still running "
                         f"were stopped; {n_done} of {len(PLAN)} fits are saved in {OUT_RUNS} with their prediction "
                         f"files. Running the same command again resumes from there.")
    finally:
        pool_.terminate()
        pool_.join()
    print(f"\nAll {len(PLAN)} fits saved in {OUT_RUNS}, with prediction files in {PRED_DIR.relative_to(ROOT)} "
          f"({(time.time() - start) / 3600:.1f} h). Next: python scripts/14_exp3_tfidf_adapt.py --summary-only")


# ---------- summary and figure ----------

def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    base = runs[runs["vectorizer"] == "saved_model"].iloc[0]
    f1_new0, f1_old0 = base[f"macro_f1_{NEW_TEST}"], base[f"macro_f1_{OLD_TEST}"]
    gap = f1_old0 - f1_new0
    order = ["none", *CONDITIONS]
    runs = runs.assign(_c=runs["condition"].map(order.index)).sort_values(["_c", "k_per_category", "seed"])
    rows = []
    for (condition, k), g in runs.groupby(["condition", "k_per_category"], sort=False):
        row = {"condition": condition, "k_per_category": k, "n_new": int(g["n_new"].iloc[0]), "n_seeds": len(g)}
        for test in (NEW_TEST, OLD_TEST):
            f1 = g[f"macro_f1_{test}"]
            row.update({f"macro_f1_{test}_mean": f1.mean(), f"macro_f1_{test}_sd": f1.std(ddof=1),
                        f"macro_f1_{test}_min": f1.min(), f"macro_f1_{test}_max": f1.max(),
                        f"accuracy_{test}_mean": g[f"accuracy_{test}"].mean()})
        row["share_of_drop_recovered"] = (row[f"macro_f1_{NEW_TEST}_mean"] - f1_new0) / gap
        row[f"change_{OLD_TEST}"] = row[f"macro_f1_{OLD_TEST}_mean"] - f1_old0
        rows.append(row)
    table = pd.DataFrame(rows)
    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    return table


def plot(summary: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    STYLE = {"unweighted": ("#257de0", "o", "Unweighted"), "era_weighted": ("#f47230", "s", "Era-weighted (50%)")}
    ZERO_X = 40   # where size 0 sits on the log axis
    X_MAX = 9248 * 5.5
    base = summary[summary["condition"] == "none"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), dpi=200)
    panels = [(NEW_TEST, "Tested on test_2024_2026"), (OLD_TEST, "Tested on test_2016_2017 (forgetting check)")]
    for ax, (test, title) in zip(axes, panels):
        y0 = base[f"macro_f1_{test}_mean"]
        ax.axhline(y0, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(X_MAX, y0, f"no new data {y0:.3f}", color=INK2, fontsize=8, va="bottom", ha="right")
        if test == NEW_TEST:
            y_old = base[f"macro_f1_{OLD_TEST}_mean"]
            ax.axhline(y_old, color=INK2, lw=1, ls=(0, (1, 2)), zorder=1)
            ax.text(X_MAX, y_old, f"2016-17 level {y_old:.3f}", color=INK2, fontsize=8, va="bottom", ha="right")
        for condition in CONDITIONS:
            color, marker, label = STYLE[condition]
            s = summary[summary["condition"] == condition].sort_values("n_new")
            x = np.r_[ZERO_X, s["n_new"].to_numpy()]
            mean = np.r_[y0, s[f"macro_f1_{test}_mean"].to_numpy()]
            lo = np.r_[y0, s[f"macro_f1_{test}_min"].to_numpy()]
            hi = np.r_[y0, s[f"macro_f1_{test}_max"].to_numpy()]
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(x, mean, color=color, lw=2, zorder=3)
            ax.plot(x, mean, ls="none", marker=marker, ms=6, color=color, mec="white", mew=1.5, zorder=4)
            ax.annotate(f"{label}  {mean[-1]:.3f}", (x[-1], mean[-1]), xytext=(8, 0), textcoords="offset points",
                        color=INK, fontsize=8, va="center")
        ax.set_xscale("log")
        ticks = [ZERO_X, *summary.loc[summary["condition"] == CONDITIONS[0], "n_new"].sort_values()]
        ax.set_xticks(ticks)
        ax.set_xticklabels(["0"] + [f"{t // 1000}k" if t in (1000, 2000) else f"{t:,}" for t in ticks[1:]],
                           fontsize=8, color=INK2)
        ax.minorticks_off()
        ax.set_xlim(ZERO_X / 1.3, X_MAX)
        ax.tick_params(axis="y", labelsize=8, colors=INK2, length=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xlabel("New 2024-26 headlines added to train.csv (balanced, log scale)", fontsize=8.5, color=INK2)
        ax.set_ylabel("Macro-F1", fontsize=8.5, color=INK2)
    fig.suptitle("TF-IDF macro-F1 after adding new headlines from the adapt pool", fontsize=11, color=INK,
                 x=0.01, ha="left")
    fig.text(0.01, 0.005, "104 to 496 headlines: mean of 3 seeds, band from min to max. 1k and up: 1 seed. "
             "Size 0 is the saved model. Pool and test_2024_2026 cover the same months (2024-01 to 2026-11).",
             fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    OUT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_FIG, facecolor="white")
    plt.close(fig)


def make_summary() -> None:
    runs = read_runs()
    missing = [p for p in PLAN if p not in done_keys(runs)]
    if runs.empty or not (runs["vectorizer"] == "saved_model").any() or missing:
        sys.exit(f"STOP: {OUT_RUNS.name} is not complete ({len(missing)} of {len(PLAN)} fits missing"
                 f"{', or the size-0 row' if runs.empty or not (runs['vectorizer'] == 'saved_model').any() else ''}). "
                 f"Run python scripts/14_exp3_tfidf_adapt.py first; it resumes where it stopped.")
    if not runs.loc[runs["vectorizer"] == "full_refit", "converged"].astype(bool).all():
        print("Warning: some fits reached max_iter without converging; see the converged column")
    summary = summarize(runs)
    summary.to_csv(OUT_SUMMARY, index=False, encoding="utf-8-sig")
    plot(summary)
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(f"{OUT_SUMMARY}")
        print(summary.to_string(index=False))
    print(f"\nSaved {OUT_SUMMARY} and {OUT_FIG}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment 3: TF-IDF recovery with new 2024-26 headlines.")
    parser.add_argument("--summary-only", action="store_true",
                        help=f"write the summary CSV and figure from {OUT_RUNS.name}, without fitting")
    args = parser.parse_args()
    make_summary() if args.summary_only else run_all()


if __name__ == "__main__":
    main()
