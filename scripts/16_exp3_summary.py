"""Experiment 3 summary: TF-IDF, BanglaBERT and the from-scratch transformer recovering with new 2024-26
headlines, side by side.

Inputs
  results/exp3_tfidf.csv                                   14_exp3_tfidf_adapt.py, all 24 fits and size 0
  results/exp3_banglabert/results_banglabert_adapt.csv     notebooks/banglabert_adapt.ipynb, all 12 runs and size 0
  results/exp3_scratch/results_scratch_adapt.csv           notebooks/scratch_adapt.ipynb, all 12 runs and size 0
  results/exp3_banglabert/predictions/,                    optional: if there, every file is scored again here
  results/exp3_scratch/predictions/                        and must give the notebook's numbers
Download each notebook's Drive folder (results CSV, run_info.json, predictions/) into the project:
banglabert-adapt-output into results/exp3_banglabert/, scratch-adapt-output into results/exp3_scratch/.

Checks before writing (any failure stops the script), for each of the two notebooks:
  - its file complete; its runs used the same slices as TF-IDF: n_new per seed and k as in exp3_tfidf.csv,
    and, if data/adapt_slices/manifest.csv exists, each slice_fingerprint as in the manifest
  - prediction files, if there: test-file row order, and macro-F1 and accuracy within 0.0001 of the CSV
  - its size 0 against the model's rows in results/scores.csv (a warning only: fp16 on another GPU can
    change a few predictions)
and across the two: every run of BanglaBERT and of the from-scratch transformer drew the same train.csv sample
(n_old and train_sample_fingerprint).

Each model is measured against its own size 0 (the model trained on train.csv only):
  share_of_drop_recovered = (F1_n - F1_0) / (F1_0 on test_2016_2017 - F1_0 on test_2024_2026), on test_2024_2026
  change_test_2016_2017   = F1_n - F1_0, on test_2016_2017 (forgetting)

Conditions
  tfidf-lr             unweighted     full refit on train.csv + slice, every headline weight 1
  tfidf-lr             era_weighted   the same, the slice carrying 50% of the training weight
  banglabert           replay         the fine-tuned model trained 3 more epochs on the slice + an equal-size
                                      random sample of train.csv
  scratch_transformer  replay         the same for the from-scratch transformer, with its own learning rate and
                                      batch size and its original tokenizer

Outputs
  results/exp3_summary.csv               per model, condition and size: seeds, mean, SD, min, max of macro-F1
                                         on both test sets, mean accuracy, share recovered, change on 2016-17
  results/figures/exp3_recovery.png      macro-F1 on test_2024_2026, and the change on test_2016_2017 from size 0,
                                         against new headlines, for all four conditions

Run from the project folder:  python scripts/16_exp3_summary.py
"""
import argparse
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("exp3_tfidf", Path(__file__).with_name("14_exp3_tfidf_adapt.py"))
exp3 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(exp3)

NEW_TEST, OLD_TEST = exp3.NEW_TEST, exp3.OLD_TEST
RESULTS = ROOT / "results"
MANIFEST = ROOT / "data" / "adapt_slices" / "manifest.csv"
SCORES = RESULTS / "scores.csv"
OUT_CSV_NAME, OUT_FIG_NAME = "exp3_summary.csv", "exp3_recovery.png"
SCORE_COLUMNS = [f"macro_f1_{NEW_TEST}", f"accuracy_{NEW_TEST}", f"macro_f1_{OLD_TEST}", f"accuracy_{OLD_TEST}"]
LONG_COLUMNS = ["model", "condition", "seed", "k_per_category", "n_new", *SCORE_COLUMNS]
BERT_COLUMNS = ["run_id", "condition", "seed", "k_per_category", "n_new", "n_old", "steps", *SCORE_COLUMNS,
                "train_loss_by_epoch", "train_seconds", "run_seconds", "epochs", "learning_rate", "max_length",
                "batch_size", "slice_fingerprint", "train_sample_fingerprint", "gpu", "finished"]
SCRATCH_COLUMNS = [*BERT_COLUMNS[:BERT_COLUMNS.index("train_loss_by_epoch") + 1], "val_macro_f1_by_epoch",
                   *BERT_COLUMNS[BERT_COLUMNS.index("train_seconds"):]]
MODELS = ["tfidf-lr", "banglabert", "scratch_transformer"]
SERIES = [("tfidf-lr", "unweighted"), ("tfidf-lr", "era_weighted"), ("banglabert", "replay"),
          ("scratch_transformer", "replay")]
TOLERANCE = 1e-4


@dataclass(frozen=True)
class Notebook:
    """Where a Colab notebook's Experiment 3 results are, and what they look like."""
    model: str            # model name here and in results/scores.csv
    label: str            # model name in messages
    folder: Path          # default folder of the downloaded results
    csv_name: str         # the notebook's results CSV
    pred_prefix: str      # model name in the notebook's prediction file names
    notebook: str
    drive_folder: str     # the notebook's OUTPUT_DIR on Drive
    columns: tuple        # the results CSV's columns


BERT = Notebook("banglabert", "BanglaBERT", RESULTS / "exp3_banglabert", "results_banglabert_adapt.csv",
                "banglabert-adapt", "banglabert_adapt.ipynb", "banglabert-adapt-output", tuple(BERT_COLUMNS))
SCRATCH = Notebook("scratch_transformer", "From-scratch transformer", RESULTS / "exp3_scratch",
                   "results_scratch_adapt.csv", "scratch-adapt", "scratch_adapt.ipynb", "scratch-adapt-output",
                   tuple(SCRATCH_COLUMNS))


def stop(message: str) -> None:
    sys.exit(f"STOP: {message}")


def run_id(k: int, seed) -> str:
    return "k0000" if k == 0 else f"k{k:04d}_seed{int(seed)}"


# ---------- read and check ----------

def read_tfidf() -> pd.DataFrame:
    runs = exp3.read_runs()
    missing = [p for p in exp3.PLAN if p not in exp3.done_keys(runs)]
    if runs.empty or not (runs["vectorizer"] == "saved_model").any() or missing:
        stop(f"{exp3.OUT_RUNS.name} is not complete ({len(missing)} fits missing, or the size-0 row). "
             "Run python scripts/14_exp3_tfidf_adapt.py first.")
    return runs.assign(model="tfidf-lr")[LONG_COLUMNS]


def read_notebook(nb: Notebook, folder: Path, tfidf: pd.DataFrame) -> pd.DataFrame:
    """All of one notebook's runs, checked; every column of its CSV plus model."""
    path = folder / nb.csv_name
    if not path.exists():
        stop(f"{path} not found. Download the Drive folder {nb.drive_folder} into {folder}.")
    runs = pd.read_csv(path, encoding="utf-8-sig")
    if list(runs.columns) != list(nb.columns):
        stop(f"{path.name} does not have the columns of notebooks/{nb.notebook}")
    plan = [(0, None)] + [(k, s) for k, seeds in exp3.SCHEDULE for s in seeds]
    missing = sorted({run_id(k, s) for k, s in plan} - set(runs["run_id"]))
    if missing or runs["run_id"].duplicated().any():
        stop(f"{path.name} is not complete or has repeated runs (missing: {missing}). "
             "Run the notebook again; it resumes where it stopped.")
    trained = runs[runs["k_per_category"] > 0]
    if set(trained["condition"]) != {"replay"} or (runs.loc[runs["k_per_category"] == 0, "condition"] != "none").any():
        stop(f"{path.name} has conditions other than none (size 0) and replay")
    if trained[["epochs", "learning_rate", "max_length", "batch_size"]].nunique().max() > 1:
        stop(f"{path.name} mixes runs with different settings")

    # Same headlines as TF-IDF: n_new per seed and k, and the slice fingerprints.
    tf = tfidf[tfidf["k_per_category"] > 0].drop_duplicates(["seed", "k_per_category"])
    both = trained.merge(tf[["seed", "k_per_category", "n_new"]], on=["seed", "k_per_category"],
                         suffixes=("", "_tfidf"), how="left")
    if (both["n_new"] != both["n_new_tfidf"]).any():
        stop(f"{nb.label} and TF-IDF runs differ in n_new for the same seed and k")
    if MANIFEST.exists():
        manifest = pd.read_csv(MANIFEST, encoding="utf-8-sig")
        both = trained.merge(manifest, on=["seed", "k_per_category"], how="left")
        if (both["slice_fingerprint"] != both["fingerprint"]).any():
            stop(f"a {nb.label} run's slice_fingerprint differs from {MANIFEST.relative_to(ROOT)}")
        print(f"{nb.label} trained on the same slices as TF-IDF (fingerprints match {MANIFEST.name})")
    else:
        print(f"Note: {MANIFEST.relative_to(ROOT)} not found (run scripts/15_make_adapt_slices.py); "
              f"only n_new was compared with TF-IDF for {nb.label}")

    rescore(nb, runs, folder / "predictions")
    check_size_zero(nb, runs)
    return runs.assign(model=nb.model)


def rescore(nb: Notebook, runs: pd.DataFrame, pred_dir: Path) -> None:
    if not pred_dir.exists():
        print(f"Note: {pred_dir} not found; the notebook's {nb.label} scores are used as they are")
        return
    tests = {name: exp3.baseline.read_split(name)["headline"].to_numpy() for name in (NEW_TEST, OLD_TEST)}
    worst = 0.0
    for r in runs.itertuples():
        for name in (NEW_TEST, OLD_TEST):
            path = pred_dir / f"{nb.pred_prefix}__{r.run_id}__{name}.csv"
            if not path.exists():
                stop(f"{path} is missing")
            p = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
            if not np.array_equal(p["headline"].to_numpy(), tests[name]):
                stop(f"{path.name} does not list the rows of {name}.csv in order")
            f1, acc = exp3.score(p["true"].to_numpy(), p["pred"].to_numpy())
            diff = max(abs(f1 - getattr(r, f"macro_f1_{name}")), abs(acc - getattr(r, f"accuracy_{name}")))
            if diff > TOLERANCE:
                stop(f"{path.name}: scored here {f1:.4f} / {acc:.4f}, the CSV says "
                     f"{getattr(r, f'macro_f1_{name}'):.4f} / {getattr(r, f'accuracy_{name}'):.4f}")
            worst = max(worst, diff)
    print(f"All {2 * len(runs)} {nb.label} prediction files scored again: largest difference from the CSV {worst:.4f}")


def check_size_zero(nb: Notebook, runs: pd.DataFrame) -> None:
    if not SCORES.exists():
        return
    scores = pd.read_csv(SCORES, encoding="utf-8-sig")
    base = runs[runs["k_per_category"] == 0].iloc[0]
    for name in (NEW_TEST, OLD_TEST):
        earlier = scores[(scores["model"] == nb.model) & (scores["train_set"] == "train")
                         & (scores["test_set"] == name)]
        if earlier.empty:
            continue
        before, now = float(earlier["macro_f1"].iloc[-1]), float(base[f"macro_f1_{name}"])
        flag = "" if abs(before - now) <= 0.002 else "  <- WARNING: more than 0.002 apart"
        print(f"{nb.label} size 0 on {name}: {now:.4f} here, {before:.4f} in {SCORES.name}{flag}")


def check_same_train_samples(bert: pd.DataFrame, scratch: pd.DataFrame) -> None:
    """Both notebooks draw the train.csv half of a run with the slice's seed: the samples must be identical."""
    keys = ["run_id", "n_old", "train_sample_fingerprint"]
    both = bert.loc[bert["k_per_category"] > 0, keys].merge(
        scratch.loc[scratch["k_per_category"] > 0, keys], on="run_id", suffixes=("_bert", "_scratch"))
    differ = both[(both["n_old_bert"] != both["n_old_scratch"])
                  | (both["train_sample_fingerprint_bert"] != both["train_sample_fingerprint_scratch"])]
    n_runs = sum(len(seeds) for _, seeds in exp3.SCHEDULE)
    if len(both) != n_runs or not differ.empty:
        stop(f"{BERT.label} and the {SCRATCH.label.lower()} did not train on the same train.csv samples: "
             f"{differ['run_id'].tolist() or 'runs missing'}")
    print(f"{BERT.label} and the {SCRATCH.label.lower()} drew the same train.csv sample in all {len(both)} runs")


# ---------- summary ----------

def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model in MODELS:
        m = runs[runs["model"] == model]
        base = m[m["k_per_category"] == 0].iloc[0]
        f1_new0, f1_old0 = base[f"macro_f1_{NEW_TEST}"], base[f"macro_f1_{OLD_TEST}"]
        conditions = ["none"] + [c for mod, c in SERIES if mod == model]
        for condition in conditions:
            for k, g in m[m["condition"] == condition].groupby("k_per_category"):
                row = {"model": model, "condition": condition, "k_per_category": int(k),
                       "n_new": int(g["n_new"].iloc[0]), "n_seeds": len(g)}
                for test in (NEW_TEST, OLD_TEST):
                    f1 = g[f"macro_f1_{test}"]
                    row.update({f"macro_f1_{test}_mean": f1.mean(), f"macro_f1_{test}_sd": f1.std(ddof=1),
                                f"macro_f1_{test}_min": f1.min(), f"macro_f1_{test}_max": f1.max(),
                                f"accuracy_{test}_mean": g[f"accuracy_{test}"].mean()})
                row["share_of_drop_recovered"] = (row[f"macro_f1_{NEW_TEST}_mean"] - f1_new0) / (f1_old0 - f1_new0)
                row[f"change_{OLD_TEST}"] = row[f"macro_f1_{OLD_TEST}_mean"] - f1_old0
                rows.append(row)
    table = pd.DataFrame(rows)
    floats = table.select_dtypes("float").columns
    table[floats] = table[floats].round(4)
    return table


# ---------- figure ----------

def spread(values, gap):
    """Label heights: the values, moved apart just enough to be at least gap apart, in the same order."""
    order = np.argsort(values)
    ys = np.asarray(values, dtype=float)[order]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + gap)
    shift = (ys - np.asarray(values)[order]).mean() / 2   # centre the moved group on the values
    out = np.empty_like(ys)
    out[order] = ys - shift
    return out


def plot(summary: pd.DataFrame, out_fig: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    STYLE = {("tfidf-lr", "unweighted"): ("#257de0", "o", 6, "TF-IDF, unweighted"),   # color, marker, size, label
             ("tfidf-lr", "era_weighted"): ("#f47230", "s", 6, "TF-IDF, era-weighted (50%)"),
             ("banglabert", "replay"): ("#00b894", "D", 5.5, "BanglaBERT, slice + train sample"),
             ("scratch_transformer", "replay"): ("#f2a600", "^", 7, "From-scratch transformer, slice + train sample")}
    NAMES = {"tfidf-lr": "TF-IDF", "banglabert": "BanglaBERT", "scratch_transformer": "From-scratch"}
    ZERO_X = 40   # where size 0 sits on the log axis
    X_MAX = 9248 * 2.2
    sizes = sorted(summary.loc[summary["k_per_category"] > 0, "n_new"].unique())

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=200)
    # Left: macro-F1 on test_2024_2026. Right: change in macro-F1 on test_2016_2017 from the model's own
    # size 0, since the models start up to about 0.06 apart there and the changes are about 0.01.
    panels = [(NEW_TEST, False, "Tested on test_2024_2026", "Macro-F1"),
              (OLD_TEST, True, "Forgetting check: test_2016_2017", "Change in macro-F1 from size 0")]
    for ax, (test, as_change, title, ylabel) in zip(axes, panels):
        ends = []
        for (model, condition), (color, marker, ms, _) in STYLE.items():
            base = summary[(summary["model"] == model) & (summary["condition"] == "none")].iloc[0]
            y0 = base[f"macro_f1_{test}_mean"]
            shift = y0 if as_change else 0.0
            s = summary[(summary["model"] == model) & (summary["condition"] == condition)].sort_values("n_new")
            x = np.r_[ZERO_X, s["n_new"].to_numpy()]
            mean = np.r_[y0, s[f"macro_f1_{test}_mean"].to_numpy()] - shift
            lo = np.r_[y0, s[f"macro_f1_{test}_min"].to_numpy()] - shift
            hi = np.r_[y0, s[f"macro_f1_{test}_max"].to_numpy()] - shift
            ax.fill_between(x, lo, hi, color=color, alpha=0.15, lw=0, zorder=2)
            ax.plot(x, mean, color=color, lw=2, zorder=3)
            ax.plot(x, mean, ls="none", marker=marker, ms=ms, color=color, mec="white", mew=1.5, zorder=4)
            ends.append((x[-1], mean[-1]))
        if as_change:
            ax.axhline(0, color=INK2, lw=1, zorder=1)
        else:   # each model's own 2016-17 level: the drop to recover
            levels = {model: summary[(summary["model"] == model) & (summary["condition"] == "none")]
                      .iloc[0][f"macro_f1_{OLD_TEST}_mean"] for model in MODELS}
            for model, y_old in levels.items():
                ax.axhline(y_old, color=INK2, lw=1, ls=(0, (1, 2)), zorder=1)
        ax.set_xscale("log")
        ax.set_xlim(ZERO_X / 1.3, X_MAX)
        lo_y, hi_y = ax.get_ylim()
        if not as_change:
            # Short labels at the far left, where every line is still near its size-0 value, well below the
            # 2016-17 levels. A label sits on its line, or under it when the next level up is too close for both.
            label_height = 0.045 * (hi_y - lo_y)
            ordered = sorted(levels.items(), key=lambda item: item[1])
            for i, (model, y_old) in enumerate(ordered):
                below = i + 1 < len(ordered) and ordered[i + 1][1] - y_old < label_height
                ax.text(ZERO_X / 1.25, y_old, f"{NAMES[model]} {y_old:.3f}", color=INK2,
                        fontsize=7.5, va="top" if below else "bottom", ha="left")
        for (x_end, y_end), y_label in zip(ends, spread([y for _, y in ends], 0.05 * (hi_y - lo_y))):
            ax.annotate(f"{y_end:+.3f}".replace("-", "−") if as_change else f"{y_end:.3f}", (x_end, y_end),
                        xytext=(x_end * 1.12, y_label), textcoords="data", color=INK, fontsize=8, va="center")
        ax.set_ylim(lo_y, hi_y)
        ax.set_xticks([ZERO_X, *sizes])
        ax.set_xticklabels(["0"] + [f"{t // 1000}k" if t in (1000, 2000) else f"{t:,}" for t in sizes],
                           fontsize=8, color=INK2)
        ax.minorticks_off()
        ax.tick_params(axis="y", labelsize=8, colors=INK2, length=0)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.set_title(title, fontsize=10, color=INK, loc="left", pad=10)
        ax.set_xlabel("New 2024-26 headlines added (balanced, log scale)", fontsize=8.5, color=INK2)
        ax.set_ylabel(ylabel, fontsize=8.5, color=INK2)

    handles = [Line2D([], [], color=c, marker=m, ms=ms, mec="white", mew=1.5, lw=2, label=label)
               for c, m, ms, label in STYLE.values()]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=4, frameon=False,
               fontsize=8, labelcolor=INK, handlelength=2.2, columnspacing=1.6)
    fig.suptitle("Macro-F1 after adding new headlines from the adapt pool: TF-IDF, BanglaBERT and a from-scratch "
                 "transformer", fontsize=11, color=INK, x=0.01, ha="left")
    fig.text(0.01, 0.008, "Same slices for all three models; BanglaBERT and the from-scratch transformer also share "
             "each run's same-size train.csv sample. 104 to 496 headlines: mean of 3 seeds, band from min to max; "
             "1k and up: 1 seed.\nSize 0 is each model trained on train.csv only. Dotted lines, left: each model's "
             "size-0 macro-F1 on test_2016_2017, the level before the drop. "
             "Pool and test_2024_2026 cover the same months (2024-01 to 2026-11).", fontsize=7, color=INK2,
             linespacing=1.4)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Experiment 3: TF-IDF, BanglaBERT and from-scratch transformer summary table and figure.")
    parser.add_argument("--banglabert-dir", type=Path, default=BERT.folder,
                        help=f"folder with {BERT.csv_name} and predictions/ (default {BERT.folder.relative_to(ROOT)})")
    parser.add_argument("--scratch-dir", type=Path, default=SCRATCH.folder,
                        help=f"folder with {SCRATCH.csv_name} and predictions/ "
                             f"(default {SCRATCH.folder.relative_to(ROOT)})")
    parser.add_argument("--out-dir", type=Path, default=RESULTS,
                        help="write the CSV here and the figure in its figures/ (default results/)")
    args = parser.parse_args()

    tfidf = read_tfidf()
    bert = read_notebook(BERT, args.banglabert_dir, tfidf)
    scratch = read_notebook(SCRATCH, args.scratch_dir, tfidf)
    check_same_train_samples(bert, scratch)
    runs = pd.concat([tfidf, bert[LONG_COLUMNS], scratch[LONG_COLUMNS]], ignore_index=True)
    summary = summarize(runs)
    out_csv, out_fig = args.out_dir / OUT_CSV_NAME, args.out_dir / "figures" / OUT_FIG_NAME
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False, encoding="utf-8-sig")
    plot(summary, out_fig)

    view = summary[summary["condition"] != "none"].pivot_table(
        index=["k_per_category", "n_new"], columns=["model", "condition"],
        values=[f"macro_f1_{NEW_TEST}_mean", "share_of_drop_recovered", f"change_{OLD_TEST}"])
    with pd.option_context("display.width", 250, "display.max_columns", None):
        print(f"\nSize 0: " + ", ".join(
            f"{r.model} {NEW_TEST} {getattr(r, f'macro_f1_{NEW_TEST}_mean'):.4f}, "
            f"{OLD_TEST} {getattr(r, f'macro_f1_{OLD_TEST}_mean'):.4f}"
            for r in summary[summary["condition"] == "none"].itertuples()))
        for values in view.columns.get_level_values(0).unique():
            print(f"\n{values}")
            print(view[values].loc[:, SERIES].round(4).to_string())
    print(f"\nSaved {out_csv} and {out_fig}")


if __name__ == "__main__":
    main()
