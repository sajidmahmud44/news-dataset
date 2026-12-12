"""Step 20: final figures and tables for the paper (IEEE two-column format).

Everything goes to results/paper/. Nothing is recomputed: the numbers are read
from the result tables made by earlier steps.

Figures (PDF with embedded fonts, and PNG at 300 dpi; no titles, captions go in
the paper; Times at 8 pt at final size; one color and marker per model):
  fig1_macro_f1_over_time   one column (8.5 cm). Macro-F1 on each test period with
                            95% bootstrap CIs (results/main_results.csv). The x
                            positions follow the calendar, so the 2021-23 gap shows;
                            the line across it is dotted.
  fig2_exp3_recovery        two columns (17.8 cm). Experiment 3
                            (results/exp3_summary.csv), against new 2024-26
                            headlines added, log x-axis:
                              (a) macro-F1 on test_2024_2026
                              (b) change in macro-F1 on test_2016_2017 re-weighted to
                                  the 2016-17 category mix (forgetting)
                            Shaded bands are the min-max over the 3 seeds, which
                            exist only for 104, 248 and 496 new headlines; larger
                            sizes are single runs. Dotted horizontal lines in (a) are
                            each model's score with no adaptation.
  fig3_category_drop        one column. Per-category F1 drop from 2016-17 to 2024-26
                            with 95% bootstrap CIs (results/per_category_drop_ci.csv,
                            from 19_category_drop_ci.py); positive is a fall.

Tables, each as CSV (utf-8-sig) and as a LaTeX tabular (booktabs) to \\input inside
the paper's own table or table* environment, which holds the caption:
  table1_main_results          macro-F1 [95% CI], accuracy, drop from 2016-17 [95% CI]
  table2_drop_comparison       difference in drop between two models [95% CI]
  table3_labeling_agreement    agreement and Cohen's kappa [95% CI]
  table4_labeled_sample_scores the 400 human-labeled headlines
  table5_split_sizes           headlines per category in every split

Run from anywhere:  python scripts/20_paper_figures_tables.py
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "paper"
SPLIT_DIR = ROOT / "data" / "splits"

CM = 1 / 2.54
ONE_COL, TWO_COL = 8.5 * CM, 17.8 * CM
FONT_PT = 8

MODELS = ["tfidf-lr", "scratch_transformer", "banglabert"]
PREFIX = {"tfidf-lr": "tfidf", "scratch_transformer": "scratch_transformer", "banglabert": "banglabert"}
NAME = {"tfidf-lr": "TF-IDF+LR", "scratch_transformer": "Scratch transformer", "banglabert": "BanglaBERT"}
# Okabe-Ito blue, vermillion, bluish green: passes the CVD, normal-vision and 3:1
# contrast-on-white checks as a set (all pairs). Markers repeat identity for grayscale.
COLOR = {"tfidf-lr": "#0072b2", "scratch_transformer": "#d55e00", "banglabert": "#009e73"}
MARKER = {"tfidf-lr": "o", "scratch_transformer": "s", "banglabert": "^"}
INK, INK_MUTED, GRID = "#1f1f1f", "#666666", "#e3e3e3"

PERIODS = ["test_2016_2017", "test_2018", "test_2019", "test_2020", "test_2024_2026"]
PERIOD_LABEL = {"test_2016_2017": "2016-17", "test_2018": "2018", "test_2019": "2019",
                "test_2020": "2020", "test_2024_2026": "2024-26"}
PERIOD_X = {"test_2016_2017": 2016.5, "test_2018": 2018, "test_2019": 2019, "test_2020": 2020,
            "test_2024_2026": 2025}
CATEGORIES = ["Economy", "Education", "Entertainment", "International", "National", "Politics",
              "Science&Technology", "Sports"]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(RES / name, encoding="utf-8-sig")


def en_dash(text: str) -> str:
    """2016-17 -> 2016–17 for figure labels."""
    return text.replace("-", "–")


def category_label(c: str) -> str:
    return c.replace("&", " & ")


# ---------------------------------------------------------------- figures

def style() -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "font.size": FONT_PT, "axes.labelsize": FONT_PT, "xtick.labelsize": FONT_PT,
        "ytick.labelsize": FONT_PT, "legend.fontsize": FONT_PT,
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embed TrueType fonts (IEEE PDF eXpress)
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.edgecolor": INK_MUTED, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
        "lines.linewidth": 1.2, "lines.markersize": 4,
        "legend.frameon": False, "legend.handlelength": 2.2, "legend.columnspacing": 1.2,
        "savefig.dpi": 300,
    })


def save(fig, name: str) -> None:
    for ext in ("pdf", "png"):
        # Fixed figure size (no tight bbox); no creation date, so reruns give identical PDFs.
        fig.savefig(OUT / f"{name}.{ext}", dpi=300, metadata={"CreationDate": None} if ext == "pdf" else None)
    w, h = fig.get_size_inches() / CM
    print(f"Saved {name}.pdf/.png ({w:.1f} x {h:.1f} cm)")
    plt.close(fig)


def fig1_over_time(main: pd.DataFrame) -> None:
    main = main.set_index("test_set").loc[PERIODS]
    fig, ax = plt.subplots(figsize=(ONE_COL, 5.6 * CM), layout="constrained")
    x = np.array([PERIOD_X[p] for p in PERIODS])
    for offset, model in zip([-0.14, 0, 0.14], MODELS):
        p = PREFIX[model]
        y = main[f"{p}_macro_f1"].to_numpy()
        err = np.vstack([y - main[f"{p}_macro_f1_ci_low"], main[f"{p}_macro_f1_ci_high"] - y])
        xs = x + offset
        ax.plot(xs[:4], y[:4], color=COLOR[model], lw=1.2)
        ax.plot(xs[3:], y[3:], color=COLOR[model], lw=1.2, ls=(0, (1, 1.5)))
        ax.errorbar(xs, y, yerr=err, fmt=MARKER[model], color=COLOR[model], ms=4, mec="white", mew=0.5,
                    elinewidth=0.8, capsize=1.8, capthick=0.8, label=NAME[model])
    ax.set_xticks(x, [en_dash(PERIOD_LABEL[p]) for p in PERIODS])
    ax.grid(axis="x", visible=False)
    ax.set_xlabel("Test period")
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0.6, 0.9)
    ax.legend(loc="lower left", handlelength=1.6)
    save(fig, "fig1_macro_f1_over_time")


def fig2_recovery(exp3: pd.DataFrame) -> None:
    lines = [("tfidf-lr", "unweighted", "-", "TF-IDF+LR"),
             ("tfidf-lr", "era_weighted", "--", "TF-IDF+LR, era-weighted"),
             ("scratch_transformer", "replay", "-", NAME["scratch_transformer"]),
             ("banglabert", "replay", "-", NAME["banglabert"])]
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(TWO_COL, 6.2 * CM), layout="constrained")
    ticks = sorted(exp3.loc[exp3["n_new"] > 0, "n_new"].unique())
    for model in MODELS:
        base = exp3[(exp3.model == model) & (exp3.condition == "none")].iloc[0]
        ax_a.axhline(base["macro_f1_test_2024_2026_mean"], color=COLOR[model], lw=0.9, ls=(0, (1, 1.5)))
    ax_b.axhline(0, color=INK_MUTED, lw=0.8)
    for model, condition, ls, _ in lines:
        d = exp3[(exp3.model == model) & (exp3.condition == condition)].sort_values("n_new")
        base = exp3[(exp3.model == model) & (exp3.condition == "none")].iloc[0]
        hollow = ls == "--"
        kw = dict(color=COLOR[model], ls=ls, marker=MARKER[model], ms=4, mew=0.8,
                  mfc="white" if hollow else COLOR[model], mec=COLOR[model] if hollow else "white")
        seeds = d[d.n_seeds > 1]
        # (a) recovery on 2024-26
        ax_a.fill_between(seeds.n_new, seeds.macro_f1_test_2024_2026_min, seeds.macro_f1_test_2024_2026_max,
                          color=COLOR[model], alpha=0.10 if hollow else 0.18, lw=0)
        ax_a.plot(d.n_new, d.macro_f1_test_2024_2026_mean, **kw)
        # (b) forgetting on the re-weighted 2016-17 mix, relative to no adaptation
        b0 = base["macro_f1_test_2016_2017_reweighted_mean"]
        ax_b.fill_between(seeds.n_new, seeds.macro_f1_test_2016_2017_reweighted_min - b0,
                          seeds.macro_f1_test_2016_2017_reweighted_max - b0,
                          color=COLOR[model], alpha=0.10 if hollow else 0.18, lw=0)
        ax_b.plot(d.n_new, d.macro_f1_test_2016_2017_reweighted_mean - b0, **kw)
    for ax, label in [(ax_a, "(a)"), (ax_b, "(b)")]:
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xticklabels([f"{t:,}" for t in ticks])
        ax.set_xlabel("New 2024–26 headlines added (log scale)")
        ax.set_title(label, loc="left", fontweight="bold", fontsize=FONT_PT, pad=3)   # panel letter only
    ax_a.set_ylabel("Macro-F1 on 2024–26 test set")
    ax_b.set_ylabel("Change in macro-F1 on\n2016\u201317 test set (re-weighted)")
    handles = [Line2D([], [], color=COLOR[m], ls=ls, marker=MARKER[m], ms=4, mew=0.8,
                      mfc="white" if ls == "--" else COLOR[m], mec=COLOR[m] if ls == "--" else "white",
                      label=label) for m, _, ls, label in lines]
    handles.append(Line2D([], [], color=INK_MUTED, lw=0.9, ls=(0, (1, 1.5)), label="No adaptation"))
    fig.legend(handles=handles, loc="outside upper center", ncol=5)
    save(fig, "fig2_exp3_recovery")


def fig3_category_drop(per_cat: pd.DataFrame) -> None:
    def wide(col: str) -> pd.DataFrame:
        return per_cat.pivot(index="category", columns="model", values=col)[MODELS]
    drop, low, high = wide("drop"), wide("drop_ci_low"), wide("drop_ci_high")
    order = drop.mean(axis=1).sort_values().index                # largest mean drop at the top
    drop, low, high = drop.loc[order], low.loc[order], high.loc[order]
    fig, ax = plt.subplots(figsize=(ONE_COL, 8.0 * CM), layout="constrained")
    y = np.arange(len(drop))
    h = 0.26
    for i, model in enumerate(MODELS):
        ys = y + (1 - i) * h
        ax.barh(ys, drop[model], height=h, color=COLOR[model], edgecolor="white", linewidth=0.5,
                label=NAME[model])
        err = np.vstack([drop[model] - low[model], high[model] - drop[model]])
        ax.errorbar(drop[model], ys, xerr=err, fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.3,
                    capthick=0.6)
    ax.axvline(0, color=INK_MUTED, lw=0.8)
    ax.set_yticks(y, [category_label(c) for c in drop.index])
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("F1 drop, 2016\u201317 to 2024\u201326")
    fig.legend(loc="outside upper center", ncol=3, handlelength=1.2, columnspacing=0.9)
    save(fig, "fig3_category_drop")


# ---------------------------------------------------------------- tables

def tex_escape(text) -> str:
    return str(text).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")


def f3(v) -> str:
    """Three decimals, with a typeset minus sign for negative values."""
    v = round(float(v), 3)
    return f"$-${abs(v):.3f}" if v < 0 else f"{abs(v):.3f}"


def ci(v, lo, hi) -> str:
    return f"{f3(v)} [{f3(lo)}, {f3(hi)}]"


def write_table(name: str, csv: pd.DataFrame, tex_lines: list, environment: str) -> None:
    csv.to_csv(OUT / f"{name}.csv", index=False, encoding="utf-8-sig")
    header = [f"% {name}: generated by scripts/20_paper_figures_tables.py; do not edit by hand.",
              f"% \\input inside a {environment} environment; needs \\usepackage{{booktabs}}."]
    (OUT / f"{name}.tex").write_text("\n".join(header + tex_lines) + "\n", encoding="utf-8")
    print(f"Saved {name}.csv/.tex")


def share(v) -> str:
    """Share of bootstrap resamples; 0 of 1,000 is reported as below 0.001."""
    return r"$<$0.001" if v == 0 else f"{v:.3f}"


def tex_period(test_set: str) -> str:
    return PERIOD_LABEL[test_set].replace("-", "--")


def drop_cis(drops: pd.DataFrame) -> pd.DataFrame:
    """One row per model and test set: drop and its CI, from drop_comparison.csv."""
    parts = [drops.rename(columns={f"model_{s}": "model", f"drop_{s}": "drop", f"drop_{s}_ci_low": "lo",
                                   f"drop_{s}_ci_high": "hi"})[["model", "test_set", "drop", "lo", "hi"]]
             for s in ("a", "b")]
    allrows = pd.concat(parts)
    spread = allrows.groupby(["model", "test_set"])[["drop", "lo", "hi"]].agg(lambda s: s.max() - s.min())
    if (spread.to_numpy() > 1e-9).any():
        raise SystemExit("drop_comparison.csv gives different drop CIs for the same model and test set")
    return allrows.drop_duplicates(["model", "test_set"]).set_index(["model", "test_set"])


def table1(main: pd.DataFrame, drops: pd.DataFrame) -> None:
    main = main.set_index("test_set").loc[PERIODS]
    dci = drop_cis(drops)
    rows = []
    for t in PERIODS:
        for m in MODELS:
            p = PREFIX[m]
            row = {"test_set": PERIOD_LABEL[t], "model": NAME[m], "macro_f1": main.at[t, f"{p}_macro_f1"],
                   "macro_f1_ci_low": main.at[t, f"{p}_macro_f1_ci_low"],
                   "macro_f1_ci_high": main.at[t, f"{p}_macro_f1_ci_high"], "accuracy": main.at[t, f"{p}_accuracy"]}
            if t == "test_2016_2017":
                row.update(drop=np.nan, drop_ci_low=np.nan, drop_ci_high=np.nan)
            else:
                d = dci.loc[(m, t)]
                if abs(d["drop"] - main.at[t, f"{p}_macro_f1_drop"]) > 5e-4:
                    raise SystemExit(f"{m} {t}: drop differs between main_results and drop_comparison")
                row.update(drop=d["drop"], drop_ci_low=d["lo"], drop_ci_high=d["hi"])
            rows.append(row)
    csv = pd.DataFrame(rows)
    # Six CI columns: \footnotesize and narrower column gaps keep it inside \textwidth.
    tex = [r"\footnotesize", r"\setlength{\tabcolsep}{3.5pt}",
           r"\begin{tabular}{l" + "cc" * len(MODELS) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{NAME[m]}}}" for m in MODELS) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(MODELS))),
           "Test period & " + " & ".join(["Macro-F1 [95\\% CI] & Drop [95\\% CI]"] * len(MODELS)) + r" \\",
           r"\midrule"]
    for t in PERIODS:
        cells = []
        for m in MODELS:
            r = csv[(csv.test_set == PERIOD_LABEL[t]) & (csv.model == NAME[m])].iloc[0]
            cells.append(ci(r.macro_f1, r.macro_f1_ci_low, r.macro_f1_ci_high))
            cells.append("---" if np.isnan(r["drop"]) else ci(r["drop"], r.drop_ci_low, r.drop_ci_high))
        tex.append(f"{tex_period(t)} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("table1_main_results", csv, tex, "table* (two-column)")


def table2(drops: pd.DataFrame) -> None:
    csv = pd.DataFrame({
        "model_a": drops.model_a.map(NAME), "model_b": drops.model_b.map(NAME),
        "test_set": drops.test_set.map(PERIOD_LABEL),
        "drop_a": drops.drop_a, "drop_b": drops.drop_b, "diff_a_minus_b": drops.diff_a_minus_b,
        "diff_ci_low": drops.diff_ci_low, "diff_ci_high": drops.diff_ci_high,
        "share_resamples_diff_le_0": drops.share_resamples_diff_le_0,
    })
    # One header row per model pair keeps the table one column wide.
    tex = [r"\begin{tabular}{lcc}", r"\toprule",
           r"Test period & Drop A $-$ drop B [95\% CI] & Share $\le 0$ \\"]
    for (a, b), g in csv.groupby([csv.model_a, csv.model_b], sort=False):
        tex += [r"\midrule", rf"\multicolumn{{3}}{{l}}{{\emph{{A = {tex_escape(a)}, B = {tex_escape(b)}}}}} \\"]
        for r in g.itertuples():
            tex.append(f"{r.test_set.replace('-', '--')} & {ci(r.diff_a_minus_b, r.diff_ci_low, r.diff_ci_high)}"
                       f" & {share(r.share_resamples_diff_le_0)}" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("table2_drop_comparison", csv, tex, "table (one-column)")


def table3(agree: pd.DataFrame) -> None:
    names = {"labeler1 vs labeler2": "Annotator 1 vs. annotator 2",
             "labeler1 vs source": "Annotator 1 vs. source label",
             "labeler2 vs source": "Annotator 2 vs. source label"}
    csv = agree.assign(comparison=agree.comparison.map(names))
    if csv.comparison.isna().any():
        raise SystemExit("labeling_agreement.csv has an unexpected comparison")
    # A1/A2 (define in the caption) keep the table one column wide.
    short = {"Annotator 1 vs. annotator 2": r"A1 vs.\ A2", "Annotator 1 vs. source label": r"A1 vs.\ source",
             "Annotator 2 vs. source label": r"A2 vs.\ source"}
    tex = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{lccc}", r"\toprule",
           r"Comparison & $n$ & Agreement & Cohen's $\kappa$ [95\% CI] \\", r"\midrule"]
    for r in csv.itertuples():
        tex.append(f"{short[r.comparison]} & {r.n} & {f3(r.agreement)} & "
                   f"{ci(r.kappa, r.kappa_ci_low, r.kappa_ci_high)}" + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("table3_labeling_agreement", csv, tex, "table (one-column)")


def table4(scores: pd.DataFrame) -> None:
    settings = [("source", "all", "Source labels"), ("consensus", "labelers agree", "Annotator labels"),
                ("source", "labelers agree", "Source labels")]
    csv = scores.assign(model=scores.model.map(NAME),
                        gold=scores.gold.map({"source": "source label", "consensus": "annotator consensus"}),
                        subset=scores.subset.map({"all": "all 400", "labelers agree": "both annotators agree"}))
    n = {(g, s): int(scores[(scores.gold == g) & (scores.subset == s)].n.iloc[0]) for g, s, _ in settings}
    tex = [r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l" + "cc" * len(settings) + "}", r"\toprule",
           " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{lab}, $n={n[(g, s)]}$}}" for g, s, lab in settings) + r" \\",
           " ".join(rf"\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(settings))),
           "Model & " + " & ".join(["Acc. & Macro-F1 [95\\% CI]"] * len(settings)) + r" \\", r"\midrule"]
    for m in MODELS:
        cells = []
        for g, s, _ in settings:
            r = scores[(scores.model == m) & (scores.gold == g) & (scores.subset == s)].iloc[0]
            cells += [f3(r.accuracy), ci(r.macro_f1, r.macro_f1_ci_low, r.macro_f1_ci_high)]
        tex.append(f"{tex_escape(NAME[m])} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("table4_labeled_sample_scores", csv, tex, "table* (two-column)")


def table5(sizes: pd.DataFrame) -> None:
    sizes = sizes.set_index("category")
    for name in ("test_2024_2026", "adapt_pool"):
        counts = pd.read_csv(SPLIT_DIR / f"{name}.csv", usecols=["category"], encoding="utf-8-sig")["category"].value_counts()
        sizes[name] = counts.reindex(CATEGORIES)
        sizes.loc["All", name] = counts.sum()
    if sizes.loc[CATEGORIES].sum().ne(sizes.loc["All"]).any():
        raise SystemExit("split sizes: the All row is not the sum of the categories")
    sizes = sizes.astype(int).loc[CATEGORIES + ["All"]]
    csv = sizes.reset_index()
    cols = ["train", "val", "test_2016_2017", "test_2018", "test_2019", "test_2020", "test_2024_2026", "adapt_pool"]
    tex = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
           r" & \multicolumn{2}{c}{2016--17} & \multicolumn{4}{c}{Test} & \multicolumn{2}{c}{2024--26} \\",
           r"\cmidrule(lr){2-3} \cmidrule(lr){4-7} \cmidrule(lr){8-9}",
           r"Category & Train & Val & 2016--17 & 2018 & 2019 & 2020 & Test & Adapt pool \\", r"\midrule"]
    for c in CATEGORIES + ["All"]:
        if c == "All":
            tex.append(r"\midrule")
        tex.append(f"{tex_escape(category_label(c))} & " + " & ".join(f"{sizes.at[c, k]:,}" for k in cols) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}"]
    write_table("table5_split_sizes", csv, tex, "table* (two-column)")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    main_results, drops = read("main_results.csv"), read("drop_comparison.csv")
    fig1_over_time(main_results)
    fig2_recovery(read("exp3_summary.csv"))
    fig3_category_drop(read("per_category_drop_ci.csv"))
    table1(main_results, drops)
    table2(drops)
    table3(read("labeling_agreement.csv"))
    table4(read("labeled_sample_scores.csv"))
    table5(read("split_sizes.csv"))


if __name__ == "__main__":
    main()
