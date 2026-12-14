"""Figures for the 4-page report (report/figures/*.pdf), drawn at IEEE column width from the saved results.

Each analysis script calls make(<name>) at its end, so running the analysis also writes its report figure:
    selection_curve.py -> selection_curve.pdf     screen_glasso.py -> screen_test.pdf
    interpret.py       -> measures.pdf            plot_feature_growth.py -> data_vs_measures.pdf
                                                   (also uses learning_curve.py's results/learning_curve_ridge_raw.csv)
To redraw all four at once from the saved results:
    python scripts/report_figures.py
Needs results/selection_curve.csv, results/screen_glasso.csv, results/oof_patterns_groups.csv,
results/ridge_raw/inner_scores.csv.
"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps

OUT = ROOT / "report" / "figures"
COL = 3.45  # IEEE column width (inches)


def style():
    ps.apply()
    plt.rcParams.update({"font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7, "xtick.labelsize": 6.5,
                         "ytick.labelsize": 6.5, "legend.fontsize": 6.2, "pdf.fonttype": 42})


def selection_curve():
    c = pd.read_csv(ROOT / "results" / "selection_curve.csv")
    ref = pd.read_csv(ROOT / "results" / "ridge_raw" / "inner_scores.csv").groupby("outer_fold")["mean_mae"].min()
    fig, ax = plt.subplots(figsize=(COL, 2.1))
    ax.axhline(ref.mean(), color="#666666", lw=0.9, ls="--")
    ax.text(10, ref.mean() - 0.06, f"ridge, all 4290 features ({ref.mean():.2f})", color="#666666", fontsize=6,
            va="top")
    names = {"corr_ridge": "Correlation filter", "mi_ridge": "Mutual information", "perm_ridge": "RF permutation",
             "glasso_ridge": "Group lasso (whole measures)"}
    for name, label in names.items():
        d = c[c.pipeline == name].sort_values("n_features")
        ax.plot(d.n_features, d.mae, marker="o", ms=2.5, lw=1.4, color=ps.METHOD_COLORS[name], label=label)
    ax.set_ylim(bottom=ref.mean() - 0.35)
    ax.set_xscale("log")
    ax.set_xlabel("Number of features kept (log scale)")
    ax.set_ylabel("Inner-CV MAE (years)")
    ax.legend(loc="upper right", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "selection_curve.pdf")


def screen_test():
    d = pd.read_csv(ROOT / "results" / "screen_glasso.csv")
    fig, ax = plt.subplots(figsize=(COL, 2.0))
    spec = [("ridge_raw", "Ridge, all features", "#666666", "--"),
            ("corr_ridge", "Correlation filter + ridge", ps.PALETTE[0], "-"),
            ("screen_glasso", "Feature-level screen + group lasso", ps.PALETTE[7], "-"),
            ("group_screen", "Measure-level screen + group lasso", ps.PALETTE[3], "-")]
    for name, label, color, ls in spec:
        s = d[d.pipeline == name].sort_values("n_features")
        ax.plot(s.n_features / 1000, s.mae, marker="o", ms=2.5, lw=1.4, color=color, ls=ls, label=label)
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(plt.NullLocator())
    ax.set_xticks([4.29, 21.45, 72.93], ["4.3k (real)", "21k", "73k"])
    ax.set_xlabel("Total features (real + simulated noise measures)")
    ax.set_ylabel("MAE (years, nested CV)")
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "screen_test.pdf")


def group_importance(n=12):
    g = pd.read_csv(ROOT / "results" / "oof_patterns_groups.csv", index_col=0)
    # scale-free ranking as in interpret.py: mean |corr(feature, OOF prediction)| per measure (ridge_raw)
    sys.path.insert(0, str(ROOT))
    from src.data import feature_table, load_dataset
    X, y, ids = load_dataset()
    p = pd.read_csv(ROOT / "results" / "ridge_raw" / "predictions.csv").set_index("participant_id")
    yhat = p.loc[ids.astype(str).tolist(), "pred"].to_numpy()
    r = X.corrwith(pd.Series(yhat)).abs()
    ft = feature_table(X.columns)
    diag = r[ft.is_diag.to_numpy()].groupby(ft.group[ft.is_diag].to_numpy()).mean()
    off = r[~ft.is_diag.to_numpy()].groupby(ft.group[~ft.is_diag].to_numpy()).mean()
    order = r.groupby(ft.group.to_numpy()).mean().sort_values(ascending=False).index[:n][::-1]
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    yy = np.arange(len(order))
    ax.barh(yy + 0.19, diag[order], height=0.36, color=ps.PALETTE[0], label="diagonal entries")
    ax.barh(yy - 0.19, off[order], height=0.36, color="#9a9a9a", label="off-diagonal entries")
    ax.set_yticks(yy, [o.replace("_", " ") for o in order])
    ax.set_xlabel("Mean |corr(feature, out-of-fold prediction)|")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.35, 1.0), ncol=2, frameon=False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "measures.pdf")


def data_vs_measures():
    """(a) learning curve of ridge_raw: MAE vs number of training participants (learning_curve.py, 3 random
    subsets per size in each outer fold); (b) MAE vs number of real measures used (measure_subsets.py, 20 random
    subsets of the 78 per size, each evaluated with the full nested CV; dots = individual draws)."""
    lc = pd.read_csv(ROOT / "results" / "learning_curve_ridge_raw.csv")
    g = lc.groupby("fraction").agg(n=("n_train", "mean"), mae=("mae", "mean"), sd=("mae", "std"),
                                   dummy=("mae_dummy", "mean"))
    ms = pd.read_csv(ROOT / "results" / "measure_subsets.csv")  # measure_subsets.py: 20 draws per size
    fg = ms.groupby("n_measures").mae.agg(["mean", "std"]).fillna(0)
    fig, (a, b) = plt.subplots(1, 2, figsize=(COL, 1.75), sharey=True)
    a.errorbar(g.n, g.mae, yerr=g.sd, color=ps.PALETTE[0], marker="o", ms=2.5, lw=1.4, capsize=2)
    a.set_xlabel("Training participants")
    a.set_ylabel("MAE (years)")
    a.set_title("(a) more participants", loc="left")
    b.scatter(ms.n_measures, ms.mae, s=3, color=ps.PALETTE[0], alpha=0.3, lw=0, zorder=1)  # individual draws
    b.errorbar(fg.index, fg["mean"], yerr=fg["std"], color=ps.PALETTE[0], marker="o", ms=2.5, lw=1.4, capsize=2,
               zorder=2)
    b.set_xlabel("Measures used (of 78)")
    b.set_title("(b) more measures", loc="left")
    b.set_xticks([5, 20, 40, 78])
    for ax in (a, b):
        ax.axhline(g.dummy.mean(), color="#666666", lw=0.8, ls="--")
    a.text(g.n.min(), g.dummy.mean() - 0.15, "mean-age guess", fontsize=5.5, color="#666666", va="top")
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "data_vs_measures.pdf")


MAKERS = {"selection_curve": lambda: selection_curve(), "screen_test": lambda: screen_test(),
          "measures": lambda: group_importance(), "data_vs_measures": lambda: data_vs_measures()}


def make(name):
    """Draw one report figure (called at the end of the analysis script that produced its data)."""
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    MAKERS[name]()
    print(f"report figure written: report/figures/{name}.pdf")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    selection_curve()
    screen_test()
    group_importance()
    data_vs_measures()
    print("written:", sorted(p.name for p in OUT.iterdir()))
