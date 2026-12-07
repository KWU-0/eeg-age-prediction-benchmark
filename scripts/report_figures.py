"""Figures for the 4-page report (report/figures/*.pdf), drawn at IEEE column width from the saved results.

    python scripts/report_figures.py
Needs results/selection_curve.csv, results/screen_glasso.csv, results/oof_patterns_groups.csv,
results/ridge_raw/inner_scores.csv (and figures/scalp_maps.pdf from scalp_maps.py, copied as is).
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


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    style()
    selection_curve()
    screen_test()
    group_importance()
    shutil.copy(ROOT / "figures" / "scalp_maps.pdf", OUT / "scalp_maps.pdf")
    print("written:", sorted(p.name for p in OUT.iterdir()))
