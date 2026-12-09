"""Error vs number of kept features, for every two-step selection pipeline (feature selection, objective 1).

Reads results/<NAME>/inner_scores.csv (saved by the harness: inner-CV MAE of every candidate in every outer fold).
For each number of kept features k: the best inner MAE over the other hyperparameters (e.g. ridge alpha), then
mean +- std over the 5 outer folds. Inner-CV scores, so the test folds are never involved.
Group lasso keeps whole groups: its x-value is the mean number of features kept at each penalty.
Reference: ridge on all features (ridge_raw), best alpha, same inner splits.

    python scripts/selection_curve.py            -> figures/selection_curve.png, results/selection_curve.csv
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import plot_style as ps

RESULTS = ROOT / "results"
P_ALL = 4290
PIPELINES = ["corr_ridge", "mi_ridge", "perm_ridge", "svr_rbf", "mi_svr", "glasso_ridge", "glasso"]


def k_value(v):
    return P_ALL if str(v) == "all" else float(v)


def curve(name):
    path = RESULTS / name / "inner_scores.csv"
    if not path.exists():
        return None
    d = pd.read_csv(path)
    if "param:select__k" in d:
        d["n_features"] = d["param:select__k"].map(k_value)
        per_fold = d.groupby(["outer_fold", "n_features"])["mean_mae"].min().reset_index()
    else:  # group lasso: features kept at each penalty, from the selection logged... recomputed per outer fold
        col = "param:select__alpha_ratio" if "param:select__alpha_ratio" in d else "param:model__alpha_ratio"
        counts = _glasso_counts()
        d["n_features"] = [counts[(f, r)] for f, r in zip(d.outer_fold, d[col])]
        per_fold = d.groupby(["outer_fold", col]).agg(mean_mae=("mean_mae", "min"),
                                                       n_features=("n_features", "first")).reset_index()
        per_fold = per_fold.rename(columns={col: "alpha_ratio"})
        g = per_fold.groupby("alpha_ratio").agg(n_features=("n_features", "mean"), mae=("mean_mae", "mean"),
                                                 sd=("mean_mae", "std")).reset_index()
        return g.sort_values("n_features").assign(pipeline=name)
    g = per_fold.groupby("n_features")["mean_mae"].agg(mae="mean", sd="std").reset_index()
    return g.assign(pipeline=name)


_COUNTS = {}


def _glasso_counts():
    """Number of features the group lasso keeps at each penalty, per outer training set."""
    if _COUNTS:
        return _COUNTS
    from src.data import feature_table, load_dataset
    from src.selection import _ALPHA_RATIOS, group_lasso_path
    from src.splits import load_splits
    X, y, ids = load_dataset()
    groups = feature_table(X.columns)["group"].to_numpy()
    for f in load_splits(ids):
        path, _ = group_lasso_path(X.to_numpy()[f["train"]], y.to_numpy()[f["train"]], groups, _ALPHA_RATIOS)
        for r, (w, _) in path.items():
            kept = {g for g in np.unique(groups) if np.any(w[groups == g] != 0)} or {None}
            _COUNTS[(f["outer"], r)] = int(np.isin(groups, list(kept)).sum()) or 55
    return _COUNTS


if __name__ == "__main__":
    ps.apply()
    curves = [c for c in (curve(n) for n in PIPELINES) if c is not None]
    allc = pd.concat(curves, ignore_index=True)
    allc.to_csv(RESULTS / "selection_curve.csv", index=False)
    ref = pd.read_csv(RESULTS / "ridge_raw" / "inner_scores.csv").groupby("outer_fold")["mean_mae"].min()

    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.axhspan(ref.mean() - ref.std(), ref.mean() + ref.std(), color="#e7e7e7", alpha=0.6, lw=0)
    ax.axhline(ref.mean(), color="#666666", lw=1, ls="--")
    ax.text(12, ref.mean() - 0.06, f"ridge, all 4290 features ({ref.mean():.2f})", color="#666666", fontsize=8,
            va="top")
    for c in curves:
        name = c.pipeline.iloc[0]
        ls = "--" if name in ("svr_rbf", "mi_svr", "glasso") else "-"
        ax.plot(c.n_features, c.mae, marker="o", ms=4, lw=2, ls=ls, color=ps.METHOD_COLORS[name],
                label=ps.METHOD_LABELS[name])
    ax.set_xscale("log")
    ax.set_xlabel("Number of features kept (log scale)")
    ax.set_ylabel("Inner-CV MAE (years)")
    ax.set_title("Error vs number of features kept (606 participants, mean over 5 outer folds)", loc="left",
                 fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper right", ncol=1)
    fig.tight_layout()
    (ROOT / "figures").mkdir(exist_ok=True)
    fig.savefig(ROOT / "figures" / "selection_curve.png")
    print(allc.round(3).to_string(index=False))
    from report_figures import make
    make("selection_curve")                       # the same data, at the report's column width
