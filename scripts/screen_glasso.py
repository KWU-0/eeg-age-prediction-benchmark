"""Test of the recommended large-scale pipeline: correlation screen -> group lasso -> ridge.

Recommendation to the lab (README, "Feature selection"): at ~15 million features, first keep the features most
correlated with age (fast, chunked), then let the group lasso choose whole EEG measures among the survivors,
then fit ridge on them. This script measures whether that actually works, on a simulated bigger embedding:
the 4290 real features plus m pure-noise features organised in groups of 55 like real measures
("noise0_emb0" ... ), for m = 0, 4 x 4290 and 16 x 4290 (up to ~73,000 features).

Compared under the shared nested CV (same splits as everything else):
  ridge_raw        ridge on everything (no selection)
  corr_ridge       correlation filter (k tuned), then ridge
  screen_glasso    FEATURE-level correlation screen (keep 3000 features) -> group lasso -> ridge on kept groups
  group_screen     GROUP-level screen (keep the 60 measures with the highest mean |corr|) -> group lasso -> ridge
Finding: the feature-level screen fails. A noise measure often survives with only 1-2 of its 55 features, a real
measure with dozens; the group lasso penalty grows with sqrt(group size), so the small noise fragments are
penalised less and win. Screening whole measures (equal sizes) avoids this.
Reported per noise level: MAE, how many REAL vs NOISE measures the selection keeps (outer refits), and the time
of the selection step.

    python scripts/screen_glasso.py [pipelines...]   -> results/screen_glasso.csv, figures/screen_glasso.png
    python scripts/screen_glasso.py --plot-only      (redraw the figure from the saved CSV)
    (with names, only those pipelines are run and merged into the existing CSV)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data import feature_table, load_dataset
from src.evaluate import run_nested_cv
from src.selection import CorrelationSelector, abs_correlation, group_lasso_path
from src.splits import load_splits

RATIOS = (0.3, 0.1, 0.05, 0.02, 0.01, 0.005)
_PATHS = {}


class ScreenGroupLasso(SelectorMixin, BaseEstimator):
    """Keep the k_screen features most correlated with age, run the group lasso on them only (groups read from the
    column names), keep every group with a non-zero weight. Returns a mask over ALL input features."""

    def __init__(self, k_screen=3000, alpha_ratio=0.02):
        self.k_screen = k_screen
        self.alpha_ratio = alpha_ratio

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        groups = feature_table(X.columns)["group"].to_numpy()
        Xv, yv = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        key = (Xv.shape, float(Xv[:, :50].sum()), float(yv.sum()), self.k_screen)   # cheap cache key
        if key not in _PATHS:
            keep = np.sort(np.argsort(-abs_correlation(Xv, yv), kind="stable")[: self.k_screen])
            path, _ = group_lasso_path(Xv[:, keep], yv, groups[keep], RATIOS)
            _PATHS[key] = (keep, path)
        keep, path = _PATHS[key]
        w = path[self.alpha_ratio][0]
        kept_groups = set(groups[keep][w != 0]) or {groups[keep][np.argmax(np.abs(w))]}
        self.groups_ = sorted(kept_groups)
        self.support_ = np.isin(groups, self.groups_)
        return self

    def _get_support_mask(self):
        return self.support_


class GroupScreenGroupLasso(SelectorMixin, BaseEstimator):
    """Keep the n_groups measures whose features have the highest MEAN |correlation| with age (whole measures,
    O(n p), chunkable), run the group lasso on those complete measures, keep groups with a non-zero weight."""

    def __init__(self, n_groups=60, alpha_ratio=0.02):
        self.n_groups = n_groups
        self.alpha_ratio = alpha_ratio

    def fit(self, X, y):
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        groups = feature_table(X.columns)["group"].to_numpy()
        Xv, yv = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        key = ("group", Xv.shape, float(Xv[:, :50].sum()), float(yv.sum()), self.n_groups)
        if key not in _PATHS:
            score = pd.Series(abs_correlation(Xv, yv)).groupby(groups).mean()
            top = set(score.sort_values(ascending=False).index[: self.n_groups])
            keep = np.where(np.isin(groups, list(top)))[0]
            path, _ = group_lasso_path(Xv[:, keep], yv, groups[keep], RATIOS)
            _PATHS[key] = (keep, path)
        keep, path = _PATHS[key]
        w = path[self.alpha_ratio][0]
        kept_groups = set(groups[keep][w != 0]) or {groups[keep][np.argmax(np.abs(w))]}
        self.groups_ = sorted(kept_groups)
        self.support_ = np.isin(groups, self.groups_)
        return self

    def _get_support_mask(self):
        return self.support_


ALPHAS = [10.0, 100.0, 1000.0]
PIPELINES = {
    "ridge_raw": (Pipeline([("model", Ridge())]), {"model__alpha": ALPHAS}),
    "corr_ridge": (Pipeline([("select", CorrelationSelector()), ("model", Ridge())]),
                   {"select__k": [500, 1000, 2000, 4290], "model__alpha": ALPHAS}),
    "screen_glasso": (Pipeline([("select", ScreenGroupLasso()), ("model", Ridge())]),
                      {"select__alpha_ratio": list(RATIOS), "model__alpha": ALPHAS}),
    "group_screen": (Pipeline([("select", GroupScreenGroupLasso()), ("model", Ridge())]),
                     {"select__alpha_ratio": list(RATIOS), "model__alpha": ALPHAS}),
}


def plot(out):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import NullLocator
    import plot_style as ps
    ps.apply()
    colors = {"ridge_raw": "#666666", "corr_ridge": ps.PALETTE[0], "screen_glasso": ps.PALETTE[7],
              "group_screen": ps.PALETTE[3]}
    labels = {"ridge_raw": "Ridge, all features (no selection)", "corr_ridge": "Correlation filter + ridge",
              "screen_glasso": "Feature-level screen + group lasso + ridge",
              "group_screen": "Measure-level screen + group lasso + ridge"}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for name in ["ridge_raw", "corr_ridge", "screen_glasso", "group_screen"]:
        d = out[out.pipeline == name].sort_values("n_features")
        ax.plot(d.n_features / 1000, d.mae, marker="o", ms=5, lw=2, color=colors[name], label=labels[name],
                ls="--" if name == "ridge_raw" else "-")
    ax.set_xscale("log")
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([4.29, 21.45, 72.93], ["4.3k (real only)", "21k", "73k"])
    ax.set_xlabel("Total features (4290 real + simulated noise measures)")
    ax.set_ylabel("MAE (years, nested CV)")
    ax.set_title("Recommended pipeline on a growing, mostly uninformative embedding", loc="left", fontsize=9.5)
    ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "screen_glasso.png")
    from report_figures import make
    make("screen_test")                           # the same data, at the report's column width


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        plot(pd.read_csv(ROOT / "results" / "screen_glasso.csv"))
        sys.exit()
    only = sys.argv[1:]
    X, y, ids = load_dataset()
    folds = load_splits(ids)
    real_groups = set(feature_table(X.columns)["group"])
    stds = X.std().to_numpy()
    rng = np.random.default_rng(0)
    rows = []
    for mult in [0, 4, 16]:
        m = mult * X.shape[1]
        noise = pd.DataFrame(rng.normal(size=(len(X), m)) * rng.choice(stds, m),
                             columns=[f"noise{i // 55}_emb{i % 55}" for i in range(m)])
        Xn = pd.concat([X, noise], axis=1)
        _PATHS.clear()
        for name, (pipe, grid) in PIPELINES.items():
            if only and name not in only:
                continue
            r = run_nested_cv(name, pipe, grid, Xn, y, ids, folds, time_budget_min=120, on_over_budget="warn",
                              save=False, verbose=False)
            f = r["folds"]
            row = {"pipeline": name, "noise_multiple": mult, "n_features": Xn.shape[1], "mae": f.mae.mean(),
                   "mae_sd": f.mae.std(), "n_kept": f.n_selected.median() if f.n_selected.notna().any() else Xn.shape[1],
                   "select_time_s": np.mean([json.loads(t).get("select", 0.0) for t in f.refit_step_times_s]),
                   "total_time_min": f.time_s.sum() / 60}
            sel = [s for s in r["selected"].values() if s]
            if sel:
                kept_groups = [set(c.rsplit("_emb", 1)[0] for c in s) for s in sel]
                row["real_groups_kept"] = np.mean([len(g & real_groups) for g in kept_groups])
                row["noise_groups_kept"] = np.mean([len(g - real_groups) for g in kept_groups])
                row["noise_share_of_kept_features"] = np.mean([np.mean([not c.split("_emb")[0] in real_groups
                                                                        for c in s]) for s in sel])
            rows.append(row)
            print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)
        del Xn, noise
    out = pd.DataFrame(rows)
    csv = ROOT / "results" / "screen_glasso.csv"
    if only and csv.exists():
        old = pd.read_csv(csv)
        out = pd.concat([old[~old.pipeline.isin(out.pipeline)], out], ignore_index=True)
    out.to_csv(csv, index=False)

    plot(out)
    print(out.round(3).to_string(index=False))
