"""Reversibility and interpretation (objective 2), generic over pipelines.

For each pipeline and outer fold, the configuration chosen by the nested CV (results/<NAME>/folds.csv) is refit
on the outer training set, then:
1. Linear probe: w_j = f(e_j) - f(0), b = f(0)  ->  one weight per ORIGINAL feature, whatever the steps
   (scaling, selection, PCA, PLS, linear model): this is the "inverse transform" of the whole pipeline.
2. Reversibility test: R^2 between the pipeline's test predictions and b + X_test w. = 1 means the pipeline is
   exactly linear, so w describes it completely (reversible). < 1: nonlinear, w is only a rough local summary.
3. Stability of w across the 5 outer folds (mean pairwise Pearson r), per feature and per feature group.
Then, from the out-of-fold predictions of every pipeline (results/<NAME>/predictions.csv):
4. Cross-validated Haufe pattern (Haufe et al. 2014): a_j = cov(x_j, yhat_oof) / var(yhat_oof), i.e. which
   features the predictions co-vary with. Unlike weights, patterns are what can be read physiologically.
   We use out-of-fold predictions: training-set patterns of a model that fits the training ages (almost)
   perfectly would just reproduce the plain feature-age correlations.

    python scripts/interpret.py [pipelines...]
Outputs: results/interpretation_summary.csv, results/interpret/*.npy, results/oof_patterns_groups.csv,
figures/interpret_groups.png, figures/interpret_matrix.png, figures/interpretability_vs_performance.png
"""
import itertools
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from sklearn.base import clone

from src.data import feature_table, load_dataset
from src.evaluate import params_from_json
from src.splits import load_splits

RESULTS = ROOT / "results"
OUT = RESULTS / "interpret"
DEFAULT = ["pls", "ridge_raw", "ridge_all", "structured_ridge", "elasticnet", "pca_ridge", "corr_ridge",
           "glasso", "glasso_ridge", "svr_rbf", "pls_boost"]
MODULES = {"ridge_all": "ridge", "structured_ridge": "structured", "svr_rbf": "svr", "pca_ridge": "pca_ridge"}


def module_for(name):
    return importlib.import_module(f"src.pipelines.{MODULES.get(name, name)}")


def linear_probe(model, columns):
    p = len(columns)
    b = float(np.ravel(model.predict(pd.DataFrame(np.zeros((1, p)), columns=columns)))[0])
    return np.ravel(model.predict(pd.DataFrame(np.eye(p), columns=columns))) - b, b


def mean_pairwise_r(vs):
    vs = [v for v in vs if np.std(v) > 0]
    return float(np.mean([np.corrcoef(a, b)[0, 1] for a, b in itertools.combinations(vs, 2)])) if len(vs) > 1 else np.nan


def pattern(X, v):
    Xc, vc = X - X.mean(0), v - v.mean()
    return Xc.T @ vc / (len(v) - 1) / v.var(ddof=1)


def analyse(name, X, y, ids, folds, groups):
    fold_info = pd.read_csv(RESULTS / name / "folds.csv").set_index("outer_fold")
    m = module_for(name)
    W, lin_r2 = [], []
    for f in folds:
        params = params_from_json(fold_info.loc[f["outer"], "best_params"])
        model = clone(m.build_pipeline()).set_params(**params).fit(X.iloc[f["train"]], y.iloc[f["train"]])
        w, b = linear_probe(model, X.columns)
        Xte = X.iloc[f["test"]]
        yhat = np.ravel(model.predict(Xte))
        lin = b + Xte.to_numpy() @ w
        lin_r2.append(1 - np.sum((yhat - lin) ** 2) / np.sum((yhat - yhat.mean()) ** 2))
        W.append(w)
    preds = pd.read_csv(RESULTS / name / "predictions.csv").set_index("participant_id")
    yhat_oof = preds.loc[ids.astype(str).tolist(), "pred"].to_numpy()
    a = pattern(X.to_numpy(), yhat_oof)
    univ = pattern(X.to_numpy(), y.to_numpy())
    OUT.mkdir(parents=True, exist_ok=True)
    np.save(OUT / f"{name}_weights.npy", np.array(W))
    np.save(OUT / f"{name}_oof_pattern.npy", a)
    gabs = lambda v: pd.Series(np.abs(v)).groupby(groups).mean().to_numpy()  # noqa: E731
    return {
        "pipeline": name, "mae": float(pd.read_csv(RESULTS / name / "folds.csv").mae.mean()),
        "linearity_r2": float(np.min(lin_r2)), "reversible": bool(np.min(lin_r2) > 0.999),
        "weights_stability": mean_pairwise_r(W),
        "group_weights_stability": mean_pairwise_r([gabs(w) for w in W]),
        "frac_nonzero_weights": float(np.mean([np.mean(np.abs(w) > 1e-10) for w in W])),
        "oof_pattern_vs_univariate_r": float(np.corrcoef(a, univ)[0, 1]),
    }, a


if __name__ == "__main__":
    names = sys.argv[1:] or [n for n in DEFAULT if (RESULTS / n / "folds.csv").exists()]
    X, y, ids = load_dataset()
    folds = load_splits(ids)
    ft = feature_table(X.columns)
    groups = ft["group"].to_numpy()
    rows, pats = [], {}
    for n in names:
        r, a = analyse(n, X, y, ids, folds, groups)
        rows.append(r)
        pats[n] = a
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    summ = pd.DataFrame(rows)
    summ.to_csv(RESULTS / "interpretation_summary.csv", index=False)

    # Group-level OOF patterns (mean |pattern| per group, each pipeline scaled to its max)
    univ = pattern(X.to_numpy(), y.to_numpy())
    G = pd.DataFrame({k: pd.Series(np.abs(v), index=X.columns).groupby(groups).mean()
                      for k, v in {"univariate_age": univ, **pats}.items()})
    G.to_csv(RESULTS / "oof_patterns_groups.csv")
    print("Spearman between group rankings:\n", G.corr("spearman").round(2))

    import matplotlib.pyplot as plt
    import plot_style as ps
    ps.apply()

    # Figure 1: top groups for the best pipeline, scale-free (|corr(feature, OOF prediction)| per group)
    best = summ.sort_values("mae").pipeline.iloc[0]
    preds = pd.read_csv(RESULTS / best / "predictions.csv").set_index("participant_id")
    yhat = preds.loc[ids.astype(str).tolist(), "pred"].to_numpy()
    r = X.apply(lambda c: np.corrcoef(c, yhat)[0, 1])
    sign_mean = r.groupby(groups).mean()
    absr = r.abs().groupby(groups).mean().sort_values(ascending=False)
    top = absr.head(20)[::-1]
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    ax.barh(range(len(top)), top.values, color=ps.PALETTE[0], height=0.7)
    ax.set_yticks(range(len(top)), top.index, fontsize=7.5)
    ax.set_xlabel(f"Mean |corr(feature, out-of-fold prediction)| within the group ({best})")
    ax.set_title("Which EEG measures the age predictions follow (top 20 of 78)", loc="left", fontsize=9.5)
    # No direction shown on purpose: entries are tangent-space covariance values (how a measure co-varies
    # across the spatial patterns), not the measure's average level, so a sign is not "higher/lower with age".
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "interpret_groups.png")

    # Figure 2: 10x10 matrix view (mean |corr| over groups for each matrix entry)
    M = r.abs().groupby([ft.i, ft.j]).mean()
    n = int(ft["n"].iloc[0])
    mat = np.full((n, n), np.nan)
    for (i, j), v in M.items():
        mat[i, j] = mat[j, i] = v
    fig, ax = plt.subplots(figsize=(4.2, 3.6))
    im = ax.imshow(mat, cmap="Blues", vmin=0)
    ax.set_xticks(range(n)); ax.set_yticks(range(n)); ax.grid(False)
    ax.set_xlabel("PCA spatial pattern j"); ax.set_ylabel("PCA spatial pattern i")
    ax.set_title("Age-relatedness per matrix entry\n(mean |corr| with OOF prediction, over 78 measures)",
                 loc="left", fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "interpret_matrix.png")
    diag = np.mean([mat[i, i] for i in range(n)])
    off = np.nanmean(mat[~np.eye(n, dtype=bool)])
    print(f"mean |corr| diagonal {diag:.3f} vs off-diagonal {off:.3f}")

    # Figure 3: interpretability vs performance
    LABEL_OFFSETS = {"ridge_raw": (-46, 5), "structured_ridge": (-80, -4), "glasso": (6, 4), "corr_ridge": (4, -13),
                     "pls": (6, 2), "glasso_ridge": (6, -10)}
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for _, row in summ.iterrows():
        filled = row.reversible
        ax.scatter(row.mae, row.weights_stability if filled else 0.0, s=60,
                   facecolor=ps.PALETTE[0] if filled else "white", edgecolor=ps.PALETTE[0] if filled else ps.PALETTE[7],
                   lw=1.5, zorder=3)
        dx, dy = LABEL_OFFSETS.get(row.pipeline, (5, 3))
        ax.annotate(row.pipeline, (row.mae, row.weights_stability if filled else 0.0), fontsize=7,
                    xytext=(dx, dy), textcoords="offset points", color="#191919")
    ax.set_xlabel("MAE (years, nested CV) - lower is better")
    ax.set_ylabel("Stability of the weight map across folds\n(not reversible = 0)")
    ax.set_ylim(-0.08, 1.0)
    ax.set_title("Interpretability vs performance (filled = exactly reversible)", loc="left", fontsize=9.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "interpretability_vs_performance.png")
    from report_figures import make
    make("measures")                              # report version of the top-measures figure
