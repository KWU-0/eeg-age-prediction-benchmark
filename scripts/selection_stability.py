"""How stable is each selection method? (feature selection, objective 1)

A selection is only interpretable if it is reproducible. For every selector, the ranking is computed on each of
the 5 outer training sets; we then measure how much the top-k sets overlap between folds:
mean pairwise Jaccard index |A n B| / |A u B| (1 = same features every fold; chance = k / (2p - k)).
Also at the level of feature GROUPS (EEG measures): Jaccard of the sets of groups that the top-k features
come from. Group lasso selects groups directly: its row uses the penalty giving closest to k features.

    python scripts/selection_stability.py   -> results/selection_stability.csv, figures/selection_stability.png
"""
import itertools
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd

from src.data import feature_table, load_dataset
from src.fast_perm import CVPermutationSelector, forest_permutation_importance
from src.selection import _ALPHA_RATIOS, MutualInfoSelector, abs_correlation, group_lasso_path
from src.splits import load_splits

KS = [10, 50, 200, 1000]


def jaccard_mean(sets):
    return float(np.mean([len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2)]))


def baseline_scores(X, y):
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=42)
    rf = RandomForestRegressor(100, n_jobs=-1, random_state=42).fit(Xa, ya)
    return forest_permutation_importance(rf, Xb, yb, n_repeats=5, random_state=42)


if __name__ == "__main__":
    X, y, ids = load_dataset()
    folds = load_splits(ids)
    groups = feature_table(X.columns)["group"].to_numpy()
    Xv, yv = X.to_numpy(), y.to_numpy()
    p = Xv.shape[1]
    rankers = {
        "correlation filter": lambda X, y: abs_correlation(X, y),
        "mutual information filter": lambda X, y: MutualInfoSelector().fit(X, y).scores_,
        "RF permutation filter (5-fold CV)": lambda X, y: CVPermutationSelector().fit(X, y).importances_,
        "paper baseline ranking (1 hold-out)": baseline_scores,
    }
    rows = []
    for name, fn in rankers.items():
        scores = [fn(Xv[f["train"]], yv[f["train"]]) for f in folds]
        for k in KS:
            tops = [set(np.argsort(-s, kind="stable")[:k]) for s in scores]
            rows.append({"method": name, "k": k, "jaccard_features": jaccard_mean(tops),
                         "jaccard_groups": jaccard_mean([set(groups[list(t)]) for t in tops]),
                         "chance_features": k / (2 * p - k)})
        print(name, "done", flush=True)

    # group lasso: selected groups at each penalty
    paths = [group_lasso_path(Xv[f["train"]], yv[f["train"]], groups, _ALPHA_RATIOS)[0] for f in folds]
    for k in KS:
        best = None
        for r in _ALPHA_RATIOS:
            gsets = [{g for g in np.unique(groups) if np.any(path[r][0][groups == g] != 0)} for path in paths]
            nfeat = np.mean([np.isin(groups, list(s)).sum() for s in gsets])
            if best is None or abs(np.log(max(nfeat, 1) / k)) < abs(np.log(max(best[1], 1) / k)):
                best = (gsets, nfeat, r)
        gsets, nfeat, r = best
        fsets = [set(np.where(np.isin(groups, list(s)))[0]) for s in gsets]
        rows.append({"method": "group lasso", "k": k, "jaccard_features": jaccard_mean(fsets),
                     "jaccard_groups": jaccard_mean(gsets), "chance_features": k / (2 * p - k),
                     "note": f"penalty ratio {r}: {nfeat:.0f} features on average"})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "selection_stability.csv", index=False)
    print(out.round(3).to_string(index=False))

    import matplotlib.pyplot as plt
    import plot_style as ps
    ps.apply()
    colors = {"correlation filter": ps.PALETTE[0], "mutual information filter": ps.PALETTE[1],
              "RF permutation filter (5-fold CV)": ps.PALETTE[2], "group lasso": ps.PALETTE[3],
              "paper baseline ranking (1 hold-out)": ps.PALETTE[7]}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3), sharey=True)
    for name, d in out.groupby("method", sort=False):
        axes[0].plot(d.k, d.jaccard_features, marker="o", ms=4, lw=2, color=colors[name], label=name)
        axes[1].plot(d.k, d.jaccard_groups, marker="o", ms=4, lw=2, color=colors[name])
    ch = out.drop_duplicates("k")
    axes[0].plot(ch.k, ch.chance_features, color="#666666", ls="--", lw=1, label="chance")
    for ax, t in zip(axes, ["A. Same features across folds", "B. Same feature groups across folds"]):
        ax.set_xscale("log"); ax.set_xlabel("Number of features kept (log)"); ax.set_title(t, loc="left", fontsize=9.5)
        ax.set_ylim(0, 1.02)
    axes[0].set_ylabel("Mean pairwise Jaccard (5 outer folds)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.14, 1, 1))
    fig.savefig(ROOT / "figures" / "selection_stability.png")
