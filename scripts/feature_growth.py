"""Simulated embedding growth: does feature selection become necessary as the lab adds features?

A) Real-feature growth: ridge_raw on random subsets of n_groups feature groups (3 draws each).
B) Uninformative growth: append m pure-noise features (Gaussian, per-column std drawn from the real
   columns' stds) to all 4290 real features; compare ridge_raw (no selection) with a univariate filter
   (|corr| with age, k tuned in the inner loop) + ridge, and with PLS.
Everything runs through run_nested_cv on the shared splits (save=False). Ridge alpha grid is reduced
(on 606 participants ridge_raw picks alpha ~ 30-300).
Output: results/feature_growth.csv
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data import feature_table, load_dataset
from src.selection import CorrelationSelector
from src.evaluate import run_nested_cv
from src.splits import load_splits

X, y, ids = load_dataset()
folds = load_splits(ids)
groups = feature_table(X.columns)["group"].to_numpy()
ALPHAS = [1.0, 100.0, 1000.0, 1e4]
ridge = (Pipeline([("model", Ridge())]), {"model__alpha": ALPHAS})
rows = []


def run(tag, Xmat, pipe, grid, **info):
    r = run_nested_cv(tag, pipe, grid, Xmat, y, ids, folds, time_budget_min=60, on_over_budget="warn",
                      save=False, verbose=False)
    f = r["folds"]
    rows.append({"pipeline": tag, **info, "n_features": Xmat.shape[1], "mae": f.mae.mean(), "mae_sd": f.mae.std(),
                 "fit_time_s": f.time_s.sum()})
    print(rows[-1], flush=True)


# A) real-feature growth
rng = np.random.default_rng(0)
uniq = np.unique(groups)
for n_groups in [5, 10, 20, 40, 78]:
    for draw in range(1 if n_groups == 78 else 3):
        keep = rng.choice(uniq, n_groups, replace=False)
        run("ridge_raw", X.loc[:, np.isin(groups, keep)], *ridge, experiment="real_groups", n_groups=n_groups, draw=draw)

# B) uninformative growth
stds = X.std().to_numpy()
kbest = (Pipeline([("select", CorrelationSelector()), ("model", Ridge())]),
         {"select__k": [100, 500, 1000, 2000, 4290, "all"], "model__alpha": ALPHAS})
pls = (Pipeline([("model", PLSRegression(scale=False, max_iter=1000))]), {"model__n_components": [2, 5, 8, 12, 20]})
for mult in [0, 1, 4]:
    m = mult * X.shape[1]
    noise = pd.DataFrame(rng.normal(size=(len(X), m)) * rng.choice(stds, m),
                         columns=[f"noise{i // 55}_emb{i % 55}" for i in range(m)])
    Xn = pd.concat([X, noise], axis=1)
    for tag, (pipe, grid) in {"ridge_raw": ridge, "kbest_ridge": kbest, "pls": pls}.items():
        run(tag, Xn, pipe, grid, experiment="added_noise", noise_multiple=mult)

pd.DataFrame(rows).to_csv(ROOT / "results" / "feature_growth.csv", index=False)
