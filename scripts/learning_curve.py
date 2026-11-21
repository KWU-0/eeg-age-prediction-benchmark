"""Learning curve: how does the error change with the number of training participants?

    python scripts/learning_curve.py ridge_raw                 # default fractions and repeats
    python scripts/learning_curve.py pls --repeats 5

For each outer fold of the shared splits, the pipeline is trained on random subsets of the outer-train
participants (fractions of it, several repeats each), with its hyperparameters tuned by 5-fold CV on
that subset only, and always evaluated on the full outer test fold.
If the error is still dropping at the largest size, more participants would likely help;
if it has flattened, the limit is the information in the embeddings, not the sample size.

Outputs: results/learning_curve_<NAME>.csv and figures/learning_curve_<NAME>.png
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold
from tqdm.auto import tqdm

from src.data import load_dataset
from src.evaluate import RESULTS_DIR
from src.splits import load_splits, target_strata

parser = argparse.ArgumentParser()
parser.add_argument("pipeline", help="module name in src/pipelines/, e.g. ridge_raw")
parser.add_argument("--fractions", type=float, nargs="+", default=[0.2, 0.35, 0.5, 0.7, 1.0])
parser.add_argument("--repeats", type=int, default=3, help="random subsets per fraction (not used at 1.0)")
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

module = importlib.import_module(f"src.pipelines.{args.pipeline}")
X, y, ids = load_dataset()
folds = load_splits(ids)
rng = np.random.default_rng(args.seed)


def fit_predict(X_tr, y_tr, X_te):
    if module.PARAM_GRID:
        model = GridSearchCV(module.build_pipeline(), module.PARAM_GRID, scoring="neg_mean_absolute_error",
                             cv=KFold(5, shuffle=True, random_state=args.seed), n_jobs=-1)
    else:
        model = module.build_pipeline()
    return model.fit(X_tr, y_tr).predict(X_te)


def stratified_subset(train_idx, n):
    """n participants from train_idx, spread evenly over age bins (so small subsets keep the age range)."""
    strata = target_strata(y.iloc[train_idx], n_splits=1)
    picked = []
    for s in np.unique(strata):
        members = train_idx[strata == s]
        k = int(round(n * len(members) / len(train_idx)))
        picked.extend(rng.choice(members, size=min(k, len(members)), replace=False))
    return np.array(picked)


jobs = [(f, frac, r) for f in folds for frac in args.fractions for r in range(1 if frac >= 1 else args.repeats)]
rows, t0 = [], time.time()
for f, frac, r in tqdm(jobs, desc=f"learning curve {module.NAME}", unit="fit", dynamic_ncols=True):
    n = int(round(frac * len(f["train"])))
    tr = f["train"] if frac >= 1 else stratified_subset(f["train"], n)
    pred = fit_predict(X.iloc[tr], y.iloc[tr], X.iloc[f["test"]])
    rows.append({"outer_fold": f["outer"], "fraction": frac, "repeat": r, "n_train": len(tr),
                 "mae": mean_absolute_error(y.iloc[f["test"]], pred),
                 "mae_dummy": mean_absolute_error(y.iloc[f["test"]], np.full(len(f["test"]), y.iloc[tr].mean()))})

df = pd.DataFrame(rows)
df.to_csv(RESULTS_DIR / f"learning_curve_{module.NAME}.csv", index=False)

# Average repeats within each fold first, then mean ± std across outer folds
per_fold = df.groupby(["fraction", "outer_fold"]).agg(n_train=("n_train", "mean"), mae=("mae", "mean"),
                                                      mae_dummy=("mae_dummy", "mean")).reset_index()
curve = per_fold.groupby("fraction").agg(n_train=("n_train", "mean"), mae=("mae", "mean"), mae_std=("mae", "std"),
                                         mae_dummy=("mae_dummy", "mean"))
print(curve.round(2).to_string())

fig, ax = plt.subplots(figsize=(6, 4))
ax.errorbar(curve["n_train"], curve["mae"], yerr=curve["mae_std"], marker="o", capsize=4, label=module.NAME)
ax.plot(curve["n_train"], curve["mae_dummy"], "k--", lw=1, label="predict the mean")
ax.set(xlabel="training participants", ylabel="MAE on outer test folds (years)",
       title=f"Learning curve — {module.NAME}")
ax.legend(frameon=False)
plt.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
plt.savefig(ROOT / "figures" / f"learning_curve_{module.NAME}.png", dpi=200)
print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Saved results/learning_curve_{module.NAME}.csv "
      f"and figures/learning_curve_{module.NAME}.png")
