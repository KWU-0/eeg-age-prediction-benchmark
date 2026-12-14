"""How does the error depend on the number of real EEG measures used? (Fig. 1b of the report)

For n_measures in {5, 10, 20, 40}: draw a random subset of the 78 measures (all 55 features of each), and run
ridge on raw features through the usual nested CV (shared splits, reduced alpha grid as in feature_growth.py).
Repeated for 20 independent draws per size (one run with all 78). The spread over draws shows how much the
result depends on WHICH measures are drawn; each draw's MAE is itself the mean over the 5 outer folds.

    python scripts/measure_subsets.py [--draws 20] [--seed 0]   -> results/measure_subsets.csv
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.data import feature_table, load_dataset
from src.evaluate import run_nested_cv
from src.splits import load_splits

parser = argparse.ArgumentParser()
parser.add_argument("--draws", type=int, default=20)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

X, y, ids = load_dataset()
folds = load_splits(ids)
groups = feature_table(X.columns)["group"].to_numpy()
measures = np.unique(groups)
rng = np.random.default_rng(args.seed)
ALPHAS = [1.0, 100.0, 1000.0, 1e4]

rows = []
for n in [5, 10, 20, 40, len(measures)]:
    for draw in range(1 if n == len(measures) else args.draws):
        keep = rng.choice(measures, n, replace=False)
        r = run_nested_cv("ridge_raw", Pipeline([("model", Ridge())]), {"model__alpha": ALPHAS},
                          X.loc[:, np.isin(groups, keep)], y, ids, folds, time_budget_min=60,
                          on_over_budget="warn", save=False, verbose=False)
        rows.append({"n_measures": n, "draw": draw, "mae": r["folds"].mae.mean()})
        print(rows[-1], flush=True)

df = pd.DataFrame(rows)
df.to_csv(ROOT / "results" / "measure_subsets.csv", index=False)
print(df.groupby("n_measures").mae.agg(["count", "mean", "std", "min", "max"]).round(2).to_string())

from report_figures import make  # noqa: E402  (scripts/ is on the path when run as a script)
make("data_vs_measures")
