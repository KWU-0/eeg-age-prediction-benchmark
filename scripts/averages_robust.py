"""Does the robust large-scale pipeline stay robust when the 78 measure averages are added?

Plain ridge on embedding + averages (embedding_avg_ridge, 7.59) is slightly worse than ridge on the embedding
(7.45, difference not significant): ridge has no selection step. Here we run the pipeline recommended for large
embeddings (scripts/screen_glasso.py: measure-level correlation screen -> group lasso -> ridge) on
  group_screen          the embedding only (4290 features)
  group_screen_avg      the embedding + each measure's average value, added to that measure's group
                        (column <measure>_emb55, so every group has 56 values and group sizes stay equal)
  group_screen_avg_scaled   same, but each average is first rescaled (on training data only) to the typical
                        spread of the embedding features: the averages' raw spreads range from 4e-5 to 110 (embedding:
                        0.24-2.6), which distorts the scale-dependent group lasso and ridge
Both are saved as pipelines (results/<NAME>/) and therefore appear in scripts/paired_compare.py.

    python scripts/averages_robust.py [names...]   -> results/<NAME>/ for each, results/averages_robust.csv
    python scripts/averages_robust.py --summary-only   (rebuild the CSV from the saved results)
"""
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from averages_check import load_averages
from screen_glasso import PIPELINES
from src.evaluate import run_nested_cv
from src.data import load_dataset
from src.splits import load_splits

def summarise(name, folds_df, selected, n_features):
    """MAE plus, per outer fold, how many measures (groups) and how many averages the selection kept."""
    per_fold = [s or [] for s in selected.values()]
    measures = [len({c.rsplit("_emb", 1)[0] for c in s}) for s in per_fold]
    averages = [sum(c.endswith("_emb55") for c in s) for s in per_fold]
    return {"pipeline": name, "n_features": n_features, "mae": folds_df.mae.mean(), "mae_sd": folds_df.mae.std(),
            "r2": folds_df.r2.mean(), "measures_kept_per_fold": measures, "averages_kept_per_fold": averages}


class AverageRescaler(TransformerMixin, BaseEstimator):
    """Rescale the average columns (<measure>_emb55) to the median spread of the other (embedding) columns,
    using training statistics only; embedding columns are left untouched. Keeps the DataFrame and its names."""

    def fit(self, X, y=None):
        self.avg_ = [c for c in X.columns if c.endswith("_emb55")]
        emb = X.drop(columns=self.avg_)
        self.target_ = float(emb.std().median())
        self.mean_, self.std_ = X[self.avg_].mean(), X[self.avg_].std().replace(0, 1)
        return self

    def transform(self, X):
        X = X.copy()
        X[self.avg_] = (X[self.avg_] - self.mean_) / self.std_ * self.target_
        return X


if __name__ == "__main__" and "--summary-only" in sys.argv:
    import json
    rows = []
    for name, n in [("group_screen", 4290), ("group_screen_avg", 4368), ("group_screen_avg_scaled", 4368)]:
        d = ROOT / "results" / name
        rows.append(summarise(name, pd.read_csv(d / "folds.csv"), json.loads((d / "selected_features.json").read_text()), n))
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "averages_robust.csv", index=False)
    print(out.round(3).to_string(index=False))
    sys.exit()

if __name__ == "__main__":
    warnings.filterwarnings("ignore", message=".*not n\\(n\\+1\\)/2.*")   # 56 values per group: no matrix positions
    X, y, ids = load_dataset()
    folds = load_splits(ids)
    A = load_averages(ids)
    XA = pd.concat([X, A.rename(columns=lambda m: f"{m}_emb55")], axis=1)
    pipe, grid = PIPELINES["group_screen"]
    rows = []
    only = sys.argv[1:]
    scaled = Pipeline([("rescale", AverageRescaler())] + pipe.steps)
    for name, M, p, g in [("group_screen", X, pipe, grid), ("group_screen_avg", XA, pipe, grid),
                          ("group_screen_avg_scaled", XA, scaled, grid)]:
        if only and name not in only:
            continue
        r = run_nested_cv(name, p, g, M, y, ids, folds, on_over_budget="warn", verbose=False)
        rows.append(summarise(name, r["folds"], r["selected"], M.shape[1]))
        print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    csv = ROOT / "results" / "averages_robust.csv"
    if only and csv.exists():
        old = pd.read_csv(csv)
        out = pd.concat([old[~old.pipeline.isin(out.pipeline)], out], ignore_index=True)
    out.to_csv(csv, index=False)
