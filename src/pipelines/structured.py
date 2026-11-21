"""Structure-aware selection + ridge.

Uses the embedding structure (feature group x 10x10 matrix entry, see src/data.feature_table):
1. `part` keeps all entries, only the diagonal (i = j, per-region terms) or only the off-diagonal
   (i != j, region-pair terms) of every group.
2. Groups are ranked on the training data by the mean |correlation with age| of their kept entries,
   and the `n_groups` best groups are kept whole.
Cheap (one correlation per feature, scales linearly with the number of features) and directly
interpretable: the selection says WHICH kinds of EEG measures matter. Scaling (z-score or raw) is tuned.
"""
import numpy as np
from joblib import hash as joblib_hash
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import feature_table

NAME = "structured_ridge"

# The structure depends only on the column names, and the correlations only on the training data:
# both are cached so the grid (part x n_groups x alpha) doesn't recompute them for every candidate.
_STRUCTURE_CACHE, _CORR_CACHE = {}, {}


def _structure(columns):
    key = tuple(columns)
    if key not in _STRUCTURE_CACHE:
        info = feature_table(columns)
        _STRUCTURE_CACHE[key] = (info["group"].to_numpy(), info["is_diag"].to_numpy(dtype=bool))
    return _STRUCTURE_CACHE[key]


def _abs_corr(X, y):
    key = joblib_hash((X, y))
    if key not in _CORR_CACHE:
        Xc, yc = X - X.mean(0), y - y.mean()
        denom = np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12
        _CORR_CACHE[key] = np.abs(Xc.T @ yc) / denom
    return _CORR_CACHE[key]


class StructuredSelector(SelectorMixin, BaseEstimator):
    """Keep whole feature groups (best n_groups by mean |corr| with y), restricted to a matrix part.

    part : "all", "diag" or "offdiag".   n_groups : int or "all".
    Needs a DataFrame input (column names carry the structure).
    """

    def __init__(self, part="all", n_groups="all"):
        self.part = part
        self.n_groups = n_groups

    def fit(self, X, y):
        if not hasattr(X, "columns"):
            raise TypeError("StructuredSelector needs a pandas DataFrame with the original column names.")
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        groups, is_diag = _structure(X.columns)
        in_part = {"all": np.ones(len(groups), bool), "diag": is_diag, "offdiag": ~is_diag}[self.part]
        abs_corr = _abs_corr(np.asarray(X, dtype=float), np.asarray(y, dtype=float))

        unique, inverse = np.unique(groups, return_inverse=True)
        sums = np.bincount(inverse, weights=abs_corr * in_part, minlength=len(unique))
        counts = np.bincount(inverse, weights=in_part.astype(float), minlength=len(unique))
        self.group_scores_ = dict(zip(unique, sums / np.maximum(counts, 1)))
        ranked = sorted(self.group_scores_, key=self.group_scores_.get, reverse=True)
        n = len(ranked) if self.n_groups == "all" else min(int(self.n_groups), len(ranked))
        self.groups_ = ranked[:n]
        self.support_ = np.isin(groups, self.groups_) & in_part
        return self

    def _get_support_mask(self):
        return self.support_


def build_pipeline():
    return Pipeline([
        ("select", StructuredSelector()),
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])


PARAM_GRID = {
    "scale": [StandardScaler(), "passthrough"],   # z-score or raw features
    "select__part": ["all", "diag", "offdiag"],
    "select__n_groups": [3, 10, 25, 50, "all"],
    "model__alpha": [0.1, 10.0, 1000.0],
}
