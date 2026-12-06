"""Baseline from Naifeh et al. (ICABME 2025): permutation-based feature importance + random forest.

Deliberate difference from the paper: importance is computed INSIDE each training set (on an internal
hold-out of it), never on data later used for testing, so the nested-CV score is not inflated.

Speed: permutation importance is computed with the exact fast method of src/fast_perm.py (only the trees that
split on a shuffled feature are re-run): same result as sklearn's permutation_importance for the same shuffles,
minutes instead of hours. The first 206-participant run (results_n206/) used sklearn's version.
"""
import numpy as np
from joblib import hash as joblib_hash
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.fast_perm import forest_permutation_importance

NAME = "baseline_perm_rf"
SEED = 42

# The ranking depends on the training data but not on k, so it is cached: a grid over k then costs
# one permutation-importance run per training set instead of one per k value.
_RANKING_CACHE = {}


class PermutationSelector(SelectorMixin, BaseEstimator):
    """Keep the k features whose shuffling most increases the MAE of a random forest.

    The forest is fitted on (1 - val_size) of the training data; each feature is shuffled
    n_repeats times on the remaining val_size, and the mean increase in MAE is its importance.

    k : int, float in (0, 1] (fraction of features), or "all".
    Cost grows linearly with the number of features x n_repeats.
    """

    def __init__(self, k=100, val_size=0.25, n_repeats=5, n_estimators=100, random_state=SEED):
        self.k = k
        self.val_size = val_size
        self.n_repeats = n_repeats
        self.n_estimators = n_estimators
        self.random_state = random_state

    def _ranking(self, X, y):
        key = joblib_hash((X, y, self.val_size, self.n_repeats, self.n_estimators, self.random_state))
        if key not in _RANKING_CACHE:
            X_a, X_b, y_a, y_b = train_test_split(X, y, test_size=self.val_size, random_state=self.random_state)
            rf = RandomForestRegressor(n_estimators=self.n_estimators, n_jobs=-1,
                                       random_state=self.random_state).fit(X_a, y_a)
            # mean increase in MAE when each feature is shuffled (exact, only affected trees re-predicted)
            _RANKING_CACHE[key] = forest_permutation_importance(rf, X_b, y_b, n_repeats=self.n_repeats,
                                                                random_state=self.random_state)
        return _RANKING_CACHE[key]

    def fit(self, X, y):
        if hasattr(X, "columns"):  # remember column names, otherwise sklearn warns at transform time
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X, y = np.asarray(X), np.asarray(y)
        self.importances_ = self._ranking(X, y)
        p = X.shape[1]
        if self.k == "all":
            k = p
        elif isinstance(self.k, float):
            k = max(1, round(self.k * p))
        else:
            k = min(int(self.k), p)
        self.support_ = np.zeros(p, dtype=bool)
        self.support_[np.argsort(self.importances_)[::-1][:k]] = True
        return self

    def _get_support_mask(self):
        return self.support_


def build_pipeline(random_state=SEED):
    return Pipeline([
        ("select", PermutationSelector(random_state=random_state)),
        ("model", RandomForestRegressor(n_estimators=300, n_jobs=-1, random_state=random_state)),
    ])


# Number of kept features spans small to everything (roughly log-spaced); RF's features-per-split
# is the main RF hyperparameter. Kept small: the baseline should mirror the paper, not be heavily tuned.
PARAM_GRID = {
    "select__k": [10, 50, 200, 1000, "all"],
    "model__max_features": ["sqrt", 1.0],
}


def SIMPLICITY(params):  # for --one-se: fewer kept features = simpler
    k = params.get("select__k", "all")
    return float("inf") if k == "all" else float(k)
