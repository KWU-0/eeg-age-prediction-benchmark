"""Exact, fast permutation importance for tree ensembles (random forests).

Shuffling feature f only changes the output of trees that split on f. So instead of re-predicting the
whole forest once per feature (p x n_repeats forest predictions, ~minutes for 4290 features), we
re-predict only (tree, feature) pairs where the tree uses the feature: sum_t |features used by t|
single-tree predictions per repeat. The result is identical to brute force with the same shuffles
(see tests/test_fast_perm.py); features never used by any tree get exactly 0.

This makes it cheap enough to average importance over several internal folds and repeats, which is
what the ranking needs on ~200 participants (a single 25% hold-out of ~33 people is very noisy).
"""
import numpy as np
from joblib import hash as joblib_hash
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import SelectorMixin
from sklearn.model_selection import KFold


def _tree_predict(tree, X32):
    out = tree.tree_.predict(X32)          # (n, n_outputs[, 1]) depending on the sklearn version
    return out.reshape(out.shape[0], -1)[:, 0]


def forest_permutation_importance(forest, X, y, n_repeats=5, random_state=0):
    """Increase in MAE when each feature is shuffled (mean over repeats). Returns (p,) array.

    Uses the same shuffle of rows for every feature within a repeat (an unbiased choice: each feature is
    still shuffled independently of y and of the other columns' *values*, which are left intact).
    """
    X32 = np.ascontiguousarray(X, dtype=np.float32)
    y = np.asarray(y, dtype=float)
    n, p = X32.shape
    trees = forest.estimators_
    per_tree = np.stack([_tree_predict(t, X32) for t in trees])        # (n_trees, n)
    base = per_tree.mean(0)
    base_mae = np.abs(base - y).mean()
    rng = np.random.default_rng(random_state)

    imp = np.zeros((n_repeats, p))
    used = [np.unique(t.tree_.feature[t.tree_.feature >= 0]) for t in trees]
    all_used = np.unique(np.concatenate(used)) if used else np.array([], int)
    for r in range(n_repeats):
        perm = rng.permutation(n)
        delta = np.zeros((p, n))                                         # summed change of tree outputs
        for t, tree in enumerate(trees):
            Xp = X32.copy()
            for f in used[t]:
                Xp[:, f] = X32[perm, f]
                delta[f] += _tree_predict(tree, Xp) - per_tree[t]
                Xp[:, f] = X32[:, f]
        pred = base[None, :] + delta[all_used] / len(trees)
        imp[r, all_used] = np.abs(pred - y[None, :]).mean(1) - base_mae
    return imp.mean(0)


_CACHE = {}


class CVPermutationSelector(SelectorMixin, BaseEstimator):
    """Keep the k features with the highest RF permutation importance, averaged over internal CV folds.

    Same idea as the paper baseline's PermutationSelector, but the importance of each feature is the mean
    over `n_splits` internal folds (forest on the rest, shuffle on the held-out fold) x `n_repeats`.
    Exact and fast thanks to forest_permutation_importance.
    k : int, float in (0, 1] (fraction), "all", or "positive" (all features with mean importance > 0).
    """

    def __init__(self, k=100, n_splits=5, n_repeats=5, n_estimators=300, max_features="sqrt",
                 random_state=42):
        self.k = k
        self.n_splits = n_splits
        self.n_repeats = n_repeats
        self.n_estimators = n_estimators
        self.max_features = max_features
        self.random_state = random_state

    def _importance(self, X, y):
        key = joblib_hash((X, y, self.n_splits, self.n_repeats, self.n_estimators, self.max_features,
                           self.random_state))
        if key not in _CACHE:
            imps = []
            cv = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
            for i, (tr, va) in enumerate(cv.split(X)):
                rf = RandomForestRegressor(self.n_estimators, max_features=self.max_features, n_jobs=-1,
                                           random_state=self.random_state + i).fit(X[tr], y[tr])
                imps.append(forest_permutation_importance(rf, X[va], y[va], self.n_repeats,
                                                          self.random_state + i))
            _CACHE[key] = np.mean(imps, 0)
        return _CACHE[key]

    def fit(self, X, y):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.importances_ = self._importance(X, y)
        p = X.shape[1]
        order = np.argsort(self.importances_)[::-1]
        if self.k == "all":
            k = p
        elif self.k == "positive":
            k = max(1, int((self.importances_ > 0).sum()))
        elif isinstance(self.k, float):
            k = max(1, round(self.k * p))
        else:
            k = min(int(self.k), p)
        self.support_ = np.zeros(p, dtype=bool)
        self.support_[order[:k]] = True
        return self

    def _get_support_mask(self):
        return self.support_
