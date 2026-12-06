"""Feature selection steps, all usable as the "select" step of a two-step pipeline (selection, then regression).

Every selector is fitted on training data only (the harness guarantees it) and exposes get_support(), so the
kept features are logged per fold in results/<NAME>/selected_features.json.

Scalability matters: the lab may grow to ~15 million features. Each selector notes its cost.
    CorrelationSelector   |corr(feature, age)|, top k        O(n p) time, works chunk by chunk (any p)
    MutualInfoSelector    mutual information with age, top k  O(p n log n), much slower per feature, parallel
    GroupLassoSelector    keeps whole feature groups          O(n p) per iteration x hundreds of iterations
    (permutation importance: src/fast_perm.py)               needs a random forest on all features

Rankings depend on the training data but not on k, so they are cached: a grid over k then costs one ranking
per training set. Caches live in memory for the duration of one run.
"""
import numpy as np
from joblib import hash as joblib_hash
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.feature_selection import SelectorMixin, mutual_info_regression

from src.data import feature_table

_CACHE = {}


def _n_keep(k, p, scores=None):
    """Number of features to keep: int, fraction in (0, 1], or "all"."""
    if k == "all":
        return p
    if isinstance(k, float) and 0 < k <= 1:
        return max(1, round(k * p))
    return min(int(k), p)


def simplicity_k(params, key="select__k"):
    """For the one-standard-error rule: fewer kept features = simpler ("all" = most complex)."""
    k = params.get(key, "all")
    return float("inf") if k == "all" else float(k)


class _TopKSelector(SelectorMixin, BaseEstimator):
    """Base: rank features by a score computed on the training data, keep the k best."""

    def _scores(self, X, y):
        raise NotImplementedError

    def fit(self, X, y):
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        X, y = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
        self.scores_ = self._scores(X, y)
        p = X.shape[1]
        self.support_ = np.zeros(p, dtype=bool)
        # stable sort: ties keep column order, so results are reproducible
        self.support_[np.argsort(-self.scores_, kind="stable")[:_n_keep(self.k, p)]] = True
        return self

    def _get_support_mask(self):
        return self.support_


def abs_correlation(X, y, chunk_size=50_000):
    """|Pearson correlation| of every column with y, computed in chunks of columns.

    Memory stays O(n x chunk_size) whatever the number of features, so the same code works on a matrix
    that is read from disk chunk by chunk (e.g. 15 million features)."""
    y = np.asarray(y, dtype=float)
    yc = y - y.mean()
    yn = np.sqrt((yc ** 2).sum())
    out = np.empty(X.shape[1])
    for start in range(0, X.shape[1], chunk_size):
        Xc = np.asarray(X[:, start:start + chunk_size], dtype=float)
        Xc = Xc - Xc.mean(0)
        out[start:start + chunk_size] = np.abs(Xc.T @ yc) / (np.sqrt((Xc ** 2).sum(0)) * yn + 1e-12)
    return out


class CorrelationSelector(_TopKSelector):
    """Keep the k features most correlated with age (absolute Pearson r). Same ranking as sklearn's
    SelectKBest(f_regression), but chunked so that it scales to any number of features."""

    def __init__(self, k=100, chunk_size=50_000):
        self.k = k
        self.chunk_size = chunk_size

    def _scores(self, X, y):
        key = ("corr", joblib_hash((X, y)))
        if key not in _CACHE:
            _CACHE[key] = abs_correlation(X, y, self.chunk_size)
        return _CACHE[key]


class MutualInfoSelector(_TopKSelector):
    """Keep the k features with the highest mutual information with age (k-nearest-neighbour estimator,
    Kraskov et al. 2004, as in sklearn). Unlike correlation it also detects nonlinear relations, but it is
    noisier on a few hundred participants and much more expensive per feature."""

    def __init__(self, k=100, n_neighbors=3, random_state=0, n_jobs=-1):
        self.k = k
        self.n_neighbors = n_neighbors
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _scores(self, X, y):
        key = ("mi", joblib_hash((X, y, self.n_neighbors, self.random_state)))
        if key not in _CACHE:
            _CACHE[key] = mutual_info_regression(X, y, n_neighbors=self.n_neighbors,
                                                 random_state=self.random_state, n_jobs=self.n_jobs)
        return _CACHE[key]


# ---------------------------------------------------------------------------------------------------
# Group lasso
# ---------------------------------------------------------------------------------------------------
def group_lasso_path(X, y, groups, alpha_ratios, max_iter=3000, tol=1e-6):
    """Group lasso solutions for a decreasing sequence of penalties, with warm starts.

    Minimises  1/(2n) ||y - b - X w||^2 + alpha * sum_g sqrt(p_g) ||w_g||_2   (intercept b not penalised)
    by accelerated proximal gradient descent (FISTA, Beck & Teboulle 2009). alpha = ratio * alpha_max, where
    alpha_max is the smallest penalty that sets every group to zero. Returns {ratio: (w, b)}.
    Cost per iteration: two matrix-vector products, O(n p).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, p = X.shape
    x_mean, y_mean = X.mean(0), y.mean()
    Xc, yc = X - x_mean, y - y_mean
    uniq, gidx = np.unique(groups, return_inverse=True)
    sizes = np.bincount(gidx).astype(float)
    weights = np.sqrt(sizes)

    def group_norms(v):
        return np.sqrt(np.bincount(gidx, weights=v ** 2, minlength=len(uniq)))

    grad0 = Xc.T @ yc / n
    alpha_max = float(np.max(group_norms(grad0) / weights))
    # Lipschitz constant of the gradient: largest eigenvalue of Xc^T Xc / n (power iteration)
    v = np.random.default_rng(0).normal(size=p)
    for _ in range(100):
        v = Xc.T @ (Xc @ v)
        v /= np.linalg.norm(v)
    L = float(v @ (Xc.T @ (Xc @ v))) / n * 1.01

    out, w = {}, np.zeros(p)
    for ratio in sorted(alpha_ratios, reverse=True):
        alpha = ratio * alpha_max
        z, w_old, t = w.copy(), w.copy(), 1.0
        for it in range(max_iter):
            grad = Xc.T @ (Xc @ z - yc) / n
            u = z - grad / L
            norms = group_norms(u)
            shrink = np.maximum(0.0, 1.0 - (alpha / L) * weights / np.maximum(norms, 1e-300))
            w = u * shrink[gidx]
            t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
            z = w + ((t - 1) / t_new) * (w - w_old)
            delta = np.linalg.norm(w - w_old)
            if delta <= tol * max(1.0, np.linalg.norm(w)):
                break
            w_old, t = w.copy(), t_new
        out[ratio] = (w.copy(), float(y_mean - x_mean @ w))
    return out, alpha_max


_ALPHA_RATIOS = (0.8, 0.5, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005)


def _groups_of(X):
    if not hasattr(X, "columns"):
        raise TypeError("Group lasso needs a pandas DataFrame (column names carry the feature groups).")
    return feature_table(X.columns)["group"].to_numpy()


def _cached_path(X, y, groups):
    Xv, yv = np.asarray(X, dtype=float), np.asarray(y, dtype=float)
    key = ("glasso", joblib_hash((Xv, yv, tuple(groups))))
    if key not in _CACHE:
        _CACHE[key] = group_lasso_path(Xv, yv, groups, _ALPHA_RATIOS)
    return _CACHE[key]


class GroupLassoSelector(SelectorMixin, BaseEstimator):
    """Keep the feature GROUPS (whole EEG measures) that the group lasso gives a non-zero weight.

    alpha_ratio in _ALPHA_RATIOS: penalty relative to the smallest one that removes every group (larger =
    fewer groups). Selecting whole measures is interpretable and tells the lab which measures are worth
    computing. The whole penalty path is computed once per training set and cached.
    """

    def __init__(self, alpha_ratio=0.1):
        self.alpha_ratio = alpha_ratio

    def fit(self, X, y):
        groups = _groups_of(X)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        path, self.alpha_max_ = _cached_path(X, y, groups)
        w, _ = path[self.alpha_ratio]
        kept = {g for g in np.unique(groups) if np.any(w[groups == g] != 0)}
        if not kept:                      # never return an empty selection: keep the strongest group
            norms = {g: np.linalg.norm(w[groups == g]) for g in np.unique(groups)}
            kept = {max(norms, key=norms.get)}
        self.groups_ = sorted(kept)
        self.support_ = np.isin(groups, self.groups_)
        return self

    def _get_support_mask(self):
        return self.support_


class GroupLassoRegressor(RegressorMixin, BaseEstimator):
    """The group lasso used directly as the predictor (a regularized model, allowed to stand alone)."""

    def __init__(self, alpha_ratio=0.1):
        self.alpha_ratio = alpha_ratio

    def fit(self, X, y):
        groups = _groups_of(X)
        path, self.alpha_max_ = _cached_path(X, y, groups)
        self.coef_, self.intercept_ = path[self.alpha_ratio]
        self.groups_ = sorted({g for g in np.unique(groups) if np.any(self.coef_[groups == g] != 0)})
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float) @ self.coef_ + self.intercept_


def simplicity_glasso(params, key="select__alpha_ratio"):
    """For the one-standard-error rule: a larger penalty keeps fewer groups (simpler)."""
    return -float(params.get(key, params.get("model__alpha_ratio", 0)))
