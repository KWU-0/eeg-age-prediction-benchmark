"""Feature engineering from the embeddings, then ridge.

Two derived feature sets, computed participant by participant (nothing fitted, so no leakage):
1. "matrix": rebuild each group's symmetric n x n matrix and summarise it with quantities that don't
   depend on how its dimensions are oriented: sorted eigenvalues, trace and Frobenius norm.
   Nonlinear in the original entries, so they add information a linear model can't build itself,
   and compress each group from n(n+1)/2 noisy values to n + 2 more robust ones.
2. "bands": for every measure available in several frequency bands (e.g. envelopemean_alpha / _theta),
   differences of its diagonal entries between each pair of bands. If the values are tangent-space
   (log-like), a difference is a log-ratio, i.e. the classic band-ratio markers (e.g. alpha vs theta).
`include` (tuned) chooses which sets are used, optionally together with the original features.
`offdiag_scale` undoes a possible sqrt(2) scaling of off-diagonal entries (unknown, so tuned).
Generic: matrix size and groups are read from the column names.
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import feature_table

NAME = "engineered_ridge"
BANDS = ["indiv_alpha", "delta", "theta", "alpha", "beta", "gamma"]   # "indiv_alpha" checked before "alpha"


def _split_band(group):
    """('envelopemean', 'alpha') for 'envelopemean_alpha'; None for groups without a single band (pac, iapf...)."""
    if group.startswith("pac"):
        return None
    for band in BANDS:
        if group.endswith("_" + band):
            return group[: -len(band) - 1], band
    return None


class EngineeredFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, include="matrix+bands", offdiag_scale=1.0):
        self.include = include
        self.offdiag_scale = offdiag_scale

    def fit(self, X, y=None):
        if not hasattr(X, "columns"):
            raise TypeError("EngineeredFeatures needs a pandas DataFrame with the original column names.")
        info = feature_table(X.columns)
        if info["n"].isna().any():
            raise ValueError("Some groups are not n x n upper triangles; matrix features need full matrices.")
        self.columns_ = list(X.columns)
        self.groups_ = list(dict.fromkeys(info["group"]))
        self.n_ = int(info["n"].iloc[0])
        # positions of each group's entries, ordered by t, and their (i, j)
        self.index_ = {g: np.where(info["group"].to_numpy() == g)[0][np.argsort(info.loc[info.group == g, "t"].to_numpy())]
                       for g in self.groups_}
        rows, cols = np.triu_indices(self.n_)
        self.rows_, self.cols_ = rows, cols
        # band structure: measure -> {band: group}
        measures = {}
        for g in self.groups_:
            split = _split_band(g)
            if split:
                measures.setdefault(split[0], {})[split[1]] = g
        self.band_pairs_ = [(m, b1, b2) for m, bands in measures.items()
                            for k, b1 in enumerate(sorted(bands)) for b2 in sorted(bands)[k + 1:]]
        self.measures_ = measures
        return self

    def _matrices(self, Xv):
        """(n_participants, n_groups, n, n) symmetric matrices."""
        vals = np.stack([Xv[:, self.index_[g]] for g in self.groups_], axis=1)        # (p, G, T)
        off = self.rows_ != self.cols_
        vals = vals.copy()
        vals[:, :, off] *= self.offdiag_scale
        M = np.zeros(vals.shape[:2] + (self.n_, self.n_))
        M[:, :, self.rows_, self.cols_] = vals
        M[:, :, self.cols_, self.rows_] = vals
        return M

    def transform(self, X):
        Xv = np.asarray(X[self.columns_] if hasattr(X, "columns") else X, dtype=float)
        parts = []
        M = self._matrices(Xv)
        if "matrix" in self.include:
            eig = np.linalg.eigvalsh(M)                                              # sorted ascending
            trace = np.trace(M, axis1=2, axis2=3)[..., None]
            norm = np.linalg.norm(M, axis=(2, 3))[..., None]
            parts.append(np.concatenate([eig, trace, norm], axis=2).reshape(len(Xv), -1))
        if "bands" in self.include:
            diag = np.diagonal(M, axis1=2, axis2=3)                                  # (p, G, n)
            gi = {g: k for k, g in enumerate(self.groups_)}
            parts.append(np.concatenate(
                [diag[:, gi[self.measures_[m][b1]]] - diag[:, gi[self.measures_[m][b2]]]
                 for m, b1, b2 in self.band_pairs_], axis=1))
        if "original" in self.include:
            parts.append(Xv)
        return np.concatenate(parts, axis=1)


def build_pipeline():
    return Pipeline([
        ("engineer", EngineeredFeatures()),
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])


# Kept small for a quick verdict (~40 candidates). To also test the off-diagonal scaling, add
# "engineer__offdiag_scale": [1.0, 1 / np.sqrt(2)]  (doubles the runtime).
PARAM_GRID = {
    "engineer__include": ["matrix", "bands", "matrix+bands", "matrix+bands+original"],
    "scale": [StandardScaler(), "passthrough"],
    "model__alpha": np.logspace(-2, 4, 5).tolist(),
}
