"""PLS compression followed by gradient boosting.

Two steps, as the host lab asks for non-regularized pipelines: (1) PLS compresses the features into a
few components chosen to covary with age (fitted on training folds only), (2) histogram gradient
boosting, the standard nonlinear model for tabular data, predicts age from those components.
Trees need many examples per split and work poorly on thousands of weak features, so compressing first
gives nonlinearity its fairest chance. If this still doesn't beat ridge / PLS, the age relation is
essentially linear in these embeddings. Not reversible (the boosted trees have no weights in feature space).
"""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

NAME = "pls_boost"


class PLSComponents(TransformerMixin, BaseEstimator):
    """PLS as a pipeline step that outputs its components (sklearn's PLSRegression.fit_transform
    returns a tuple when given y, which a Pipeline can't pass on)."""

    def __init__(self, n_components=10, scale=False):
        self.n_components = n_components
        self.scale = scale

    def fit(self, X, y):
        self.pls_ = PLSRegression(n_components=self.n_components, scale=self.scale, max_iter=1000).fit(X, y)
        return self

    def transform(self, X):
        return self.pls_.transform(X)


def build_pipeline():
    return Pipeline([
        ("reduce", PLSComponents()),
        ("model", HistGradientBoostingRegressor(early_stopping=False, random_state=0)),
    ])


PARAM_GRID = {
    "reduce__n_components": [5, 10, 20],
    "reduce__scale": [False, True],              # raw or z-scored features inside PLS
    "model__learning_rate": [0.03, 0.1],
    "model__max_iter": [200],
    "model__max_depth": [2, 3],                  # shallow trees: little data per split
}
