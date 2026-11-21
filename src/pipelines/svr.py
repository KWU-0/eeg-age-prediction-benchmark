"""Support vector regression with an RBF kernel on all standardized features.

Nonlinear: tests whether nonlinearity adds anything over ridge. NOT reversible (no weights in feature
space), so it sits on the performance side of the interpretability trade-off.
Age is standardized before fitting (and transformed back), so C and epsilon are on a sensible scale.
Features are (optionally, tuned) z-scored, then divided by sqrt(n_features), so gamma is relative to the embedding size:
gamma = 1 matches sklearn's default, whatever the number of features (generic for bigger embeddings).
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR


def _per_feature_count(X):
    return X / np.sqrt(X.shape[1])

NAME = "svr_rbf"


def build_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("normalize", FunctionTransformer(_per_feature_count)),
        ("model", TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler())),
    ])


PARAM_GRID = {
    "scale": [StandardScaler(), "passthrough"],   # z-score or raw features
    "model__regressor__C": np.logspace(-1, 2, 4).tolist(),
    "model__regressor__gamma": [0.1, 1.0, 10.0],   # relative kernel width (1 = sklearn default)
}
