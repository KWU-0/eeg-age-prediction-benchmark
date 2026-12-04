"""Support vector regression with an RBF kernel, after a feature selection step.

Two steps, as the host lab asks for non-regularized pipelines: (1) keep the k features most
correlated with age (univariate F-test, fitted on training folds only; cheap and scales linearly with
the number of features), (2) RBF support vector regression on them. k is tuned, "all" included, so the
benchmark shows whether selecting helps.
Nonlinear: tests whether nonlinearity adds anything over ridge. NOT reversible (no weights in feature
space), so it sits on the performance side of the interpretability trade-off.
Age is standardized before fitting (and transformed back), so C and epsilon are on a sensible scale.
Features are (optionally, tuned) z-scored, then divided by sqrt(n_features kept), so gamma is relative
to the number of features: gamma = 1 matches sklearn's default, whatever that number is.
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

NAME = "svr_rbf"


def _per_feature_count(X):
    return X / np.sqrt(X.shape[1])


def build_pipeline():
    return Pipeline([
        ("select", SelectKBest(f_regression)),
        ("scale", StandardScaler()),
        ("normalize", FunctionTransformer(_per_feature_count)),
        ("model", TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler())),
    ])


PARAM_GRID = {
    "select__k": [100, 500, 2000, "all"],         # features kept by the correlation filter
    "scale": [StandardScaler(), "passthrough"],   # z-score or raw features
    "model__regressor__C": np.logspace(-1, 2, 4).tolist(),
    "model__regressor__gamma": [0.1, 1.0, 10.0],   # relative kernel width (1 = sklearn default)
}
