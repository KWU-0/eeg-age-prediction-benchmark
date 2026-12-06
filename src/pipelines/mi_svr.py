"""Mutual-information filter, then nonlinear SVR (two steps).

A nonlinear filter followed by a nonlinear regressor: the combination most likely to find nonlinear age effects
if there are any. Same SVR set-up as svr_rbf (whose filter is the correlation F-test), so comparing the two
isolates the filter. NOT reversible (kernel model).
"""
import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVR

from src.pipelines.svr import _per_feature_count
from src.selection import MutualInfoSelector, simplicity_k

NAME = "mi_svr"


def build_pipeline():
    return Pipeline([
        ("select", MutualInfoSelector()),
        ("scale", StandardScaler()),
        ("normalize", FunctionTransformer(_per_feature_count)),
        ("model", TransformedTargetRegressor(regressor=SVR(kernel="rbf"), transformer=StandardScaler())),
    ])


PARAM_GRID = {
    "select__k": [100, 500, 2000, "all"],         # same values as svr_rbf
    "scale": [StandardScaler(), "passthrough"],
    "model__regressor__C": np.logspace(-1, 2, 4).tolist(),
    "model__regressor__gamma": [0.1, 1.0, 10.0],
}
SIMPLICITY = simplicity_k
