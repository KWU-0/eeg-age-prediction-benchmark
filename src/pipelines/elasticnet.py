"""Elastic net on all standardized features (includes LASSO as l1_ratio = 1).

Sparse: drives many weights exactly to zero, so it selects features as it fits. With a diffuse age
signal we expect pure LASSO to do worse than ridge; elastic net (mix of L1 and L2) sits in between.
The number of non-zero weights per fold is logged as n_selected. Scaling (z-score or raw) is tuned;
the alpha range is wide because raw features have smaller spread than z-scored ones.
"""
import numpy as np
from sklearn.linear_model import ElasticNet
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "elasticnet"


def build_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", ElasticNet(max_iter=5000, tol=1e-3)),
    ])


PARAM_GRID = {
    "scale": [StandardScaler(), "passthrough"],   # z-score or raw features
    "model__l1_ratio": [0.1, 0.5, 0.9, 1.0],
    "model__alpha": np.logspace(-3, 1, 9).tolist(),
}
