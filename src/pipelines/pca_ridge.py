"""PCA followed by ridge.

PCA keeps the directions of largest variance, without looking at age. Contrast with PLS: if PLS wins,
the high-variance directions are not the age-related ones. Reversible through the PCA loadings
(coefficients on components map back to features). Components are capped by the number of
training participants (~130 in an inner fold). Scaling (z-score or raw) is tuned.
"""
import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "pca_ridge"


def build_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("reduce", PCA(svd_solver="full")),
        ("model", Ridge()),
    ])


PARAM_GRID = {
    "scale": [StandardScaler(), "passthrough"],   # z-score or raw features
    "reduce__n_components": [5, 10, 20, 50, 100],
    "model__alpha": np.logspace(-2, 4, 7).tolist(),
}
