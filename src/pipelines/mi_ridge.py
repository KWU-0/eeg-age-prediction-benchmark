"""Mutual-information filter, then ridge (two steps).

(1) Keep the k features with the highest mutual information with age (k-nearest-neighbour estimator; training
data only). Unlike correlation, MI also catches nonlinear relations, but it is noisier with a few hundred
participants and far more expensive per feature. Compare with corr_ridge: same regressor, only the filter
differs. (2) Ridge on the raw kept features.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.pipelines.corr_ridge import K_GRID
from src.selection import MutualInfoSelector, simplicity_k

NAME = "mi_ridge"


def build_pipeline():
    return Pipeline([("select", MutualInfoSelector()), ("model", Ridge())])


PARAM_GRID = {"select__k": K_GRID, "model__alpha": np.logspace(-1, 5, 7).tolist()}
SIMPLICITY = simplicity_k
