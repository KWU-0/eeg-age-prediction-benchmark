"""Reference pipeline: ridge regression on all standardized features, no feature selection.

Ridge keeps every feature and shrinks all weights toward zero (L2 penalty, strength alpha), which
suits data with many more features than participants and age information spread across many features.
It is fast and fully reversible: the weights map directly back to (group, i, j).
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

NAME = "ridge_all"


def build_pipeline():
    return Pipeline([
        ("scale", StandardScaler()),
        ("model", Ridge()),
    ])


# Penalty strength from weak to very strong, log-spaced; tuned on the shared inner folds.
PARAM_GRID = {"model__alpha": np.logspace(-4, 5, 19).tolist()}
