"""Relaxed group lasso: group lasso as a group SELECTOR, then ridge on the kept groups (two steps).

"Relaxed" as in the relaxed lasso (Meinshausen 2007): the penalised model selects, an unpenalised (here lightly
ridge-penalised) refit then removes the selection model's extra shrinkage of the kept weights.

The group lasso picks which EEG measures to keep; ridge then refits them without the group lasso's strong
shrinkage. Compare with glasso (same selection, no refit) and structured_ridge (groups ranked by mean
correlation instead). Reversible.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.selection import _ALPHA_RATIOS, GroupLassoSelector, simplicity_glasso

NAME = "glasso_ridge"


def build_pipeline():
    return Pipeline([("select", GroupLassoSelector()), ("model", Ridge())])


PARAM_GRID = {"select__alpha_ratio": list(_ALPHA_RATIOS), "model__alpha": np.logspace(-1, 5, 7).tolist()}
SIMPLICITY = simplicity_glasso
