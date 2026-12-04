"""Ensemble of the three top linear pipelines: average of PLS, ridge and PCA + ridge predictions.

When good models make partly different errors, averaging their predictions often gives a small gain
for free. Each member is tuned on its own inside each training set (internal 5-fold CV on training
data only, so the outer test fold stays untouched), on raw features, which did best before.
Reversible: an average of linear models is a linear model.
"""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import VotingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline

NAME = "ensemble_linear"
_ALPHAS = np.logspace(-4, 5, 19)
_CV = KFold(5, shuffle=True, random_state=0)


def build_pipeline():
    pls = GridSearchCV(PLSRegression(scale=False, max_iter=1000), {"n_components": [1, 2, 3, 5, 8, 12, 20]},
                       cv=_CV, scoring="neg_mean_absolute_error")
    ridge = RidgeCV(alphas=_ALPHAS)
    pca_ridge = GridSearchCV(Pipeline([("reduce", PCA(svd_solver="full")), ("ridge", RidgeCV(alphas=_ALPHAS))]),
                             {"reduce__n_components": [20, 50, 100]}, cv=_CV, scoring="neg_mean_absolute_error")
    return Pipeline([("model", VotingRegressor([("pls", pls), ("ridge", ridge), ("pca_ridge", pca_ridge)]))])


PARAM_GRID = {}   # members tune themselves; nothing left to tune at the ensemble level
