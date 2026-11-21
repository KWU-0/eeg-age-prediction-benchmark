"""Brain-age bias correction, usable around any pipeline.

Models trained to minimize error shrink predictions toward the mean age: the young are predicted too
old, the old too young. The bias is described by a line  pred = a + b * age  with slope b < 1.
The correction inverts it:  corrected = (pred - a) / b.

Leakage-free: a and b are estimated on the TRAINING data only, from out-of-fold predictions
(internal cross-validation), because in-sample predictions of a flexible model (e.g. ridge with tiny
alpha) are nearly perfect and would show no bias. The test participants' true ages are never used.

Expected trade-off: errors become more even across ages, but the overall MAE usually gets slightly
worse (the shrinkage that is undone was lowering the error).
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import KFold, cross_val_predict


class BiasCorrected(RegressorMixin, BaseEstimator):
    """Wrap a regressor/pipeline; correct its predictions for regression-to-the-mean bias."""

    def __init__(self, estimator, n_splits=5, min_slope=0.1, random_state=0):
        self.estimator = estimator
        self.n_splits = n_splits
        self.min_slope = min_slope          # guards against dividing by a near-zero slope
        self.random_state = random_state

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        cv = KFold(self.n_splits, shuffle=True, random_state=self.random_state)
        oof = cross_val_predict(clone(self.estimator), X, y, cv=cv)
        self.slope_, self.intercept_ = np.polyfit(y, oof, 1)
        self.slope_ = max(self.slope_, self.min_slope)
        self.estimator_ = clone(self.estimator).fit(X, y)
        return self

    def predict(self, X):
        return (self.estimator_.predict(X) - self.intercept_) / self.slope_

    @property
    def named_steps(self):  # lets the harness find the wrapped pipeline's 'select' / 'model' steps
        return getattr(self.estimator_, "named_steps", {})
