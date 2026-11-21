"""Stacking per feature group.

Stage 1: one ridge per feature group ("expert"), each predicting age from its own matrix entries only.
Stage 2: a ridge combining the experts' predictions, i.e. learning how much to trust each group.
Leakage-free: stage 2 is trained on OUT-OF-FOLD stage-1 predictions (internal CV on the training data),
otherwise every expert would look perfect on data it was fitted on.
With positive=True, stage-2 weights are non-negative, so `group_weights_` reads directly as
"how much each EEG measure contributes" — interpretable, and generic (any number of groups).
"""
import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import feature_table

NAME = "stacking_groups"
_ALPHAS = np.logspace(-3, 5, 17)   # stage-1 penalty, tuned per group by RidgeCV's fast internal CV


class GroupStacking(RegressorMixin, BaseEstimator):
    """Two-stage stacking over feature groups. Needs a DataFrame (column names carry the groups)."""

    def __init__(self, final_alpha=1.0, positive=True, scale=False, n_splits=5, random_state=0):
        self.final_alpha = final_alpha
        self.positive = positive
        self.scale = scale
        self.n_splits = n_splits
        self.random_state = random_state

    def _expert(self):
        ridge = RidgeCV(alphas=_ALPHAS)
        return make_pipeline(StandardScaler(), ridge) if self.scale else ridge

    def fit(self, X, y):
        if not hasattr(X, "columns"):
            raise TypeError("GroupStacking needs a pandas DataFrame with the original column names.")
        groups = feature_table(X.columns)["group"].to_numpy()
        self.groups_ = list(dict.fromkeys(groups))                    # keeps column order
        self.columns_ = [np.where(groups == g)[0] for g in self.groups_]
        Xv, yv = np.asarray(X, dtype=float), np.asarray(y, dtype=float)

        # Stage 1, out-of-fold predictions for training stage 2
        oof = np.zeros((len(yv), len(self.groups_)))
        for tr, va in KFold(self.n_splits, shuffle=True, random_state=self.random_state).split(Xv):
            for k, cols in enumerate(self.columns_):
                oof[va, k] = self._expert().fit(Xv[np.ix_(tr, cols)], yv[tr]).predict(Xv[np.ix_(va, cols)])

        # Stage 2 on out-of-fold predictions; stage 1 refit on all training data
        self.final_ = Ridge(alpha=self.final_alpha, positive=self.positive).fit(oof, yv)
        self.experts_ = [self._expert().fit(Xv[:, cols], yv) for cols in self.columns_]
        self.group_weights_ = dict(zip(self.groups_, self.final_.coef_))
        return self

    def predict(self, X):
        Xv = np.asarray(X, dtype=float)
        stage1 = np.column_stack([e.predict(Xv[:, cols]) for e, cols in zip(self.experts_, self.columns_)])
        return self.final_.predict(stage1)


def build_pipeline():
    from sklearn.pipeline import Pipeline
    return Pipeline([("model", GroupStacking())])


PARAM_GRID = {
    "model__final_alpha": [0.1, 1.0, 10.0, 100.0, 1000.0],
    "model__positive": [True, False],
    "model__scale": [False, True],     # raw or z-scored features inside each expert
}
