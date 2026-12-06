"""Group lasso used directly as the predictor (regularized model: may stand alone, like ridge or elastic net).

Like the lasso, but the penalty acts on whole feature GROUPS (the 78 EEG measures): each measure is kept
entirely or dropped entirely. So the model itself answers "which EEG measures are needed?", and it scales with
the number of measures rather than the number of matrix entries. Raw features (the tangent-space scaling
carries information). Reversible: weights live in the original feature space.
Implementation and tests: src/selection.py, tests/test_selection.py.
"""
from sklearn.pipeline import Pipeline

from src.selection import _ALPHA_RATIOS, GroupLassoRegressor, simplicity_glasso

NAME = "glasso"


def build_pipeline():
    return Pipeline([("model", GroupLassoRegressor())])


PARAM_GRID = {"model__alpha_ratio": list(_ALPHA_RATIOS)}
SIMPLICITY = lambda p: simplicity_glasso(p, "model__alpha_ratio")  # noqa: E731
