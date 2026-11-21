"""Partial least squares regression (PLS).

Compresses all features into a few components chosen to covary with age (unlike PCA, which ignores
age), then regresses on them. Suited to many correlated features carrying a diffuse signal.
Reversible: the model's coefficients live in the original feature space.
`scale` (z-score inside PLS or not) is tuned, so this also tests raw vs standardized features.
"""
from sklearn.cross_decomposition import PLSRegression
from sklearn.pipeline import Pipeline

NAME = "pls"


def build_pipeline():
    return Pipeline([("model", PLSRegression(max_iter=1000))])


PARAM_GRID = {
    "model__n_components": [1, 2, 3, 5, 8, 12, 20],
    "model__scale": [True, False],
}
