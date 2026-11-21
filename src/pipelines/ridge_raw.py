"""Ridge on the RAW features (no z-scoring).

If the embeddings are tangent-space vectors, their relative scales (diagonal vs off-diagonal entries)
are meaningful; z-scoring erases that. Compare with ridge_all (z-scored) to see which is better.
The data is already centered, so no centering step is needed (Ridge fits an intercept anyway).
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

NAME = "ridge_raw"


def build_pipeline():
    return Pipeline([("model", Ridge())])


PARAM_GRID = {"model__alpha": np.logspace(-4, 5, 19).tolist()}
