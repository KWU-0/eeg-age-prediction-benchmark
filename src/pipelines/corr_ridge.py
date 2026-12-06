"""Correlation filter, then ridge (two steps).

(1) Keep the k features most correlated with age (absolute Pearson r, training data only). This is the
simplest and cheapest selection there is: one pass over the data, done in chunks of features, so it scales to
the lab's future ~15 million features. Every other selection method should beat it to justify its cost.
(2) Ridge on the raw kept features. k is tuned in the inner loop ("all" included, so the benchmark shows
whether selecting helps at all). Reversible: ridge weights on the kept features, zero elsewhere.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.selection import CorrelationSelector, simplicity_k

NAME = "corr_ridge"
K_GRID = [10, 50, 100, 200, 500, 1000, 2000, "all"]


def build_pipeline():
    return Pipeline([("select", CorrelationSelector()), ("model", Ridge())])


PARAM_GRID = {"select__k": K_GRID, "model__alpha": np.logspace(-1, 5, 7).tolist()}
SIMPLICITY = simplicity_k
