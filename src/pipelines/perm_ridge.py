"""Random-forest permutation importance as a FILTER, then ridge (two steps).

Separates the two halves of the paper's method: same kind of ranking as the baseline (but averaged over 5
internal folds x 5 repeats, which makes it about twice as stable across folds), followed by ridge instead of a
random forest. If this beats the baseline by a lot, the forest, not the selection, was the weak link.
Uses the exact fast permutation importance of src/fast_perm.py.
"""
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.fast_perm import CVPermutationSelector
from src.pipelines.corr_ridge import K_GRID
from src.selection import simplicity_k

NAME = "perm_ridge"


def build_pipeline():
    return Pipeline([("select", CVPermutationSelector()), ("model", Ridge())])


PARAM_GRID = {"select__k": K_GRID, "model__alpha": np.logspace(-1, 5, 7).tolist()}
SIMPLICITY = simplicity_k
