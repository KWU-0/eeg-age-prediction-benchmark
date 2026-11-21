"""Trivial reference: always predict the mean age of the training set. Every pipeline must beat it."""
from sklearn.dummy import DummyRegressor
from sklearn.pipeline import Pipeline

NAME = "dummy_mean"


def build_pipeline():
    return Pipeline([("model", DummyRegressor(strategy="mean"))])


PARAM_GRID = {}
