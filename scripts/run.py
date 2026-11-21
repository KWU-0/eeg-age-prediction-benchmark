"""Run any pipeline under the shared nested CV.

    python scripts/run.py baseline                # src/pipelines/baseline.py
    python scripts/run.py ridge --budget 10       # src/pipelines/ridge.py, stop if estimated > 10 min
    python scripts/run.py baseline --warn         # only warn if over budget, run anyway
    python scripts/run.py pls --bias-correct      # same pipeline + brain-age bias correction -> pls_bc

A pipeline module in src/pipelines/ must define NAME (results folder name), build_pipeline() and PARAM_GRID.
Results: results/<NAME>/
"""
import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.bias import BiasCorrected
from src.data import load_dataset
from src.evaluate import ComputationTooLong, run_nested_cv
from src.splits import load_splits

parser = argparse.ArgumentParser()
parser.add_argument("pipeline", help="module name in src/pipelines/, e.g. baseline or ridge")
parser.add_argument("--budget", type=float, default=60, help="time budget in minutes (default 60)")
parser.add_argument("--warn", action="store_true", help="warn instead of stopping when over budget")
parser.add_argument("--bias-correct", action="store_true",
                    help="wrap the pipeline in the brain-age bias correction (results saved as <NAME>_bc)")
args = parser.parse_args()

module = importlib.import_module(f"src.pipelines.{args.pipeline}")
name, pipeline, grid = module.NAME, module.build_pipeline(), module.PARAM_GRID
if args.bias_correct:
    name, pipeline = f"{name}_bc", BiasCorrected(pipeline)
    grid = {f"estimator__{k}": v for k, v in grid.items()}
X, y, ids = load_dataset()
folds = load_splits(ids)
try:
    run_nested_cv(name, pipeline, grid, X, y, ids, folds,
                  time_budget_min=args.budget, on_over_budget="warn" if args.warn else "raise")
except ComputationTooLong as e:
    sys.exit(f"Stopped before the full run: {e}")
