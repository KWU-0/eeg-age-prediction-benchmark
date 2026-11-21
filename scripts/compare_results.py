"""Compare every pipeline saved in results/: one summary table and one figure.

    python scripts/compare_results.py                       # all pipelines in results/
    python scripts/compare_results.py ridge_all dummy_mean  # only these

Outputs: results/summary.csv and figures/comparison_mae.png
Because all pipelines share the same outer folds, the figure connects each fold across pipelines:
a pipeline is convincingly better if it wins on most folds, not just on average.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import RESULTS_DIR

FIGURES_DIR = ROOT / "figures"

wanted = sys.argv[1:]
paths = sorted(RESULTS_DIR.glob("*/folds.csv"))
if wanted:
    paths = [p for p in paths if p.parent.name in wanted]
if not paths:
    sys.exit("No results found. Run a pipeline first: python scripts/run.py <pipeline>")

folds = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
if "bias_slope" not in folds:
    folds["bias_slope"] = np.nan

# Summary table, best (lowest mean MAE) first
summary = folds.groupby("pipeline").agg(
    mae_mean=("mae", "mean"), mae_std=("mae", "std"),
    rmse_mean=("rmse", "mean"), r2_mean=("r2", "mean"), bias_slope=("bias_slope", "mean"),
    n_selected_median=("n_selected", "median"), time_min=("time_s", lambda t: t.sum() / 60),
).sort_values("mae_mean")
summary.round(2).to_csv(RESULTS_DIR / "summary.csv")
print(summary.round(2).to_string())

# Figure: MAE per outer fold, folds connected across pipelines
order = summary.index.tolist()
wide = folds.pivot(index="outer_fold", columns="pipeline", values="mae")[order]
fig, ax = plt.subplots(figsize=(1.6 * len(order) + 2, 4))
for fold, row in wide.iterrows():
    ax.plot(range(len(order)), row.values, color="gray", alpha=0.4, lw=1)
ax.scatter([i for i in range(len(order)) for _ in wide.index], wide.T.values.ravel(),
           color="gray", s=15, zorder=2, label="outer fold")
ax.errorbar(range(len(order)), summary["mae_mean"], yerr=summary["mae_std"], fmt="o",
            color="crimson", ms=8, capsize=4, zorder=3, label="mean ± std")
ax.set_xticks(range(len(order)), order, rotation=20, ha="right")
ax.set_ylabel("MAE (years)")
ax.set_title("Age prediction error per pipeline (lower is better)")
ax.legend(frameon=False)
plt.tight_layout()
FIGURES_DIR.mkdir(exist_ok=True)
plt.savefig(FIGURES_DIR / "comparison_mae.png", dpi=200)
print(f"\nSaved {RESULTS_DIR / 'summary.csv'} and {FIGURES_DIR / 'comparison_mae.png'}")
