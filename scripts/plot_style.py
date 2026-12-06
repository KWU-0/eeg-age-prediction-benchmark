"""Shared figure style: one categorical palette in a fixed order, recessive axes, thin marks.
Colors follow the entity (a method keeps its color in every figure)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

# Fixed method -> color mapping, shared by every figure
METHOD_COLORS = {
    "corr_ridge": PALETTE[0], "mi_ridge": PALETTE[1], "perm_ridge": PALETTE[2], "glasso_ridge": PALETTE[3],
    "svr_rbf": PALETTE[4], "mi_svr": PALETTE[6], "glasso": PALETTE[5], "baseline_perm_rf": PALETTE[7],
}
METHOD_LABELS = {
    "corr_ridge": "Correlation filter + ridge", "mi_ridge": "Mutual-information filter + ridge",
    "perm_ridge": "RF permutation filter + ridge", "glasso_ridge": "Group lasso (groups) + ridge",
    "svr_rbf": "Correlation filter + SVR", "mi_svr": "Mutual-information filter + SVR",
    "glasso": "Group lasso", "baseline_perm_rf": "Paper baseline (permutation + RF)",
}


def apply():
    plt.rcParams.update({
        "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "axes.axisbelow": True, "legend.frameon": False, "savefig.dpi": 200, "figure.dpi": 100,
    })
