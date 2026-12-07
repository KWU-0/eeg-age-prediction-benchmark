"""Two checks with the lab's per-participant AVERAGE values of the 78 measures (median over epochs, mean over
electrodes): data/dortmund_eeg_RawAVG_embeddings_ses-1.csv.

1. Does the covariance embedding carry more age information than the measures' average levels?
   Ridge on the 78 averages (z-scored) vs ridge on the embedding (ridge_raw) vs both together, under the same
   shared nested CV; saved as pipelines avg78_ridge and embedding_avg_ridge (results/<NAME>/), so they also appear
   in scripts/paired_compare.py.
2. Do well-known EEG age markers go in the direction reported in the literature? Spearman correlation of the
   average value with age (monotonic trend only: several measures are known to change non-linearly with age, so
   this is a sanity check, not a developmental analysis).

    python scripts/averages_check.py   -> results/averages_vs_embedding.csv, results/age_markers.csv,
                                          figures/age_markers.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data import DATA_DIR, load_dataset
from src.evaluate import run_nested_cv
from src.splits import load_splits

AVERAGES_FILE = DATA_DIR / "dortmund_eeg_RawAVG_embeddings_ses-1.csv"

# measure, expected direction with adult age, short description (directions as commonly reported; see README)
MARKERS = [
    ("iapf", "-", "individual alpha peak frequency (alpha slowing)"),
    ("aperiodic_exponent", "-", "aperiodic 1/f exponent (spectrum flattens)"),
    ("envelopemean_alpha", "-", "alpha amplitude envelope"),
    ("fooofed_pow_alpha", "-", "periodic alpha power"),
    ("iapp", "-", "individual alpha peak power"),
    ("relative_amplitude_beta", "+", "relative beta amplitude"),
    ("relative_amplitude_theta", "-", "relative theta amplitude"),
]


def load_averages(ids):
    a = pd.read_csv(AVERAGES_FILE)
    a = a.rename(columns={a.columns[0]: "participant_id"}).set_index("participant_id")
    ids = pd.Index(np.asarray(ids).astype(str))
    missing = ids.difference(a.index)
    if len(missing):
        raise ValueError(f"{len(missing)} participants have no averages, e.g. {list(missing[:3])}")
    return a.loc[ids].reset_index(drop=True)


if __name__ == "__main__":
    X, y, ids = load_dataset()
    folds = load_splits(ids)
    A = load_averages(ids)
    alphas = np.logspace(-3, 5, 17).tolist()

    rows = []
    runs = {
        "avg78_ridge": (A, Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                        {"model__alpha": alphas}),
        "embedding_avg_ridge": (pd.concat([X, A.add_prefix("avg_")], axis=1),
                                Pipeline([("scale", StandardScaler()), ("model", Ridge())]),
                                {"scale": [StandardScaler(), "passthrough"], "model__alpha": alphas}),
    }
    for name, (M, pipe, grid) in runs.items():
        r = run_nested_cv(name, pipe, grid, M, y, ids, folds, on_over_budget="warn", verbose=False)
        f = r["folds"]
        rows.append({"pipeline": name, "n_features": M.shape[1], "mae": f.mae.mean(), "mae_sd": f.mae.std(),
                     "r2": f.r2.mean()})
    ref = pd.read_csv(ROOT / "results" / "ridge_raw" / "folds.csv")
    rows.insert(1, {"pipeline": "ridge_raw (embedding)", "n_features": X.shape[1], "mae": ref.mae.mean(),
                    "mae_sd": ref.mae.std(), "r2": ref.r2.mean()})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "averages_vs_embedding.csv", index=False)
    print(out.round(3).to_string(index=False))

    m_rows = []
    for col, expected, desc in MARKERS:
        rho, p = spearmanr(A[col], y)
        m_rows.append({"measure": col, "description": desc, "expected_direction": expected,
                       "spearman_rho": rho, "p_value": p,
                       "matches": (rho < 0) == (expected == "-") and p < 0.05})
    markers = pd.DataFrame(m_rows)
    markers.to_csv(ROOT / "results" / "age_markers.csv", index=False)
    print(markers.round(4).to_string(index=False))

    # figure: average value vs age for four markers, with the median per decade
    import matplotlib.pyplot as plt
    import plot_style as ps
    ps.apply()
    show = ["iapf", "aperiodic_exponent", "envelopemean_alpha", "relative_amplitude_beta"]
    fig, axes = plt.subplots(1, 4, figsize=(7.4, 2.2))
    decade = (y // 10) * 10
    for ax, col in zip(axes, show):
        rho = markers.set_index("measure").loc[col, "spearman_rho"]
        ax.scatter(y, A[col], s=4, color=ps.PALETTE[0], alpha=0.25, lw=0)
        med = pd.Series(A[col].to_numpy()).groupby(decade.to_numpy()).median()
        ax.plot(med.index + 5, med.values, color=ps.INK, lw=1.8, marker="o", ms=3)
        ax.set_title(f"{col}\nSpearman ρ = {rho:+.2f}", fontsize=7.5, loc="left")
        ax.set_xlabel("Age (years)", fontsize=7.5)
        ax.tick_params(labelsize=7)
    axes[0].set_ylabel("Average value", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(ROOT / "figures" / "age_markers.png")
