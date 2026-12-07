"""Scalp maps: where on the head the age-related information of each EEG measure sits.

Each of the 78 measures has its own PCA: 10 spatial components, each a weighting of the 64 electrodes
(data/PCA_components/<measure>.csv, 10 rows x 64 electrode columns, from the lab). The embedding's diagonal
entry (i, i) of a measure describes how much the measure varies over epochs along component i.

For each measure we take the cross-validated Haufe pattern of its 10 diagonal entries,
    a_i = cov(x_ii, yhat_oof) / var(yhat_oof)      (out-of-fold predictions of a reference pipeline),
and project it onto the electrodes through the squared loadings of the components:
    m_e = sum_i a_i * U[e, i]^2 .
m_e > 0: the measure fluctuates more (over epochs) at electrode e in participants predicted older; m_e < 0: less.
Only diagonal entries are used: they carry most of the age information (README, Interpretation) and are the most
reliable over time according to the lab, and they avoid any assumption about how off-diagonal entries are
scaled. The projection ignores the tangent-space reference, so read the maps as approximate spatial summaries.
Each map is scaled to its own maximum (measures have different units).

    python scripts/scalp_maps.py [pipeline] [n_measures]   (default: ridge_raw, 6)
    -> figures/scalp_maps.png, results/scalp_maps.csv (electrode x measure values, unscaled)
Needs MNE-Python (pip install mne) for the electrode positions and the topographic plots.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd

from src.data import DATA_DIR, feature_table, load_dataset

PCA_DIR = DATA_DIR / "PCA_components"


def load_loadings(measure):
    """64 x 10 matrix U (electrodes x components) and the electrode names."""
    c = pd.read_csv(PCA_DIR / f"{measure}.csv", index_col=0)
    return c.T.to_numpy(), list(c.columns)


def electrode_map(pattern, ft, measure):
    sel = ft[(ft.group == measure) & ft.is_diag].sort_values("i")
    a = pattern[sel.index.to_numpy()]                    # (10,) pattern of the diagonal entries, by component i
    U, chans = load_loadings(measure)
    return (U ** 2) @ a, chans


if __name__ == "__main__":
    pipeline = sys.argv[1] if len(sys.argv) > 1 else "ridge_raw"
    n_show = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    X, y, ids = load_dataset()
    ft = feature_table(X.columns).reset_index(drop=True)
    preds = pd.read_csv(ROOT / "results" / pipeline / "predictions.csv").set_index("participant_id")
    yhat = preds.loc[ids.astype(str).tolist(), "pred"].to_numpy()
    Xv = X.to_numpy()
    Xc, vc = Xv - Xv.mean(0), yhat - yhat.mean()
    pattern = Xc.T @ vc / (len(vc) - 1) / vc.var(ddof=1)
    corr = np.abs(X.corrwith(pd.Series(yhat))).to_numpy()

    # measures ranked by mean |corr(feature, prediction)| of their entries (same ranking as interpret.py)
    rank = pd.Series(corr).groupby(ft.group.to_numpy()).mean().sort_values(ascending=False)
    maps, chans = {}, None
    for m in rank.index:
        vals, ch = electrode_map(pattern, ft, m)
        if chans is None:
            chans = ch
        elif ch != chans:
            raise ValueError(f"Electrode order differs for {m}")
        maps[m] = vals
    out = pd.DataFrame(maps, index=chans)
    out.to_csv(ROOT / "results" / "scalp_maps.csv")
    print("Top measures:", list(rank.index[:n_show]))

    import matplotlib.pyplot as plt
    import mne
    import plot_style as ps
    ps.apply()
    info = mne.create_info(chans, sfreq=250.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"))
    top = list(rank.index[:n_show])
    fig, axes = plt.subplots(1, n_show, figsize=(1.25 * n_show, 2.05))
    for ax, m in zip(np.atleast_1d(axes), top):
        v = out[m].to_numpy()
        v = v / np.max(np.abs(v))
        im, _ = mne.viz.plot_topomap(v, info, axes=ax, show=False, cmap="RdBu_r", vlim=(-1, 1),
                                     contours=0, sensors=True)
        ax.set_title(m.replace("_", " "), fontsize=6.5)
    cax = fig.add_axes([0.35, 0.2, 0.3, 0.035])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([-1, 0, 1])
    cb.set_ticklabels(["lower with age", "0", "higher with age"])
    cb.ax.tick_params(labelsize=6)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.86, bottom=0.3, wspace=0.05)
    fig.savefig(ROOT / "figures" / "scalp_maps.png", dpi=300)
    fig.savefig(ROOT / "figures" / "scalp_maps.pdf")
