"""Control for the scalp maps: do they show where AGE information sits, or only the shape of the lab's PCA?

Each map is m_e = sum_i a_i U[e,i]^2 (scripts/scalp_maps.py). Because every map goes through the squared PCA
loadings, maps could look alike whatever the weights a_i. Two controls, per measure:
  A. Equal weights (a_i = 1): the PCA's own spatial footprint, with no age information at all.
  B. Shuffled predictions (200 permutations of the out-of-fold predictions across participants): the maps one gets
     when the predictions carry no relation to the features.
Reported per measure:
  r_equal   = spatial correlation between the age map and control A (|r| close to 1: the map is the PCA shape)
  r_null    = median |spatial correlation| between the age map and the shuffled maps
  focus     = share of the map's |m| that falls on 9 parieto-occipital electrodes, and the same share in the
              shuffled maps (95th percentile): the age map is "posterior because of age" only if it exceeds them.
    python scripts/scalp_maps_control.py   -> results/scalp_maps_control.csv, figures/scalp_maps_control.png
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd

from scalp_maps import load_loadings
from src.data import feature_table, load_dataset

POSTERIOR = ["PO7", "PO8", "PO3", "PO4", "POz", "O1", "O2", "Oz", "Pz"]
N_PERM = 200


def diag_pattern(Xd, yhat):
    Xc, vc = Xd - Xd.mean(0), yhat - yhat.mean()
    return Xc.T @ vc / (len(vc) - 1) / vc.var(ddof=1)


if __name__ == "__main__":
    X, y, ids = load_dataset()
    ft = feature_table(X.columns).reset_index(drop=True)
    preds = pd.read_csv(ROOT / "results" / "ridge_raw" / "predictions.csv").set_index("participant_id")
    yhat = preds.loc[ids.astype(str).tolist(), "pred"].to_numpy()
    top = list(pd.read_csv(ROOT / "results" / "scalp_maps.csv", index_col=0).columns[:6])
    rng = np.random.default_rng(0)
    perms = [rng.permutation(len(yhat)) for _ in range(N_PERM)]
    rows, maps = [], {}
    for m in top:
        sel = ft[(ft.group == m) & ft.is_diag].sort_values("i").index.to_numpy()
        Xd = X.to_numpy()[:, sel]
        U, chans = load_loadings(m)
        post = np.isin(chans, POSTERIOR)
        age_map = (U ** 2) @ diag_pattern(Xd, yhat)
        equal_map = (U ** 2) @ np.ones(U.shape[1])
        null_maps = [(U ** 2) @ diag_pattern(Xd, yhat[p]) for p in perms]
        focus = lambda v: np.abs(v[post]).sum() / np.abs(v).sum()  # noqa: E731
        r_null = [abs(np.corrcoef(age_map, n)[0, 1]) for n in null_maps]
        rows.append({"measure": m,
                     "r_equal": np.corrcoef(age_map, equal_map)[0, 1],
                     "r_null_median": float(np.median(r_null)),
                     "focus_age": focus(age_map), "focus_equal": focus(equal_map),
                     "focus_null_p95": float(np.percentile([focus(n) for n in null_maps], 95)),
                     "share_posterior_electrodes": post.mean()})
        maps[m] = (age_map, equal_map, chans)
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "results" / "scalp_maps_control.csv", index=False)
    print(out.round(3).to_string(index=False))

    import matplotlib.pyplot as plt
    import mne
    import plot_style as ps
    ps.apply()
    chans = maps[top[0]][2]
    info = mne.create_info(chans, sfreq=250.0, ch_types="eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"))
    fig, axes = plt.subplots(2, len(top), figsize=(1.25 * len(top), 2.9))
    for j, m in enumerate(top):
        age_map, equal_map, _ = maps[m]
        mne.viz.plot_topomap(age_map / np.abs(age_map).max(), info, axes=axes[0, j], show=False, cmap="RdBu_r",
                             vlim=(-1, 1), contours=0)
        mne.viz.plot_topomap(equal_map / np.abs(equal_map).max(), info, axes=axes[1, j], show=False, cmap="RdBu_r",
                             vlim=(-1, 1), contours=0)
        axes[0, j].set_title(m.replace("_", " "), fontsize=6.5)
    axes[0, 0].text(-0.25, 0.5, "age map", transform=axes[0, 0].transAxes, rotation=90, va="center", fontsize=7)
    axes[1, 0].text(-0.25, 0.5, "PCA only\n(equal weights)", transform=axes[1, 0].transAxes, rotation=90,
                    va="center", ha="center", fontsize=7)
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.02, wspace=0.05, hspace=0.15)
    fig.savefig(ROOT / "figures" / "scalp_maps_control.png", dpi=250)
