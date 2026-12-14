"""How do the selection methods scale with the number of features? (feature selection, objective 1)

The lab may reach ~15 million features (7000 measures x 2080 entries of a 64x64 matrix). We can't test that
size, so we time each selection step on growing embeddings and extrapolate:
  - n = 485 participants (one outer training set),
  - p = 4290 x {1, 4, 16, 64}: the real 4290 features plus simulated ones (Gaussian, same spread as the real
    columns, organised in groups of 55 like the real measures). Runtime depends on the size, not the content.
For each method: wall-clock time of one fit and peak memory traced during it (NumPy allocations; the input
matrix itself is NOT counted). Then a power law  time ~ a * p^b  fitted on the measured points (log-log) and
extrapolated to 15 million features. The data matrix alone at that size is n x p x 8 bytes = 58 GB (float64),
so only methods that can work on chunks of features are realistic there.

    python scripts/scaling.py [--max-mult 64] [--tag laptop]
        -> results/scaling[_TAG].csv, results/scaling_extrapolation[_TAG].csv, figures/scaling[_TAG].png
MI and random forests use all cores (n_jobs=-1); NumPy linear algebra may also use several cores.
Times are wall-clock and machine-specific: use --tag to keep the results of different machines side by side
(saved runs: no tag = 2-core Intel Xeon 2.3 GHz virtual machine, 8 GB RAM; "laptop" = the team's Apple-silicon Mac).
"""
import argparse
import sys
import time
import tracemalloc
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np
import pandas as pd

from src import selection
from src.data import feature_table, load_dataset
from src.fast_perm import CVPermutationSelector, forest_permutation_importance

TARGET_P = 15_000_000
N = 485


def baseline_ranking(X, y):
    """The paper baseline's ranking step: RF (100 trees, all features per split) on 75%, permutation on 25%."""
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.model_selection import train_test_split
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.25, random_state=42)
    rf = RandomForestRegressor(100, n_jobs=-1, random_state=42).fit(Xa, ya)
    return forest_permutation_importance(rf, Xb, yb, n_repeats=5, random_state=42)


def ridge_all(X, y):
    from sklearn.linear_model import Ridge
    return Ridge(alpha=300.0).fit(X, y)


def glasso_iters(X, y, groups, iters=200):
    """Group lasso at one penalty, a FIXED number of iterations (cost per iteration is what scales; the number
    of iterations needed is reported separately from the real data)."""
    return selection.group_lasso_path(X, y, groups, (0.1,), max_iter=iters, tol=0.0)


METHODS = {
    # name: (callable(X, y, groups), max multiple of 4290 to test)
    "correlation filter": (lambda X, y, g: selection.abs_correlation(X, y), 64),
    "mutual information filter": (lambda X, y, g: selection.MutualInfoSelector(k=100).fit(X, y), 16),
    "group lasso (200 iterations)": (lambda X, y, g: glasso_iters(X, y, g), 64),
    "RF permutation filter (5-fold CV)": (lambda X, y, g: CVPermutationSelector(k=100).fit(X, y), 16),
    "paper baseline ranking": (lambda X, y, g: baseline_ranking(X, y), 16),
    "ridge on all features (reference)": (lambda X, y, g: ridge_all(X, y), 64),
}


def make_data(mult, X0, y0, groups0, rng):
    n_extra = X0.shape[1] * (mult - 1)
    if n_extra == 0:
        return X0, groups0
    stds = rng.choice(X0.std(0), n_extra)
    extra = rng.normal(size=(X0.shape[0], n_extra)) * stds
    extra_groups = np.array([f"sim{i // 55}" for i in range(n_extra)], dtype=object)
    return np.hstack([X0, extra]), np.concatenate([groups0, extra_groups])


def measure(fn, X, y, groups):
    selection._CACHE.clear()
    tracemalloc.start()
    t0 = time.perf_counter()
    fn(X, y, groups)
    dt = time.perf_counter() - t0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return dt, peak / 1e6


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-mult", type=int, default=64)
    ap.add_argument("--tag", default="", help="suffix for the output files, e.g. the machine name")
    args = ap.parse_args()
    sfx = f"_{args.tag}" if args.tag else ""
    X, y, ids = load_dataset()
    groups0 = feature_table(X.columns)["group"].to_numpy().astype(object)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), N, replace=False)
    X0, y0 = X.to_numpy()[idx], y.to_numpy()[idx]

    rows = []
    for mult in [1, 4, 16, 64]:
        if mult > args.max_mult:
            break
        Xm, gm = make_data(mult, X0, y0, groups0, rng)
        print(f"p = {Xm.shape[1]:,} features ({Xm.nbytes / 1e9:.2f} GB)", flush=True)
        for name, (fn, max_mult) in METHODS.items():
            if mult > max_mult:
                continue
            dt, mb = measure(fn, Xm, y0, gm)
            rows.append({"method": name, "n_features": Xm.shape[1], "time_s": dt, "peak_mem_mb": mb})
            print(f"   {name:38s} {dt:8.2f} s   {mb:8.1f} MB", flush=True)
        del Xm
    df = pd.DataFrame(rows)

    # power-law fit and extrapolation to 15M features
    fits = []
    for name, d in df.groupby("method"):
        b, a = np.polyfit(np.log(d.n_features), np.log(d.time_s), 1)
        bm, am = np.polyfit(np.log(d.n_features), np.log(np.maximum(d.peak_mem_mb, 1e-3)), 1)
        fits.append({"method": name, "time_exponent": b, "time_at_15M_h": float(np.exp(a) * TARGET_P ** b / 3600),
                     "mem_exponent": bm, "mem_at_15M_gb": float(np.exp(am) * TARGET_P ** bm / 1000)})
    fits = pd.DataFrame(fits).sort_values("time_at_15M_h")
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / f"scaling{sfx}.csv", index=False)
    fits.to_csv(ROOT / "results" / f"scaling_extrapolation{sfx}.csv", index=False)
    print(fits.round(3).to_string(index=False))

    import matplotlib.pyplot as plt
    import plot_style as ps
    ps.apply()
    colors = dict(zip(METHODS, [ps.PALETTE[0], ps.PALETTE[1], ps.PALETTE[3], ps.PALETTE[2], ps.PALETTE[7],
                                "#666666"]))
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4))
    for name, d in df.groupby("method", sort=False):
        ls = "--" if "reference" in name else "-"
        axes[0].plot(d.n_features, d.time_s, marker="o", ms=4, lw=2, ls=ls, color=colors[name], label=name)
        axes[1].plot(d.n_features, d.peak_mem_mb, marker="o", ms=4, lw=2, ls=ls, color=colors[name])
    for ax, lab in zip(axes, ["Time per fit (s)", "Peak traced memory (MB)"]):
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("Number of features (log)"); ax.set_ylabel(lab)
    axes[0].set_title("A. Runtime", loc="left", fontsize=9.5)
    axes[1].set_title("B. Memory (excluding the data itself)", loc="left", fontsize=9.5)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(ROOT / "figures" / f"scaling{sfx}.png")
