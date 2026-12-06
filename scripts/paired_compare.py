"""Paired comparison of pipelines on the shared outer folds.

Every participant is predicted exactly once per pipeline (outer test folds are shared), so pipelines can be
compared on the SAME people: diff_i = |err_A,i| - |err_B,i|. This is much more sensitive than comparing
fold-level mean ± std. Reported per pair:
  - mean MAE difference with a 95% bootstrap CI (resampling participants),
  - Wilcoxon signed-rank p-value on the paired absolute errors (treats participants as independent),
  - Nadeau-Bengio corrected resampled t-test (Nadeau & Bengio 2003, Machine Learning 52:239-281) on the
    per-fold MAE differences. The outer training sets overlap (each pair shares ~75% of its participants), so
    fold scores are correlated and a plain t-test is overconfident; the correction inflates the variance by
    (1/K + n_test/n_train) instead of 1/K. This is the main test to report. With only K = 5 folds it is
    conservative: a "tie" means "no evidence of a difference", not "proven equal".
  - Holm-adjusted p-values for both tests: we compare ~20 pipelines with the reference, so some would look
    significant at p < 0.05 by chance alone; Holm's step-down method controls the chance of ANY false positive
    (family-wise error rate) across all comparisons in the table.
  - share of the 5 outer folds where A beats B.

Usage: python scripts/paired_compare.py [reference_pipeline]   (default reference: ridge_raw)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t as t_dist
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parents[1] / "results"


def load_errors():
    errs = {}
    for f in sorted(RESULTS.glob("*/predictions.csv")):
        p = pd.read_csv(f).set_index("participant_id").sort_index()
        errs[f.parent.name] = p.assign(abs_err=(p["pred"] - p["age"]).abs())
    return errs


def nadeau_bengio(fold_diffs, n_train, n_test):
    """Corrected resampled t-test on per-fold score differences; returns (t, two-sided p)."""
    d = np.asarray(fold_diffs, dtype=float)
    k = len(d)
    var = d.var(ddof=1)
    if var == 0:
        return 0.0, 1.0
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var)
    return float(t), float(2 * t_dist.sf(abs(t), df=k - 1))


def holm(pvalues):
    """Holm step-down adjusted p-values (same order as the input)."""
    p = np.asarray(pvalues, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adj[i] = running
    return adj


def compare(a, b, n_boot=5000, seed=0):
    common = a.index.intersection(b.index)
    d = (a.loc[common, "abs_err"] - b.loc[common, "abs_err"]).to_numpy()
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    fold_a = a.loc[common].groupby("outer_fold")["abs_err"].mean()
    fold_b = b.loc[common].groupby("outer_fold")["abs_err"].mean()
    n = len(common)
    n_test = n / len(fold_a)                       # average outer test-fold size
    _, nb_p = nadeau_bengio(fold_a - fold_b, n_train=n - n_test, n_test=n_test)
    return {"mae_diff": d.mean(), "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5),
            "nb_p": nb_p, "wilcoxon_p": wilcoxon(d).pvalue, "folds_won": (fold_a < fold_b).mean()}


if __name__ == "__main__":
    ref = sys.argv[1] if len(sys.argv) > 1 else "ridge_raw"
    errs = load_errors()
    rows = [{"pipeline": n, "mae": e["abs_err"].mean(), **compare(e, errs[ref])}
            for n, e in errs.items() if n != ref]
    out = pd.DataFrame(rows)
    out["nb_p_holm"] = holm(out["nb_p"])
    out["wilcoxon_p_holm"] = holm(out["wilcoxon_p"])
    out = out[["pipeline", "mae", "mae_diff", "ci_low", "ci_high", "nb_p", "nb_p_holm", "wilcoxon_p",
               "wilcoxon_p_holm", "folds_won"]].sort_values("mae")
    print(f"Paired vs reference '{ref}' (MAE {errs[ref]['abs_err'].mean():.2f}); mae_diff < 0 means better than reference")
    print(out.round(3).to_string(index=False))
    print("nb_p: Nadeau-Bengio corrected t-test (main test); *_holm: adjusted for all comparisons in this table.")
    out.to_csv(RESULTS / f"paired_vs_{ref}.csv", index=False)
