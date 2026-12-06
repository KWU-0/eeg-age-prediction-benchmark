"""Checks for src/selection.py:  python tests/test_selection.py"""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.feature_selection import SelectKBest, f_regression
from src.selection import abs_correlation, group_lasso_path


def test_correlation_matches_sklearn():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, 300)); y = X[:, :5].sum(1) + rng.normal(size=100)
    a = np.argsort(-abs_correlation(X, y, chunk_size=64))[:20]
    b = np.argsort(-SelectKBest(f_regression, k=20).fit(X, y).scores_)[:20]
    assert set(a) == set(b)


def test_group_lasso_optimality():
    """KKT conditions of the group lasso: for a zero group, ||X_g^T r||/n <= alpha*sqrt(p_g);
    for a non-zero group, X_g^T r / n = alpha*sqrt(p_g) * w_g/||w_g||  (r = residual)."""
    rng = np.random.default_rng(1)
    n, G, s = 150, 30, 8
    groups = np.repeat(np.arange(G), s)
    X = rng.normal(size=(n, G * s))
    y = X[:, :s] @ rng.normal(size=s) + 0.5 * X[:, s:2 * s] @ rng.normal(size=s) + rng.normal(size=n)
    path, amax = group_lasso_path(X, y, groups, (0.5, 0.2, 0.05), max_iter=20000, tol=1e-10)
    Xc, yc = X - X.mean(0), y - y.mean()
    for ratio, (w, b) in path.items():
        alpha = ratio * amax
        r = yc - Xc @ w
        for g in range(G):
            m = groups == g
            gr = Xc[:, m].T @ r / n
            if np.all(w[m] == 0):
                assert np.linalg.norm(gr) <= alpha * np.sqrt(s) * (1 + 1e-4)
            else:
                target = alpha * np.sqrt(s) * w[m] / np.linalg.norm(w[m])
                assert np.allclose(gr, target, atol=1e-5 * max(1, alpha)), (ratio, g)


def test_group_lasso_vs_skglm():
    try:
        from skglm import GroupLasso as _  # noqa
        from skglm.estimators import GroupLasso
    except ImportError:
        print("  (skglm not installed: comparison skipped)"); return
    rng = np.random.default_rng(2)
    n, G, s = 120, 20, 5
    groups = np.repeat(np.arange(G), s)
    X = rng.normal(size=(n, G * s)); y = X[:, :s].sum(1) + rng.normal(size=n)
    path, amax = group_lasso_path(X, y, groups, (0.2,), max_iter=20000, tol=1e-10)
    Xc, yc = X - X.mean(0), y - y.mean()
    ref = GroupLasso(groups=s, alpha=0.2 * amax, weights=np.sqrt(np.full(G, s)), fit_intercept=False, tol=1e-10,
                     max_iter=1000).fit(Xc, yc)
    assert np.allclose(path[0.2][0], ref.coef_, atol=1e-5), np.abs(path[0.2][0] - ref.coef_).max()


if __name__ == "__main__":
    for t in [test_correlation_matches_sklearn, test_group_lasso_optimality, test_group_lasso_vs_skglm]:
        t0 = time.time(); t(); print(f"{t.__name__}: OK ({time.time() - t0:.1f} s)")
