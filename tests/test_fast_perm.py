"""Fast permutation importance must equal brute force with the same shuffles."""
import sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from src.fast_perm import forest_permutation_importance

def brute(rf, X, y, n_repeats, seed):
    rng = np.random.default_rng(seed); base = np.abs(rf.predict(X) - y).mean()
    imp = np.zeros((n_repeats, X.shape[1]))
    for r in range(n_repeats):
        perm = rng.permutation(len(y))
        for f in range(X.shape[1]):
            Xp = X.copy(); Xp[:, f] = X[perm, f]
            imp[r, f] = np.abs(rf.predict(Xp) - y).mean() - base
    return imp.mean(0)

def test_equal():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 40)).astype(np.float32).astype(float); y = X[:, 0] * 3 + X[:, 1] + rng.normal(size=80)
    rf = RandomForestRegressor(50, max_features="sqrt", random_state=0).fit(X[:60], y[:60])
    a = forest_permutation_importance(rf, X[60:], y[60:], 3, 1); b = brute(rf, X[60:], y[60:], 3, 1)
    assert np.allclose(a, b, atol=1e-6), np.abs(a - b).max()

if __name__ == "__main__":
    test_equal(); print("equal to brute force: OK")
    import pandas as pd
    from src.data import load_dataset
    X, y, _ = load_dataset(); X, y = X.to_numpy(), y.to_numpy()
    rf = RandomForestRegressor(100, n_jobs=1, random_state=0).fit(X[:130], y[:130])
    t = time.time(); forest_permutation_importance(rf, X[130:165], y[130:165], 5); print(f"4290 features, 100 trees (max_features=1.0), 5 repeats: {time.time()-t:.1f} s")
