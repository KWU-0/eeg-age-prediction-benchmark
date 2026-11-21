"""Shared nested cross-validation splits.

Generated ONCE, saved to splits/nested_splits.json, committed, and loaded by every pipeline,
so all methods are compared on exactly the same participants in every fold.

Folds are stored as participant IDs (not row positions): if the dataset changes (new participants,
different order), loading fails loudly instead of silently mixing people up.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
SPLITS_FILE = ROOT / "splits" / "nested_splits.json"

N_OUTER = 5
N_INNER = 5
N_BINS = 5     # quantile bins of the target used for stratification
SEED = 42


def target_strata(y, n_splits, n_bins=N_BINS):
    """Quantile bins of y, with fewer bins if some would be too small to appear in every fold."""
    y = np.asarray(y, dtype=float)
    for b in range(n_bins, 1, -1):
        bins = pd.qcut(y, q=b, labels=False, duplicates="drop")
        if np.bincount(bins).min() >= n_splits:
            return bins
    return np.zeros(len(y), dtype=int)  # too few samples to stratify


def make_nested_splits(ids, y, n_outer=N_OUTER, n_inner=N_INNER, n_bins=N_BINS, seed=SEED):
    ids, y = np.asarray(ids).astype(str), np.asarray(y, dtype=float)
    if len(np.unique(ids)) != len(ids):
        raise ValueError("Participant IDs are not unique.")

    outer_cv = StratifiedKFold(n_outer, shuffle=True, random_state=seed)
    folds = []
    for k, (tr, te) in enumerate(outer_cv.split(ids, target_strata(y, n_outer, n_bins))):
        inner_cv = StratifiedKFold(n_inner, shuffle=True, random_state=seed + k + 1)
        inner_val = [ids[tr][va].tolist() for _, va in inner_cv.split(tr, target_strata(y[tr], n_inner, n_bins))]
        folds.append({"outer": k, "test": ids[te].tolist(), "inner_val": inner_val})

    return {"n_participants": len(ids), "n_outer": n_outer, "n_inner": n_inner,
            "n_bins": n_bins, "seed": seed, "folds": folds}


def save_splits(splits, path=SPLITS_FILE, overwrite=False):
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists. These splits are shared by the whole team: "
                              "only regenerate on purpose (overwrite=True) and tell everyone.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(splits))


def load_splits(ids, path=SPLITS_FILE):
    """Return folds as row positions for the given ids (the order returned by load_dataset).

    Each fold: {"outer", "train", "test", "inner"}, where train/test are positions in the full data
    and inner is a list of (train, val) positions *within the outer training set*, which is what
    sklearn's GridSearchCV(cv=...) expects.
    """
    splits = json.loads(Path(path).read_text())
    ids = np.asarray(ids).astype(str)
    saved = {i for f in splits["folds"] for i in f["test"]}
    if saved != set(ids):
        raise ValueError(f"Splits were made for {len(saved)} participants, data has {len(ids)} "
                         f"({len(saved - set(ids))} missing, {len(set(ids) - saved)} new). Regenerate the splits.")

    pos = {pid: p for p, pid in enumerate(ids)}
    folds = []
    for f in splits["folds"]:
        test = np.array(sorted(pos[i] for i in f["test"]))
        train = np.setdiff1d(np.arange(len(ids)), test)
        local = {p: q for q, p in enumerate(train)}       # full-data position -> position within train
        inner = []
        for val_ids in f["inner_val"]:
            val = np.array(sorted(local[pos[i]] for i in val_ids))
            inner.append((np.setdiff1d(np.arange(len(train)), val), val))
        folds.append({"outer": f["outer"], "train": train, "test": test, "inner": inner})
    return folds
