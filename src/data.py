"""Load EEG embeddings, join them with age, and describe the feature structure.

Generic: nothing about the current dataset size is hard-coded.
- Feature columns are named <group>_emb<t>. If a group has T = n(n+1)/2 dimensions, they are read
  as the row-major upper triangle of a symmetric n x n matrix (n inferred from T, e.g. 55 -> 10x10),
  and each column gets its matrix position (i, j). Otherwise i, j are left empty.
- The first column of the embeddings file is taken as the participant ID (saved pandas index).
"""
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
EMBEDDINGS_FILE = DATA_DIR / "Dortmund_embeddings_ses-1.csv"   # exact case: Linux/Mac file names are case-sensitive
PARTICIPANTS_FILE = DATA_DIR / "participants.tsv"


def load_dataset(embeddings_file=EMBEDDINGS_FILE, participants_file=PARTICIPANTS_FILE,
                 id_col="participant_id", target_col="age"):
    """Return X (participants x features), y (target), ids. Keeps only participants present in both files.

    Rows are sorted by ID so the order is identical on every machine.
    """
    emb = pd.read_csv(embeddings_file)
    emb = emb.rename(columns={emb.columns[0]: id_col})
    parts = pd.read_csv(participants_file, sep="\t")[[id_col, target_col]]
    df = emb.merge(parts, on=id_col, how="inner", validate="one_to_one")
    df = df.dropna(subset=[target_col]).sort_values(id_col).reset_index(drop=True)

    n_dropped = len(emb) - len(df)
    if n_dropped:
        warnings.warn(f"{n_dropped} participants with embeddings but no {target_col} were dropped.")

    X = df.drop(columns=[id_col, target_col])
    y = df[target_col].astype(float).rename(target_col)
    return X, y, df[id_col].rename(id_col)


def _matrix_size(T):
    """n such that n(n+1)/2 == T, or None if T is not a triangular number."""
    n = (np.sqrt(8 * T + 1) - 1) / 2
    return int(n) if float(n).is_integer() else None


def feature_table(columns):
    """One row per feature column: group, emb index t, matrix position (i, j), is_diag, matrix size n."""
    columns = pd.Index(columns)
    t = columns.str.extract(r"_emb(\d+)$")[0]
    if t.isna().any():
        bad = columns[t.isna()][:5].tolist()
        raise ValueError(f"Columns not matching '<group>_emb<t>': {bad} ...")

    info = pd.DataFrame({"group": columns.str.replace(r"_emb\d+$", "", regex=True),
                         "t": t.astype(int).values}, index=columns)
    info[["i", "j", "n"]] = pd.NA

    for group, idx in info.groupby("group").groups.items():
        T = info.loc[idx, "t"].max() + 1
        n = _matrix_size(T)
        if n is None:
            warnings.warn(f"Group '{group}' has {T} dims (not n(n+1)/2): no matrix positions assigned.")
            continue
        rows, cols = np.triu_indices(n)
        tt = info.loc[idx, "t"].values
        info.loc[idx, "i"], info.loc[idx, "j"], info.loc[idx, "n"] = rows[tt], cols[tt], n

    info = info.astype({"i": "Int64", "j": "Int64", "n": "Int64"})
    info["is_diag"] = info["i"] == info["j"]
    return info
