"""Generate the shared nested-CV splits once and save them to splits/nested_splits.json.

    python scripts/make_splits.py            # refuses if the file already exists
    python scripts/make_splits.py --force    # regenerate on purpose (tell the team!)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.data import load_dataset
from src.splits import SPLITS_FILE, load_splits, make_nested_splits, save_splits

X, y, ids = load_dataset()
splits = make_nested_splits(ids, y)
save_splits(splits, overwrite="--force" in sys.argv)

folds = load_splits(ids)  # reload to check the file round-trips correctly
print(f"Saved {SPLITS_FILE.name}: {splits['n_outer']} outer x {splits['n_inner']} inner folds, "
      f"{splits['n_participants']} participants")
for f in folds:
    print(f"  outer {f['outer']}: train {len(f['train'])}, test {len(f['test'])}, "
          f"test age {y.iloc[f['test']].mean():.1f} ± {y.iloc[f['test']].std():.1f}")
