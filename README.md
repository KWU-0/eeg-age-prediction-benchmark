# EEG-based age prediction — pipeline benchmark

CS-433 Machine Learning (EPFL, fall 2026) — ML4Science project with a host lab. Deadline: Dec 17, 16:00.

We benchmark supervised pipelines that predict age from the lab's handcrafted EEG embeddings. Two goals:
1. **Feature selection**: which strategies work, and do they still hold as the lab adds features?
2. **Reversibility**: can a pipeline's result be mapped back to interpretable EEG quantities?

Reference method: Naifeh et al., *EEG-Based Age Prediction: A Machine Learning Approach* (ICABME 2025),
permutation feature importance + random forest.

## Quick start

```bash
uv pip install -r requirements.txt          # uv-managed env: use `uv pip`, not `pip`
```

Put the lab's files in `data/` (never committed): `dortmund_embeddings_ses-1.csv` and `participants.tsv`.

```bash
python scripts/run.py ridge_raw             # run a pipeline        -> results/<NAME>/
python scripts/compare_results.py           # compare all pipelines -> results/summary.csv, figures/comparison_mae.png
python scripts/learning_curve.py ridge_raw  # error vs number of training participants
```

`run.py` options: `--budget <min>` (default 60: stops before starting if the estimated runtime is
longer), `--warn` (only warn instead), `--bias-correct` (adds the brain-age bias correction, saved as `<NAME>_bc`).
`python scripts/make_splits.py` was run once; **don't rerun it** unless the dataset changes (then tell everyone).

## Data

206 adults (20–70 years) have both an embedding and an age (608 in `participants.tsv`).
Each embedding has 4290 features = **78 feature groups × 55**. Column `<group>_emb<t>`: the 55 values of a group
are the upper triangle of a symmetric **10×10 matrix** (likely tangent-space covariance), so every feature maps
to (group, i, j): diagonal entries are per-dimension terms, off-diagonal ones are pairs.
`feature_table()` in `src/data.py` gives this mapping. Exploration and decisions: `notebooks/01_eda.ipynb`.

## Evaluation protocol

Nested cross-validation, 5 outer × 5 inner folds, stratified on age. Folds are stored as participant IDs in
`splits/nested_splits.json` and **shared by every pipeline**. Scaling, selection and tuning only see
inner-loop training data; each outer test fold is used once. Metrics, as mean ± std over outer folds:
MAE (primary), RMSE, R², and the **bias slope** (slope of predicted on true age: 1 = unbiased,
0 = always predicts the mean).

## Results so far

| Pipeline | What it is | MAE (years) | Bias slope |
|---|---|---|---|
| `pls` | partial least squares, raw or z-scored (tuned) | 8.0 ± 0.4 | 0.44 |
| `pca_ridge` | PCA then ridge | 8.1 ± 0.4 | 0.43 |
| `ridge_raw` | ridge on raw features | 8.1 ± 0.5 | 0.44 |
| `svr_rbf` | nonlinear SVR (RBF kernel) | 8.2 ± 0.5 | 0.41 |
| `elasticnet` | sparse linear (LASSO included) | 8.7 ± 0.5 | 0.42 |
| `ridge_all` | ridge on z-scored features | 8.7 ± 0.8 | — |
| `structured_ridge` | keep diagonal / off-diagonal / best groups, then ridge | 9.0 ± 1.3 | 0.42 |
| `stacking_groups` | one ridge per group, combined by a second ridge | 10.2 ± 0.5 | 0.28 |
| `baseline_perm_rf` | **paper baseline**: permutation importance + random forest | 10.6 ± 0.5 | — |
| `dummy_mean` | always predict the training mean age | 11.6 ± 0.4 | 0 |
| `pls_bc`, `ridge_raw_bc` | with brain-age bias correction | 13.6–13.7 | 1.2 |

What we learned:
- **The paper's method transfers badly** to large embeddings: barely better than guessing the mean, slow,
  and the number of features it keeps is unstable across folds (50 to all 4290).
- **The age signal is linear and spread out** across many features and groups. Methods that use all features
  jointly with mild constraints tie at the top; anything that selects, splits or stacks does worse;
  nonlinearity (SVR) adds nothing.
- **Raw features beat z-scored ones**: the lab's scaling carries information (consistent with tangent space).
- **Ridge error is flat for α ≲ 1** (it converges to the minimum-norm solution).
- **All models pull predictions toward the mean** (young predicted too old, old too young). Correcting this
  without using test ages makes errors even across ages, but far larger overall: not usable for prediction.
- **The learning curve has not flattened**: the error is still dropping at the full training size, so the
  main bottleneck is the number of participants. Embeddings for the other ~400 participants would likely help.

## Open questions (sent to the supervisor)

Why only 206 of 608 participants have embeddings, and whether more can come · what the 10 matrix dimensions
are (regions, sources?) · whether embeddings are tangent-space covariances · whether centering used all
participants (possible small leakage) · what "target variable mapping" means exactly.

## Next steps

- **Selection (person 2)**: accuracy vs number of features kept (can anything match ridge with far fewer?),
  stability of selected features/groups across folds (`results/<NAME>/selected_features.json`),
  runtime as features grow. Optional: group lasso.
- **Interpretation (person 3)**: map ridge/PLS weights back to features (Haufe patterns), aggregate per group,
  fold into 10×10 matrices, check stability across folds; interpretability vs performance figure.
  The stacking's per-group weights (`group_weights_`) are another view.
- **Report**: 4 pages LaTeX + ethics section + AI-usage appendix; reproducibility check on a fresh clone.

## Adding a pipeline

Create `src/pipelines/<module>.py` with:
```python
NAME = "my_method"            # results folder name
def build_pipeline(): ...     # an sklearn Pipeline
PARAM_GRID = {...}            # tuned in the inner loop ({} for none)
```
Name the selection step `"select"` (kept features are logged per fold) and the regressor `"model"`
(non-zero weights of sparse models are logged too). Put scaling inside the pipeline; to tune it, add
`"scale": [StandardScaler(), "passthrough"]` to the grid. Then `python scripts/run.py <module>`.
Never evaluate outside `run_nested_cv`, never regenerate the splits, never commit data.

## Repository layout

```
data/                       lab files (not versioned)
splits/nested_splits.json   shared folds (committed)
notebooks/
  01_eda.ipynb              data exploration and early decisions
  02_results.ipynb          comparison, predicted vs true age, error by age range
src/                        machinery
  data.py                   load + join the files; feature_table() -> (group, t, i, j)
  splits.py                 make / save / load the shared nested folds
  evaluate.py               run_nested_cv(): harness for every pipeline (time guard, progress bar, saving)
  bias.py                   brain-age bias correction (learned on training folds only)
src/pipelines/              one file per method (see results table)
scripts/
  run.py                    run any pipeline
  compare_results.py        summary table + comparison figure
  learning_curve.py         error vs training size
  make_splits.py            generate the shared splits (already done)
results/<NAME>/             folds.csv, predictions.csv, selected_features.json, run_info.json
figures/                    generated figures
```
