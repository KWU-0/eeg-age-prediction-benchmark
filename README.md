# EEG-based age prediction — pipeline benchmark

CS-433 Machine Learning (EPFL, fall 2026) — ML4Science project with a host lab. Deadline: Dec 17, 16:00.

We benchmark supervised pipelines that predict age from the lab's handcrafted EEG embeddings. Two goals:
1. **Feature selection**: which strategies work, and do they still hold as the lab adds features
   (up to ~15 million predictors in the future)?
2. **Reversibility**: can a pipeline's result be mapped back to interpretable EEG quantities?

Reference method: Naifeh et al., *EEG-Based Age Prediction: A Machine Learning Approach* (ICABME 2025),
permutation feature importance + random forest.

## Quick start

```bash
uv pip install -r requirements.txt          # uv-managed env: use `uv pip`, not `pip`
```

Put the lab's files in `data/` (never committed): `Dortmund_embeddings_ses-1.csv` and `participants.tsv`.
File names are case-sensitive on Linux/Mac.

```bash
python scripts/run.py ridge_raw             # run a pipeline        -> results/<NAME>/
python scripts/compare_results.py           # compare all pipelines -> results/summary.csv, figures/comparison_mae.png
python scripts/learning_curve.py ridge_raw  # error vs number of training participants
```

`run.py` options: `--budget <min>` (default 60: stops before starting if the estimated runtime is
longer), `--warn` (only warn instead), `--bias-correct` (adds the brain-age bias correction, saved as `<NAME>_bc`).
The shared splits were regenerated for the 606-participant data (Dec 4). **Don't rerun** `make_splits.py`
unless the dataset changes again (then tell everyone, since all results must be rerun).

## Data

**606 adults (20–70 years)** with both an embedding and an age (first version: 206, only participants
recorded in both sessions). Each embedding has 4290 features = **78 feature groups × 55**. Column
`<group>_emb<t>`: the 55 values of a group are the upper triangle (row by row) of a symmetric **10×10
tangent-space covariance matrix**, confirmed by the lab. The 10 dimensions are **not regions**: they are
the first 10 principal components of the average covariance matrix over participants (spatial patterns,
dimension 0 = largest variance). A diagonal entry = activity along one pattern, an off-diagonal entry =
co-variation between two patterns. `feature_table()` in `src/data.py` maps every feature to (group, i, j).
Note: the PCA and the tangent-space reference were computed on all participants (small train/test overlap,
to mention as a limitation).

## Evaluation protocol

Nested cross-validation, 5 outer × 5 inner folds, stratified on age. Folds are stored as participant IDs in
`splits/nested_splits.json` and **shared by every pipeline**. Scaling, selection and tuning only see
inner-loop training data; each outer test fold is used once. Metrics, as mean ± std over outer folds:
MAE (primary), RMSE, R², and the **bias slope** (slope of predicted on true age: 1 = unbiased,
0 = always predicts the mean).

Lab's rule: regularized models (ridge, elastic net) and PLS may stand alone; every other pipeline has
**two steps, feature selection then regression**.

## Results (606 participants)

| Pipeline | What it is | MAE (years) | R² |
|---|---|---|---|
| `pls` | partial least squares (raw features chosen in every fold) | 7.4 ± 0.2 | 0.58 |
| `structured_ridge` | keep diagonal / off-diagonal / best groups, then ridge | 7.4 ± 0.3 | 0.57 |
| `ridge_raw` | ridge on raw features | 7.5 ± 0.3 | 0.58 |
| `ensemble_linear` | average of PLS, ridge and PCA + ridge | 7.5 ± 0.3 | 0.58 |
| `svr_rbf` | correlation filter, then nonlinear SVR | 7.5 ± 0.4 | 0.58 |
| `engineered_ridge` | matrix summaries + band contrasts (+ originals), then ridge | 7.6 ± 0.4 | 0.57 |
| `elasticnet` | sparse linear (LASSO included) | 7.6 ± 0.5 | 0.57 |
| `pls_boost` | PLS components, then gradient boosting | 7.6 ± 0.4 | 0.56 |
| `pca_ridge` | PCA then ridge | 7.7 ± 0.5 | 0.56 |
| `ridge_all` | ridge on z-scored features | 7.8 ± 0.4 | 0.55 |
| `dummy_mean` | always predict the training mean age | 12.7 ± 0.4 | 0 |

The paper's baseline (`baseline_perm_rf`), stacking and the bias-corrected versions were only run on the
first 206-participant data: those results are in `results_n206/` and `figures_n206/` (there, the baseline
reached MAE 10.6, R² 0.15, against 8.0 and 0.48 for the best models). The paper reports R² 0.46 on children.

What we learned:
- **The paper's method transfers badly** to large embeddings: barely better than guessing the mean, slow,
  and the number of features it keeps is unstable across folds.
- **The age signal is linear and spread across the whole embedding.** The top linear methods tie within
  noise; nonlinear models (SVR, gradient boosting) add nothing; averaging the top models adds nothing
  (they make the same errors). Every selection step's own inner loop chose to keep all or most features.
- **Raw features beat z-scored ones**: the tangent-space scaling carries information.
- **All models pull predictions toward the mean**; more data reduced this pull. Correcting it without
  using test ages evens errors across ages but makes them far larger overall: not usable for prediction.
- **Data size is the main lever.** Going from 206 to 606 participants improved every model, and the
  learning curve still hasn't flattened at the full training size: more participants would still help.
- Deriving extra features from the embeddings (matrix summaries, band contrasts) and stacking per group
  did not help.

## Next steps

- **Selection (person 2)**: at the lab's target scale (~15M predictors, ~7000 features × 64×64 matrices),
  only methods that are cheap per feature and can work on chunks of features are realistic. Measure how
  each selection method's runtime and memory grow with the number of features (simulate bigger embeddings),
  and how stable its selection is across folds (`results/<NAME>/selected_features.json`).
- **Interpretation (person 3)**: map PLS / ridge weights back to features (Haufe patterns), aggregate per
  group and per 10×10 entry, check stability across folds. Interpreting entries spatially needs the lab's
  PCA spatial patterns. Check whether known age markers (aperiodic exponent, alpha peak frequency, alpha
  power) carry weight.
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
src/                        machinery
  data.py                   load + join the files; feature_table() -> (group, t, i, j)
  splits.py                 make / save / load the shared nested folds
  evaluate.py               run_nested_cv(): harness for every pipeline (time guard, progress bar, saving)
  bias.py                   brain-age bias correction (learned on training folds only)
src/pipelines/              one file per method (see results table; plus baseline, stacking, dummy)
scripts/
  run.py                    run any pipeline
  compare_results.py        summary table + comparison figure
  learning_curve.py         error vs training size
  make_splits.py            generate the shared splits (already done)
results/<NAME>/             folds.csv, predictions.csv, selected_features.json, run_info.json (606 participants)
results_n206/, figures_n206/  first run on 206 participants (includes the paper baseline)
figures/                    generated figures
```
