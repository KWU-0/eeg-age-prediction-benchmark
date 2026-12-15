# EEG-based age prediction — pipeline benchmark

CS-433 Machine Learning (EPFL, fall 2026) — ML4Science project with the Psychophysics and Neural Dynamics Lab (CHUV).
Karl Uriot, Miray Tümer, Erik Maffei. Report: *Benchmarking Supervised Pipelines for EEG-Based Age Prediction:
Feature Selection and Interpretability* (`report/main.pdf`).

We benchmark supervised pipelines that predict age from the lab's handcrafted EEG embeddings. Two goals:
1. **Feature selection**: which strategies work, and do they still hold as the lab adds features
   (up to ~15 million predictors in the future)?
2. **Reversibility**: can a pipeline's result be mapped back to interpretable EEG quantities?

Reference method: Naifeh et al., *EEG-Based Age Prediction: A Machine Learning Approach* (ICABME 2025),
permutation feature importance + random forest.

## Quick start

```bash
pip install -r requirements.txt             # or `uv pip install -r requirements.txt` in a uv-managed env
```

Tested with Python 3.10 and numpy 2.2.6, pandas 2.3.3, scipy 1.15.3, scikit-learn 1.7.2, matplotlib 3.10.9,
joblib 1.6.0, tqdm 4.70.1 (and mne >= 1.6, only for `scripts/scalp_maps.py`). From a clean checkout with the data in
`data/`, `python scripts/run.py ridge_raw` reproduces the reference result (MAE 7.45) in under a minute, and
`python scripts/report_figures.py` redraws the report figures from the saved results.

The data are not public: the embeddings were provided by the host lab (Psychophysics and Neural Dynamics Lab,
CHUV) and can be requested from them; the raw EEG is the open Dortmund Vital Study dataset (OpenNeuro ds005385).
Put the lab's files in `data/` (never committed): `participants.tsv` and the embeddings as
`Dortmund_embeddings_ses-1.csv`. The lab's 606-participant file is called `Dortmund_embeddings_ses-1-2.csv`:
rename (or copy) it to `Dortmund_embeddings_ses-1.csv`. File names are case-sensitive on Linux/Mac.

```bash
python scripts/run.py ridge_raw             # run a pipeline        -> results/<NAME>/
python scripts/run.py mi_ridge mi_svr       # several in one process (shared cached rankings computed once)
python scripts/run.py corr_ridge --one-se   # simplest setting within 1 std. error of the best -> corr_ridge_1se
python scripts/compare_results.py           # compare all pipelines -> results/summary.csv, figures/comparison_mae.png
python scripts/paired_compare.py ridge_raw  # paired tests on the same participants vs a reference pipeline
python scripts/learning_curve.py ridge_raw  # error vs number of training participants
```

Analyses (each writes results/*.csv and figures/*.png; see "Feature selection" and "Interpretation" below):
`selection_curve.py` (error vs number of kept features), `selection_stability.py` (same features across
folds?), `scaling.py` (runtime/memory vs number of features), `measure_subsets.py` (error vs number of real measures,
20 random sets per size: Fig. 1b of the report), `feature_growth.py` + `plot_feature_growth.py`
(simulated embedding growth), `screen_glasso.py` (test of the recommended large-scale pipeline),
`interpret.py` (reversibility, Haufe patterns, interpretation figures).
Tests: `python tests/test_selection.py`, `python tests/test_fast_perm.py`.

`run.py` options: `--budget <min>` (default 60: stops before starting if the estimated runtime is
longer), `--warn` (only warn instead), `--bias-correct` (adds the brain-age bias correction, saved as `<NAME>_bc`),
`--one-se` (one-standard-error rule, needs `SIMPLICITY(params)` in the pipeline module, saved as `<NAME>_1se`).
The shared splits were regenerated for the 606-participant data (Dec 4). **Don't rerun** `make_splits.py`
unless the dataset changes again (then all results must be rerun).

## Data

**606 adults (20–70 years)** with both an embedding and an age (first version: 206, only participants
recorded in both sessions). Each embedding has 4290 features = **78 feature groups × 55**. Column
`<group>_emb<t>`: the 55 values of a group are the upper triangle (row by row) of a symmetric **10×10
tangent-space covariance matrix**, confirmed by the lab. For each measure, the covariance is computed **over
epochs** across electrodes (confirmed), then reduced by a **measure-specific PCA** to 10 spatial components
(computed on the average covariance matrix; 10 = smallest rank over participants). So the 10 dimensions are
**not regions**, and component i of one measure is not the same scalp pattern as component i of another.
A diagonal entry = how much the measure varies over epochs along one component, an off-diagonal entry =
co-variation of two components. `feature_table()` in `src/data.py` maps every feature to (group, i, j).
The PCA loadings (10 x 64 electrodes per measure) are in `data/PCA_components/<measure>.csv`.
Note: the PCA and the tangent-space reference were computed on all participants (small train/test overlap,
to mention as a limitation).

Also from the lab: `data/dortmund_eeg_RawAVG_embeddings_ses-1.csv`, each participant's **average value** of the
78 measures (median over epochs, mean over electrodes); used by `scripts/averages_check.py`.

## Evaluation protocol

Nested cross-validation, 5 outer × 5 inner folds, stratified on age. Folds are stored as participant IDs in
`splits/nested_splits.json` and **shared by every pipeline**. Scaling, selection and tuning only see
inner-loop training data; each outer test fold is used once. Metrics, as mean ± std over outer folds:
MAE (primary), RMSE, R², and the **bias slope** (slope of predicted on true age: 1 = unbiased,
0 = always predicts the mean).

Saved per pipeline in `results/<NAME>/`: `folds.csv` (outer metrics, chosen hyperparameters as reloadable JSON
(`params_from_json` in `src/evaluate.py`), refit time **per pipeline step** (e.g. selection vs regression) and
peak traced memory), `predictions.csv`, `selected_features.json`, **`inner_scores.csv`** (inner-CV MAE of every
hyperparameter candidate in every outer fold), `run_info.json`.
Comparisons between pipelines use **paired tests** on the same participants (`scripts/paired_compare.py`),
since mean ± std over 5 folds can't separate differences of 0.1 year: a bootstrap 95% CI of the MAE difference,
the **Nadeau–Bengio corrected resampled t-test** on the per-fold differences (main test: it accounts for the
overlap between training sets, which makes plain tests overconfident), and a Wilcoxon signed-rank test on
per-participant errors (more sensitive, but treats participants as independent). All p-values are also given
**Holm-adjusted** for the 24 comparisons (controls the chance of any false positive).

Lab's rule: regularized models (ridge, elastic net) and PLS may stand alone; every other pipeline has
**two steps, feature selection then regression**.

## Results (606 participants)

All on the same splits; Δ = difference in MAE vs `ridge_raw` on the same participants, with 95% bootstrap CI.

| Pipeline | What it is | MAE (years) | R² | Δ vs ridge_raw [95% CI] |
|---|---|---|---|---|
| `glasso_ridge` | relaxed group lasso: group lasso keeps whole EEG measures (23–50 of 78), ridge refits them | 7.31 ± 0.22 | 0.58 | −0.14 [−0.31, 0.03] |
| `pls` | partial least squares (raw features chosen in every fold) | 7.36 ± 0.17 | 0.58 | −0.09 [−0.26, 0.08] |
| `mi_ridge` | mutual-information filter, then ridge (kept all features) | 7.42 ± 0.28 | 0.58 | −0.03 [−0.07, 0.01] |
| `perm_ridge` | RF permutation filter, then ridge (kept all features) | 7.42 ± 0.28 | 0.58 | −0.03 [−0.07, 0.01] |
| `structured_ridge` | keep diagonal / off-diagonal / best groups, then ridge | 7.44 ± 0.28 | 0.57 | −0.00 [−0.09, 0.09] |
| `ridge_raw` | ridge on raw features | 7.45 ± 0.33 | 0.58 | reference |
| `ensemble_linear` | average of PLS, ridge and PCA + ridge | 7.48 ± 0.30 | 0.58 | +0.03 [−0.11, 0.17] |
| `corr_ridge` | correlation filter, then ridge | 7.49 ± 0.20 | 0.57 | +0.04 [−0.05, 0.14] |
| `glasso` | group lasso as the predictor | 7.50 ± 0.36 | 0.56 | +0.05 [−0.14, 0.25] |
| `mi_svr` | mutual-information filter, then nonlinear SVR | 7.50 ± 0.35 | 0.58 | +0.06 [−0.12, 0.23] |
| `svr_rbf` | correlation filter, then nonlinear SVR | 7.52 ± 0.37 | 0.58 | +0.08 [−0.08, 0.23] |
| `engineered_ridge` | matrix summaries + band contrasts (+ originals), then ridge | 7.58 ± 0.39 | 0.57 | +0.14 [−0.11, 0.38] |
| `glasso_ridge_1se` | `glasso_ridge`, simplest setting within 1 SE (13–40 measures) | 7.59 ± 0.36 | 0.56 | +0.14 [−0.09, 0.38] |
| `embedding_avg_ridge` | ridge on the embedding + the 78 measure averages | 7.59 ± 0.24 | 0.57 | +0.15 [−0.09, 0.38] |
| `elasticnet` | sparse linear (LASSO included) | 7.59 ± 0.50 | 0.57 | +0.15 [−0.01, 0.32] |
| `pls_boost` | PLS components, then gradient boosting | 7.62 ± 0.41 | 0.56 | +0.17 [−0.07, 0.42] |
| `corr_ridge_1se` | `corr_ridge`, simplest setting within 1 SE (1000–2000 features in 4/5 folds) | 7.63 ± 0.08 | 0.57 | +0.18 [−0.03, 0.40] |
| `pca_ridge` | PCA then ridge | 7.73 ± 0.47 | 0.56 | +0.29 [0.04, 0.54] |
| `ridge_all` | ridge on z-scored features | 7.78 ± 0.35 | 0.55 | +0.33 [0.14, 0.51] |
| `avg78_ridge` | ridge on the 78 measure averages only (no embedding) | 9.01 ± 0.39 | 0.40 | +1.57 [1.05, 2.06] |
| `baseline_perm_rf` | **paper baseline**: permutation importance (top 50 kept in every fold) + RF | 9.41 ± 0.26 | 0.38 | +1.97 [1.51, 2.44] |
| `ridge_raw_bc` | `ridge_raw` + brain-age bias correction (bias slope 1.09 instead of 0.57) | 10.61 ± 0.75 | 0.14 | +3.16 |
| `dummy_mean` | always predict the training mean age | 12.74 ± 0.35 | 0 | +5.30 |

Stacking was only run on the first 206-participant data (`results_n206/`, MAE 10.2 there).
The paper reports R² 0.46 on children (5–18 years); R² depends on the age range, so it is not directly comparable.

What we learned:
- **The top ~15 pipelines are a statistical tie.** With the corrected t-test and Holm correction, no pipeline
  differs from ridge_raw except the paper baseline (Holm p = 0.009), ridge on the measure averages alone
  (p = 0.03) and the mean-age guess (p = 0.006), all worse (Holm over the 24 comparisons in
  `results/paired_vs_ridge_raw.csv`).
  `glasso_ridge` is numerically best, but its lead is not significant (corrected p = 0.26, Holm 1.0; vs PLS:
  −0.05 [−0.26, 0.16]), and in the inner CV it is not better than ridge on all features (selection curve below).
  With 5 folds the corrected test is conservative: "tie" means no evidence of a difference.
- **The paper's baseline is clearly worse** (+2 years vs ridge, corrected t-test Holm p = 0.009). With 606 participants it is no longer
  "barely better than the mean" (R² 0.38 vs 0.15 on 206) and its selection became stable (50 features in
  every fold). Both of its steps cost accuracy: in the inner CV the forest on the top 50 features reaches 9.6 years,
  ridge on the same 50 features 9.0, and ridge on all features 7.9. When the number of kept features is tuned
  (`perm_ridge`, `mi_ridge`, and `corr_ridge` in 4 of 5 folds), every fold keeps all of them, so these filters
  bring no gain over using everything.
- **The age signal is linear and spread across the whole embedding.** Nonlinear models (SVR, boosting) and
  nonlinear filters (mutual information) add nothing; averaging top models adds nothing.
- **Raw features likely beat z-scored ones** (+0.33 year for z-scoring, CI [0.14, 0.51], Wilcoxon Holm p = 0.011),
  consistent with the tangent-space scaling carrying information; the stricter fold-level test does not
  confirm it (corrected p = 0.06, Holm 1.0), so report it as a likely, not proven, effect.
- **All models pull predictions toward the mean** (bias slope ≈ 0.57); more data reduced this pull. Correcting
  it without using test ages (`ridge_raw_bc`) removes the age dependence of the errors (slope 1.09, slightly
  over-corrected) but makes them far larger overall (MAE 10.61 vs 7.45): stretching the predictions also
  stretches their noise. The correction is for brain-age-gap studies, not for prediction accuracy.
- **Data size is the main lever.** Going from 206 to 606 participants improved every model, and the learning
  curve still hasn't flattened at the full training size.


## Feature selection (objective 1)

Methods compared, all as the "select" step of a two-step pipeline (`src/selection.py`, `src/fast_perm.py`):
correlation filter (`corr_ridge`, `svr_rbf`), mutual-information filter (`mi_ridge`, `mi_svr`), random-forest
permutation importance (`perm_ridge`; paper baseline `baseline_perm_rf`), group lasso selecting whole EEG
measures (`glasso_ridge`; `glasso` uses it as the predictor). Group lasso is our own implementation (FISTA),
checked against the optimality conditions and against the `skglm` library (`tests/test_selection.py`).
Permutation importance uses an exact fast algorithm (only the trees using a shuffled feature are re-run:
identical result, ~500× faster; `tests/test_fast_perm.py`).

**Accuracy vs number of kept features** (`figures/selection_curve.png`, inner CV): every method's error
decreases steadily as more features are kept; none matches ridge on all 4290 features with far fewer.
At 1000 features the filters lose ~0.2–0.3 year; at 100 features, 0.8–1.5 years. Correlation and permutation
rankings are the best small subsets, mutual information the worst. With the one-standard-error rule (simplest
setting within noise of the best), the correlation filter keeps 1000–2000 features in 4 of 5 folds (+0.18 year, CI contains 0)
and the group lasso 13–40 of the 78 measures (+0.14 year, CI contains 0).

**Stability** (`figures/selection_stability.png`, mean pairwise Jaccard of the top-k sets over the 5 outer
training sets; chance ≈ k / 2p): correlation filter 0.60–0.75 at every k; group lasso 0.5–0.8; RF permutation
(5-fold averaged) 0.5 at k ≤ 50 dropping to 0.23 at k = 1000; the paper's single-hold-out ranking 0.45 at k = 10
but 0.09–0.17 beyond; mutual information only 0.10–0.31. At the level of EEG measures (groups) all methods
agree much more. The cheapest method is also the most reproducible.

**Scaling** (`scripts/scaling.py`): wall-clock times measured on two machines, a 2-core 2.3 GHz Intel Xeon virtual
machine with 8 GB RAM (`results/scaling*.csv`, `figures/scaling.png`) and the team's Apple-silicon MacBook Pro
(`--tag laptop`: `results/scaling*_laptop.csv`, `figures/scaling_laptop.png`). Absolute times are machine-specific
(the laptop is 1.6-27x faster, most for methods using several cores); on both machines time grows about linearly
with the number of features (except mutual information on the laptop, p^0.6) and the order of methods is the
same at the extremes (correlation filter fastest, paper baseline ranking slowest). One fit on 485 participants with
4290 to 274,560 features (real + simulated), runtime extrapolated (power law) to the lab's ~15 million:

| Method | Time grows like (VM) | Time per fit at 15M, VM / laptop (extrapolated) | Notes |
|---|---|---|---|
| Correlation filter | p^1.1 | ~1 min / ~20 s | processes features in chunks: memory bounded by the chunk size (~0.4 GB), can stream from disk |
| Ridge on all features (reference) | p^1.0 | ~2 min / ~1 min | needs the whole matrix in memory: 58 GB at 15M (float64) |
| Group lasso, per 200 iterations | p^1.2 | ~1.5 h / 6 min | needs ~3000 iterations x several penalties: days unless features are pre-screened |
| Mutual-information filter | p^0.9 | ~2.6 h / 6 min | parallel per feature, but sklearn's implementation copies the whole matrix |
| Paper baseline ranking | p^1.0 | ~14 h / 3.9 h per ranking | a nested CV needs ~30 rankings: 5-18 days |

RF permutation with sqrt(p) features per split grew slowly over this range, but the forest needs the full
matrix in memory and its trees get slower as the number of candidate features grows; we don't extrapolate it.

**Simulated embedding growth** (`figures/feature_growth.png`): more real feature groups keep helping
(5 groups 10.3 → 20 groups 8.7 → 78 groups 7.4, 3 random draws each; with 20 draws per size in
`measure_subsets.py`: 5 measures 10.45 ± 0.58, 10: 9.53 ± 0.54, 20: 8.47 ± 0.30, 40: 7.86 ± 0.25, all 78: 7.43). If new features are uninformative, ridge and PLS on everything
degrade (+4290 noise features: 8.7; +17,160: 9.6), while **correlation filter + ridge holds up** (8.0, then 8.2).
With 206 participants the filter could not do this (it was worse than no selection): with more participants,
cheap screening starts to pay off.

**Tested recommendation** (`scripts/screen_glasso.py`, `figures/screen_glasso.png`, `results/screen_glasso.csv`):
we ran screen → group lasso → ridge under the same nested CV on the real 4290 features plus simulated noise
measures (groups of 55), up to 72,930 features. How the screen is done matters:

| Total features | Ridge, all | Correlation filter + ridge | Feature-level screen + group lasso | **Measure-level screen + group lasso** |
|---|---|---|---|---|
| 4,290 (real only) | 7.42 | 7.49 | 7.30 | **7.30** (44 real measures kept) |
| 21,450 (+4× noise) | 9.80 | 8.13 | 10.19 (113 noise measures kept) | **7.30** (44 real, 0 noise) |
| 72,930 (+16× noise) | 10.92 | 8.52 | 11.01 (291 noise measures kept) | **7.32** (39 real, 0 noise) |

- **Feature-level screen fails**: a noise measure often survives with 1–2 of its 55 features, a real measure
  with dozens; the group-lasso penalty grows with √(group size), so the small noise fragments are penalised
  less and win, and then the whole noise measure is kept. Worse than no selection.
- **Measure-level screen works**: rank whole measures by the mean |correlation| of their features with age
  (one pass over the data, chunkable), keep the top 60, run the group lasso on complete measures. Accuracy is
  unchanged by 16× more (useless) features and no noise measure is ever kept; the selection step takes ~20 s.
- Caveat: the added features are pure noise. Real new measures will be weakly informative, which is harder to
  separate; the number of measures kept by the screen (60) was fixed, not tuned.

**Feature scales matter** (`scripts/averages_robust.py`, `results/averages_robust.csv`): adding each measure's
average value (`data/dortmund_eeg_RawAVG_embeddings_ses-1.csv`, spreads 4e-5 to 110 vs 0.24-2.6 for the embedding)
to its group breaks the pipeline (7.72 years, 28-39 measures kept) unless the averages are first rescaled to the
embedding's spread on training data (7.29 years, same as without them). New feature families (e.g. from hctsa)
must be brought to comparable scales before a scale-dependent selection such as the group lasso.

**Redundancy is not handled** by this pipeline: the screen scores each measure independently, so near-duplicate
measures pass together (and can crowd out different ones), and the group lasso has no reason to drop exact copies.
Large feature libraries such as hctsa are highly redundant (catch22 was derived from them by clustering features
that behave similarly and keeping representatives). Already among our 78 measures, beta spectral entropy and relative beta amplitude are near-duplicates
(mean |corr| of matching entries 0.96; 1 pair > 0.95, 2 > 0.9, 6 > 0.8 out of 3003).

**Recommendation for the lab's ~15M features:**
1. Bring new feature families to comparable scales (e.g. rescale each family on training data). *Tested.*
2. Remove near-duplicate measures (correlation between measure summaries, e.g. > 0.95; cheap: per measure, not
   per feature) and, optionally, cluster measures at a lower threshold and keep the most age-related measure per
   cluster, so similar measures cannot crowd out different ones. Keep real measures as representatives, not PCA
   components, to stay interpretable. *Not tested here.*
3. Screen **whole measures** by mean |correlation| with age (chunked, minutes, the most stable ranking). *Tested.*
4. Group lasso to choose among the surviving measures (it does not reliably remove redundancy itself, hence
   step 2), then ridge or PLS. *Tested.*

Random-forest permutation importance and mutual information are too slow and less stable for this purpose.

## Interpretation and reversibility (objective 2)

`scripts/interpret.py` refits each pipeline's chosen configuration per outer fold and probes it with unit
vectors: w_j = f(e_j) − f(0) gives one weight per ORIGINAL feature for any composition of scaling, selection,
PCA, PLS and a linear model (the "inverse transform"). A pipeline counts as **reversible** if these weights
reproduce its test predictions exactly: linearity R² = 1.000 for every linear pipeline (ridge, PLS, PCA + ridge,
elastic net, group lasso, filters + ridge); 0.21 for the SVR and < 0 for PLS + boosting (not reversible).

- **Interpretability vs performance** (`figures/interpretability_vs_performance.png`): there is no trade-off here.
  The most accurate pipelines are reversible; the nonlinear (non-reversible) ones are not more accurate.
  Weight maps are fairly stable across folds (mean pairwise r: PLS 0.83, ridge 0.78), less so with selection
  (correlation filter 0.70, group lasso + ridge 0.67, elastic net 0.60).
- **What to interpret:** weights are not physiology; Haufe patterns are (Haufe et al. 2014). We use
  cross-validated patterns, cov(feature, out-of-fold prediction). With 606 participants ridge chooses α ≈ 30–300
  and no longer interpolates the training ages, but note that a model with α ≈ 0 would make its training-set
  pattern identical to the plain feature–age correlations.
- **All pipelines point to the same EEG measures** (rank correlation of group importance ≥ 0.98 between every
  pair, and with the univariate age correlations): amplitude-envelope mean and variability in the delta, alpha
  (incl. individual alpha), beta and theta bands, Hjorth activity, relative beta amplitude and beta spectral
  entropy, then IAPF and alpha peak bandwidth (`figures/interpret_groups.png`).
- **Matrix view** (`figures/interpret_matrix.png`): diagonal entries (one spatial pattern) are about twice as
  age-related as off-diagonal ones (mean |r| with the prediction 0.138 vs 0.073), strongest for the first
  components. The lab independently found the diagonal values to be the most reliable over a 5-year follow-up,
  which suggests the less noisy variance estimates drive performance. Caveat: each measure has its own PCA, so
  this figure averages entry (i, j) over different scalp patterns; and entries are covariances over epochs, so a
  sign does not say the measure's average level is higher or lower with age.
- **Scalp maps: not informative** (`scripts/scalp_maps.py`, control in `scripts/scalp_maps_control.py`,
  `figures/scalp_maps_control.png`). Projecting each measure's diagonal age pattern through its PCA loadings
  (m_e = sum_i a_ii U_ei^2) gives maps concentrated over parieto-occipital electrodes, but they are mirror images of
  the PCA's own footprint with equal weights (spatial |r| >= 0.98) and match maps from shuffled predictions
  (|r| >= 0.93), and their posterior focus is no larger than under shuffling. The maps show the shape of the PCA,
  not where the age information is, so we draw no spatial conclusion. A meaningful map would need a projection
  that accounts for the tangent-space reference.
- **Embedding vs averages** (`scripts/averages_check.py`): ridge on the 78 measure averages reaches 9.01 years
  vs 7.45 for the embedding (corrected t-test, Holm p = 0.03); adding the averages to the embedding does not help
  (7.59). The covariance embedding carries much more age information than average levels.
- **Known age markers** (average values, Spearman with age, `results/age_markers.csv`, `figures/age_markers.png`):
  aperiodic exponent −0.23, alpha envelope −0.25, periodic alpha power −0.15, alpha peak power −0.18, relative beta
  +0.32, relative theta −0.11 (all p < 0.01, expected directions); alpha peak frequency −0.08 (p = 0.05, expected
  direction but weak). Many measures change non-linearly with age (lab's caution), so these are sanity checks,
  not a developmental analysis.

## Report and next steps

- **Report**: `report/main.tex` (LaTeX, IEEE two-column; the bibliography is embedded, so it compiles on its own
  in Overleaf together with `report/figures/`), compiled to `report/main.pdf`. Figures are regenerated from the
  saved results: each analysis script writes its report figure when it runs (`selection_curve.py`,
  `screen_glasso.py`, `interpret.py`, `plot_feature_growth.py`), and `python scripts/report_figures.py` redraws all four.
- Optional: stability selection; mRMR; screen -> group lasso with weakly informative simulated measures.


## Adding a pipeline

Create `src/pipelines/<module>.py` with:
```python
NAME = "my_method"            # results folder name
def build_pipeline(): ...     # an sklearn Pipeline
PARAM_GRID = {...}            # tuned in the inner loop ({} for none)
```
For `--one-se`, also define `SIMPLICITY(params)` (smaller = simpler, e.g. `src.selection.simplicity_k`).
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
  selection.py              selection steps: correlation, mutual information, group lasso (+ group lasso regressor)
  fast_perm.py              exact fast permutation importance for random forests; CV-averaged selector
src/pipelines/              one file per method (see results table; plus baseline, stacking, dummy)
scripts/
  run.py                    run any pipeline
  compare_results.py        summary table + comparison figure
  learning_curve.py         error vs training size
  measure_subsets.py        error vs number of real measures (20 random sets per size)
  make_splits.py            generate the shared splits (already done)
  paired_compare.py         paired tests vs a reference pipeline
  selection_curve.py        error vs number of kept features          selection_stability.py  same features across folds?
  scaling.py                runtime / memory vs number of features    feature_growth.py (+ plot_)  simulated growth
  interpret.py              reversibility, Haufe patterns, interpretation figures
  screen_glasso.py          test of the recommended screen -> group lasso pipeline on simulated big embeddings
  averages_check.py         embedding vs the lab's measure averages; known age-marker directions
  scalp_maps.py             age patterns projected onto the electrodes (needs mne)
  scalp_maps_control.py     control: are the scalp maps just the PCA's footprint? (yes)
  averages_robust.py        recommended pipeline with the measure averages added (raw vs rescaled)
  report_figures.py         figures for the report (report/figures/)
  plot_style.py             shared figure style (colors follow the method)
report/                     the report: main.tex, main.pdf, references.bib, figures/ (Overleaf-ready)
tests/                      test_selection.py, test_fast_perm.py
results/<NAME>/             folds.csv, predictions.csv, selected_features.json, inner_scores.csv, run_info.json (606)
results_n206/, figures_n206/  first run on 206 participants (includes the paper baseline)
figures/                    generated figures
```
