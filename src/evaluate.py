"""Nested cross-validation harness shared by every pipeline.

    results = run_nested_cv("baseline", pipeline, param_grid, X, y, ids, folds, time_budget_min=60)

For each outer fold: every hyperparameter candidate is scored (MAE) on the saved inner splits
(outer-train data only), the best pipeline is refit on the whole outer-train set and scored once
on the outer test set. Nothing from the outer test set is seen during selection or tuning.

Saved per pipeline (results/<NAME>/): folds.csv (outer metrics, chosen params, refit time per pipeline step and
peak memory), predictions.csv, selected_features.json, inner_scores.csv (inner MAE of EVERY candidate in every
outer fold: lets you plot e.g. error vs number of kept features), run_info.json.

Computation-time guard (scalability):
Progress: a bar counts every model fit (inner fits + refits) with elapsed time and time remaining.

1. Probe: before the run, every candidate of the grid is fitted once on one inner split and timed.
   This is extrapolated to the full nested CV. If the estimate exceeds the budget, the run stops
   with an explanation (or only warns, with on_over_budget="warn").
2. Pace check: after each outer fold, the projected total from the actual pace is re-checked.
"""
import json
import time
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import ParameterGrid
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT / "results"
SCORING = "neg_mean_absolute_error"


class ComputationTooLong(RuntimeError):
    pass


def regression_metrics(y_true, y_pred):
    """MAE, RMSE, R2, and the bias slope: slope of predicted on true age
    (1 = no regression-to-the-mean bias, 0 = always predicts the mean)."""
    y_true, y_pred = np.asarray(y_true, dtype=float), np.asarray(y_pred, dtype=float)
    return {"mae": mean_absolute_error(y_true, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "r2": r2_score(y_true, y_pred),
            "bias_slope": float(np.polyfit(y_true, y_pred, 1)[0])}


def _fmt(seconds):
    if seconds < 60:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.1f} min" if seconds < 3600 else f"{seconds / 3600:.1f} h"


def _over_budget(message, on_over_budget):
    if on_over_budget == "raise":
        raise ComputationTooLong(message)
    warnings.warn(message)


def _candidates(param_grid):
    return list(ParameterGrid(param_grid)) if param_grid else [{}]


def _with_params(pipeline, params):
    """Fresh copy of the pipeline with params set; estimator-valued params (e.g. a scaler) are copied too,
    so no fitted object is ever shared between fits."""
    fresh = {k: clone(v) if hasattr(v, "get_params") else v for k, v in params.items()}
    return clone(pipeline).set_params(**fresh)


def _fit_score(pipeline, params, X, y, tr, va):
    t0 = time.time()
    model = _with_params(pipeline, params).fit(X.iloc[tr], y.iloc[tr])
    fit_s = time.time() - t0
    return mean_absolute_error(y.iloc[va], model.predict(X.iloc[va])), fit_s


# ---------------------------------------------------------------------------------------------------
# Hyperparameters as JSON that can be loaded back (estimator-valued params, e.g. a scaler, included)
# ---------------------------------------------------------------------------------------------------
def params_to_json(params):
    """JSON string of a params dict; estimators are stored as {"__estimator__": "module.Class", "params": {...}}."""
    def enc(v):
        if hasattr(v, "get_params"):
            return {"__estimator__": f"{type(v).__module__}.{type(v).__name__}", "params": v.get_params(deep=False)}
        if isinstance(v, np.generic):
            return v.item()
        return v
    return json.dumps({k: enc(v) for k, v in params.items()}, default=str)


def params_from_json(text):
    """Inverse of params_to_json; also reads the older format where a scaler was saved as 'StandardScaler()'."""
    import importlib

    def dec(v):
        if isinstance(v, dict) and "__estimator__" in v:
            module, cls = v["__estimator__"].rsplit(".", 1)
            return getattr(importlib.import_module(module), cls)(**v["params"])
        if isinstance(v, str) and v.endswith("()") and v[:-2].isidentifier():          # old format
            import sklearn.preprocessing as pre
            if hasattr(pre, v[:-2]):
                return getattr(pre, v[:-2])()
        return v
    return {k: dec(v) for k, v in json.loads(text).items()}


# ---------------------------------------------------------------------------------------------------
# Choosing the winner in the inner loop
# ---------------------------------------------------------------------------------------------------
def _choose(results, n_inner, selection_rule="best", simplicity=None):
    """results: list of dicts with mean_mae, std_mae, params.
    "best":   lowest mean inner MAE (default; what all results so far used).
    "one_se": the SIMPLEST candidate whose mean MAE is within one standard error of the best
              (standard error = std over inner splits / sqrt(n_inner)). `simplicity(params)` returns a number,
              smaller = simpler (e.g. fewer kept features). Ties are broken by lower MAE. Useful for feature
              selection: when keeping 200 features is as good as keeping 4290 within noise, keep 200."""
    best = min(results, key=lambda r: r["mean_mae"])
    if selection_rule == "best" or simplicity is None:
        return best
    if selection_rule != "one_se":
        raise ValueError(f"Unknown selection_rule {selection_rule!r}")
    threshold = best["mean_mae"] + best["std_mae"] / np.sqrt(n_inner)
    ok = [r for r in results if r["mean_mae"] <= threshold]
    return min(ok, key=lambda r: (simplicity(r["params"]), r["mean_mae"]))


def _tune(pipeline, param_grid, X, y, inner, bar, prefix="", selection_rule="best", simplicity=None):
    """Inner loop: score every candidate on every inner split (MAE).
    Returns (best params, its inner MAE, list of per-candidate results), so every candidate's score can be saved."""
    results, cands = [], _candidates(param_grid)
    for c, params in enumerate(cands, 1):
        maes, times = [], []
        for s, (tr, va) in enumerate(inner, 1):
            bar.set_postfix_str(f"{prefix}tuning: candidate {c}/{len(cands)}, inner split {s}/{len(inner)}")
            mae, fit_s = _fit_score(pipeline, params, X, y, tr, va)
            maes.append(mae)
            times.append(fit_s)
            bar.update(1)
        results.append({"candidate": c - 1, "params": params, "mean_mae": float(np.mean(maes)),
                        "std_mae": float(np.std(maes, ddof=1)) if len(maes) > 1 else 0.0,
                        "split_maes": maes, "mean_fit_s": float(np.mean(times))})
    chosen = _choose(results, len(inner), selection_rule, simplicity)
    return chosen["params"], chosen["mean_mae"], results


# ---------------------------------------------------------------------------------------------------
# Refit with per-step timing and peak memory
# ---------------------------------------------------------------------------------------------------
def fit_timed(model, X, y):
    """Fit `model` and measure, per pipeline step, the fit time (s); plus the peak memory traced during the fit (MB).

    For a sklearn Pipeline the steps are fitted one after the other exactly like Pipeline.fit does
    (fit_transform on each transformer, fit on the last step), which lets us time them separately: e.g. how
    long the feature SELECTION takes vs the REGRESSION. Other estimators are timed as a whole ("total").
    Memory: peak of allocations traced by Python's tracemalloc (NumPy arrays included; memory allocated inside
    compiled libraries such as BLAS is not). Use it to compare methods, not as an exact RAM requirement.
    """
    import tracemalloc
    from sklearn.pipeline import Pipeline

    times = {}
    tracemalloc.start()
    try:
        if isinstance(model, Pipeline):
            Xt = X
            for name, step in model.steps[:-1]:
                if step is None or step == "passthrough":
                    continue
                t0 = time.time()
                Xt = step.fit_transform(Xt, y)
                times[name] = time.time() - t0
            name, last = model.steps[-1]
            if last is not None and last != "passthrough":
                t0 = time.time()
                last.fit(Xt, y)
                times[name] = time.time() - t0
        else:
            t0 = time.time()
            model.fit(X, y)
            times["total"] = time.time() - t0
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return model, times, peak / 1e6


def estimate_runtime(pipeline, param_grid, X, y, folds):
    """Fit every grid candidate once on one inner split of the first outer fold; extrapolate."""
    f = folds[0]
    X_tr, y_tr = X.iloc[f["train"]].reset_index(drop=True), y.iloc[f["train"]].reset_index(drop=True)
    cands = _candidates(param_grid)
    t0 = time.time()
    with tqdm(total=len(cands), desc="probe", unit="fit", leave=False, dynamic_ncols=True) as bar:
        _tune(pipeline, param_grid, X_tr, y_tr, [f["inner"][0]], bar, prefix="timing one inner split | ")
    probe = time.time() - t0
    n_inner, n_outer = len(f["inner"]), len(folds)
    # per outer fold: n_inner probe-sized passes over the grid + one refit (~ one candidate on more data)
    per_fold = probe * n_inner + probe / len(cands) * 1.5
    return {"probe_s": probe, "estimated_total_s": per_fold * n_outer,
            "n_candidates": len(cands), "n_fits": n_outer * (n_inner * len(cands) + 1)}


@contextmanager
def _warnings_above_bar():
    """Print each distinct warning once, above the progress bar, instead of breaking it."""
    seen, original = set(), warnings.showwarning

    def show(message, category, filename, lineno, file=None, line=None):
        key = (category, str(message))
        if key not in seen:
            seen.add(key)
            tqdm.write(f"{category.__name__}: {message}  (further identical warnings hidden)")

    warnings.showwarning = show
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("always")  # let every warning reach `show`, which deduplicates
            warnings.showwarning = show
            yield
    finally:
        warnings.showwarning = original


def _selected_features(estimator, feature_names):
    """Names of the features a fitted pipeline uses, when this is well defined:
    - the features kept by a step named 'select' (if it has get_support), else
    - the features with a non-zero weight in the step named 'model' (sparse models like LASSO).
    Returns None otherwise (e.g. PCA, kernels)."""
    steps = getattr(estimator, "named_steps", {})
    names = np.asarray(feature_names)
    sel = steps.get("select")
    if sel is not None and hasattr(sel, "get_support"):
        mask = sel.get_support()
        return list(names[mask]) if len(mask) == len(names) else None
    coef = getattr(steps.get("model"), "coef_", None)
    if coef is not None:
        coef = np.ravel(coef)
        if len(coef) == len(names):
            return list(names[coef != 0])
    return None


def run_nested_cv(name, pipeline, param_grid, X, y, ids, folds, time_budget_min=60,
                  on_over_budget="raise", save=True, verbose=True, selection_rule="best", simplicity=None):
    """Run a pipeline under the shared nested CV. Returns per-fold metrics, predictions, selected features,
    and the inner-loop score of every candidate.

    selection_rule: "best" (lowest inner MAE, default) or "one_se" (simplest candidate within one standard
    error of the best; needs `simplicity(params) -> number`, smaller = simpler). See _choose."""
    with _warnings_above_bar():
        return _run(name, pipeline, param_grid, X, y, ids, folds, time_budget_min, on_over_budget, save, verbose,
                    selection_rule, simplicity)


def _run(name, pipeline, param_grid, X, y, ids, folds, time_budget_min, on_over_budget, save, verbose,
         selection_rule="best", simplicity=None):
    X, y, ids = X.reset_index(drop=True), y.reset_index(drop=True), pd.Series(np.asarray(ids))
    budget_s = time_budget_min * 60

    est = estimate_runtime(pipeline, param_grid, X, y, folds)
    if verbose:
        print(f"[{name}] {est['n_candidates']} candidates, {est['n_fits']} fits in total | "
              f"probe {_fmt(est['probe_s'])} -> estimated total ~{_fmt(est['estimated_total_s'])} "
              f"(budget {_fmt(budget_s)})")
    if est["estimated_total_s"] > budget_s:
        _over_budget(
            f"[{name}] estimated runtime ~{_fmt(est['estimated_total_s'])} exceeds the budget of {_fmt(budget_s)}. "
            "Options: shrink the grid, add a cheap pre-filter before the expensive step, reduce repeats/trees, "
            "or raise time_budget_min if this is expected.", on_over_budget)

    fold_rows, pred_rows, inner_rows, selected = [], [], [], {}
    t_start = time.time()
    bar = tqdm(total=est["n_fits"], desc=name, unit="fit", dynamic_ncols=True,
               bar_format="{desc}: {percentage:3.0f}%|{bar}| {n}/{total} fits [{elapsed} elapsed, ~{remaining} left]{postfix}")
    maes_so_far = []
    for k, f in enumerate(folds):
        t0 = time.time()
        score_info = f" | MAE so far {np.mean(maes_so_far):.2f}" if maes_so_far else ""
        prefix = f"outer fold {k + 1}/{len(folds)}{score_info} | "
        X_tr, y_tr = X.iloc[f["train"]].reset_index(drop=True), y.iloc[f["train"]].reset_index(drop=True)
        X_te, y_te = X.iloc[f["test"]], y.iloc[f["test"]]

        best_params, inner_mae, cand_results = _tune(pipeline, param_grid, X_tr, y_tr, f["inner"], bar, prefix,
                                                     selection_rule, simplicity)
        inner_rows += [{"pipeline": name, "outer_fold": f["outer"], "candidate": r["candidate"],
                        "params": params_to_json(r["params"]), **{f"param:{k}": (v if not hasattr(v, "get_params")
                                                                                   else type(v).__name__)
                                                                  for k, v in r["params"].items()},
                        "mean_mae": r["mean_mae"], "std_mae": r["std_mae"],
                        "split_maes": json.dumps(r["split_maes"]), "mean_fit_s": r["mean_fit_s"],
                        "chosen": r["params"] is best_params} for r in cand_results]
        bar.set_postfix_str(f"{prefix}refitting best on outer train")
        best, step_times, peak_mb = fit_timed(_with_params(pipeline, best_params), X_tr, y_tr)
        bar.update(1)

        y_hat = best.predict(X_te)
        m = regression_metrics(y_te, y_hat)
        maes_so_far.append(m["mae"])
        feats = _selected_features(best, X.columns)
        selected[f["outer"]] = feats
        fold_rows.append({"pipeline": name, "outer_fold": f["outer"], **m, "inner_mae": inner_mae,
                          "n_selected": None if feats is None else len(feats),
                          "best_params": params_to_json(best_params), "time_s": time.time() - t0,
                          "refit_step_times_s": json.dumps({k: round(v, 4) for k, v in step_times.items()}),
                          "refit_peak_mem_mb": round(peak_mb, 1), "selection_rule": selection_rule})
        pred_rows += [{"participant_id": ids[p], "outer_fold": f["outer"], "age": a, "pred": h}
                      for p, a, h in zip(f["test"], y_te, y_hat)]
        if verbose:
            bar.write(f"[{name}] fold {f['outer']}: MAE {m['mae']:.2f} | RMSE {m['rmse']:.2f} | R2 {m['r2']:.2f} "
                      f"| bias slope {m['bias_slope']:.2f} "
                      f"| {best_params} | {_fmt(time.time() - t0)}")

        projected = (time.time() - t_start) / (k + 1) * len(folds)
        if k < len(folds) - 1 and projected > 1.5 * budget_s:
            bar.close()
            _over_budget(f"[{name}] actual pace projects ~{_fmt(projected)} in total, "
                         f"well over the budget of {_fmt(budget_s)}.", on_over_budget)
    bar.close()

    folds_df, preds_df = pd.DataFrame(fold_rows), pd.DataFrame(pred_rows)
    summary = folds_df[["mae", "rmse", "r2", "bias_slope"]].agg(["mean", "std"])
    if verbose:
        print(f"[{name}] done in {_fmt(time.time() - t_start)} | mean ± std over outer folds:\n{summary.round(2)}")

    if save:
        out = RESULTS_DIR / name
        out.mkdir(parents=True, exist_ok=True)
        folds_df.to_csv(out / "folds.csv", index=False)
        preds_df.to_csv(out / "predictions.csv", index=False)
        (out / "selected_features.json").write_text(json.dumps(selected))
        pd.DataFrame(inner_rows).to_csv(out / "inner_scores.csv", index=False)
        (out / "run_info.json").write_text(json.dumps(
            {"param_grid": param_grid, "estimate": est, "total_time_s": time.time() - t_start}, default=str))

    return {"folds": folds_df, "predictions": preds_df, "selected": selected, "summary": summary,
            "inner_scores": pd.DataFrame(inner_rows)}
