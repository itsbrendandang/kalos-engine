"""Reliability report for a surrogate on SYNTHETIC data (torch-free, ~2 s).

    .venv/bin/python examples/reliability_report.py

Fits a scikit-learn GP on a seeded synthetic campaign, validates it with
grouped cross-validation, runs the diagnostics, and prints the decision with
every check. Then shows the three other states on deliberately broken inputs.
Nothing here is wet-lab data; the numbers describe this simulation only.
"""
from __future__ import annotations

import json
import warnings

import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

from kalos.reliability import (
    assess,
    assess_predictions,
    conformal,
    cross_validate,
    grouped_kfold,
    metrics,
)
from kalos.reliability.diagnostics import (
    distribution_shift,
    extrapolation_score,
    outlier_report,
    replicate_summary,
    residual_analysis,
)


def fit_predict(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Any surrogate works: return the predictive mean and sd of a new measurement."""
    kernel = ConstantKernel(1.0) * Matern(np.ones(X_tr.shape[1]), nu=2.5) + WhiteKernel(0.1)
    gp = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        gp.fit(X_tr, y_tr)
    mean, std = gp.predict(X_te, return_std=True)
    return mean, np.maximum(std, 1e-9)


def show(title: str, decision) -> None:
    print(f"\n== {title}: {decision.state.upper()} (gate status: {decision.gate_status})")
    for r in decision.reasons:
        mark = {True: "pass", False: "FAIL", None: "not judged"}[r.passed]
        value = "" if r.value is None else f" value={r.value:.3f}"
        thr = "" if r.threshold is None else f" threshold={r.threshold:.3f}"
        print(f"   [{mark:>10}] {r.code}{value}{thr}")
    if decision.actionable_fix:
        print(f"   fix: {decision.actionable_fix}")


def main() -> None:
    rng = np.random.default_rng(0)
    box = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])
    recipes = rng.random((40, 3))
    X = np.repeat(recipes, 3, axis=0)                      # 40 recipes, 3 replicates each
    groups = np.repeat(np.arange(40), 3)                   # replicates must stay together
    truth = lambda Z: np.sin(3 * Z[:, 0]) + 3 * (Z[:, 1] - 0.5) ** 2 + Z[:, 2]  # noqa: E731
    y = truth(X) + rng.normal(0, 0.15, len(X))             # synthetic measurements

    cv = cross_validate(fit_predict, X, y, grouped_kfold(groups, 5, shuffle=True, seed=0), groups=groups)
    X_next = rng.random((200, 3))                           # where the model will be used
    decision = assess(
        cv, coverage=0.9,
        extrapolation=extrapolation_score(X, X_next, bounds=box),
        shift=distribution_shift(X, X_next, seed=0),
        outliers=outlier_report(cv.standardized_residuals),
    )
    show("grouped CV on a synthetic campaign", decision)

    lo, hi = metrics.gaussian_interval(cv.mean, cv.std, 0.9)
    cov = metrics.coverage_with_ci(cv.y_true, lo, hi)
    print(f"\n90% interval: coverage {cov['coverage']:.3f} (Wilson 95% [{cov['ci_low']:.3f}, {cov['ci_high']:.3f}]), "
          f"mean width {metrics.mean_interval_width(lo, hi):.3f}, "
          f"interval score {metrics.interval_score(cv.y_true, lo, hi, 0.1):.3f}, "
          f"NLL {metrics.gaussian_nll(cv.y_true, cv.mean, cv.std):.3f}, "
          f"ECE {metrics.expected_calibration_error(cv.y_true, cv.mean, cv.std):.3f}")
    rep = replicate_summary(X, y)
    print(f"pure-error sd from replicates: {rep['pure_error_sd']:.3f} on {rep['degrees_of_freedom']} dof "
          "(simulated noise sd 0.15)")
    res = residual_analysis(cv.y_true, cv.mean, cv.std)
    print(f"residuals: bias t-ratio {res['bias']['t_ratio']:.2f}, sd of standardized residuals "
          f"{res['normality']['std_standardized_residual']:.2f}")

    mean_next, std_next = fit_predict(X, y, X_next)
    band = conformal.normalized_conformal_intervals(cv.y_true, cv.mean, cv.std, mean_next, std_next, alpha=0.1)
    print(f"\nnormalised conformal band for 200 new points: q = {band.q:.3f}, guarantee = {band.guarantee}")
    print(f"   caveat: {band.caveat}")

    show("too few points", assess_predictions(cv.y_true[:8], cv.mean[:8], cv.std[:8]))
    show("overconfident sd (x0.3)", assess_predictions(cv.y_true, cv.mean, cv.std * 0.3))
    broken = cv.y_true.copy()
    broken[4] = np.nan
    show("a NaN measurement", assess_predictions(broken, cv.mean, cv.std))

    print("\nJSON (first 300 chars):", json.dumps(decision.to_dict(), allow_nan=False)[:300], "...")


if __name__ == "__main__":
    main()
