"""Measured evidence for the reliability layer. ALL DATA HERE IS SYNTHETIC.

    python -m kalos.reliability.experiments            # all three, ~2-4 min, 3 processes
    python -m kalos.reliability.experiments --only 1   # one experiment
    python -m kalos.reliability.experiments --seeds 20 --procs 3 --out benchmarks/results/reliability

Writes raw JSON (one file per experiment) and ``tables.md`` to ``--out``.

1. ``gp_vs_conformal_iid``  GP predictive intervals vs split / normalised
   conformal / CV+ on Branin, Hartmann-6 and Friedman-1 with homoscedastic
   noise, heteroscedastic noise and 5% outliers; i.i.d. train, calibration and
   test points (so exchangeability holds by construction).
2. ``adaptive_coverage``    a short Bayesian-optimization loop
   (``kalos.core.optimize.propose_batch``): coverage of the 90% interval at the
   PROPOSED points, measured after the interval was issued, against coverage at
   i.i.d. points for the same fitted model.
3. ``decision_risk_coverage``  the decision layer on synthetic campaigns of
   varying difficulty: error among each verdict, risk-coverage curve, and the
   cost of abstaining.

torch / botorch are imported lazily inside the worker functions of experiments
1 and 2 only; importing this module (or ``kalos.reliability``) stays torch-free.
A GP fit that raises is recorded as a failure with its message and excluded
from the averages with the count reported; there is no fallback model.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import sys
import time
import warnings
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr

from . import conformal as C
from . import metrics as M
from .decision import ReliabilityDecision, assess
from .diagnostics import distribution_shift, extrapolation_score, outlier_report
from .risk_coverage import abstention_report, aurc, aurc_reference, risk_coverage_curve
from .validation import cross_validate, grouped_kfold

COVERAGE = 0.9
ALPHA = 1.0 - COVERAGE

# ------------------------------------------------------------------ simulators
_H6_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_H6_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_H6_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def branin(x: np.ndarray) -> np.ndarray:
    """Negated Branin on [-5, 10] x [0, 15] (a maximization problem)."""
    x1, x2 = x[:, 0], x[:, 1]
    b, c, t = 5.1 / (4 * np.pi ** 2), 5 / np.pi, 1 / (8 * np.pi)
    return -((x2 - b * x1 ** 2 + c * x1 - 6.0) ** 2 + 10.0 * (1 - t) * np.cos(x1) + 10.0)


def hartmann6(x: np.ndarray) -> np.ndarray:
    """Hartmann-6 on [0, 1]^6, sign chosen so larger is better."""
    inner = ((x[:, None, :] - _H6_P[None]) ** 2 * _H6_A[None]).sum(-1)
    return (_H6_ALPHA[None] * np.exp(-inner)).sum(-1)


def friedman1(x: np.ndarray) -> np.ndarray:
    """Friedman-1 on [0, 1]^10; only the first five inputs matter."""
    return (10 * np.sin(np.pi * x[:, 0] * x[:, 1]) + 20 * (x[:, 2] - 0.5) ** 2 + 10 * x[:, 3] + 5 * x[:, 4])


FUNCTIONS: dict[str, tuple[Callable[[np.ndarray], np.ndarray], np.ndarray]] = {
    "branin": (branin, np.array([[-5.0, 0.0], [10.0, 15.0]])),
    "hartmann6": (hartmann6, np.array([[0.0] * 6, [1.0] * 6])),
    "friedman1": (friedman1, np.array([[0.0] * 10, [1.0] * 10])),
}
NOISES = ("homoscedastic", "heteroscedastic", "outliers_5pct")


def _uniform(rng: np.random.Generator, n: int, box: np.ndarray) -> np.ndarray:
    return box[0] + rng.random((n, box.shape[1])) * (box[1] - box[0])


def _function_scale(name: str) -> tuple[float, float, float]:
    """(sd, min, max) of the noise-free function over a fixed 20000-point uniform sample."""
    f, box = FUNCTIONS[name]
    v = f(_uniform(np.random.default_rng(12345), 20000, box))
    return float(v.std()), float(v.min()), float(v.max())


def observe(name: str, noise: str, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One noisy measurement per row. With S the function's sd over the box:
    homoscedastic: sd 0.1 S; heteroscedastic: sd (0.02 + 0.3 u(x)) S with u the
    function value rescaled to [0, 1]; outliers_5pct: homoscedastic plus, for a
    random 5% of rows, an extra N(0, (1.0 S)^2) shock (in train, calibration
    and test alike, so the rows stay exchangeable)."""
    f = FUNCTIONS[name][0](X)
    s, lo, hi = _function_scale(name)
    if noise == "homoscedastic":
        return f + rng.normal(0, 0.1 * s, len(f))
    if noise == "heteroscedastic":
        u = np.clip((f - lo) / (hi - lo), 0, 1)
        return f + rng.normal(0, 1, len(f)) * (0.02 + 0.3 * u) * s
    if noise == "outliers_5pct":
        y = f + rng.normal(0, 0.1 * s, len(f))
        hit = rng.random(len(f)) < 0.05
        return y + hit * rng.normal(0, 1.0 * s, len(f))
    raise ValueError(f"unknown noise model {noise!r}")


# ------------------------------------------------------------------ GP helpers
def _torch_setup() -> None:
    import torch

    torch.set_num_threads(1)


def _gp_fit_predict(box: np.ndarray) -> Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """fit_predict for the engine's GP: predictive (observation-noise) mean and sd."""
    from kalos.core.surrogate import Surrogate

    def fp(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = Surrogate().fit(X_tr, y_tr, box)
        return s.posterior(X_te, observation_noise=True)

    return fp


def _interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, scale: float) -> dict[str, float]:
    return {"coverage": M.empirical_coverage(y, lo, hi), "hits": float(np.sum((y >= lo) & (y <= hi))),
            "n": float(y.size), "width": M.mean_interval_width(lo, hi) / scale,
            "interval_score": M.interval_score(y, lo, hi, ALPHA) / scale}


# ------------------------------------------------------------------ experiment 1
N_TRAIN, N_CAL, N_TEST = 60, 40, 500


def _run_iid(task: tuple[str, str, int]) -> dict[str, Any]:
    name, noise, seed = task
    _torch_setup()
    warnings.filterwarnings("ignore")
    f_box = FUNCTIONS[name][1]
    rng = np.random.default_rng([seed, sorted(FUNCTIONS).index(name), NOISES.index(noise)])
    X = _uniform(rng, N_TRAIN + N_CAL, f_box)
    y = observe(name, noise, X, rng)
    Xt = _uniform(rng, N_TEST, f_box)
    yt = observe(name, noise, Xt, rng)
    scale = float(np.std(yt))
    tr, ca = np.arange(N_TRAIN), np.arange(N_TRAIN, N_TRAIN + N_CAL)
    fp = _gp_fit_predict(f_box)
    out: dict[str, Any] = {"function": name, "noise": noise, "seed": seed, "methods": {}}
    try:
        m_all, s_all = fp(X[tr], y[tr], np.vstack([X[ca], Xt]))
        mc, sc, mt, st = m_all[:N_CAL], s_all[:N_CAL], m_all[N_CAL:], s_all[N_CAL:]
        lo, hi = M.gaussian_interval(mt, st, COVERAGE)
        out["methods"]["gp_train60"] = {**_interval_metrics(yt, lo, hi, scale), "nll": M.gaussian_nll(yt, mt, st),
                                        "ece": M.expected_calibration_error(yt, mt, st)}
        ma, sa = fp(X, y, Xt)
        lo, hi = M.gaussian_interval(ma, sa, COVERAGE)
        out["methods"]["gp_all100"] = {**_interval_metrics(yt, lo, hi, scale), "nll": M.gaussian_nll(yt, ma, sa),
                                       "ece": M.expected_calibration_error(yt, ma, sa)}
        r = C.split_conformal_intervals(y[ca], mc, mt, alpha=ALPHA, exchangeable=True)
        assert r.lower is not None and r.upper is not None
        out["methods"]["split_conformal"] = _interval_metrics(yt, r.lower, r.upper, scale)
        r = C.normalized_conformal_intervals(y[ca], mc, sc, mt, st, alpha=ALPHA, exchangeable=True)
        if r.available and r.lower is not None and r.upper is not None:
            out["methods"]["normalized_conformal"] = _interval_metrics(yt, r.lower, r.upper, scale)
        else:
            out["methods"]["normalized_conformal"] = {"unavailable": r.reason}
        splits = grouped_kfold(np.arange(N_TRAIN + N_CAL), 5, shuffle=True, seed=seed)
        r = C.cv_plus_intervals(fp, X, y, Xt, splits, alpha=ALPHA, exchangeable=True)
        assert r.lower is not None and r.upper is not None
        out["methods"]["cv_plus_5fold"] = _interval_metrics(yt, r.lower, r.upper, scale)
    except Exception as exc:
        out["failed"] = f"{type(exc).__name__}: {exc}"
    return out


def _boot_ci(values: np.ndarray, seed: int = 0, n_boot: int = 2000) -> tuple[float, float]:
    """95% percentile bootstrap CI of the mean over seeds (seeded)."""
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, v.size, size=(n_boot, v.size))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def _summarise_iid(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for name in FUNCTIONS:
        for noise in NOISES:
            runs = [r for r in rows if r["function"] == name and r["noise"] == noise]
            ok = [r for r in runs if "failed" not in r]
            for method in ("gp_train60", "gp_all100", "split_conformal", "normalized_conformal", "cv_plus_5fold"):
                ms = [r["methods"][method] for r in ok if "unavailable" not in r["methods"].get(method, {"unavailable": 1})]
                if not ms:
                    table.append({"function": name, "noise": noise, "method": method, "n_seeds": 0,
                                  "n_failed": len(runs) - len(ok)})
                    continue
                cov = np.array([m["coverage"] for m in ms])
                hits, n = int(sum(m["hits"] for m in ms)), int(sum(m["n"] for m in ms))
                boot = _boot_ci(cov)
                wil = M.wilson_interval(hits, n)
                nll = [m["nll"] for m in ms if "nll" in m]
                ece = [m["ece"] for m in ms if "ece" in m]
                table.append({
                    "function": name, "noise": noise, "method": method, "n_seeds": len(ms),
                    "n_failed": len(runs) - len(ok), "n_unavailable": len(ok) - len(ms),
                    "coverage_mean": float(cov.mean()), "coverage_seed_bootstrap_ci95": list(boot),
                    "coverage_pooled_wilson_ci95": list(wil),
                    "coverage_min_seed": float(cov.min()), "fraction_seeds_below_0.85": float((cov < 0.85).mean()),
                    "width_mean": float(np.mean([m["width"] for m in ms])),
                    "interval_score_mean": float(np.mean([m["interval_score"] for m in ms])),
                    "nll_mean": float(np.mean(nll)) if nll else None,
                    "ece_mean": float(np.mean(ece)) if ece else None,
                    "nominal_in_seed_bootstrap_ci": bool(boot[0] <= COVERAGE <= boot[1]),
                })
    return table


# ------------------------------------------------------------------ experiment 2
BO_FUNCTIONS = ("branin", "hartmann6")
BO_N_INIT, BO_ITERS, BO_Q, BO_N_IID = 20, 8, 2, 100


def _run_adaptive(task: tuple[str, int]) -> dict[str, Any]:
    name, seed = task
    _torch_setup()
    warnings.filterwarnings("ignore")
    from kalos.core.optimize import propose_batch
    from kalos.core.surrogate import Surrogate

    box = FUNCTIONS[name][1]
    rng = np.random.default_rng([seed, 7, sorted(FUNCTIONS).index(name)])
    X = _uniform(rng, BO_N_INIT, box)
    y = observe(name, "homoscedastic", X, rng)
    fp = _gp_fit_predict(box)
    rec: dict[str, Any] = {"function": name, "seed": seed, "iterations": []}
    try:
        for it in range(BO_ITERS):
            sur = Surrogate().fit(X, y, box)
            batch = propose_batch(sur, box, q=BO_Q, num_restarts=4, raw_samples=64, seed=seed * 1000 + it)
            Xp = np.asarray(batch.X, dtype=float)
            Xi = _uniform(rng, BO_N_IID, box)
            # Intervals are issued BEFORE the outcomes below are drawn.
            mp_, sp = sur.posterior(Xp, observation_noise=True)
            mi, si = sur.posterior(Xi, observation_noise=True)
            cv = cross_validate(fp, X, y, grouped_kfold(np.arange(len(y)), 4, shuffle=True, seed=seed + it),
                                check_leakage=False)
            nc_p = C.normalized_conformal_intervals(cv.y_true, cv.mean, cv.std, mp_, sp, alpha=ALPHA)
            nc_i = C.normalized_conformal_intervals(cv.y_true, cv.mean, cv.std, mi, si, alpha=ALPHA)
            yp = observe(name, "homoscedastic", Xp, rng)
            yi = observe(name, "homoscedastic", Xi, rng)
            lo_p, hi_p = M.gaussian_interval(mp_, sp, COVERAGE)
            lo_i, hi_i = M.gaussian_interval(mi, si, COVERAGE)
            row: dict[str, Any] = {
                "iteration": it, "n_train": len(y), "n_proposed": int(len(yp)),
                "gp": {"hits_proposals": int(np.sum((yp >= lo_p) & (yp <= hi_p))),
                       "hits_iid": int(np.sum((yi >= lo_i) & (yi <= hi_i))),
                       "z_proposals": ((yp - mp_) / sp).tolist()},
                "guarantee": nc_p.guarantee,
            }
            if nc_p.available and nc_i.available:
                assert nc_p.lower is not None and nc_p.upper is not None
                assert nc_i.lower is not None and nc_i.upper is not None
                row["cv_normalized_conformal"] = {
                    "hits_proposals": int(np.sum((yp >= nc_p.lower) & (yp <= nc_p.upper))),
                    "hits_iid": int(np.sum((yi >= nc_i.lower) & (yi <= nc_i.upper))), "q": nc_p.q}
            else:
                row["cv_normalized_conformal"] = {"unavailable": nc_p.reason or nc_i.reason}
            rec["iterations"].append(row)
            X, y = np.vstack([X, Xp]), np.concatenate([y, yp])
    except Exception as exc:
        rec["failed"] = f"{type(exc).__name__}: {exc}"
    return rec


def _summarise_adaptive(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table: list[dict[str, Any]] = []
    for name in BO_FUNCTIONS:
        ok = [r for r in rows if r["function"] == name and "failed" not in r]
        n_failed = sum(1 for r in rows if r["function"] == name and "failed" in r)
        for method in ("gp", "cv_normalized_conformal"):
            per_seed_p, per_seed_i, hp, np_, hi, ni = [], [], 0, 0, 0, 0
            for r in ok:
                its = [it for it in r["iterations"] if "unavailable" not in it[method]]
                if not its:
                    continue
                a = sum(it[method]["hits_proposals"] for it in its)
                b = sum(it["n_proposed"] for it in its)
                c = sum(it[method]["hits_iid"] for it in its)
                d = BO_N_IID * len(its)
                per_seed_p.append(a / b)
                per_seed_i.append(c / d)
                hp, np_, hi, ni = hp + a, np_ + b, hi + c, ni + d
            if not per_seed_p:
                table.append({"function": name, "method": method, "n_seeds": 0, "n_failed": n_failed})
                continue
            p, i = np.array(per_seed_p), np.array(per_seed_i)
            table.append({
                "function": name, "method": method, "n_seeds": len(p), "n_failed": n_failed,
                "n_proposals": np_, "n_iid_points": ni,
                "coverage_at_proposals": hp / np_, "coverage_at_proposals_seed_bootstrap_ci95": list(_boot_ci(p)),
                "coverage_at_proposals_wilson_ci95_assuming_independence": list(M.wilson_interval(hp, np_)),
                "coverage_at_iid": hi / ni, "coverage_at_iid_seed_bootstrap_ci95": list(_boot_ci(i)),
                "gap_iid_minus_proposals_mean_over_seeds": float((i - p).mean()),
                "gap_seed_bootstrap_ci95": list(_boot_ci(i - p)),
                "guarantee": C.GUARANTEE_NONE,
            })
    return table


# ------------------------------------------------------------------ experiment 3
CAMPAIGN_KINDS = ("well_behaved", "high_noise", "pure_noise", "tiny_n", "shifted_test", "outliers_overconfident")
CAMPAIGN_N_TEST = 200
BAD_SPEARMAN, BAD_COVERAGE = 0.2, 0.8


def _campaign_truth(x: np.ndarray) -> np.ndarray:
    return np.sin(2 * np.pi * x[:, 0]) + 4 * (x[:, 1] - 0.5) ** 2 + 2 * x[:, 2] * x[:, 3]


def _sk_fit_predict(seed: int) -> Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]:
    """A torch-free GP (scikit-learn: constant * Matern-5/2 ARD + white noise),
    used so experiment 3 exercises the decision layer with a second surrogate."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    def fp(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        k = (ConstantKernel(1.0, (1e-2, 1e2)) * Matern(np.ones(X_tr.shape[1]), (5e-2, 1e2), nu=2.5)
             + WhiteKernel(0.1, (1e-4, 1e1)))
        gp = GaussianProcessRegressor(k, normalize_y=True, random_state=seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            gp.fit(X_tr, y_tr)
        mean, std = gp.predict(X_te, return_std=True)
        return mean, np.maximum(std, 1e-9)

    return fp


def _confidence(d: ReliabilityDecision) -> float:
    """Scalar ordering of verdicts for the risk-coverage curve: state rank
    (reliable 3 > exploratory 2 > insufficient_evidence 1 > refused 0) plus the
    fraction of judged checks that passed, scaled into [0, 1)."""
    rank = {"reliable": 3, "exploratory": 2, "insufficient_evidence": 1, "refused": 0}[d.state]
    judged = [r for r in d.reasons if r.passed is not None]
    frac = sum(1 for r in judged if r.passed) / len(judged) if judged else 0.0
    return rank + 0.999 * frac


def _run_campaign(task: tuple[str, int]) -> dict[str, Any]:
    kind, seed = task
    warnings.filterwarnings("ignore")
    rng = np.random.default_rng([seed, 31, CAMPAIGN_KINDS.index(kind)])
    d, s_f = 4, 0.9
    n = 8 if kind == "tiny_n" else 60
    box = np.array([[0.0] * d, [1.0] * d])
    if kind == "shifted_test":
        X = rng.random((n, d)) * 0.6
        Xt = 0.6 + rng.random((CAMPAIGN_N_TEST, d)) * 0.4
    else:
        X, Xt = rng.random((n, d)), rng.random((CAMPAIGN_N_TEST, d))

    def measure(Z: np.ndarray) -> np.ndarray:
        f = _campaign_truth(Z)
        if kind == "pure_noise":
            return rng.normal(0, s_f, len(Z))
        if kind == "high_noise":
            return f + rng.normal(0, 1.0 * s_f, len(Z))
        if kind == "outliers_overconfident":
            y0 = f + rng.normal(0, 0.05 * s_f, len(Z))
            return y0 + (rng.random(len(Z)) < 0.15) * rng.normal(0, 2.0 * s_f, len(Z))
        return f + rng.normal(0, 0.1 * s_f, len(Z))

    y, yt = measure(X), measure(Xt)
    fp = _sk_fit_predict(seed)
    cv = cross_validate(fp, X, y, grouped_kfold(np.arange(n), min(5, n), shuffle=True, seed=seed),
                        groups=np.arange(n))
    decision = assess(
        cv, coverage=COVERAGE,
        extrapolation=extrapolation_score(X, Xt, bounds=box), shift=distribution_shift(X, Xt, seed=seed),
        outliers=outlier_report(cv.standardized_residuals),
    )
    mt, st = fp(X, y, Xt)
    lo, hi = M.gaussian_interval(mt, st, COVERAGE)
    nrmse = float(np.sqrt(np.mean((yt - mt) ** 2)) / np.std(yt))
    cov = M.empirical_coverage(yt, lo, hi)
    rho = float(spearmanr(mt, yt).statistic) if np.ptp(mt) > 0 else float("nan")
    # "Bad" = what a `reliable` verdict promises does not hold on fresh data:
    # the 90% interval covers < 80%, or the model does not rank the new runs.
    bad = bool(cov < BAD_COVERAGE or not (rho >= BAD_SPEARMAN))
    return {"kind": kind, "seed": seed, "n": n, "state": decision.state, "confidence": _confidence(decision),
            "failed_checks": [r.code for r in decision.failed], "test_nrmse": nrmse, "test_coverage_90": cov,
            "test_spearman": rho if np.isfinite(rho) else None, "bad_outcome": bad, "box": box.tolist()}


def _summarise_campaigns(rows: list[dict[str, Any]]) -> dict[str, Any]:
    states = ("reliable", "exploratory", "insufficient_evidence", "refused")
    by_kind = []
    for kind in CAMPAIGN_KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        by_kind.append({"kind": kind, "n": len(rs), **{s: sum(r["state"] == s for r in rs) for s in states},
                        "bad_outcome_rate": float(np.mean([r["bad_outcome"] for r in rs])),
                        "test_nrmse_mean": float(np.mean([r["test_nrmse"] for r in rs])),
                        "test_coverage_90_mean": float(np.mean([r["test_coverage_90"] for r in rs]))})
    by_state = []
    for s in states:
        rs = [r for r in rows if r["state"] == s]
        if rs:
            k = int(sum(r["bad_outcome"] for r in rs))
            by_state.append({"state": s, "n": len(rs), "bad_outcome_rate": k / len(rs),
                             "bad_outcome_wilson_ci95": list(M.wilson_interval(k, len(rs))),
                             "test_nrmse_mean": float(np.mean([r["test_nrmse"] for r in rs])),
                             "test_coverage_90_mean": float(np.mean([r["test_coverage_90"] for r in rs]))})
        else:
            by_state.append({"state": s, "n": 0})
    bad = np.array([float(r["bad_outcome"]) for r in rows])
    nrm = np.array([r["test_nrmse"] for r in rows])
    conf = np.array([r["confidence"] for r in rows])
    st = [r["state"] for r in rows]
    return {
        "by_kind": by_kind, "by_state": by_state,
        "aurc": {"bad_outcome": {"decision_layer": aurc(bad, conf), **aurc_reference(bad)},
                 "test_nrmse": {"decision_layer": aurc(nrm, conf), **aurc_reference(nrm)}},
        "risk_coverage_curve_bad_outcome": risk_coverage_curve(bad, conf),
        "abstention_answer_reliable_only": {"bad_outcome": abstention_report(st, bad),
                                            "test_nrmse": abstention_report(st, nrm)},
        "abstention_answer_reliable_or_exploratory": {
            "bad_outcome": abstention_report(st, bad, answered_states=("reliable", "exploratory"))},
        "ece_null_quantile_q95": {str(k): M.ece_null_quantile(k) for k in (20, 30, 50, 100, 200, 500, 1000)},
    }


# ------------------------------------------------------------------ tables + main
def _f(v: Any, nd: int = 3) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_f(x, nd) for x in v) + "]"
    return f"{v:.{nd}f}" if isinstance(v, float) else str(v)


def _tables(res: dict[str, Any]) -> str:
    out = ["<!-- generated by `python -m kalos.reliability.experiments`; synthetic data; do not edit by hand -->", ""]
    if "gp_vs_conformal_iid" in res:
        out += ["### Table 1. 90% intervals on i.i.d. test points (synthetic)", "",
                "| function | noise | method | seeds | coverage | seed-bootstrap 95% CI | 0.90 in CI | "
                "min seed | width / sd(y) | interval score / sd(y) | NLL | ECE |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in res["gp_vs_conformal_iid"]["summary"]:
            if not r["n_seeds"]:
                out.append(f"| {r['function']} | {r['noise']} | {r['method']} | 0 | all runs failed or unavailable |||||||||")
                continue
            out.append(
                f"| {r['function']} | {r['noise']} | {r['method']} | {r['n_seeds']} | {_f(r['coverage_mean'])} | "
                f"{_f(r['coverage_seed_bootstrap_ci95'])} | {'yes' if r['nominal_in_seed_bootstrap_ci'] else 'NO'} | "
                f"{_f(r['coverage_min_seed'])} | {_f(r['width_mean'])} | {_f(r['interval_score_mean'])} | "
                f"{_f(r['nll_mean'])} | {_f(r['ece_mean'])} |")
        out.append("")
    if "adaptive_coverage" in res:
        out += ["### Table 2. 90% interval coverage at BO proposals vs i.i.d. points (synthetic)", "",
                "| function | method | seeds | proposals | coverage at proposals | seed-bootstrap 95% CI | "
                "coverage at i.i.d. | seed-bootstrap 95% CI | gap (i.i.d. - proposals) | gap 95% CI |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for r in res["adaptive_coverage"]["summary"]:
            if not r["n_seeds"]:
                out.append(f"| {r['function']} | {r['method']} | 0 | all runs failed or unavailable |||||||")
                continue
            out.append(
                f"| {r['function']} | {r['method']} | {r['n_seeds']} | {r['n_proposals']} | "
                f"{_f(r['coverage_at_proposals'])} | {_f(r['coverage_at_proposals_seed_bootstrap_ci95'])} | "
                f"{_f(r['coverage_at_iid'])} | {_f(r['coverage_at_iid_seed_bootstrap_ci95'])} | "
                f"{_f(r['gap_iid_minus_proposals_mean_over_seeds'])} | {_f(r['gap_seed_bootstrap_ci95'])} |")
        out.append("")
    if "decision_risk_coverage" in res:
        s = res["decision_risk_coverage"]["summary"]
        out += ["### Table 3a. Decision-layer verdicts by synthetic campaign kind", "",
                "| kind | campaigns | reliable | exploratory | insufficient_evidence | refused | bad-outcome rate | "
                "test nRMSE | test 90% coverage |", "|---|---|---|---|---|---|---|---|---|"]
        for r in s["by_kind"]:
            out.append(f"| {r['kind']} | {r['n']} | {r['reliable']} | {r['exploratory']} | {r['insufficient_evidence']} | "
                       f"{r['refused']} | {_f(r['bad_outcome_rate'])} | {_f(r['test_nrmse_mean'])} | "
                       f"{_f(r['test_coverage_90_mean'])} |")
        out += ["", "### Table 3b. Outcome on fresh test data by verdict", "",
                "| verdict | campaigns | bad-outcome rate | Wilson 95% CI | test nRMSE | test 90% coverage |",
                "|---|---|---|---|---|---|"]
        for r in s["by_state"]:
            if r["n"]:
                out.append(f"| {r['state']} | {r['n']} | {_f(r['bad_outcome_rate'])} | {_f(r['bad_outcome_wilson_ci95'])} | "
                           f"{_f(r['test_nrmse_mean'])} | {_f(r['test_coverage_90_mean'])} |")
            else:
                out.append(f"| {r['state']} | 0 | n/a | n/a | n/a | n/a |")
        out += ["", "### Table 3c. Abstention accounting (answer only `reliable`)", "",
                "| error | coverage (answered) | risk answered | risk abstained | risk always-answer | "
                "random abstention 5th-95th pct | p(random as good) | AURC | AURC random | AURC oracle |",
                "|---|---|---|---|---|---|---|---|---|---|"]
        for key in ("bad_outcome", "test_nrmse"):
            a, u = s["abstention_answer_reliable_only"][key], s["aurc"][key]
            ra = a["random_abstention"] or {}
            out.append(f"| {key} | {_f(a['coverage'])} | {_f(a['risk_answered'])} | {_f(a['risk_abstained'])} | "
                       f"{_f(a['risk_always_answer'])} | {_f([ra.get('p05'), ra.get('p95')])} | "
                       f"{_f(a['p_random_at_least_as_good'])} | {_f(u['decision_layer'])} | {_f(u['random'])} | "
                       f"{_f(u['oracle'])} |")
        out += ["", "### Table 4. ECE of a perfectly calibrated Gaussian model: 95th percentile by n", "",
                "| n | " + " | ".join(s["ece_null_quantile_q95"]) + " |",
                "|---|" + "---|" * len(s["ece_null_quantile_q95"]),
                "| ECE q95 | " + " | ".join(_f(v) for v in s["ece_null_quantile_q95"].values()) + " |", ""]
    return "\n".join(out)


def _versions() -> dict[str, str]:
    import scipy
    import sklearn

    v = {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
         "sklearn": sklearn.__version__}
    try:
        import botorch
        import gpytorch
        import torch

        v.update(torch=torch.__version__, botorch=botorch.__version__, gpytorch=gpytorch.__version__)
    except ImportError:  # pragma: no cover - experiments 1 and 2 need torch
        pass
    return v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", default="1,2,3", help="comma-separated experiment numbers")
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--campaign-seeds", type=int, default=30)
    ap.add_argument("--procs", type=int, default=3)
    ap.add_argument("--out", default="benchmarks/results/reliability")
    args = ap.parse_args(argv)
    only = {s.strip() for s in args.only.split(",")}
    procs = max(1, min(3, args.procs))
    os.environ.setdefault("KALOS_NO_PAID_CALLS", "1")
    os.environ.setdefault("KALOS_TORCH_THREADS", "1")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    command = "python -m kalos.reliability.experiments " + " ".join(argv if argv is not None else sys.argv[1:])
    meta = {"synthetic": True, "wet_lab_verified": False, "command": command.strip(), "versions": _versions(),
            "nominal_coverage": COVERAGE}
    results: dict[str, Any] = {}
    t_all = time.time()
    with ProcessPoolExecutor(max_workers=procs, mp_context=mp.get_context("spawn")) as pool:
        if "1" in only:
            t0 = time.time()
            tasks = [(f, nz, s) for f in FUNCTIONS for nz in NOISES for s in range(args.seeds)]
            rows = list(pool.map(_run_iid, tasks, chunksize=4))
            results["gp_vs_conformal_iid"] = {
                **meta, "design": {"n_train": N_TRAIN, "n_calibration": N_CAL, "n_test": N_TEST, "seeds": args.seeds,
                                   "note": "gp_train60, split_conformal and normalized_conformal share one GP fitted "
                                           "on 60 rows; gp_all100 and cv_plus_5fold use all 100 rows"},
                "seconds": round(time.time() - t0, 1), "summary": _summarise_iid(rows), "runs": rows}
            print(f"[1] gp_vs_conformal_iid: {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)
        if "2" in only:
            t0 = time.time()
            rows = list(pool.map(_run_adaptive, [(f, s) for f in BO_FUNCTIONS for s in range(args.seeds)]))
            results["adaptive_coverage"] = {
                **meta, "design": {"n_init": BO_N_INIT, "iterations": BO_ITERS, "q": BO_Q, "n_iid_per_iteration": BO_N_IID,
                                   "seeds": args.seeds, "noise": "homoscedastic, sd 0.1 x function sd",
                                   "acquisition": "kalos.core.optimize.propose_batch (qLogNEI), maximize"},
                "seconds": round(time.time() - t0, 1), "summary": _summarise_adaptive(rows), "runs": rows}
            print(f"[2] adaptive_coverage: {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)
        if "3" in only:
            t0 = time.time()
            rows = list(pool.map(_run_campaign, [(k, s) for k in CAMPAIGN_KINDS for s in range(args.campaign_seeds)],
                                 chunksize=4))
            results["decision_risk_coverage"] = {
                **meta, "design": {"kinds": list(CAMPAIGN_KINDS), "seeds_per_kind": args.campaign_seeds,
                                   "n_test": CAMPAIGN_N_TEST, "surrogate": "sklearn GaussianProcessRegressor",
                                   "bad_outcome": f"test 90% coverage < {BAD_COVERAGE} or test Spearman < {BAD_SPEARMAN} (or undefined)"},
                "seconds": round(time.time() - t0, 1), "summary": _summarise_campaigns(rows), "runs": rows}
            print(f"[3] decision_risk_coverage: {len(rows)} runs in {time.time() - t0:.0f}s", flush=True)
    for key, val in results.items():
        (out_dir / f"{key}.json").write_text(json.dumps(val, indent=1, allow_nan=False) + "\n")
    if only >= {"1", "2", "3"}:
        (out_dir / "tables.md").write_text(_tables(results) + "\n")
    print(_tables(results))
    print(f"total {time.time() - t_all:.0f}s -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
