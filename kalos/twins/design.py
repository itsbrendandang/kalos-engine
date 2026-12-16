"""Information-driven choice of the next experiment from a finite candidate set.

For a candidate experiment x (initial state, input signal, sampling window) and
the current estimate theta_hat, with observation noise sigma:

    S(x)  = d y(x; theta) / d log(theta)  at theta_hat        (finite differences)
    F(x)  = S'S / sigma^2                                      expected Fisher information
    IG(x) = 1/2 [ logdet(F_prior + F(x)) - logdet(F_prior) ]   D-optimal gain = expected
            reduction of the log-volume of the Laplace confidence ellipsoid (log-parameters)
    I(x)  = max(0, outcome(yhat(x; theta_hat)) - best_outcome)  plug-in outcome improvement

    A(x)  = lambda * norm(I)(x) + (1 - lambda) * norm(IG)(x),   norm = min-max over the candidate set,
            optionally divided by cost(x).

lambda = 1 is improvement-only, lambda = 0 information-only.

LIMITATIONS: F(x) is evaluated at the plug-in theta_hat (locally optimal design;
a poor theta_hat gives a poor design); the improvement term uses the plug-in
prediction with no predictive uncertainty (it is not an expected improvement);
min-max normalisation makes A depend on the candidate set, and when a term is
constant over the set its normalised value is 0 for every candidate.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from kalos.twins.calibrate import CalibrationProblem, calibrate_least_squares
from kalos.twins.simulate import Trajectory, simulate, synthetic_reference
from kalos.twins.systems import DataError, DynamicSystem

STRATEGIES = ("improvement", "information", "mixed", "random")


@dataclass(frozen=True)
class CandidateExperiment:
    """One runnable experiment: initial state, sampling times, optional input, cost."""

    s0: tuple[float, ...]
    t_eval: tuple[float, ...]
    u: Callable[[float], float] | None = None
    cost: float = 1.0
    label: str = ""


def expected_fisher_information(system: DynamicSystem, theta, cand: CandidateExperiment, sigma: float, *,
                                rel_step: float = 1e-4) -> np.ndarray:
    """F(x) = S'S / sigma^2 in log-parameter coordinates (p x p)."""
    if sigma <= 0:
        raise DataError("sigma must be > 0 to compute Fisher information")
    th = np.asarray(theta, float).reshape(-1)
    lo, hi = system.param_bounds[:, 0], system.param_bounds[:, 1]
    cols = []
    for j in range(th.shape[0]):
        h = rel_step * max(abs(th[j]), 1e-3 * (hi[j] - lo[j]))
        up, dn = th.copy(), th.copy()
        up[j], dn[j] = min(th[j] + h, hi[j]), max(th[j] - h, lo[j])
        yu = simulate(system, up, cand.s0, cand.t_eval, cand.u, rtol=1e-8).observations.ravel()
        yd = simulate(system, dn, cand.s0, cand.t_eval, cand.u, rtol=1e-8).observations.ravel()
        scale = abs(th[j]) if th[j] != 0 else 1e-3 * (hi[j] - lo[j])
        cols.append((yu - yd) / (up[j] - dn[j]) * scale)
    s = np.column_stack(cols)
    return s.T @ s / sigma**2


def information_gain(f_prior: np.ndarray, f_cand: np.ndarray, *, ridge: float = 1e-9) -> float:
    """1/2 [logdet(F_prior + F_cand) - logdet(F_prior)] with a tiny ridge so a singular prior is finite."""
    eye = ridge * np.eye(f_prior.shape[0])
    return 0.5 * float(np.linalg.slogdet(f_prior + f_cand + eye)[1] - np.linalg.slogdet(f_prior + eye)[1])


def _minmax(v: np.ndarray) -> np.ndarray:
    span = float(v.max() - v.min())
    return np.zeros_like(v) if span <= 0 else (v - v.min()) / span


@dataclass
class DesignScores:
    """Per-candidate scores; `chosen` indexes the candidate with the largest acquisition."""

    information_gain: np.ndarray
    improvement: np.ndarray
    acquisition: np.ndarray
    chosen: int
    lam: float
    cost_weighted: bool

    def to_dict(self) -> dict[str, Any]:
        return {"information_gain": self.information_gain.tolist(), "improvement": self.improvement.tolist(),
                "acquisition": self.acquisition.tolist(), "chosen": self.chosen, "lam": self.lam,
                "cost_weighted": self.cost_weighted}


def score_candidates(system: DynamicSystem, theta_hat, f_prior: np.ndarray,
                     candidates: list[CandidateExperiment], sigma: float, *,
                     outcome_fn: Callable[[Trajectory], float] | None = None,
                     best_outcome: float | None = None, lam: float = 0.5,
                     use_cost: bool = False) -> DesignScores:
    """Score every candidate with A(x) = lam * norm(I) + (1 - lam) * norm(IG) [/ cost]."""
    if not 0.0 <= lam <= 1.0:
        raise DataError("lam must be in [0, 1]")
    if not candidates:
        raise DataError("candidate set is empty")
    if lam > 0 and (outcome_fn is None or best_outcome is None):
        raise DataError("outcome_fn and best_outcome are required when lam > 0")
    ig = np.array([information_gain(f_prior, expected_fisher_information(system, theta_hat, c, sigma))
                   for c in candidates])
    imp = np.zeros(len(candidates))
    if outcome_fn is not None and best_outcome is not None:
        imp = np.array([
            max(0.0, outcome_fn(simulate(system, theta_hat, c.s0, c.t_eval, c.u, kind="predicted"))
                - best_outcome) for c in candidates])
    acq = lam * _minmax(imp) + (1.0 - lam) * _minmax(ig)
    if use_cost:
        costs = np.array([c.cost for c in candidates], float)
        if (costs <= 0).any():
            raise DataError("candidate costs must be > 0")
        acq = acq / costs
    return DesignScores(ig, imp, acq, int(np.argmax(acq)), float(lam), use_cost)


def run_design_loop(system: DynamicSystem, theta_true, candidates: list[CandidateExperiment],
                    initial: CandidateExperiment, *, sigma: float, n_rounds: int, strategy: str, seed: int,
                    outcome_fn: Callable[[Trajectory], float], lam: float = 0.5, fit_budget: int = 60,
                    theta0=None) -> dict[str, Any]:
    """Sequential design on a SYNTHETIC reference system (truth known only to this harness).

    Each round: least-squares fit on all data so far -> record relative parameter
    error and the log CI volume -1/2 logdet(F_total) (log-parameters, known sigma)
    -> pick the next candidate by `strategy` -> generate its synthetic noisy data.
    The noise seed depends only on (seed, round), so strategies face the same noise
    stream. Returns per-round metrics (index 0 = after the initial experiment only).
    """
    if strategy not in STRATEGIES:
        raise DataError(f"strategy must be one of {STRATEGIES}")
    th_true = np.asarray(theta_true, float)
    rng = np.random.default_rng(seed)

    def run(c: CandidateExperiment, k: int) -> Trajectory:
        return synthetic_reference(system, th_true, c.s0, c.t_eval, c.u, noise_sigma=sigma,
                                   seed=seed * 7919 + k, label=c.label)

    exps = [initial]
    data = [run(initial, 0)]
    theta_start = None if theta0 is None else np.asarray(theta0, float)
    err, logvol, chosen, outcomes = [], [], [], []
    for k in range(n_rounds + 1):
        problem = CalibrationProblem(system, data, theta0=theta_start)
        fit = calibrate_least_squares(problem, fit_budget, seed, n_starts=2)
        if fit.theta_hat is None:
            raise DataError("least-squares fit produced no estimate")
        th = fit.theta_hat
        theta_start = th
        f_tot = sum(expected_fisher_information(system, th, e, sigma) for e in exps)
        f_tot = np.asarray(f_tot)
        err.append(float(np.sqrt(np.mean(((th - th_true) / th_true) ** 2))))
        logvol.append(-0.5 * float(np.linalg.slogdet(f_tot + 1e-9 * np.eye(len(th)))[1]))
        outcomes.append(max(outcome_fn(d) for d in data))
        if k == n_rounds:
            break
        if strategy == "random":
            j = int(rng.integers(len(candidates)))
        else:
            lam_k = {"improvement": 1.0, "information": 0.0, "mixed": lam}[strategy]
            j = score_candidates(system, th, f_tot, candidates, sigma, outcome_fn=outcome_fn,
                                 best_outcome=outcomes[-1], lam=lam_k).chosen
        chosen.append(candidates[j].label or str(j))
        exps.append(candidates[j])
        data.append(run(candidates[j], k + 1))
    return {"strategy": strategy, "seed": seed, "param_rel_error": err, "log_ci_volume": logvol,
            "best_observed_outcome": outcomes, "chosen": chosen, "data_kind": "synthetic_reference"}


def with_cost(c: CandidateExperiment, cost: float) -> CandidateExperiment:
    """Copy of a candidate with a different evaluation cost."""
    return replace(c, cost=float(cost))
