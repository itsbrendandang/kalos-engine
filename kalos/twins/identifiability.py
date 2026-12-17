"""Parameter uncertainty and practical identifiability at a calibrated theta_hat.

With scaled residuals r(theta) (n values), Jacobian J = dr/dtheta at theta_hat
(central finite differences) and p parameters:

    sigma^2 = r'r / (n - p)                      residual variance
    FIM     = J'J / sigma^2                      Fisher information (Gaussian noise)
    Cov     = sigma^2 (J'J)^-1                   Gauss-Newton / Laplace covariance
    CI_j    = theta_j +/- t_{n-p, 1-a/2} sqrt(Cov_jj)

The verdict uses the eigenvalues of the LOG-parameter information
J_s'J_s with J_s = J diag(|theta_hat|) (scale-free: a direction is a relative
change of the parameters):

    cond = lambda_max / lambda_min
    "not identifiable"     cond > 1e8, or n <= p   (a parameter combination leaves the fit unchanged)
    "weakly identifiable"  cond > 1e4, or some relative CI half-width > 50 %
    "identifiable"         otherwise

LIMITATIONS: this is a LOCAL, linearised analysis at theta_hat assuming i.i.d.
Gaussian residuals and a correctly specified model. The thresholds are
conventions, not theorems. With model discrepancy sigma^2 absorbs the misfit and
the intervals describe the pseudo-true parameters, not physical truth. These are
approximate confidence intervals; they are not claimed to be calibrated unless a
coverage study (see the examples) measures it.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy import stats

from kalos.twins.calibrate import CalibrationProblem, calibrate_least_squares
from kalos.twins.simulate import Trajectory, add_measurement_noise, simulate
from kalos.twins.systems import (
    DataError,
    DynamicSystem,
    IntegrationError,
    ParameterError,
)

COND_NOT_IDENTIFIABLE = 1e8
COND_WEAK = 1e4
REL_CI_WEAK = 0.5


def residual_jacobian(problem: CalibrationProblem, theta, *, rel_step: float = 1e-4) -> np.ndarray:
    """dr/dtheta (n x p) by central differences with step rel_step * max(|theta_j|, 1e-3 * width_j);
    one-sided where the box does not allow a symmetric step."""
    th = np.asarray(theta, float).reshape(-1)
    lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
    cols = []
    for j in range(th.shape[0]):
        h = rel_step * max(abs(th[j]), 1e-3 * (hi[j] - lo[j]))
        up, dn = th.copy(), th.copy()
        up[j] = min(th[j] + h, hi[j])
        dn[j] = max(th[j] - h, lo[j])
        if up[j] == dn[j]:
            raise ParameterError(f"cannot differentiate w.r.t. {problem.system.param_names[j]}: zero-width box")
        cols.append((problem.residual_vector(up) - problem.residual_vector(dn)) / (up[j] - dn[j]))
    return np.column_stack(cols)


@dataclass
class IdentifiabilityReport:
    """Local identifiability and uncertainty summary (see module docstring for the math)."""

    param_names: tuple[str, ...]
    theta_hat: np.ndarray
    verdict: str
    reason: str
    sigma2: float
    dof: int
    covariance: np.ndarray | None
    std_errors: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    level: float
    correlation: np.ndarray | None
    fim_eigenvalues: np.ndarray
    condition_number: float
    weakest_direction: dict[str, float] = field(default_factory=dict)
    method: str = "Gauss-Newton/Laplace covariance from a finite-difference residual Jacobian"
    caveat: str = ("Local linearised approximation assuming i.i.d. Gaussian residuals and a correct model "
                   "structure; approximate confidence intervals, not validated coverage.")

    def to_dict(self) -> dict[str, Any]:
        def arr(a: np.ndarray | None) -> Any:
            return None if a is None else np.where(np.isfinite(a), a, np.nan).tolist()
        return {
            "param_names": list(self.param_names), "theta_hat": self.theta_hat.tolist(),
            "verdict": self.verdict, "reason": self.reason, "sigma2": self.sigma2, "dof": self.dof,
            "covariance": arr(self.covariance), "std_errors": arr(self.std_errors),
            "ci_lower": arr(self.ci_lower), "ci_upper": arr(self.ci_upper), "level": self.level,
            "correlation": arr(self.correlation), "fim_log_eigenvalues": self.fim_eigenvalues.tolist(),
            "condition_number": float(self.condition_number), "weakest_direction": self.weakest_direction,
            "method": self.method, "caveat": self.caveat,
        }


def analyze_identifiability(problem: CalibrationProblem, theta_hat, *, level: float = 0.95,
                            rel_step: float = 1e-4) -> IdentifiabilityReport:
    """Laplace covariance, CIs, correlation, FIM spectrum and a verdict at `theta_hat`.

    When the verdict is "not identifiable" the covariance is None and the CIs are
    infinite: no finite interval is supported by the data.
    """
    th = np.asarray(theta_hat, float).reshape(-1)
    names = tuple(problem.system.param_names)
    p = th.shape[0]
    r = problem.residual_vector(th)
    # A residual that is zero for every theta (the first sample of a run whose initial state
    # was read off that sample) carries no information about the noise.
    n = r.shape[0] - problem.n_structural_zero_residuals(th)
    jac = residual_jacobian(problem, th, rel_step=rel_step)
    dof = n - p
    inf = np.full(p, np.inf)
    scale = np.where(np.abs(th) > 0, np.abs(th), 1e-3 * (problem.bounds[:, 1] - problem.bounds[:, 0]))
    js = jac * scale
    evals, evecs = np.linalg.eigh(js.T @ js)
    lam_max = float(max(evals[-1], 0.0))
    lam_min = float(max(evals[0], 0.0))
    cond = float("inf") if lam_min <= 0 or lam_max <= 0 else lam_max / lam_min
    weakest = {nm: float(v) for nm, v in zip(names, evecs[:, 0], strict=True)}
    combo = ", ".join(f"{v:+.2f} dlog({nm})" for nm, v in weakest.items())
    if dof <= 0:
        return IdentifiabilityReport(names, th, "not identifiable",
                                     f"{n} residuals cannot determine {p} parameters; collect more data",
                                     float("nan"), dof, None, inf, -inf, inf, level, None, evals, cond, weakest)
    sigma2 = float(r @ r) / dof
    if cond > COND_NOT_IDENTIFIABLE:
        reason = (f"log-parameter Fisher information is singular to working precision (condition number "
                  f"{cond:.3g} > {COND_NOT_IDENTIFIABLE:.0e}): the combination [{combo}] does not change the "
                  "fit; fix a parameter, reparametrise, or add an experiment that excites it")
        return IdentifiabilityReport(names, th, "not identifiable", reason, sigma2, dof, None, inf, -inf, inf,
                                     level, None, evals, cond, weakest)
    cov_log = sigma2 * np.linalg.inv(js.T @ js)
    cov = cov_log * np.outer(scale, scale)
    se = np.sqrt(np.clip(np.diag(cov), 0.0, None))
    tq = float(stats.t.ppf(0.5 + level / 2.0, dof))
    corr = cov / np.outer(se, se) if (se > 0).all() else None
    rel = tq * se / scale
    if cond > COND_WEAK or (rel > REL_CI_WEAK).any():
        worst = names[int(np.argmax(rel))]
        verdict = "weakly identifiable"
        reason = (f"condition number {cond:.3g}; widest relative {level:.0%} CI half-width {rel.max():.0%} "
                  f"({worst}); weakest combination [{combo}]")
    else:
        verdict = "identifiable"
        reason = f"condition number {cond:.3g}; all relative {level:.0%} CI half-widths <= {rel.max():.1%}"
    return IdentifiabilityReport(names, th, verdict, reason, sigma2, dof, cov, se, th - tq * se, th + tq * se,
                                 level, corr, evals, cond, weakest)


@dataclass
class ProfileLikelihood:
    """Profile of one parameter: for each fixed value the others are re-optimised."""

    param: str
    grid: np.ndarray
    rss: np.ndarray
    threshold_rss: float
    ci_lower: float
    ci_upper: float
    open_left: bool
    open_right: bool
    level: float
    n_simulations: int

    def to_dict(self) -> dict[str, Any]:
        return {"param": self.param, "grid": self.grid.tolist(), "rss": self.rss.tolist(),
                "threshold_rss": self.threshold_rss, "ci_lower": self.ci_lower, "ci_upper": self.ci_upper,
                "open_left": self.open_left, "open_right": self.open_right, "level": self.level,
                "n_simulations": self.n_simulations}


def profile_likelihood(problem: CalibrationProblem, theta_hat, index: int, *, grid=None, n_grid: int = 15,
                       level: float = 0.95) -> ProfileLikelihood:
    """Profile likelihood of parameter `index`.

    The interval keeps grid values with n log(RSS/RSS_min) <= chi2_1(level). An
    interval that reaches the edge of the grid is flagged open on that side
    (the data do not bound the parameter there).
    """
    from scipy.optimize import least_squares

    th = np.asarray(theta_hat, float).reshape(-1)
    lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
    g = np.linspace(lo[index], hi[index], n_grid) if grid is None else np.asarray(grid, float)
    free = [j for j in range(th.shape[0]) if j != index]
    count = [0]
    rss = np.empty(g.shape[0])
    for i, val in enumerate(g):
        def res(z: np.ndarray, val: float = float(val)) -> np.ndarray:
            full = th.copy()
            full[index] = val
            full[free] = z
            count[0] += 1
            try:
                return problem.residual_vector(full)
            except IntegrationError:
                return np.full(problem.n_residuals, 1e6)
        if free:
            eps = 1e-6 * (hi[free] - lo[free])
            sol = least_squares(res, np.clip(th[free], lo[free] + eps, hi[free] - eps),  # type: ignore[call-overload]
                                bounds=(lo[free], hi[free]), x_scale=hi[free] - lo[free], diff_step=1e-5)
            rss[i] = 2.0 * sol.cost
        else:
            rss[i] = float(np.sum(res(np.empty(0)) ** 2))
    n = problem.n_residuals
    rss_min = float(min(rss.min(), np.sum(problem.residual_vector(th) ** 2)))
    thr = rss_min * float(np.exp(stats.chi2.ppf(level, 1) / n))
    inside = np.flatnonzero(rss <= thr)
    if inside.size == 0:
        # No grid value is inside the threshold: the interval is narrower than the grid can
        # show. Report the grid values that bracket the estimate (an outer bound), never a
        # zero-width interval at the estimate.
        below, above = g[g < th[index]], g[g > th[index]]
        return ProfileLikelihood(problem.system.param_names[index], g, rss, thr,
                                 float(below.max()) if below.size else float(th[index]),
                                 float(above.min()) if above.size else float(th[index]),
                                 not below.size, not above.size, level, count[0])
    return ProfileLikelihood(problem.system.param_names[index], g, rss, thr, float(g[inside[0]]),
                             float(g[inside[-1]]), bool(inside[0] == 0), bool(inside[-1] == g.shape[0] - 1),
                             level, count[0])


def parametric_bootstrap(problem: CalibrationProblem, theta_hat, sigma: float, *, n_boot: int = 50,
                         seed: int = 0, budget: int = 200, level: float = 0.95) -> dict[str, Any]:
    """Parametric bootstrap: simulate at theta_hat, add N(0, sigma^2) noise (observation
    units), refit by least squares from theta_hat, repeat. Returns the samples, their
    covariance and percentile intervals. Bootstrap data are "synthetic_reference"."""
    th = np.asarray(theta_hat, float).reshape(-1)
    clean = problem.simulate_all(th, kind="synthetic_reference")
    samples = []
    for b in range(int(n_boot)):
        data = [add_measurement_noise(tr, sigma, seed=int(seed) * 100003 + b * 101 + k)
                for k, tr in enumerate(clean)]
        sub = replace(problem, trajectories_measured=data, theta0=th)
        res = calibrate_least_squares(sub, budget, seed, n_starts=1)
        if res.theta_hat is not None and res.converged:  # a refit that ran out of budget is not an estimate
            samples.append(res.theta_hat)
    if len(samples) < 3:
        raise DataError("bootstrap produced fewer than 3 successful refits")
    arr = np.asarray(samples)
    a = (1.0 - level) / 2.0
    return {"samples": arr, "covariance": np.cov(arr.T), "ci_lower": np.quantile(arr, a, axis=0),
            "ci_upper": np.quantile(arr, 1.0 - a, axis=0), "level": level, "n_boot": len(samples),
            "method": "parametric bootstrap (Gaussian noise, least-squares refits)"}


@dataclass
class PredictionBand:
    """Pointwise trajectory band from parameter uncertainty. Always kind="predicted"."""

    t: np.ndarray
    median: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    level: float
    n_used: int
    n_rejected: int
    central: Trajectory
    kind: str = "predicted"
    method: str = "Monte-Carlo propagation of N(theta_hat, Cov) through the simulator"
    caveat: str = ("Parameter uncertainty only (plus Gaussian observation noise if noise_sigma was given); "
                   "ignores model discrepancy; pointwise, not simultaneous; nominal level, coverage not "
                   "guaranteed.")

    def to_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "t": self.t.tolist(), "median": self.median.tolist(),
                "lower": self.lower.tolist(), "upper": self.upper.tolist(), "level": self.level,
                "n_used": self.n_used, "n_rejected": self.n_rejected, "method": self.method,
                "caveat": self.caveat}


def propagate_uncertainty(system: DynamicSystem, theta_hat, cov, s0, t_eval, n_samples: int = 200,
                          seed: int = 0, *, u=None, level: float = 0.95,
                          noise_sigma: float = 0.0) -> PredictionBand:
    """Sample theta ~ N(theta_hat, cov), simulate each, return pointwise quantile bands.

    Samples outside the system's parameter box or whose integration fails are
    rejected and counted (`n_rejected`); more than half rejected raises `DataError`.
    """
    th = np.asarray(theta_hat, float).reshape(-1)
    c = np.asarray(cov, float)
    if c.shape != (th.shape[0], th.shape[0]) or not np.isfinite(c).all():
        raise DataError("cov must be a finite (p, p) matrix; a 'not identifiable' fit has no covariance")
    rng = np.random.default_rng(seed)
    draws = rng.multivariate_normal(th, c, size=int(n_samples), method="svd")
    central = simulate(system, th, s0, t_eval, u, kind="predicted")
    outs = []
    for d in draws:
        try:
            y = simulate(system, d, s0, t_eval, u, kind="predicted", rtol=1e-6, atol=1e-8).observations
        except (ParameterError, IntegrationError):
            continue
        if noise_sigma > 0:
            y = y + noise_sigma * rng.standard_normal(y.shape)
        outs.append(y)
    if len(outs) < max(2, n_samples // 2):
        raise DataError(f"only {len(outs)}/{n_samples} parameter samples were simulable inside the box; the "
                        "covariance is too wide for a meaningful band")
    stack = np.asarray(outs)
    a = (1.0 - level) / 2.0
    return PredictionBand(central.t, np.median(stack, axis=0), np.quantile(stack, a, axis=0),
                          np.quantile(stack, 1.0 - a, axis=0), level, len(outs), int(n_samples) - len(outs),
                          central)
