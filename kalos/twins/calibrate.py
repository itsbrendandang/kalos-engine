"""Simulator calibration with a counted evaluation budget and one shared interface.

Loss. For experiments e = 1..E with observations y_e (n_e x m) and simulations
yhat_e(theta), the scaled residual vector is r(theta) = concat_e (yhat_e - y_e)/s
with s = 1 ("rmse") or the pooled per-channel standard deviation of the data
("nrmse"); the loss is L(theta) = sqrt(mean(r^2)).

Budget. ONE simulator evaluation = one evaluation of L at one theta (which
simulates every experiment of the problem once). Every call made by every
calibrator - including finite-difference gradient/Jacobian probes - goes through
the same counter, and a calibrator is stopped the moment it asks for evaluation
`budget + 1`. `history[i]` is the best loss seen in evaluations 0..i.

Fairness. All calibrators receive the same box, the same data (noise is fixed by
the caller's seed), the same budget, and the same initial design
(`initial_design`: `theta0` if the problem has one, then scrambled Sobol points
from `seed`). Design-based methods evaluate that design first; local methods use
its rows as their successive start points.

LIMITATION: a failed simulation is counted, recorded as loss=inf in the history
and replaced by a large finite penalty for the optimizer; it is reported in
`n_failed_sims`. A failed GP fit in `kalos_bo` stops the run with
`converged=False` and the reason - it is never replaced by random search.
"""
from __future__ import annotations

import time
import warnings
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from kalos.twins.simulate import Trajectory, simulate
from kalos.twins.systems import (
    BudgetError,
    DataError,
    DynamicSystem,
    IntegrationError,
    ParameterError,
)

LOSSES = ("rmse", "nrmse")


class _BudgetExhausted(Exception):
    """Internal: raised by the counter to stop an optimizer at exactly `budget` evaluations."""


@dataclass
class CalibrationProblem:
    """Fit `system` parameters to trajectories (each carries its own `s0` and input `u`).

    `trajectories_measured` may be of kind "measured" or "synthetic_reference";
    the kinds are recorded in every result so synthetic studies stay labelled.
    `theta0` is an optional initial (possibly wrong) simulator setting.
    """

    system: DynamicSystem
    trajectories_measured: list[Trajectory]
    loss: str = "rmse"
    param_bounds: np.ndarray | None = None
    theta0: np.ndarray | None = None
    method: str = "RK45"
    rtol: float = 1e-8
    atol: float = 1e-10
    bounds: np.ndarray = field(init=False)
    scale: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        if self.loss not in LOSSES:
            raise DataError(f"loss must be one of {LOSSES}")
        if not self.trajectories_measured:
            raise DataError("at least one trajectory is required")
        for tr in self.trajectories_measured:
            if tr.kind not in ("measured", "synthetic_reference"):
                raise DataError(f"cannot calibrate against a {tr.kind!r} trajectory; pass measured or "
                                "synthetic_reference data")
            if tr.s0 is None:
                raise DataError("every trajectory needs s0 (the initial state of its experiment)")
            if tr.observations.shape[1] != len(self.system.observation_names):
                raise DataError("trajectory observation width does not match system.observation_names")
            if not np.isfinite(tr.observations).all():
                raise DataError("observations contain NaN/inf; remove or flag those rows before calibrating")
        b = np.asarray(self.system.param_bounds if self.param_bounds is None else self.param_bounds, float)
        if b.shape != (self.system.n_params, 2) or (b[:, 0] >= b[:, 1]).any() or not np.isfinite(b).all():
            raise ParameterError("param_bounds must be a finite (n_params, 2) array with lower < upper")
        self.bounds = b
        if self.theta0 is not None:
            th0 = np.asarray(self.theta0, float).reshape(-1)
            if th0.shape[0] != b.shape[0] or (th0 < b[:, 0]).any() or (th0 > b[:, 1]).any():
                raise ParameterError("theta0 must lie inside param_bounds")
            self.theta0 = th0
        y_all = np.vstack([tr.observations for tr in self.trajectories_measured])
        if self.loss == "nrmse":
            sd = y_all.std(axis=0)
            # a spread at rounding level would scale residuals to overflow, not to order one
            floor = 1e-9 * np.maximum(np.abs(y_all).max(axis=0), 1e-300)
            if (sd <= floor).any():
                raise DataError("nrmse needs non-constant observations in every channel; use loss='rmse'")
            self.scale = sd
        else:
            self.scale = np.ones(y_all.shape[1])

    @property
    def data_kinds(self) -> list[str]:
        return sorted({tr.kind for tr in self.trajectories_measured})

    @property
    def n_residuals(self) -> int:
        return int(sum(tr.observations.size for tr in self.trajectories_measured))

    def simulate_all(self, theta, *, kind: str = "simulated") -> list[Trajectory]:
        """Simulate every experiment at `theta` (raises typed errors; not counted)."""
        return [
            simulate(self.system, theta, tr.s0, tr.t, tr.u, method=self.method, rtol=self.rtol,
                     atol=self.atol, kind=kind, label=tr.label)
            for tr in self.trajectories_measured
        ]

    def n_structural_zero_residuals(self, theta) -> int:
        """Residuals that are zero for every theta: observed values at a run's first time
        point that equal the observation of its supplied initial state exactly."""
        th = np.asarray(theta, float).reshape(-1)
        n = 0
        for tr in self.trajectories_measured:
            if tr.s0 is not None:
                first = np.atleast_2d(self.system.observe(tr.s0[None, :], th))[0]
                n += int(np.sum(first == tr.observations[0]))
        return n

    def residual_vector(self, theta) -> np.ndarray:
        """Scaled residuals r(theta); raises on invalid theta or failed integration."""
        sims = self.simulate_all(theta)
        return np.concatenate([
            ((s.observations - tr.observations) / self.scale).ravel()
            for s, tr in zip(sims, self.trajectories_measured, strict=True)
        ])

    def loss_value(self, theta) -> float:
        r = self.residual_vector(theta)
        return float(np.sqrt(np.mean(r**2)))


class _Counter:
    """Counted objective: enforces the budget and keeps the best-so-far history."""

    def __init__(self, problem: CalibrationProblem, budget: int, tick: Callable[[], None] | None = None) -> None:
        if int(budget) < 1:
            raise BudgetError("budget must be >= 1 simulator evaluation")
        self.problem = problem
        self.budget = int(budget)
        # Called before every evaluation; it may raise to stop the optimizer (a caller's
        # wall-clock deadline). It never changes a number: no evaluation is skipped or altered.
        self.tick = tick
        self.n_evals = 0
        self.n_failed = 0
        self.history: list[float] = []
        self.best_loss = float("inf")
        self.best_theta: np.ndarray | None = None
        y_all = np.vstack([tr.observations for tr in problem.trajectories_measured])
        self.penalty = 1e3 * max(1.0, float(np.ptp(y_all / problem.scale)))

    @property
    def remaining(self) -> int:
        return self.budget - self.n_evals

    def residuals(self, theta) -> np.ndarray:
        if self.n_evals >= self.budget:
            raise _BudgetExhausted
        if self.tick is not None:
            self.tick()
        th = np.clip(np.asarray(theta, float).reshape(-1), self.problem.bounds[:, 0], self.problem.bounds[:, 1])
        self.n_evals += 1
        try:
            r = self.problem.residual_vector(th)
            loss = float(np.sqrt(np.mean(r**2)))
        except IntegrationError:
            self.n_failed += 1
            r = np.full(self.problem.n_residuals, self.penalty)
            loss = float("inf")
        if loss < self.best_loss:
            self.best_loss, self.best_theta = loss, th.copy()
        self.history.append(self.best_loss)
        return r

    def loss(self, theta) -> float:
        r = self.residuals(theta)
        return float(np.sqrt(np.mean(r**2)))


@dataclass
class CalibrationResult:
    """Outcome of one calibrator run. `theta_hat` is None when nothing could be evaluated
    or the method is unavailable (`available=False`)."""

    theta_hat: np.ndarray | None
    loss: float
    n_evals: int
    runtime_s: float
    history: list[float]
    method: str
    converged: bool
    message: str
    budget: int = 0
    seed: int = 0
    n_failed_sims: int = 0
    available: bool = True
    data_kinds: list[str] = field(default_factory=list)
    param_names: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["theta_hat"] = None if self.theta_hat is None else np.asarray(self.theta_hat).tolist()
        d["param_names"] = list(self.param_names)
        return d


def initial_design(problem: CalibrationProblem, n: int, seed: int) -> np.ndarray:
    """Shared initial design: `theta0` (if set) followed by scrambled Sobol points (seeded)."""
    from scipy.stats import qmc

    lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
    rows: list[np.ndarray] = [] if problem.theta0 is None else [np.asarray(problem.theta0, float)]
    m = max(0, int(n) - len(rows))
    if m:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            u = qmc.Sobol(d=lo.shape[0], scramble=True, seed=int(seed)).random(m)
        rows.extend(lo + u * (hi - lo))
    return np.asarray(rows[: int(n)], float).reshape(-1, lo.shape[0])


def default_n_init(problem: CalibrationProblem, budget: int) -> int:
    """Initial-design size shared by all methods: min(budget, 4 p + 2)."""
    return int(min(budget, 4 * problem.bounds.shape[0] + 2))


def _finish(c: _Counter, method: str, t0: float, seed: int, converged: bool, message: str) -> CalibrationResult:
    return CalibrationResult(
        theta_hat=c.best_theta, loss=c.best_loss, n_evals=c.n_evals, runtime_s=time.perf_counter() - t0,
        history=list(c.history), method=method, converged=bool(converged and c.best_theta is not None),
        message=message, budget=c.budget, seed=int(seed), n_failed_sims=c.n_failed,
        data_kinds=c.problem.data_kinds, param_names=tuple(c.problem.system.param_names),
    )


def _interior(problem: CalibrationProblem, x: np.ndarray) -> np.ndarray:
    lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
    eps = 1e-6 * (hi - lo)
    return np.clip(x, lo + eps, hi - eps)


def calibrate_least_squares(problem: CalibrationProblem, budget: int, seed: int, *,
                            n_starts: int = 3, tick: Callable[[], None] | None = None) -> CalibrationResult:
    """Bounded nonlinear least squares (scipy TRF, 2-point Jacobian), multi-start.

    Starts are the rows of the shared initial design; every residual call
    (including Jacobian probes) is counted. Stops after `n_starts` converged
    starts or when the budget runs out, so `n_evals` can be below `budget`.

    `tick`, if given, is called before every model evaluation (scipy's TRF has no
    per-iteration callback that can stop it, the residual function is the one hook it
    always calls). An exception it raises propagates out of this function unchanged;
    no partial result is returned.
    """
    from scipy.optimize import least_squares

    t0 = time.perf_counter()
    c = _Counter(problem, budget, tick)
    width = problem.bounds[:, 1] - problem.bounds[:, 0]
    starts = initial_design(problem, n_starts, seed)
    done, msg = 0, ""
    try:
        for x0 in starts:
            res = least_squares(c.residuals, _interior(problem, x0), method="trf", x_scale=width,  # type: ignore[call-overload]
                                bounds=(problem.bounds[:, 0], problem.bounds[:, 1]), diff_step=1e-5)
            done += int(res.status > 0)
            msg = f"{done}/{len(starts)} starts converged; last: {res.message}"
    except _BudgetExhausted:
        msg = f"budget exhausted after {done} converged start(s)"
    return _finish(c, "least_squares", t0, seed, done > 0, msg)


def calibrate_lbfgs(problem: CalibrationProblem, budget: int, seed: int, *, n_starts: int = 3) -> CalibrationResult:
    """L-BFGS-B on the mean squared residual in unit-box coordinates with forward
    finite-difference gradients (step 1e-4 of the box) - the gradient-based baseline.
    Each gradient costs p extra simulator evaluations, all counted."""
    from scipy.optimize import minimize

    t0 = time.perf_counter()
    c = _Counter(problem, budget)
    lo = problem.bounds[:, 0]
    width = problem.bounds[:, 1] - lo

    def obj(z: np.ndarray) -> float:
        return c.loss(lo + np.clip(z, 0.0, 1.0) * width) ** 2

    starts = initial_design(problem, n_starts, seed)
    done, msg = 0, ""
    try:
        for x0 in starts:
            z0 = (_interior(problem, x0) - lo) / width
            res = minimize(obj, z0, method="L-BFGS-B", jac="2-point", bounds=[(0.0, 1.0)] * len(lo),
                           options={"eps": 1e-4, "maxfun": 10 * budget, "ftol": 1e-12, "gtol": 1e-10})
            done += int(res.success)
            msg = f"{done}/{len(starts)} starts converged; last: {res.message}"
    except _BudgetExhausted:
        msg = f"budget exhausted after {done} converged start(s)"
    return _finish(c, "lbfgs", t0, seed, done > 0, msg)


def calibrate_random_search(problem: CalibrationProblem, budget: int, seed: int, *,
                            n_init: int | None = None) -> CalibrationResult:
    """Shared initial design, then i.i.d. uniform draws in the box (seeded)."""
    t0 = time.perf_counter()
    c = _Counter(problem, budget)
    n0 = default_n_init(problem, budget) if n_init is None else min(int(n_init), budget)
    rng = np.random.default_rng(seed)
    lo, hi = problem.bounds[:, 0], problem.bounds[:, 1]
    pts = list(initial_design(problem, n0, seed))
    pts.extend(lo + rng.random((budget - len(pts), lo.shape[0])) * (hi - lo))
    for x in pts:
        c.loss(x)
    return _finish(c, "random_search", t0, seed, True, "budget used in full (no convergence criterion)")


def calibrate_differential_evolution(problem: CalibrationProblem, budget: int, seed: int, *,
                                     n_init: int | None = None) -> CalibrationResult:
    """scipy differential evolution (best1bin, no polish) whose initial population is the
    shared initial design. Exhausting `budget` preserves the best point but does
    not establish population convergence."""
    from scipy.optimize import Bounds, differential_evolution

    t0 = time.perf_counter()
    c = _Counter(problem, budget)
    n0 = max(5, default_n_init(problem, budget) if n_init is None else int(n_init))
    pop = initial_design(problem, n0, seed)
    msg, conv = "", False
    try:
        res = differential_evolution(
            c.loss, bounds=Bounds(problem.bounds[:, 0], problem.bounds[:, 1]), init=pop, seed=int(seed), polish=False,
            tol=1e-10, atol=0.0, maxiter=10 * budget, updating="immediate",
        )
        msg, conv = str(res.message), bool(res.success)
    except _BudgetExhausted:
        msg, conv = "budget exhausted (population had not converged)", False
    return _finish(c, "differential_evolution", t0, seed, conv, msg)


def _log_loss(history_losses: list[float]) -> np.ndarray:
    arr = np.asarray(history_losses, float)
    finite = arr[np.isfinite(arr)]
    cap = (finite.max() * 10.0) if finite.size else 1.0
    return np.log(np.clip(np.where(np.isfinite(arr), arr, cap), 1e-12, None))


def calibrate_kalos_bo(problem: CalibrationProblem, budget: int, seed: int, *,
                       n_init: int | None = None, q: int = 1, num_restarts: int = 4,
                       raw_samples: int = 128) -> CalibrationResult:
    """Bayesian optimisation through `kalos.core`: a GP (`Surrogate`) on log(loss)
    over the box and batches of `q` qLogNEI proposals (`propose_batch`, minimising),
    after the shared Sobol initial design. Default q=1 (fully sequential): in a pilot on
    oscillator seeds 0-1, q=4 batches lost most of the adaptivity at a 60-evaluation budget.

    A failed GP fit or proposal step stops the run with `converged=False` and the
    reason; the best design-point so far is still returned and labelled as such.
    """
    t0 = time.perf_counter()
    c = _Counter(problem, budget)
    from kalos.core.optimize import propose_batch  # lazy: imports torch/botorch
    from kalos.core.surrogate import FitError, Surrogate

    n0 = default_n_init(problem, budget) if n_init is None else min(int(n_init), budget)
    xs: list[np.ndarray] = []
    losses: list[float] = []
    for x in initial_design(problem, n0, seed):
        xs.append(np.asarray(x, float))
        losses.append(c.loss(x))
    box = problem.bounds.T.copy()
    it, msg, ok = 0, "budget used in full", True
    while c.remaining > 0:
        try:
            sur = Surrogate().fit(np.asarray(xs), _log_loss(losses), box)
            batch = propose_batch(sur, box, q=min(q, c.remaining), num_restarts=num_restarts,
                                  raw_samples=raw_samples, seed=int(seed) * 1000 + it, maximize=False)
        except (FitError, RuntimeError, ValueError) as exc:
            ok, msg = False, f"stopped at {c.n_evals}/{budget} evaluations: GP step failed ({type(exc).__name__}: {exc})"
            break
        cand = np.asarray(batch.X, float).reshape(-1, box.shape[1])
        if cand.shape[0] == 0:
            ok, msg = False, f"stopped at {c.n_evals}/{budget} evaluations: no distinct proposal ({batch.notice})"
            break
        for x in cand[: c.remaining]:
            xs.append(x)
            losses.append(c.loss(x))
        it += 1
    return _finish(c, "kalos_bo", t0, seed, ok, msg)


def calibrate_baybe_bo(problem: CalibrationProblem, budget: int, seed: int, *,
                       n_init: int | None = None, q: int = 1) -> CalibrationResult:
    """BayBE `Campaign` with its default recommender on log(loss) (minimised), seeded
    with the shared initial design. Returns an explicit unavailable result
    (`available=False`, `theta_hat=None`) when BayBE cannot be imported."""
    t0 = time.perf_counter()
    try:
        import pandas as pd
        from baybe import Campaign
        from baybe.objectives import SingleTargetObjective
        from baybe.parameters import NumericalContinuousParameter
        from baybe.searchspace import SearchSpace
        from baybe.targets import NumericalTarget
        from baybe.utils.random import temporary_seed
    except ImportError as exc:
        return CalibrationResult(
            theta_hat=None, loss=float("nan"), n_evals=0, runtime_s=time.perf_counter() - t0, history=[],
            method="baybe_bo", converged=False, message=f"unavailable: BayBE import failed ({exc})",
            budget=int(budget), seed=int(seed), available=False, data_kinds=problem.data_kinds,
            param_names=tuple(problem.system.param_names),
        )
    c = _Counter(problem, budget)
    names = [f"p{i}_{n}" for i, n in enumerate(problem.system.param_names)]
    n0 = default_n_init(problem, budget) if n_init is None else min(int(n_init), budget)
    msg, ok = "budget used in full", True
    with temporary_seed(int(seed)), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        params = [NumericalContinuousParameter(name=nm, bounds=(float(b[0]), float(b[1])))
                  for nm, b in zip(names, problem.bounds, strict=True)]
        campaign = Campaign(
            searchspace=SearchSpace.from_product(params),
            objective=SingleTargetObjective(NumericalTarget(name="log_loss", minimize=True)),
        )
        xs = initial_design(problem, n0, seed)
        losses = [c.loss(x) for x in xs]
        df = pd.DataFrame(xs, columns=names)
        df["log_loss"] = _log_loss(losses)
        campaign.add_measurements(df)
        while c.remaining > 0:
            try:
                rec = campaign.recommend(batch_size=min(q, c.remaining))
            except Exception as exc:  # BayBE raises many types; report, never substitute
                ok, msg = False, f"stopped at {c.n_evals}/{budget}: BayBE recommend failed ({type(exc).__name__}: {exc})"
                break
            new = [c.loss(row) for row in rec[names].to_numpy(float)]
            losses.extend(new)
            rec = rec.copy()
            rec["log_loss"] = _log_loss(losses)[-len(new):]
            campaign.add_measurements(rec)
    return _finish(c, "baybe_bo", t0, seed, ok, msg)


CALIBRATORS: dict[str, Callable[..., CalibrationResult]] = {
    "least_squares": calibrate_least_squares,
    "lbfgs": calibrate_lbfgs,
    "differential_evolution": calibrate_differential_evolution,
    "random_search": calibrate_random_search,
    "kalos_bo": calibrate_kalos_bo,
    "baybe_bo": calibrate_baybe_bo,
}


def calibrate(problem: CalibrationProblem, budget: int, seed: int, *, method: str = "least_squares",
              **options: Any) -> CalibrationResult:
    """Run one calibrator: `calibrate(problem, budget, seed, method=...) -> CalibrationResult`.

    `method` is a key of `CALIBRATORS`. `budget` is the maximum number of simulator
    evaluations (never exceeded); `seed` fixes the initial design and all randomness.
    """
    if method not in CALIBRATORS:
        raise BudgetError(f"unknown method {method!r}; choose one of {sorted(CALIBRATORS)}")
    return CALIBRATORS[method](problem, int(budget), int(seed), **options)
