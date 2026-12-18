"""Bioprocess digital twin: a fed-batch bioreactor model fitted to past runs and used
to predict a run that has not been made yet.

Model (`FedBatchBioreactor`), states X biomass [g/L], S substrate [g/L], P product
[g/L], V volume [L]; input u(t) = feed rate F [L/h] of a feed with substrate
concentration `s_feed` [g/L]; D = F / V:

    mu  = mu_max * S / (Ks + S)                      (Monod growth)
    dX/dt = mu X - D X
    dS/dt = -mu X / Yxs + D (s_feed - S)
    dP/dt = (alpha mu + beta) X - D P                (Luedeking-Piret product formation)
    dV/dt = F

Observed: X, S, P (V follows from the feed profile, which is known).

`BioprocessTwin` is the workflow on top of it:

1. `fit(runs)`: bounded nonlinear least squares on all runs at once
   (`kalos.twins.calibrate`), then local identifiability and parameter covariance
   (`kalos.twins.identifiability`).
2. `validate()`: leave-one-run-out. Each run is predicted from a fit to the other
   runs; the error and the measured fraction of held-out points inside the band are
   reported. This is the only evidence the twin has about a run it has not seen.
3. `predict_run(...)`: trajectory and end-of-run values for a proposed run, with a
   band from parameter uncertainty plus residual noise.
4. `rank_candidates(...)`: the same prediction for several proposed runs, ordered by
   predicted final product.

Honesty rules enforced here:

- A prediction is `kind="predicted"` and `wet_lab_verified=False`, always.
- The band is a model-based band at a NOMINAL level. It ignores model discrepancy
  (a real culture is not exactly Monod); its measured hit rate on held-out runs is
  what `validate()` reports. It is never described as calibrated.
- The band and its median are cut at 0 g/L where the added measurement noise took them
  below zero, because a concentration cannot be negative. The prediction says so
  (`floored_at_zero`, `floored_channels`, a sentence of caveat text); the central
  trajectory is left as computed, and no measured hit rate changes (`_floor_at_zero`).
- When the data cannot support a prediction (parameters not identifiable, or the
  fit failed) the result is `status="not_judged"` with a reason and a fix, and it
  carries no numbers.
- A proposed run outside the range of the fitted runs is flagged in `extrapolation`.

numpy + scipy only. This module does not read files: build `Trajectory` objects with
`run_from_measurements`, stating whether the data is measured.
"""
from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from kalos.twins.calibrate import CalibrationProblem, CalibrationResult, calibrate
from kalos.twins.identifiability import IdentifiabilityReport, analyze_identifiability
from kalos.twins.simulate import Trajectory, input_breakpoints, simulate
from kalos.twins.systems import (
    DataError,
    DynamicSystem,
    IntegrationError,
    ParameterError,
    PhysicalCheck,
    _set_bounds,
)
from kalos.twins.vessels import VESSEL_KEYS, VESSEL_LABEL, vessel_names, vessel_order

FloatArray = np.ndarray
FeedFn = Callable[[float], float]

#: Fewest observation rows (time points) per fitted parameter before a fit is attempted.
MIN_POINTS_PER_PARAM = 3
OBSERVED = ("X", "S", "P")
#: Parameter samples are drawn until `n_samples` fall inside the box, at most this many times over.
MAX_DRAW_FACTOR = 20

BAND_CAVEAT = ("Model-based band at a nominal level: parameter uncertainty and residual noise only. It "
               "ignores model discrepancy and is not a calibrated interval; see validate() for its "
               "measured hit rate on held-out runs.")
#: Added to `BAND_CAVEAT` of a prediction whose band was cut at zero (see `_floor_at_zero`).
FLOOR_NOTE = ("The band, its median and the end-of-run values were cut at 0 g/L for the channel(s) in "
              "floored_channels, because a concentration cannot be negative; the central trajectory is "
              "left as computed.")


def _floor_at_zero(median: FloatArray, lower: FloatArray, upper: FloatArray
                   ) -> tuple[FloatArray, FloatArray, FloatArray, list[str]]:
    """Cut a band and its median at 0 g/L, with the channels that needed it.

    X, S and P are concentrations, so a negative value is not a possible observation.
    The band adds Gaussian measurement noise to simulated trajectories, which can take
    the quantiles and the median of a channel near zero below zero; that edge is cut
    here. Run data is validated non-negative (`run_from_measurements`), so an
    observation lies inside the cut band exactly when it lay inside the uncut one, and
    no measured hit rate changes. The central (noise-free) trajectory is not touched.
    """
    floored = [nm for j, nm in enumerate(OBSERVED)
               if float(min(median[:, j].min(), lower[:, j].min(), upper[:, j].min())) < 0.0]
    if not floored:
        return median, lower, upper, []
    zero = 0.0
    return (np.clip(median, zero, None), np.clip(lower, zero, None), np.clip(upper, zero, None), floored)


class FedBatchBioreactor(DynamicSystem):
    """Fed-batch bioreactor with Monod growth and Luedeking-Piret product formation.

    theta = (mu_max [1/h], Ks [g/L], Yxs [g X / g S], alpha [g P / g X], beta [g P / g X / h]).
    `s_feed` is the substrate concentration of the feed [g/L]; the input `u(t)` is the
    feed rate [L/h] (0 for a batch phase).
    """

    name = "fed_batch_bioreactor"
    state_names = ("X", "S", "P", "V")
    param_names = ("mu_max", "Ks", "Yxs", "alpha", "beta")
    observation_names = OBSERVED

    def __init__(self, *, s_feed: float = 400.0, param_bounds=None) -> None:
        if not np.isfinite(s_feed) or s_feed <= 0:
            raise ParameterError("s_feed (feed substrate concentration, g/L) must be finite and > 0")
        self.s_feed = float(s_feed)
        self.param_bounds = _set_bounds(
            param_bounds, [[0.01, 1.5], [0.005, 10.0], [0.05, 1.0], [0.0, 5.0], [0.0, 0.5]])

    def rhs(self, t: float, s: FloatArray, u: float, theta: FloatArray) -> FloatArray:
        mu_max, ks, yxs, alpha, beta = theta
        x, sub, p, v = s
        sub_pos = max(float(sub), 0.0)  # a slightly negative S from the solver must not flip the sign of growth
        mu = mu_max * sub_pos / (ks + sub_pos)
        feed = max(float(u), 0.0)
        d = feed / v if v > 0 else 0.0
        return np.array([
            mu * x - d * x,
            -mu * x / yxs + d * (self.s_feed - sub),
            (alpha * mu + beta) * x - d * p,
            feed,
        ])

    def observe(self, s: FloatArray, theta: FloatArray) -> FloatArray:
        return np.atleast_2d(s)[:, :3]

    def physical_checks(self, t, states, theta, *, forced: bool = False) -> list[PhysicalCheck]:
        st = np.atleast_2d(states)
        tol = 1e-6 * max(1.0, float(np.max(np.abs(st))))
        low = float(st[:, :3].min())
        checks = [PhysicalCheck("non_negative_concentrations", low >= -tol,
                                f"smallest concentration {low:.3g} g/L")]
        dv = float(np.min(np.diff(st[:, 3]), initial=0.0))
        checks.append(PhysicalCheck("volume_never_decreases", dv >= -tol, f"smallest volume step {dv:.3g} L"))
        # Substrate balance: fed + initial - remaining = consumed = biomass formed / Yxs.
        yxs = float(theta[2])
        v = st[:, 3]
        fed = self.s_feed * (v[-1] - v[0])
        consumed = fed + st[0, 1] * v[0] - st[-1, 1] * v[-1]
        formed = st[-1, 0] * v[-1] - st[0, 0] * v[0]
        gap = abs(formed - yxs * consumed)
        scale = max(abs(formed), abs(yxs * consumed), 1e-9)
        checks.append(PhysicalCheck("substrate_to_biomass_balance", gap <= 1e-3 * scale,
                                    f"biomass formed {formed:.4g} g vs Yxs x substrate consumed "
                                    f"{yxs * consumed:.4g} g"))
        return checks


def _check_window(start: float, stop: float) -> None:
    if not np.isfinite(start) or np.isnan(stop) or stop <= start:
        raise DataError(f"feed stop ({stop:g} h) must be after feed start ({start:g} h), and start must be finite")


def _with_breakpoints(fn: FeedFn, points: Sequence[float]) -> FeedFn:
    """Declare where a feed profile jumps, so the integrator does not step over it."""
    fn.breakpoints = tuple(float(p) for p in points if np.isfinite(p))  # type: ignore[attr-defined]
    return fn


def feed_peak(feed: FeedFn | None, t0: float, t1: float) -> float:
    """Largest feed rate on [t0, t1]: 200 even samples plus both sides of every declared jump."""
    if feed is None:
        return 0.0
    pts = [float(x) for x in np.linspace(t0, t1, 200)]
    for bp in input_breakpoints(feed, t0, t1):
        pts += [float(bp), float(np.nextafter(bp, t0))]
    return max(float(feed(x)) for x in pts)


def constant_feed(rate: float, *, start: float = 0.0, stop: float = float("inf")) -> FeedFn:
    """Feed rate `rate` [L/h] for `start <= t < stop`, 0 otherwise."""
    if not np.isfinite(rate) or rate < 0:
        raise DataError("feed rate must be finite and >= 0")
    r, a, b = float(rate), float(start), float(stop)
    _check_window(a, b)
    return _with_breakpoints(lambda t: r if a <= t < b else 0.0, (a, b))


def exponential_feed(f0: float, growth: float, *, start: float = 0.0, stop: float = float("inf"),
                     max_rate: float = float("inf")) -> FeedFn:
    """`f0 * exp(growth * (t - start))` [L/h] for `start <= t < stop`, capped at `max_rate`."""
    if not (np.isfinite(f0) and np.isfinite(growth)) or f0 < 0:
        raise DataError("exponential feed needs finite f0 >= 0 and finite growth")
    a, b = float(start), float(stop)
    _check_window(a, b)
    if np.isnan(max_rate) or max_rate <= 0:
        raise DataError("the feed rate cap (max_rate) must be > 0; leave it out for no cap")
    cap = float(max_rate)
    f, g = float(f0), float(growth)

    def feed(t: float) -> float:
        if f == 0.0 or not a <= t < b:
            return 0.0
        # exp is capped below overflow: 0 * inf and inf rates never reach the integrator
        return min(f * float(np.exp(min(g * (t - a), 700.0))), cap)

    return _with_breakpoints(feed, (a, b))


def run_from_measurements(t, biomass, substrate, product, *, v0: float, kind: str,
                          feed: FeedFn | None = None, label: str = "",
                          vessel: str | None = None) -> Trajectory:
    """One run as a `Trajectory` for `FedBatchBioreactor`.

    `vessel` is one of `kalos.twins.vessels.VESSEL_KEYS`, or None when it is not stated;
    it is never inferred from the volume.

    `kind` has no default: say `"measured"` only for wet-lab data, `"synthetic_reference"`
    for simulated data. The initial state is the first row plus `v0` [L]; nothing is
    imputed, so a missing value (NaN) raises `DataError` naming the column and row.
    """
    tt = np.asarray(t, float).reshape(-1)
    cols = {"biomass": biomass, "substrate": substrate, "product": product}
    arrs = {}
    for name, c in cols.items():
        a = np.asarray(c, float).reshape(-1)
        if a.shape[0] != tt.shape[0]:
            raise DataError(f"{name} has {a.shape[0]} values for {tt.shape[0]} time points")
        bad = np.flatnonzero(~np.isfinite(a))
        if bad.size:
            raise DataError(f"{name} is missing or non-finite at row(s) {bad.tolist()}; remove those time "
                            "points or supply the value (nothing is imputed)")
        arrs[name] = a
    if not np.isfinite(v0) or v0 <= 0:
        raise DataError("v0 (initial volume, L) must be finite and > 0")
    if vessel is not None and vessel not in VESSEL_LABEL:
        raise DataError(f"vessel must be one of {list(VESSEL_KEYS)}, or left out when it is not known")
    y = np.column_stack([arrs["biomass"], arrs["substrate"], arrs["product"]])
    return Trajectory(t=tt, observations=y, kind=kind, s0=np.append(y[0], float(v0)), u=feed, label=label,
                      meta={"system": FedBatchBioreactor.name, "v0": float(v0), "vessel": vessel})


def _n_given_rows(run: Trajectory) -> int:
    """1 when the run's first sample was handed to the model as its initial state, else 0.

    That row is an input, not a forecast: it is left out of every held-out score.
    """
    return int(run.s0 is not None and np.array_equal(run.s0[:3], run.observations[0]))


@dataclass
class RunPrediction:
    """Prediction for one proposed run. `status` is "predicted" or "not_judged"; a
    not-judged result carries a `reason` and a `fix` and no numbers."""

    status: str
    label: str = ""
    reason: str = ""
    fix: str = ""
    t: np.ndarray | None = None
    median: np.ndarray | None = None
    lower: np.ndarray | None = None
    upper: np.ndarray | None = None
    level: float = 0.9
    final: dict[str, dict[str, float]] = field(default_factory=dict)
    final_volume_l: float | None = None
    volume_l: np.ndarray | None = None  # V(t) of the central trajectory: V0 plus the feed, no uncertainty
    vessel: str | None = None
    instrument: str | None = None  # a `kalos.twins.instruments` key the caller stated; changes no number
    extrapolation: list[str] = field(default_factory=list)
    floored_at_zero: bool = False  # the band/median of a concentration was cut at 0 g/L
    floored_channels: list[str] = field(default_factory=list)
    n_used: int = 0
    n_rejected: int = 0
    kind: str = "predicted"
    wet_lab_verified: bool = False
    method: str = ("Monte-Carlo propagation of N(theta_hat, Cov), truncated to the parameter bounds, "
                   "through the fed-batch model, plus Gaussian residual noise per channel")
    caveat: str = BAND_CAVEAT

    def to_dict(self) -> dict[str, Any]:
        def arr(a: np.ndarray | None) -> Any:
            return None if a is None else np.asarray(a).tolist()

        return {"status": self.status, "label": self.label, "reason": self.reason, "fix": self.fix,
                "kind": self.kind, "wet_lab_verified": self.wet_lab_verified, "level": self.level,
                "observation_names": list(OBSERVED), "t": arr(self.t), "median": arr(self.median),
                "lower": arr(self.lower), "upper": arr(self.upper), "final": self.final,
                "final_volume_l": self.final_volume_l, "volume_l": arr(self.volume_l), "vessel": self.vessel,
                "instrument": self.instrument,
                "extrapolation": list(self.extrapolation),
                "floored_at_zero": self.floored_at_zero,
                "floored_channels": list(self.floored_channels),
                "n_used": self.n_used, "n_rejected": self.n_rejected, "method": self.method,
                "caveat": self.caveat}


@dataclass
class TwinValidation:
    """Leave-one-run-out result. `status` "measured" or "not_judged"."""

    status: str
    reason: str = ""
    fix: str = ""
    n_runs: int = 0
    n_points: int = 0
    level: float = 0.9
    nrmse_by_channel: dict[str, float] = field(default_factory=dict)
    band_hit_rate: float | None = None
    band_hit_rate_by_channel: dict[str, float] = field(default_factory=dict)
    final_product_abs_error: list[float] = field(default_factory=list)
    per_run: list[dict[str, Any]] = field(default_factory=list)
    data_kinds: list[str] = field(default_factory=list)
    note: str = ("Each run was predicted from a fit to the other runs. The hit rate is the measured "
                 "fraction of held-out observations inside the nominal band; with few runs it is a rough "
                 "number, and it says nothing about conditions unlike these runs.")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class ScaleUpCheck:
    """Leave-the-latest-vessel-out result. `status` "measured" or "not_judged"."""

    status: str
    reason: str = ""
    fix: str = ""
    held_out_vessel: str | None = None
    fitted_vessels: list[str] = field(default_factory=list)
    n_runs_fitted: int = 0
    n_runs_held_out: int = 0
    n_points: int = 0
    level: float = 0.9
    band_hit_rate: float | None = None
    band_hit_rate_by_channel: dict[str, float] = field(default_factory=dict)
    per_run: list[dict[str, Any]] = field(default_factory=list)
    data_kinds: list[str] = field(default_factory=list)
    note: str = ("The runs in the latest vessel were predicted from a fit to the runs in earlier vessels "
                 "only. The hit rate is the measured fraction of those held-out observations inside the "
                 "nominal band. It is evidence about this one step between vessels, for these runs; it "
                 "says nothing about a later vessel.")

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


def scale_up_check_blocker(vessels: Sequence[str | None]) -> tuple[str, str] | None:
    """Why the leave-the-latest-vessel-out check cannot be run on runs with these vessels
    (one entry per run, None = not stated), as (reason, fix); None when it can."""
    unstated = sum(1 for v in vessels if v is None)
    if unstated:
        return (f"{unstated} of {len(vessels)} run(s) do not state a vessel type",
                "state the vessel of every run")
    kinds = {v for v in vessels if v is not None}
    if len(kinds) < 2:
        only = vessel_names(kinds) if kinds else "none"
        return (f"every run is in one vessel type ({only}), so there is no earlier vessel to predict from",
                "add runs made in an earlier or a later vessel")
    return None


class BioprocessTwin:
    """Fit a fed-batch model to past runs and predict proposed runs (see module docstring)."""

    def __init__(self, *, s_feed: float = 400.0, param_bounds=None, level: float = 0.9,
                 n_samples: int = 200, seed: int = 0, tick: Callable[[], None] | None = None) -> None:
        """`tick`, if given, is called between units of work: before every model evaluation
        of a fit, before identifiability, before each simulation of a prediction band and
        before each held-out run of a check. It may raise to stop the work (a caller's
        wall-clock deadline); the exception propagates unchanged and nothing partial is
        returned. It never changes a number: no seed, draw or evaluation depends on it."""
        if not 0.5 <= level < 1.0:
            raise DataError("level must be in [0.5, 1)")
        self.system = FedBatchBioreactor(s_feed=s_feed, param_bounds=param_bounds)
        self.level = float(level)
        self.n_samples = int(n_samples)
        self.seed = int(seed)
        self.runs: list[Trajectory] = []
        self.result: CalibrationResult | None = None
        self.report: IdentifiabilityReport | None = None
        self.noise_sd: np.ndarray | None = None  # per observed channel, in g/L
        self.fit_refusal: tuple[str, str] | None = None
        self.tick = tick

    def _tick(self) -> None:
        if self.tick is not None:
            self.tick()

    # ------------------------------------------------------------------ fit
    def _fit(self, runs: Sequence[Trajectory], budget: int
             ) -> tuple[CalibrationResult | None, IdentifiabilityReport | None, np.ndarray | None,
                        tuple[str, str] | None]:
        n_points = int(sum(len(r.t) for r in runs))
        need = MIN_POINTS_PER_PARAM * self.system.n_params
        if n_points < need:
            return None, None, None, (
                f"{n_points} time point(s) in {len(runs)} run(s); at least {need} are needed to fit "
                f"{self.system.n_params} parameters",
                "add runs or sample each run more often")
        try:
            problem = CalibrationProblem(self.system, list(runs), loss="nrmse", method="LSODA",
                                         rtol=1e-7, atol=1e-9)
        except DataError as exc:
            return None, None, None, (str(exc), "check the run data (every channel must vary and be finite)")
        try:
            res = calibrate(problem, budget, self.seed, method="least_squares", tick=self.tick)
        except (ValueError, FloatingPointError, OverflowError) as exc:
            # e.g. a channel whose spread is at rounding level: the scaled residuals overflow
            return None, None, None, (f"the fit failed numerically ({type(exc).__name__}: {exc})",
                                      "check the run data: every channel must vary by a measurable amount")
        if res.theta_hat is None or not np.isfinite(res.loss):
            return res, None, None, (f"the fit did not produce parameters ({res.message})",
                                     "check units and the parameter bounds, or raise the budget")
        if not res.converged:
            # the best point seen so far is not an estimate: no interval or prediction is built on it
            return res, None, None, (f"the fit did not converge within {budget} model evaluations "
                                     f"({res.message})", "raise the budget")
        self._tick()
        try:
            rep = analyze_identifiability(problem, res.theta_hat, level=self.level)
        except (IntegrationError, ParameterError) as exc:
            return res, None, None, (f"identifiability analysis failed: {exc}", "widen the parameter bounds")
        noise = None
        if np.isfinite(rep.sigma2):
            noise = float(np.sqrt(rep.sigma2)) * problem.scale
        return res, rep, noise, None

    def fit(self, runs: Sequence[Trajectory], *, budget: int = 600) -> BioprocessTwin:
        """Fit all runs at once. Never raises for weak data: check `status()`."""
        runs = list(runs)
        if not runs:
            raise DataError("fit() needs at least one run")
        for r in runs:
            if r.observations.shape[1] != len(OBSERVED) or r.s0 is None or r.s0.shape[0] != 4:
                raise DataError("each run needs observations (X, S, P) and s0 = (X0, S0, P0, V0); build runs "
                                "with run_from_measurements")
        self.runs = runs
        self.result, self.report, self.noise_sd, self.fit_refusal = self._fit(runs, budget)
        self._budget = int(budget)
        return self

    def status(self) -> dict[str, Any]:
        """What the fit supports: parameters with intervals, the identifiability verdict,
        the kinds of data used, and whether predictions will be made."""
        if not self.runs:
            return {"fitted": False, "can_predict": False, "reason": "fit() has not been called"}
        kinds = sorted({r.kind for r in self.runs})
        out: dict[str, Any] = {"fitted": self.result is not None and self.result.theta_hat is not None,
                               "n_runs": len(self.runs), "data_kinds": kinds,
                               "wet_lab_verified": kinds == ["measured"]}
        if self.fit_refusal is not None:
            out.update(can_predict=False, reason=self.fit_refusal[0], fix=self.fit_refusal[1])
            return out
        assert self.result is not None and self.report is not None and self.result.theta_hat is not None
        rep = self.report
        out.update(
            can_predict=rep.covariance is not None,
            fit_nrmse=float(self.result.loss),
            identifiability=rep.verdict,
            identifiability_reason=rep.reason,
            parameters={nm: {"estimate": float(v), "ci_lower": float(lo), "ci_upper": float(hi),
                             # at a bound the estimate is "at most / at least this", not a value
                             "at_bound": bool(min(v - b[0], b[1] - v) <= 1e-3 * (b[1] - b[0]))}
                        for nm, v, lo, hi, b in zip(self.system.param_names, self.result.theta_hat,
                                                    rep.ci_lower, rep.ci_upper, self.system.param_bounds,
                                                    strict=True)},
            parameter_ci_level=rep.level,
            parameter_ci_caveat=rep.caveat,
        )
        if rep.covariance is None:
            out.update(reason=rep.reason,
                       fix="add a run that excites the weak direction (for example a different feed "
                           "rate or a substrate-limited phase), or fix a parameter from prior knowledge")
        return out

    # -------------------------------------------------------------- predict
    def _extrapolation(self, s0: np.ndarray, t_eval: np.ndarray, feed: FeedFn | None,
                       runs: Sequence[Trajectory], vessel: str | None = None) -> list[str]:
        notes: list[str] = []
        if vessel is not None:
            seen = {v for v in (r.meta.get("vessel") for r in runs) if v is not None}
            if not seen:
                notes.append(f"vessel {VESSEL_LABEL[vessel]}: the fitted runs do not state a vessel type, so "
                             "nothing shows the fit carries to it")
            elif vessel not in seen:
                notes.append(f"vessel {VESSEL_LABEL[vessel]} is not among the fitted runs' vessels "
                             f"({vessel_names(seen)})")
        s0s = np.array([r.s0 for r in runs])
        for j, nm in enumerate(self.system.state_names):
            lo, hi = float(s0s[:, j].min()), float(s0s[:, j].max())
            pad = 0.1 * max(hi - lo, 1e-9 + 0.05 * abs(hi))
            if not lo - pad <= s0[j] <= hi + pad:
                notes.append(f"initial {nm} = {s0[j]:.4g} is outside the fitted runs' range [{lo:.4g}, {hi:.4g}]")
        # elapsed time, not the clock reading at the end: runs need not start at t = 0
        t_max = max(float(r.t[-1] - r.t[0]) for r in runs)
        dur = float(t_eval[-1] - t_eval[0])
        if dur > 1.1 * t_max:
            notes.append(f"duration {dur:.4g} h exceeds the longest fitted run ({t_max:.4g} h)")
        f_new = feed_peak(feed, float(t_eval[0]), float(t_eval[-1]))
        f_seen = max(feed_peak(r.u, float(r.t[0]), float(r.t[-1])) for r in runs)
        if f_new > 1.1 * f_seen + 1e-12:
            notes.append(f"peak feed rate {f_new:.4g} L/h exceeds the fitted runs' peak ({f_seen:.4g} L/h)")
        return notes

    def _predict(self, theta: np.ndarray, cov: np.ndarray, noise: np.ndarray | None, s0: np.ndarray,
                 t_eval: np.ndarray, feed: FeedFn | None, runs: Sequence[Trajectory], label: str,
                 seed: int, vessel: str | None = None) -> RunPrediction:
        rng = np.random.default_rng(seed)
        # N(theta_hat, Cov) truncated to the parameter box by rejection: an estimate at a bound
        # (a Monod constant too small to resolve, say) would otherwise lose half its samples.
        lo_b, hi_b = self.system.param_bounds[:, 0], self.system.param_bounds[:, 1]
        kept: list[np.ndarray] = []
        n_drawn = 0
        while len(kept) < self.n_samples and n_drawn < MAX_DRAW_FACTOR * self.n_samples:
            batch = rng.multivariate_normal(theta, cov, size=self.n_samples, method="svd")
            n_drawn += len(batch)
            kept.extend(batch[((batch >= lo_b) & (batch <= hi_b)).all(axis=1)])
        draws = np.asarray(kept[: self.n_samples]).reshape(-1, len(theta))
        if len(draws) < self.n_samples:
            return RunPrediction(
                "not_judged", label=label, level=self.level, n_used=len(draws),
                reason=f"only {len(draws)} of {n_drawn} parameter samples fall inside the parameter bounds: "
                       "the parameter uncertainty is too wide for a band",
                fix="add runs, or narrow the parameter bounds from prior knowledge")
        self._tick()
        try:
            central = simulate(self.system, theta, s0, t_eval, feed, kind="predicted", method="LSODA",
                               rtol=1e-7, atol=1e-9)
        except (IntegrationError, ParameterError) as exc:
            return RunPrediction("not_judged", label=label, level=self.level,
                                 reason=f"the proposed run could not be simulated: {exc}",
                                 fix="check the initial state, feed profile and duration")
        outs, vols = [], []
        for d in draws:
            self._tick()
            try:
                tr = simulate(self.system, d, s0, t_eval, feed, kind="predicted", method="LSODA",
                              rtol=1e-6, atol=1e-8)
            except (IntegrationError, ParameterError):
                continue
            y = tr.observations
            if noise is not None:
                y = y + noise * rng.standard_normal(y.shape)
            outs.append(y)
            assert tr.states is not None
            vols.append(tr.states[-1, 3])
        if len(outs) < max(2, self.n_samples // 2):
            return RunPrediction(
                "not_judged", label=label, level=self.level, n_used=len(outs),
                n_rejected=self.n_samples - len(outs),
                reason=f"only {len(outs)} of {self.n_samples} parameter samples could be simulated",
                fix="check the initial state, feed profile and duration, or narrow the parameter bounds")
        stack = np.asarray(outs)
        a = (1.0 - self.level) / 2.0
        med, lo, hi = np.median(stack, axis=0), np.quantile(stack, a, axis=0), np.quantile(stack, 1 - a, axis=0)
        # A concentration cannot be negative: cut the band and its median at zero (not the central run).
        med, lo, hi, floored = _floor_at_zero(med, lo, hi)
        final = {nm: {"central": float(central.observations[-1, j]), "median": float(med[-1, j]),
                      "lower": float(lo[-1, j]), "upper": float(hi[-1, j])}
                 for j, nm in enumerate(OBSERVED)}
        assert central.states is not None
        return RunPrediction("predicted", label=label, t=central.t, median=med, lower=lo, upper=hi,
                             level=self.level, final=final, final_volume_l=float(central.states[-1, 3]),
                             volume_l=central.states[:, 3].copy(), vessel=vessel,
                             extrapolation=self._extrapolation(s0, t_eval, feed, runs, vessel),
                             floored_at_zero=bool(floored), floored_channels=floored,
                             caveat=BAND_CAVEAT + (" " + FLOOR_NOTE if floored else ""),
                             n_used=len(outs), n_rejected=self.n_samples - len(outs))

    def predict_run(self, s0, t_eval, feed: FeedFn | None = None, *, label: str = "",
                    vessel: str | None = None) -> RunPrediction:
        """Predict a proposed run: `s0 = (X0, S0, P0, V0)`, times [h], feed rate function [L/h].

        `vessel` (a `VESSEL_KEYS` entry) does not change the numbers: the model has no vessel
        term. A vessel with no fitted run is reported in `extrapolation`."""
        if vessel is not None and vessel not in VESSEL_LABEL:
            raise DataError(f"vessel must be one of {list(VESSEL_KEYS)}, or left out when it is not known")
        s0a = np.asarray(s0, float).reshape(-1)
        tt = np.asarray(t_eval, float).reshape(-1)
        if s0a.shape[0] != 4 or not np.isfinite(s0a).all() or s0a[3] <= 0 or (s0a[:3] < 0).any():
            raise DataError("s0 must be (X0, S0, P0, V0) with finite, non-negative concentrations and V0 > 0")
        if tt.shape[0] < 2 or (np.diff(tt) <= 0).any():
            raise DataError("t_eval must be strictly increasing with >= 2 points")
        if not self.runs:
            return RunPrediction("not_judged", label=label, level=self.level,
                                 reason="the twin has not been fitted", fix="call fit(runs) first")
        if self.fit_refusal is not None:
            return RunPrediction("not_judged", label=label, level=self.level, reason=self.fit_refusal[0],
                                 fix=self.fit_refusal[1])
        assert self.result is not None and self.report is not None and self.result.theta_hat is not None
        if self.report.covariance is None:
            return RunPrediction(
                "not_judged", label=label, level=self.level,
                reason=f"the parameters are not identifiable from these runs: {self.report.reason}",
                fix="add a run that excites the weak direction (for example a different feed rate or a "
                    "substrate-limited phase), or fix a parameter from prior knowledge")
        return self._predict(self.result.theta_hat, self.report.covariance, self.noise_sd, s0a, tt, feed,
                             self.runs, label, self.seed, vessel)

    def rank_candidates(self, candidates: Sequence[dict[str, Any]], *, by: str = "P") -> list[RunPrediction]:
        """Predict each candidate (`{"s0", "t_eval", "feed"?, "label"?}`) and order the predicted
        ones by the central predicted final `by` (highest first); not-judged results come last.
        The order is the model's; overlapping bands mean the data do not separate the candidates."""
        if by not in OBSERVED:
            raise DataError(f"by must be one of {OBSERVED}")
        preds = [self.predict_run(c["s0"], c["t_eval"], c.get("feed"), label=str(c.get("label", f"candidate {i}")),
                                  vessel=c.get("vessel"))
                 for i, c in enumerate(candidates)]
        for p, c in zip(preds, candidates, strict=True):
            p.vessel = c.get("vessel")  # a not-judged result still says which vessel was asked about
            p.instrument = c.get("instrument")
        ok = sorted((p for p in preds if p.status == "predicted"), key=lambda p: -p.final[by]["central"])
        return ok + [p for p in preds if p.status != "predicted"]

    # ------------------------------------------------------------- validate
    def validate(self, *, budget: int | None = None) -> TwinValidation:
        """Leave-one-run-out: predict each run from a fit to the others."""
        runs = self.runs
        kinds = sorted({r.kind for r in runs})
        if len(runs) < 3:
            return TwinValidation("not_judged", n_runs=len(runs), level=self.level, data_kinds=kinds,
                                  reason=f"{len(runs)} run(s): leave-one-run-out needs at least 3 so that "
                                         "every fit still has two runs",
                                  fix="add runs made under different conditions")
        b = int(budget if budget is not None else getattr(self, "_budget", 600))
        per_run: list[dict[str, Any]] = []
        sq = np.zeros(3)
        hits = np.zeros(3)
        n_pts = 0
        final_err: list[float] = []
        pooled_sd = np.vstack([r.observations for r in runs]).std(axis=0)
        for i, held in enumerate(runs):
            self._tick()
            rest = [r for k, r in enumerate(runs) if k != i]
            res, rep, noise, refusal = self._fit(rest, b)
            row: dict[str, Any] = {"run": held.label or f"run {i}"}
            if refusal is not None or rep is None or rep.covariance is None or res is None or res.theta_hat is None:
                row.update(status="not_judged",
                           reason=refusal[0] if refusal else (rep.reason if rep is not None else "fit failed"))
                per_run.append(row)
                continue
            assert held.s0 is not None
            pred = self._predict(res.theta_hat, rep.covariance, noise, held.s0, held.t, held.u, rest,
                                 row["run"], self.seed + 1 + i, held.meta.get("vessel"))
            if pred.status != "predicted":
                row.update(status="not_judged", reason=pred.reason)
                per_run.append(row)
                continue
            assert pred.median is not None and pred.lower is not None and pred.upper is not None
            central = simulate(self.system, res.theta_hat, held.s0, held.t, held.u, kind="predicted",
                               method="LSODA", rtol=1e-7, atol=1e-9).observations
            k0 = _n_given_rows(held)
            err = (central - held.observations)[k0:]
            inside = ((held.observations >= pred.lower) & (held.observations <= pred.upper))[k0:]
            sq += (err**2).sum(axis=0)
            hits += inside.sum(axis=0)
            n_pts += len(held.t) - k0
            final_err.append(float(abs(err[-1, 2])))
            row.update(status="predicted", band_hit_rate=float(inside.mean()),
                       final_product_predicted=float(central[-1, 2]),
                       final_product_observed=float(held.observations[-1, 2]),
                       final_product_in_band=bool(inside[-1, 2]), extrapolation=pred.extrapolation)
            per_run.append(row)
        if n_pts == 0:
            return TwinValidation("not_judged", n_runs=len(runs), level=self.level, per_run=per_run,
                                  data_kinds=kinds,
                                  reason="no held-out run could be predicted from the remaining runs",
                                  fix="add runs; see per_run for the reason each fit was refused")
        rmse = np.sqrt(sq / n_pts)
        return TwinValidation(
            "measured", n_runs=len(runs), n_points=int(n_pts), level=self.level,
            nrmse_by_channel={nm: float(rmse[j] / pooled_sd[j]) if pooled_sd[j] > 0 else float("nan")
                              for j, nm in enumerate(OBSERVED)},
            band_hit_rate=float(hits.sum() / (3 * n_pts)),
            band_hit_rate_by_channel={nm: float(hits[j] / n_pts) for j, nm in enumerate(OBSERVED)},
            final_product_abs_error=final_err, per_run=per_run, data_kinds=kinds)

    # ------------------------------------------------------------- scale-up
    def validate_scale_up(self, *, budget: int | None = None) -> ScaleUpCheck:
        """Leave-the-latest-vessel-out: fit the runs in earlier vessels, predict every run in
        the latest vessel. Needs every run to state its vessel and at least two vessel types."""
        runs = self.runs
        kinds = sorted({r.kind for r in runs})
        vessels = [r.meta.get("vessel") for r in runs]
        blocker = scale_up_check_blocker(vessels)
        if blocker is not None:
            return ScaleUpCheck("not_judged", reason=blocker[0], fix=blocker[1], level=self.level,
                                data_kinds=kinds)
        latest = max((str(v) for v in vessels), key=vessel_order)
        held_runs = [r for r in runs if r.meta["vessel"] == latest]
        rest = [r for r in runs if r.meta["vessel"] != latest]
        fitted_vessels = sorted({str(r.meta["vessel"]) for r in rest}, key=vessel_order)

        def result(status: str, **more: Any) -> ScaleUpCheck:
            return ScaleUpCheck(status, held_out_vessel=latest, fitted_vessels=fitted_vessels,
                                n_runs_fitted=len(rest), n_runs_held_out=len(held_runs), level=self.level,
                                data_kinds=kinds, **more)

        b = int(budget if budget is not None else getattr(self, "_budget", 600))
        res, rep, noise, refusal = self._fit(rest, b)
        if refusal is not None or rep is None or rep.covariance is None or res is None or res.theta_hat is None:
            why = refusal[0] if refusal else (rep.reason if rep is not None else "fit failed")
            return result("not_judged",
                          reason=f"the runs in the earlier vessels alone do not support a fit: {why}",
                          fix="add runs in the earlier vessels, made under different conditions")
        per_run: list[dict[str, Any]] = []
        hits = np.zeros(3)
        n_pts = 0
        for i, held in enumerate(held_runs):
            self._tick()
            row: dict[str, Any] = {"run": held.label or f"run {i}"}
            assert held.s0 is not None
            pred = self._predict(res.theta_hat, rep.covariance, noise, held.s0, held.t, held.u, rest,
                                 row["run"], self.seed + 101 + i, latest)
            if pred.status != "predicted":
                row.update(status="not_judged", reason=pred.reason)
                per_run.append(row)
                continue
            assert pred.lower is not None and pred.upper is not None
            central = simulate(self.system, res.theta_hat, held.s0, held.t, held.u, kind="predicted",
                               method="LSODA", rtol=1e-7, atol=1e-9).observations
            k0 = _n_given_rows(held)
            inside = ((held.observations >= pred.lower) & (held.observations <= pred.upper))[k0:]
            hits += inside.sum(axis=0)
            n_pts += len(held.t) - k0
            row.update(status="predicted", band_hit_rate=float(inside.mean()),
                       final_product_predicted=float(central[-1, 2]),
                       final_product_observed=float(held.observations[-1, 2]),
                       final_product_in_band=bool(inside[-1, 2]), extrapolation=pred.extrapolation)
            per_run.append(row)
        if n_pts == 0:
            return result("not_judged", per_run=per_run,
                          reason="no run in the latest vessel could be predicted from the earlier vessels",
                          fix="see per_run for the reason each prediction was refused")
        return result("measured", n_points=int(n_pts), per_run=per_run,
                      band_hit_rate=float(hits.sum() / (3 * n_pts)),
                      band_hit_rate_by_channel={nm: float(hits[j] / n_pts) for j, nm in enumerate(OBSERVED)})
