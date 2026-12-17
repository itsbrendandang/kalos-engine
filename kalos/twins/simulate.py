"""Trajectory container and ODE simulation for `kalos.twins`.

`Trajectory.kind` is mandatory and is one of

    "measured"             readings from physical hardware (supplied by the caller)
    "simulated"            model output at given parameters
    "predicted"            model output used as a forecast (e.g. uncertainty bands)
    "synthetic_reference"  data generated from a known reference model (+ noise)

There is deliberately NO function in this package that turns a synthetic or
simulated trajectory into a "measured" one: `Trajectory.relabel` refuses it. A
synthetic reference with added noise stays "synthetic_reference".
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from kalos.twins.systems import DataError, DynamicSystem, IntegrationError

KINDS = ("measured", "simulated", "predicted", "synthetic_reference")
InputFn = Callable[[float], float]


@dataclass(frozen=True)
class Trajectory:
    """Time series with provenance.

    `states` is None for measured data whose hidden states were not observed.
    `s0` and `u` record the experiment (initial state, input signal) so a
    calibrator can re-simulate the same experiment.
    """

    t: np.ndarray
    observations: np.ndarray
    kind: str
    states: np.ndarray | None = None
    s0: np.ndarray | None = None
    u: InputFn | None = None
    label: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise DataError(f"Trajectory.kind must be one of {KINDS}, got {self.kind!r}")
        t = np.asarray(self.t, dtype=float).reshape(-1)
        y = np.asarray(self.observations, dtype=float)
        if y.ndim == 1:
            y = y.reshape(-1, 1)
        if t.shape[0] < 2 or y.shape[0] != t.shape[0]:
            raise DataError("Trajectory needs >= 2 time points and one observation row per time point")
        if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
            raise DataError("Trajectory.t must be finite and strictly increasing")
        object.__setattr__(self, "t", t)
        object.__setattr__(self, "observations", y)
        if self.states is not None:
            object.__setattr__(self, "states", np.asarray(self.states, dtype=float))
        if self.s0 is not None:
            object.__setattr__(self, "s0", np.asarray(self.s0, dtype=float).reshape(-1))

    @property
    def is_synthetic(self) -> bool:
        """True for anything that did not come from hardware."""
        return self.kind != "measured"

    def relabel(self, kind: str) -> Trajectory:
        """Change the kind. Anything not measured can never become "measured"."""
        if kind == "measured" and self.kind != "measured":
            raise DataError(
                f"refusing to relabel a {self.kind!r} trajectory as 'measured': only hardware data is measured"
            )
        return replace(self, kind=kind)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe dict; the kind and a synthetic flag are always present."""
        return {
            "kind": self.kind,
            "synthetic": self.is_synthetic,
            "label": self.label,
            "t": self.t.tolist(),
            "observations": self.observations.tolist(),
            "states": None if self.states is None else self.states.tolist(),
            "s0": None if self.s0 is None else self.s0.tolist(),
            "meta": {k: v for k, v in self.meta.items() if isinstance(v, (int, float, str, bool, list))},
        }


def input_breakpoints(u: InputFn | None, t0: float, t1: float) -> np.ndarray:
    """Times strictly inside (t0, t1) at which the input `u` jumps.

    An input function declares its jumps in a `breakpoints` attribute (the built-in feed
    profiles do). A function without it is treated as continuous: a jump it does not
    declare can be stepped over by the adaptive solver.
    """
    raw = getattr(u, "breakpoints", None)
    if u is None or raw is None:
        return np.empty(0)
    pts = np.asarray(tuple(raw), dtype=float).reshape(-1)
    return np.unique(pts[np.isfinite(pts) & (pts > t0) & (pts < t1)])


def simulate(
    system: DynamicSystem, theta, s0, t_eval, u: InputFn | None = None, *,
    method: str = "RK45", rtol: float = 1e-8, atol: float = 1e-10,
    kind: str = "simulated", check_bounds: bool = True, label: str = "",
    state_limit: float = 1e12,
) -> Trajectory:
    """Integrate `ds/dt = system.rhs(t, s, u(t), theta)` from `s0` over `t_eval`.

    Uses `scipy.integrate.solve_ivp` (`method` "RK45" or "LSODA"). Raises
    `ParameterError` for invalid `theta` and `IntegrationError` when the solver
    reports failure, returns non-finite states, or a state exceeds `state_limit`
    in magnitude - a failed integration never returns numbers. Jumps the input
    declares (see `input_breakpoints`) are integrated across exactly.
    """
    if method not in ("RK45", "LSODA"):
        raise IntegrationError(f"method must be 'RK45' or 'LSODA', got {method!r}")
    if kind not in ("simulated", "predicted", "synthetic_reference"):
        raise DataError("simulate() can only produce 'simulated', 'predicted' or 'synthetic_reference' data")
    th = system.validate_theta(theta, check_bounds=check_bounds)
    s0a = np.asarray(s0, dtype=float).reshape(-1)
    t = np.asarray(t_eval, dtype=float).reshape(-1)
    if s0a.shape[0] != system.n_states or not np.isfinite(s0a).all():
        raise DataError(f"s0 must be {system.n_states} finite values for states {system.state_names}")
    if t.shape[0] < 2 or (np.diff(t) <= 0).any():
        raise DataError("t_eval must be strictly increasing with >= 2 points")

    def blew_up(_t: float, s: np.ndarray) -> float:
        return state_limit - float(np.max(np.abs(s)))

    blew_up.terminal = True  # type: ignore[attr-defined]
    if float(np.max(np.abs(s0a))) >= state_limit:
        raise IntegrationError(f"{system.name}: the initial state already exceeds the state limit {state_limit:g}")
    # An adaptive solver can step over a jump in the input (a short feed pulse) without
    # ever evaluating it. Integrate each stretch between declared jumps separately.
    edges = np.concatenate([[t[0]], input_breakpoints(u, float(t[0]), float(t[-1])), [t[-1]]])
    rows: list[np.ndarray] = []
    s_now, n_rhs = s0a, 0
    for k in range(len(edges) - 1):
        a, b = float(edges[k]), float(edges[k + 1])
        last = k == len(edges) - 2
        # Inside a stretch the input is the one that holds on [a, b): never the value after the jump at b.
        b_in = b if last else float(np.nextafter(b, a))
        seg_t = t[(t >= a) & (t <= b)] if k == 0 else t[(t > a) & (t <= b)]
        ask = seg_t if seg_t.size and seg_t[-1] == b else np.append(seg_t, b)

        def fun(tt: float, s: np.ndarray, _b: float = b_in) -> np.ndarray:
            return system.rhs(tt, s, 0.0 if u is None else float(u(min(tt, _b))), th)

        try:
            sol = solve_ivp(fun, (a, b), s_now, t_eval=ask, method=method, rtol=rtol, atol=atol, events=blew_up)  # type: ignore[call-overload]
        except (ValueError, FloatingPointError, OverflowError) as exc:
            raise IntegrationError(f"{system.name}: solver raised {type(exc).__name__}: {exc}") from exc
        if not sol.success or sol.status != 0 or sol.y.shape[1] != ask.shape[0]:
            raise IntegrationError(
                f"{system.name}: integration failed at theta={th.tolist()} "
                f"(status {sol.status}: {sol.message}); try method='LSODA' or tighter parameter bounds"
            )
        n_rhs += int(sol.nfev)
        rows.append(sol.y.T[: seg_t.size])
        s_now = sol.y[:, -1]
    states = np.vstack(rows)
    if states.shape[0] != t.shape[0] or not np.isfinite(states).all():
        raise IntegrationError(f"{system.name}: non-finite states at theta={th.tolist()}")
    if float(np.max(np.abs(states))) >= state_limit:
        raise IntegrationError(f"{system.name}: a state exceeds the state limit {state_limit:g}")
    return Trajectory(
        t=t, observations=system.observe(states, th), kind=kind, states=states, s0=s0a, u=u, label=label,
        meta={"system": system.name, "method": method, "n_rhs": n_rhs},
    )


def add_measurement_noise(traj: Trajectory, sigma: float, seed: int) -> Trajectory:
    """Add i.i.d. Gaussian noise N(0, sigma^2) to the observations (seeded).

    The kind is PRESERVED (noisy synthetic data is still "synthetic_reference");
    hidden states are dropped because a noisy observation does not reveal them.
    """
    if not np.isfinite(sigma) or sigma < 0:
        raise DataError("sigma must be finite and >= 0")
    if traj.kind == "measured":
        raise DataError("refusing to add simulated noise to a 'measured' trajectory: the result would no "
                        "longer be hardware data; relabel it 'synthetic_reference' first")
    rng = np.random.default_rng(seed)
    y = traj.observations + sigma * rng.standard_normal(traj.observations.shape)
    return replace(traj, observations=y, states=None,
                   meta={**traj.meta, "noise_sigma": float(sigma), "noise_seed": int(seed)})


def synthetic_reference(
    system: DynamicSystem, theta_true, s0, t_eval, u: InputFn | None = None, *,
    noise_sigma: float = 0.0, seed: int = 0, label: str = "", method: str = "RK45",
) -> Trajectory:
    """Simulate a known reference model and add seeded noise; kind = "synthetic_reference"."""
    clean = simulate(system, theta_true, s0, t_eval, u, kind="synthetic_reference", label=label, method=method)
    return add_measurement_noise(clean, noise_sigma, seed)
