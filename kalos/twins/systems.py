"""Interpretable mechanistic systems for digital twins.

Continuous-time state-space form

    ds/dt = f(t, s, u(t), theta),      y = h(s, theta)

with state `s`, exogenous input `u`, parameters `theta` and observation `y`.
`DiscreteStateSpace` covers the discrete form `s[k+1] = f(s[k], a[k], theta)`.

Every system declares its parameter names and a physical box (`param_bounds`);
`validate_theta` raises a typed `ParameterError` on NaN, wrong length or
out-of-box values, so a bad parameter vector can never reach the integrator.

LIMITATION: these are small lumped models (2 states). They are reference
mechanistic models for demonstrating calibration, not validated models of any
physical rig.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

FloatArray = np.ndarray
InputFn = Callable[[float], float]


class TwinError(Exception):
    """Base class of every typed error raised by `kalos.twins`."""


class ParameterError(TwinError, ValueError):
    """A parameter vector is non-finite, of the wrong length, or outside the box."""


class IntegrationError(TwinError, RuntimeError):
    """The ODE solver failed or returned non-finite states."""


class BudgetError(TwinError, ValueError):
    """An evaluation budget is invalid for the requested method."""


class DataError(TwinError, ValueError):
    """Trajectory data cannot support the requested operation."""


@dataclass(frozen=True)
class PhysicalCheck:
    """Outcome of one physical-consistency check on a trajectory."""

    name: str
    passed: bool
    detail: str


class DynamicSystem(ABC):
    """Abstract continuous-time system `ds/dt = rhs(t, s, u, theta)`, `y = observe(s, theta)`."""

    name: str = "system"
    state_names: tuple[str, ...] = ()
    param_names: tuple[str, ...] = ()
    observation_names: tuple[str, ...] = ()
    #: (p, 2) array of [lower, upper] per parameter.
    param_bounds: FloatArray = np.zeros((0, 2))

    @abstractmethod
    def rhs(self, t: float, s: FloatArray, u: float, theta: FloatArray) -> FloatArray:
        """Time derivative of the state at time `t`, input value `u`."""

    @abstractmethod
    def observe(self, s: FloatArray, theta: FloatArray) -> FloatArray:
        """Map states of shape (n, n_states) to observations of shape (n, n_obs)."""

    @property
    def n_states(self) -> int:
        return len(self.state_names)

    @property
    def n_params(self) -> int:
        return len(self.param_names)

    @property
    def observes_full_state(self) -> bool:
        return tuple(self.observation_names) == tuple(self.state_names)

    def validate_theta(self, theta, *, check_bounds: bool = True) -> FloatArray:
        """Return `theta` as float64 or raise `ParameterError` with the offending entries."""
        th = np.asarray(theta, dtype=float).reshape(-1)
        if th.shape[0] != self.n_params:
            raise ParameterError(
                f"{self.name}: expected {self.n_params} parameters {self.param_names}, got {th.shape[0]}"
            )
        if not np.isfinite(th).all():
            bad = [self.param_names[i] for i in np.flatnonzero(~np.isfinite(th))]
            raise ParameterError(f"{self.name}: non-finite parameter(s) {bad}; supply finite values")
        if check_bounds:
            lo, hi = self.param_bounds[:, 0], self.param_bounds[:, 1]
            tol = 1e-9 * np.maximum(1.0, np.abs(hi - lo))
            out = np.flatnonzero((th < lo - tol) | (th > hi + tol))
            if out.size:
                msg = ", ".join(
                    f"{self.param_names[i]}={th[i]:.6g} not in [{lo[i]:.6g}, {hi[i]:.6g}]" for i in out
                )
                raise ParameterError(
                    f"{self.name}: parameter(s) out of bounds: {msg}; widen param_bounds or fix the value"
                )
        return th

    def physical_checks(
        self, t: FloatArray, states: FloatArray, theta: FloatArray, *, forced: bool = False
    ) -> list[PhysicalCheck]:
        """System-specific invariants of a simulated trajectory (default: none)."""
        return []


def _set_bounds(bounds, default) -> FloatArray:
    b = np.asarray(default if bounds is None else bounds, dtype=float)
    if b.ndim != 2 or b.shape[1] != 2 or not np.isfinite(b).all() or (b[:, 0] >= b[:, 1]).any():
        raise ParameterError("param_bounds must be a finite (p, 2) array with lower < upper")
    return b


def _energy_check(t: FloatArray, energy: FloatArray, *, forced: bool, label: str) -> PhysicalCheck:
    """Energy of an unforced dissipative system must not increase (to solver tolerance)."""
    if forced:
        return PhysicalCheck(label, True, "not applicable: forced system (input does work)")
    scale = max(float(np.max(np.abs(energy))), 1e-12)
    rise = float(np.max(np.diff(energy), initial=0.0))
    net = float(energy[-1] - energy[0])
    ok = rise <= 1e-4 * scale and net <= 1e-6 * scale
    return PhysicalCheck(
        label, ok,
        f"max step increase {rise:.3g}, net change {net:.3g} (energy scale {scale:.3g})",
    )


class DampedOscillator(DynamicSystem):
    """Linear mass-spring-damper `m x'' + c x' + k x = u(t)`.

    `parametrization="ratio"` (default): theta = (damping, stiffness) = (c/m, k/m), so
    `x'' = -damping x' - stiffness x + u` (u is force per unit mass). Both are
    identifiable from a free response.

    `parametrization="mck"`: theta = (m, c, k) and `x'' = (-c x' - k x + u)/m`. For an
    UNFORCED response only the ratios c/m and k/m enter, so (m, c, k) is structurally
    unidentifiable - kept deliberately to exercise the identifiability verdict.

    `allow_negative_damping=True` widens the damping box below zero (used only to
    plant a physically inconsistent model in tests).
    """

    state_names = ("x", "v")

    def __init__(
        self, *, parametrization: str = "ratio", observe_velocity: bool = False,
        param_bounds=None, allow_negative_damping: bool = False,
    ) -> None:
        if parametrization not in ("ratio", "mck"):
            raise ParameterError("parametrization must be 'ratio' or 'mck'")
        self.parametrization = parametrization
        self.name = f"damped_oscillator[{parametrization}]"
        lo_d = -5.0 if allow_negative_damping else 0.0
        if parametrization == "ratio":
            self.param_names = ("damping", "stiffness")
            default = [[lo_d, 5.0], [0.1, 50.0]]
        else:
            self.param_names = ("m", "c", "k")
            default = [[0.1, 10.0], [lo_d, 10.0], [0.1, 100.0]]
        self.param_bounds = _set_bounds(param_bounds, default)
        self.observation_names = ("x", "v") if observe_velocity else ("x",)

    def _ratios(self, theta: FloatArray) -> tuple[float, float, float]:
        if self.parametrization == "ratio":
            return float(theta[0]), float(theta[1]), 1.0
        m = float(theta[0])
        return float(theta[1]) / m, float(theta[2]) / m, 1.0 / m

    def rhs(self, t: float, s: FloatArray, u: float, theta: FloatArray) -> FloatArray:
        d, k, g = self._ratios(theta)
        return np.array([s[1], -d * s[1] - k * s[0] + g * u])

    def observe(self, s: FloatArray, theta: FloatArray) -> FloatArray:
        s = np.atleast_2d(s)
        return s if len(self.observation_names) == 2 else s[:, :1]

    def energy(self, states: FloatArray, theta: FloatArray) -> FloatArray:
        """Mechanical energy per unit mass, `E = v^2/2 + (k/m) x^2/2`."""
        _, k, _ = self._ratios(theta)
        return 0.5 * states[:, 1] ** 2 + 0.5 * k * states[:, 0] ** 2

    def physical_checks(self, t, states, theta, *, forced: bool = False) -> list[PhysicalCheck]:
        return [_energy_check(t, self.energy(states, theta), forced=forced, label="energy_non_increasing")]


class NonlinearOscillator(DynamicSystem):
    """Oscillator with unmodelled-physics terms, used as a synthetic TRUTH generator:

        x'' = -damping x' - stiffness x - cubic x^3 - coulomb tanh(v / 0.01) + u

    theta = (damping, stiffness, cubic, coulomb). With cubic = coulomb = 0 it is the
    `DampedOscillator`. Coulomb friction is smoothed with tanh so the ODE stays
    non-stiff enough for an explicit solver.
    """

    name = "nonlinear_oscillator"
    state_names = ("x", "v")
    param_names = ("damping", "stiffness", "cubic", "coulomb")

    def __init__(self, *, observe_velocity: bool = True, param_bounds=None) -> None:
        self.param_bounds = _set_bounds(param_bounds, [[0.0, 5.0], [0.1, 50.0], [0.0, 20.0], [0.0, 2.0]])
        self.observation_names = ("x", "v") if observe_velocity else ("x",)

    def rhs(self, t: float, s: FloatArray, u: float, theta: FloatArray) -> FloatArray:
        d, k, c3, mu = theta
        return np.array([s[1], -d * s[1] - k * s[0] - c3 * s[0] ** 3 - mu * np.tanh(s[1] / 0.01) + u])

    def observe(self, s: FloatArray, theta: FloatArray) -> FloatArray:
        s = np.atleast_2d(s)
        return s if len(self.observation_names) == 2 else s[:, :1]


class Pendulum(DynamicSystem):
    """Damped nonlinear pendulum `phi'' = -damping phi' - g_over_l sin(phi) + u`.

    theta = (damping, g_over_l); the angle `phi` is observed.
    """

    name = "pendulum"
    state_names = ("phi", "omega")
    param_names = ("damping", "g_over_l")
    observation_names = ("phi",)

    def __init__(self, *, param_bounds=None) -> None:
        self.param_bounds = _set_bounds(param_bounds, [[0.0, 5.0], [0.5, 50.0]])

    def rhs(self, t: float, s: FloatArray, u: float, theta: FloatArray) -> FloatArray:
        return np.array([s[1], -theta[0] * s[1] - theta[1] * np.sin(s[0]) + u])

    def observe(self, s: FloatArray, theta: FloatArray) -> FloatArray:
        return np.atleast_2d(s)[:, :1]

    def energy(self, states: FloatArray, theta: FloatArray) -> FloatArray:
        """`E = omega^2/2 + g_over_l (1 - cos phi)` (per unit m l^2)."""
        return 0.5 * states[:, 1] ** 2 + theta[1] * (1.0 - np.cos(states[:, 0]))

    def physical_checks(self, t, states, theta, *, forced: bool = False) -> list[PhysicalCheck]:
        return [_energy_check(t, self.energy(states, theta), forced=forced, label="energy_non_increasing")]


class ThermalRC(DynamicSystem):
    """Lumped thermal network with heat input `u(t)` [W] and ambient temperature `t_ambient`.

    order=1 (1R1C), theta = (R, C):
        C dT/dt = (T_amb - T)/R + u
    order=2 (2R2C), theta = (R_i, R_e, C_i, C_e), states (T_i interior, T_e envelope):
        C_i dT_i/dt = (T_e - T_i)/R_i + u
        C_e dT_e/dt = (T_i - T_e)/R_i + (T_amb - T_e)/R_e
    The interior temperature (first state) is the only observation.
    """

    def __init__(self, *, order: int = 1, t_ambient: float = 20.0, param_bounds=None) -> None:
        if order not in (1, 2):
            raise ParameterError("ThermalRC order must be 1 (1R1C) or 2 (2R2C)")
        self.order = order
        self.t_ambient = float(t_ambient)
        self.name = f"thermal_{order}r{order}c"
        if order == 1:
            self.state_names = ("T",)
            self.param_names = ("R", "C")
            default = [[0.1, 10.0], [0.5, 100.0]]
            self.observation_names = ("T",)
        else:
            self.state_names = ("T_i", "T_e")
            self.param_names = ("R_i", "R_e", "C_i", "C_e")
            default = [[0.1, 5.0], [0.1, 10.0], [0.5, 50.0], [1.0, 200.0]]
            self.observation_names = ("T_i",)
        self.param_bounds = _set_bounds(param_bounds, default)

    def rhs(self, t: float, s: FloatArray, u: float, theta: FloatArray) -> FloatArray:
        ta = self.t_ambient
        if self.order == 1:
            r, c = theta
            return np.array([((ta - s[0]) / r + u) / c])
        ri, re, ci, ce = theta
        return np.array([
            ((s[1] - s[0]) / ri + u) / ci,
            ((s[0] - s[1]) / ri + (ta - s[1]) / re) / ce,
        ])

    def observe(self, s: FloatArray, theta: FloatArray) -> FloatArray:
        return np.atleast_2d(s)[:, :1]

    def physical_checks(self, t, states, theta, *, forced: bool = False) -> list[PhysicalCheck]:
        if forced:
            return [PhysicalCheck("relaxes_to_ambient", True, "not applicable: heated system")]
        gap = np.max(np.abs(states - self.t_ambient), axis=1)
        ok = bool(gap[-1] <= gap[0] + 1e-6 * max(1.0, gap[0]))
        return [PhysicalCheck("relaxes_to_ambient", ok,
                              f"max |T - T_amb| went from {gap[0]:.4g} to {gap[-1]:.4g}")]


class DiscreteStateSpace:
    """Discrete-time system `s[k+1] = step(s[k], a[k], theta)`, `y[k] = s[k]`.

    `step` is a user callable; `rollout` iterates it over an action sequence and
    raises `IntegrationError` as soon as a state is non-finite.
    """

    def __init__(
        self, step: Callable[[FloatArray, FloatArray, FloatArray], FloatArray],
        *, state_names: tuple[str, ...], param_names: tuple[str, ...], param_bounds, name: str = "discrete",
    ) -> None:
        self.step = step
        self.state_names = tuple(state_names)
        self.param_names = tuple(param_names)
        self.param_bounds = _set_bounds(param_bounds, param_bounds)
        self.name = name
        if self.param_bounds.shape[0] != len(self.param_names):
            raise ParameterError("param_bounds must have one row per parameter")

    def rollout(self, theta, s0, actions) -> FloatArray:
        """Return states of shape (len(actions) + 1, n_states), starting at `s0`."""
        th = np.asarray(theta, dtype=float).reshape(-1)
        if th.shape[0] != len(self.param_names) or not np.isfinite(th).all():
            raise ParameterError(f"{self.name}: theta must be {len(self.param_names)} finite values")
        s = np.asarray(s0, dtype=float).reshape(-1)
        acts = np.asarray(actions, dtype=float)
        out = np.empty((acts.shape[0] + 1, s.shape[0]))
        out[0] = s
        for k in range(acts.shape[0]):
            s = np.asarray(self.step(s, acts[k], th), dtype=float).reshape(-1)
            if not np.isfinite(s).all():
                raise IntegrationError(f"{self.name}: non-finite state at step {k + 1}")
            out[k + 1] = s
        return out
