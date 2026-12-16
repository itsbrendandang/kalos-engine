"""Hybrid residual model  ds/dt = f_physics(s, u, theta) + g_ml(s, u).

Fit: estimate ds/dt along each training trajectory (smoothing-spline derivative,
or central finite differences), subtract the physics right-hand side at the same
(smoothed) states, and regress the remainder on polynomial features of the
standardised (s, u) with ridge regression:

    g(s, u) = Phi(z) W,   W = argmin ||Phi W - R||^2 + alpha ||W||^2  (bias unpenalised)

Rollout: integrate physics + g with the ordinary solver.

REQUIREMENTS / LIMITATIONS
- Needs FULL-STATE observations (`system.observes_full_state`); there is no state
  estimator here, so a partially observed system is refused with `DataError`.
- g is a low-degree polynomial: it extrapolates badly outside the state region
  covered by training data, and a rollout can become unstable there (the
  integrator then raises `IntegrationError`, it does not return garbage).
- Derivative estimation amplifies measurement noise; the smoothing level is
  taken from the supplied `noise_sigma`.
- Neural ODEs are deliberately NOT implemented: with a handful of short
  trajectories a regularised polynomial is the honest small-data choice, and a
  neural ODE would add a training stack (adjoints, tuning) without evidence here
  that it helps.
"""
from __future__ import annotations

from itertools import combinations_with_replacement
from typing import Any

import numpy as np
from scipy.interpolate import UnivariateSpline

from kalos.twins.evaluate import rollout_rmse
from kalos.twins.simulate import Trajectory
from kalos.twins.systems import DataError, DynamicSystem, IntegrationError


def estimate_derivatives(traj: Trajectory, *, method: str = "spline",
                         noise_sigma: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (smoothed states, d states/dt) from full-state observations.

    "spline": cubic smoothing spline per channel with smoothing factor n * sigma^2
    (interpolating when sigma = 0). "finite_difference": second-order `np.gradient`.
    """
    y, t = traj.observations, traj.t
    if method == "finite_difference":
        return y.copy(), np.gradient(y, t, axis=0)
    if method != "spline":
        raise DataError("derivative method must be 'spline' or 'finite_difference'")
    if len(t) < 6:
        raise DataError("need >= 6 samples per trajectory for spline derivatives")
    sm, ds = np.empty_like(y), np.empty_like(y)
    for j in range(y.shape[1]):
        spl = UnivariateSpline(t, y[:, j], k=3, s=len(t) * noise_sigma**2)
        sm[:, j], ds[:, j] = spl(t), spl.derivative()(t)
    return sm, ds


class HybridResidualModel(DynamicSystem):
    """Physics system plus a ridge-polynomial correction of its right-hand side.

    Behaves as a `DynamicSystem` with the same states/parameters as the physics
    model, so `simulate` and `kalos.twins.evaluate` work on it unchanged.
    """

    def __init__(self, physics: DynamicSystem, theta, *, degree: int = 3, alpha: float = 1e-3) -> None:
        if not physics.observes_full_state:
            raise DataError("hybrid residual fitting needs full-state observations; "
                            f"{physics.name} observes {physics.observation_names} of {physics.state_names}")
        self.physics = physics
        self.theta = physics.validate_theta(theta)
        self.degree, self.alpha = int(degree), float(alpha)
        self.name = f"hybrid[{physics.name}+ridge_poly{degree}]"
        self.state_names = physics.state_names
        self.param_names = physics.param_names
        self.observation_names = physics.observation_names
        self.param_bounds = physics.param_bounds
        self._w: np.ndarray | None = None
        self._mu = np.zeros(physics.n_states + 1)
        self._sd = np.ones(physics.n_states + 1)
        self._terms: list[tuple[int, ...]] = []
        self.fit_info: dict[str, Any] = {}

    def _features(self, z: np.ndarray) -> np.ndarray:
        zs = (np.atleast_2d(z) - self._mu) / self._sd
        cols = [np.ones(zs.shape[0])]
        cols.extend(np.prod(zs[:, list(term)], axis=1) for term in self._terms)
        return np.column_stack(cols)

    def fit(self, trajectories: list[Trajectory], *, derivative: str = "spline",
            noise_sigma: float = 0.0) -> HybridResidualModel:
        """Fit g on derivative residuals of the training trajectories."""
        zs, rs = [], []
        for tr in trajectories:
            if tr.observations.shape[1] != self.physics.n_states:
                raise DataError("trajectory does not contain full-state observations")
            s, ds = estimate_derivatives(tr, method=derivative, noise_sigma=noise_sigma)
            u = np.array([0.0 if tr.u is None else float(tr.u(tt)) for tt in tr.t])
            f = np.array([self.physics.rhs(tt, si, ui, self.theta)
                          for tt, si, ui in zip(tr.t, s, u, strict=True)])
            keep = slice(2, -2)  # spline/FD derivatives are least reliable at the ends
            zs.append(np.column_stack([s, u])[keep])
            rs.append((ds - f)[keep])
        z, r = np.vstack(zs), np.vstack(rs)
        active = z.std(axis=0) > 1e-12  # drop the input column when there is no input
        self._mu = np.where(active, z.mean(axis=0), 0.0)
        self._sd = np.where(active, z.std(axis=0), 1.0)
        idx = [int(i) for i in np.flatnonzero(active)]
        self._terms = [c for d in range(1, self.degree + 1) for c in combinations_with_replacement(idx, d)]
        phi = self._features(z)
        reg = self.alpha * len(z) * np.eye(phi.shape[1])
        reg[0, 0] = 0.0
        self._w = np.linalg.solve(phi.T @ phi + reg, phi.T @ r)
        fit = phi @ self._w
        self.fit_info = {
            "n_points": len(z), "n_features": int(phi.shape[1]), "degree": self.degree,
            "alpha": self.alpha, "derivative": derivative,
            "residual_rms_before": float(np.sqrt(np.mean(r**2))),
            "residual_rms_after": float(np.sqrt(np.mean((r - fit) ** 2))),
            "train_kinds": sorted({t.kind for t in trajectories}),
        }
        return self

    def correction(self, s: np.ndarray, u: float) -> np.ndarray:
        if self._w is None:
            raise DataError("HybridResidualModel.fit() must be called before simulation")
        return (self._features(np.append(s, u)) @ self._w)[0]

    def rhs(self, t: float, s: np.ndarray, u: float, theta: np.ndarray) -> np.ndarray:
        return self.physics.rhs(t, s, u, theta) + self.correction(s, u)

    def observe(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        return self.physics.observe(s, theta)


def compare_hybrid_to_physics(physics: DynamicSystem, theta, train: list[Trajectory],
                              heldout: list[Trajectory], *, degree: int = 3, alpha: float = 1e-3,
                              noise_sigma: float = 0.0, derivative: str = "spline") -> dict[str, Any]:
    """Fit the hybrid on `train` and compare open-loop rollout RMSE with physics-only on
    HELD-OUT trajectories. `hybrid_beats_physics` is decided on held-out data only; a
    hybrid rollout that fails to integrate counts as a loss and is reported."""
    if not heldout:
        raise DataError("held-out trajectories are required to judge the hybrid model")
    hyb = HybridResidualModel(physics, theta, degree=degree, alpha=alpha).fit(
        train, derivative=derivative, noise_sigma=noise_sigma)
    phys = [rollout_rmse(physics, theta, r) for r in heldout]
    hy: list[float] = []
    failures: list[str] = []
    for r in heldout:
        try:
            hy.append(rollout_rmse(hyb, theta, r))
        except IntegrationError as exc:
            hy.append(float("inf"))
            failures.append(str(exc))
    return {
        "physics_heldout_rmse": phys, "hybrid_heldout_rmse": hy,
        "physics_train_rmse": [rollout_rmse(physics, theta, r) for r in train],
        "hybrid_train_rmse": [rollout_rmse(hyb, theta, r) for r in train],
        "hybrid_beats_physics": bool(np.mean(hy) < np.mean(phys)),
        "n_heldout": len(heldout), "hybrid_rollout_failures": failures, "fit_info": hyb.fit_info,
        "data_kinds": sorted({r.kind for r in train + heldout}),
        "note": "neural ODEs are not implemented; g is ridge regression on polynomial features",
    }
