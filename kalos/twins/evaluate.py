"""Evaluation of a calibrated twin against reference trajectories.

All errors are root-mean-square differences in observation units between the
model and the reference observations (`measured` or `synthetic_reference`).

- one-step error: restart the model from each reference state s_k and predict
  s_{k+1} (needs a system that observes its full state);
- rollout RMSE: simulate the whole experiment from s0 (open loop);
- error-vs-horizon: RMSE of the open-loop rollout restricted to t <= t0 + h;
- stability: the rollout stays finite and within `bound_factor` x the data range;
- physical consistency: the system's own invariants on the simulated states;
- discrepancy summary: residual bias, lag-1 autocorrelation, RMSE / noise ratio.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from kalos.twins.simulate import Trajectory, simulate
from kalos.twins.systems import DataError, DynamicSystem, IntegrationError


def rollout(system: DynamicSystem, theta, ref: Trajectory, *, check_bounds: bool = True) -> Trajectory:
    """Open-loop simulation of the experiment recorded in `ref` (kind "simulated")."""
    if ref.s0 is None:
        raise DataError("reference trajectory has no s0; cannot roll out")
    return simulate(system, theta, ref.s0, ref.t, ref.u, check_bounds=check_bounds, label=ref.label)


def rollout_rmse(system: DynamicSystem, theta, ref: Trajectory, *, check_bounds: bool = True) -> float:
    sim = rollout(system, theta, ref, check_bounds=check_bounds)
    return float(np.sqrt(np.mean((sim.observations - ref.observations) ** 2)))


def error_vs_horizon(system: DynamicSystem, theta, ref: Trajectory, horizons) -> dict[str, list[float]]:
    """RMSE of the open-loop rollout over [t0, t0 + h] for each horizon h."""
    sim = rollout(system, theta, ref)
    err2 = np.mean((sim.observations - ref.observations) ** 2, axis=1)
    hs, out = [], []
    for h in np.asarray(horizons, float):
        mask = ref.t <= ref.t[0] + h + 1e-12
        if mask.sum() >= 1:
            hs.append(float(h))
            out.append(float(np.sqrt(np.mean(err2[mask]))))
    return {"horizon": hs, "rmse": out}


def one_step_error(system: DynamicSystem, theta, ref: Trajectory) -> float:
    """RMSE of one-sample-ahead predictions restarted from each reference state."""
    if not system.observes_full_state:
        raise DataError("one-step error needs full-state observations (no state estimator is implemented)")
    y = ref.observations
    sq = []
    for k in range(len(ref.t) - 1):
        step = simulate(system, theta, y[k], ref.t[k:k + 2], ref.u, rtol=1e-6, atol=1e-8)
        sq.append((step.observations[-1] - y[k + 1]) ** 2)
    return float(np.sqrt(np.mean(sq)))


def stability_check(system: DynamicSystem, theta, ref: Trajectory, *, horizon_factor: float = 3.0,
                    bound_factor: float = 10.0) -> dict[str, Any]:
    """Roll out for `horizon_factor` x the reference duration; bounded = finite and
    max |y| <= bound_factor x max |y_ref| (a heuristic bound, stated in the result)."""
    if ref.s0 is None:
        raise DataError("reference trajectory has no s0")
    t = np.linspace(ref.t[0], ref.t[0] + horizon_factor * (ref.t[-1] - ref.t[0]), 3 * len(ref.t))
    limit = bound_factor * max(float(np.max(np.abs(ref.observations))), 1e-12)
    try:
        sim = simulate(system, theta, ref.s0, t, ref.u, state_limit=1e9)
    except IntegrationError as exc:
        return {"bounded": False, "limit": limit, "max_abs": float("inf"), "detail": str(exc)}
    peak = float(np.max(np.abs(sim.observations)))
    return {"bounded": bool(peak <= limit), "limit": limit, "max_abs": peak,
            "detail": f"rollout to t={t[-1]:.4g}: max |y| {peak:.4g} vs limit {limit:.4g}"}


def physical_consistency(system: DynamicSystem, theta, ref: Trajectory, *,
                         check_bounds: bool = True) -> list[dict[str, Any]]:
    """Run the system's physical checks on its own rollout of the reference experiment."""
    sim = rollout(system, theta, ref, check_bounds=check_bounds)
    assert sim.states is not None
    th = np.asarray(theta, float)
    return [{"name": c.name, "passed": c.passed, "detail": c.detail}
            for c in system.physical_checks(sim.t, sim.states, th, forced=ref.u is not None)]


def discrepancy_summary(system: DynamicSystem, theta, refs: list[Trajectory], *,
                        noise_sigma: float | None = None) -> dict[str, Any]:
    """Residual structure of the rollouts. `rmse_over_noise` >> 1 or a lag-1 residual
    autocorrelation near 1 indicates structured model discrepancy rather than noise.
    The verdict is `not_judged` when no noise level is supplied."""
    res = [rollout(system, theta, r).observations - r.observations for r in refs]
    allr = np.vstack(res)
    rmse = float(np.sqrt(np.mean(allr**2)))
    # every observed channel, and the largest value: a discrepancy in one channel counts
    by_channel = []
    for j in range(allr.shape[1]):
        ac = []
        for r in res:
            x = r[:, j] - r[:, j].mean()
            den = float(x @ x)
            if den > 0:
                ac.append(float(x[:-1] @ x[1:]) / den)
        if ac:
            by_channel.append(float(np.mean(ac)))
    lag1 = max(by_channel) if by_channel else float("nan")
    out: dict[str, Any] = {"rmse": rmse, "bias": float(allr.mean()), "lag1_autocorrelation": lag1,
                           "max_abs_residual": float(np.max(np.abs(allr))), "n_trajectories": len(refs)}
    if noise_sigma is None or noise_sigma <= 0:
        out.update(rmse_over_noise=None, verdict="not_judged",
                   reason="no measurement-noise level supplied; cannot separate discrepancy from noise")
    else:
        ratio = rmse / noise_sigma
        # a constant offset has no autocorrelation after centring: test the channel means too
        z_bias = float(np.max(np.abs(allr.mean(axis=0))) * np.sqrt(allr.shape[0]) / noise_sigma)
        structured = ratio > 1.5 and (lag1 > 0.5 or z_bias > 3.0)
        out.update(rmse_over_noise=ratio, max_channel_bias_z=z_bias,
                   verdict="structured discrepancy" if structured else "consistent with noise",
                   reason=f"RMSE/noise = {ratio:.2f}, largest per-channel lag-1 residual autocorrelation = "
                          f"{lag1:.2f}, largest per-channel mean residual = {z_bias:.2f} standard errors "
                          "(structured when ratio > 1.5 and either autocorrelation > 0.5 or mean > 3)")
    return out


def evaluate_twin(system: DynamicSystem, theta, train: list[Trajectory], heldout: list[Trajectory], *,
                  noise_sigma: float | None = None, horizons=None) -> dict[str, Any]:
    """Full report: train and held-out rollout RMSE, horizon curve, stability, physics, discrepancy."""
    rep: dict[str, Any] = {
        "system": system.name,
        "data_kinds": sorted({r.kind for r in train + heldout}),
        "train_rollout_rmse": [rollout_rmse(system, theta, r) for r in train],
        "heldout_rollout_rmse": [rollout_rmse(system, theta, r) for r in heldout],
        "stability": [stability_check(system, theta, r) for r in heldout],
        "physical_checks": [physical_consistency(system, theta, r) for r in heldout],
        "discrepancy_train": discrepancy_summary(system, theta, train, noise_sigma=noise_sigma),
        "discrepancy_heldout": discrepancy_summary(system, theta, heldout, noise_sigma=noise_sigma),
    }
    if heldout:
        h = heldout[0]
        hz = np.linspace(0, h.t[-1] - h.t[0], 6)[1:] if horizons is None else horizons
        rep["error_vs_horizon"] = error_vs_horizon(system, theta, h, hz)
        if system.observes_full_state:
            rep["one_step_rmse"] = [one_step_error(system, theta, r) for r in heldout]
    return rep
