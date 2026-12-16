"""Simulation, analytic solutions, provenance labels and typed errors (all data synthetic)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kalos.twins import (
    DampedOscillator,
    DataError,
    DiscreteStateSpace,
    IntegrationError,
    ParameterError,
    Pendulum,
    ThermalRC,
    Trajectory,
    add_measurement_noise,
    simulate,
    synthetic_reference,
)
from kalos.twins.evaluate import physical_consistency

T = np.linspace(0.0, 6.0, 61)


@pytest.mark.parametrize("damping", [0.0, 0.5])
def test_oscillator_matches_closed_form(damping: float) -> None:
    k = 9.0
    tr = simulate(DampedOscillator(), [damping, k], [1.0, 0.0], T)
    a = damping / 2.0
    wd = np.sqrt(k - a * a)
    exact = np.exp(-a * T) * (np.cos(wd * T) + a / wd * np.sin(wd * T))
    assert np.max(np.abs(tr.observations[:, 0] - exact)) < 1e-6
    assert tr.kind == "simulated"


def test_lsoda_agrees_with_rk45() -> None:
    a = simulate(DampedOscillator(), [0.5, 9.0], [1.0, 0.0], T, method="RK45")
    b = simulate(DampedOscillator(), [0.5, 9.0], [1.0, 0.0], T, method="LSODA")
    assert np.max(np.abs(a.observations - b.observations)) < 1e-5


def test_thermal_1r1c_step_response_is_exponential() -> None:
    r, c, p, ta = 2.0, 5.0, 10.0, 20.0
    t = np.linspace(0.0, 40.0, 81)
    tr = simulate(ThermalRC(order=1, t_ambient=ta), [r, c], [ta], t, lambda _t: p)
    exact = ta + r * p * (1.0 - np.exp(-t / (r * c)))
    assert np.max(np.abs(tr.observations[:, 0] - exact)) < 1e-6


def test_thermal_2r2c_steady_state_gain() -> None:
    ri, re, p, ta = 0.5, 2.0, 4.0, 20.0
    t = np.linspace(0.0, 2000.0, 50)
    tr = simulate(ThermalRC(order=2, t_ambient=ta), [ri, re, 2.0, 20.0], [ta, ta], t, lambda _t: p,
                  method="LSODA")
    assert tr.states is not None
    assert tr.states[-1] == pytest.approx([ta + p * (ri + re), ta + p * re], abs=1e-4)


def test_pendulum_small_angle_matches_linear_oscillator() -> None:
    pen = simulate(Pendulum(), [0.2, 9.0], [0.01, 0.0], T)
    lin = simulate(DampedOscillator(), [0.2, 9.0], [0.01, 0.0], T)
    assert np.max(np.abs(pen.observations - lin.observations)) < 1e-6


def test_kind_is_mandatory_preserved_and_never_relabelled_measured() -> None:
    ref = synthetic_reference(DampedOscillator(), [0.4, 9.0], [1.0, 0.0], T, noise_sigma=0.05, seed=3)
    assert ref.kind == "synthetic_reference" and ref.is_synthetic
    assert ref.states is None  # noisy observations do not reveal hidden states
    assert add_measurement_noise(ref, 0.1, seed=1).kind == "synthetic_reference"
    with pytest.raises(DataError, match="refusing to relabel"):
        ref.relabel("measured")
    with pytest.raises(DataError):
        simulate(DampedOscillator(), [0.4, 9.0], [1.0, 0.0], T, kind="measured")
    with pytest.raises(DataError):
        Trajectory(t=T, observations=np.zeros(61), kind="real")
    d = json.loads(json.dumps(ref.to_dict()))
    assert d["kind"] == "synthetic_reference" and d["synthetic"] is True
    measured = Trajectory(t=T, observations=np.zeros(61), kind="measured")
    assert not measured.is_synthetic and measured.relabel("measured").kind == "measured"


def test_noise_is_seeded() -> None:
    a = synthetic_reference(DampedOscillator(), [0.4, 9.0], [1.0, 0.0], T, noise_sigma=0.05, seed=3)
    b = synthetic_reference(DampedOscillator(), [0.4, 9.0], [1.0, 0.0], T, noise_sigma=0.05, seed=3)
    c = synthetic_reference(DampedOscillator(), [0.4, 9.0], [1.0, 0.0], T, noise_sigma=0.05, seed=4)
    assert np.array_equal(a.observations, b.observations)
    assert not np.array_equal(a.observations, c.observations)


def test_invalid_parameters_raise_typed_errors() -> None:
    osc = DampedOscillator()
    with pytest.raises(ParameterError, match="non-finite"):
        simulate(osc, [np.nan, 9.0], [1.0, 0.0], T)
    with pytest.raises(ParameterError, match="out of bounds"):
        simulate(osc, [0.4, 500.0], [1.0, 0.0], T)
    with pytest.raises(ParameterError, match="expected 2 parameters"):
        simulate(osc, [0.4], [1.0, 0.0], T)
    with pytest.raises(DataError):
        simulate(osc, [0.4, 9.0], [1.0], T)


def test_integration_failure_raises_instead_of_returning_garbage() -> None:
    unstable = DampedOscillator(allow_negative_damping=True)
    with pytest.raises(IntegrationError):
        simulate(unstable, [-5.0, 9.0], [1.0, 0.0], np.linspace(0.0, 200.0, 50))


def test_energy_check_passes_for_damped_and_fails_for_negative_damping() -> None:
    ref = synthetic_reference(DampedOscillator(), [0.4, 9.0], [1.0, 0.0], T)
    good = physical_consistency(DampedOscillator(), [0.4, 9.0], ref)
    assert good[0]["name"] == "energy_non_increasing" and good[0]["passed"]
    planted = DampedOscillator(allow_negative_damping=True)
    bad = physical_consistency(planted, [-0.3, 9.0], ref)
    assert not bad[0]["passed"]


def test_discrete_state_space_rollout_and_failure() -> None:
    dss = DiscreteStateSpace(lambda s, a, th: th[0] * s + a, state_names=("s",), param_names=("a",),
                             param_bounds=[[0.0, 2.0]])
    out = dss.rollout([0.5], [1.0], np.zeros(3))
    assert out[:, 0] == pytest.approx([1.0, 0.5, 0.25, 0.125])
    bad = DiscreteStateSpace(lambda s, a, th: s * np.inf, state_names=("s",), param_names=("a",),
                             param_bounds=[[0.0, 2.0]])
    with pytest.raises(IntegrationError):
        bad.rollout([0.5], [1.0], np.zeros(3))
    with pytest.raises(ParameterError):
        dss.rollout([np.nan], [1.0], np.zeros(3))
