"""Hybrid residual model, evaluation metrics and experiment design (all data synthetic)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kalos.twins import (
    CalibrationProblem,
    DampedOscillator,
    DataError,
    NonlinearOscillator,
    calibrate,
    synthetic_reference,
)
from kalos.twins.design import (
    CandidateExperiment,
    expected_fisher_information,
    information_gain,
    run_design_loop,
    score_candidates,
)
from kalos.twins.evaluate import (
    discrepancy_summary,
    error_vs_horizon,
    evaluate_twin,
    stability_check,
)
from kalos.twins.hybrid import HybridResidualModel, compare_hybrid_to_physics

T = np.linspace(0.0, 6.0, 121)


def _peak(tr) -> float:
    return float(np.max(np.abs(tr.observations[:, 0])))


def _resonant(t: float) -> float:
    return math.sin(3.0 * t)


def _off(t: float) -> float:
    return math.sin(9.0 * t)


def test_hybrid_reduces_heldout_error_on_cubic_stiffness_truth() -> None:
    truth, physics = NonlinearOscillator(), DampedOscillator(observe_velocity=True)
    th = [0.3, 4.0, 3.0, 0.0]
    train = [synthetic_reference(truth, th, s0, T, noise_sigma=0.005, seed=i)
             for i, s0 in enumerate([[1.5, 0.0], [-1.0, 1.0], [0.5, -2.0]])]
    held = [synthetic_reference(truth, th, s0, T, noise_sigma=0.005, seed=10 + i)
            for i, s0 in enumerate([[1.2, 0.5], [-0.8, -1.0]])]
    fit = calibrate(CalibrationProblem(physics, train, rtol=1e-7), 120, 0, method="least_squares")
    out = compare_hybrid_to_physics(physics, fit.theta_hat, train, held, noise_sigma=0.005)
    assert out["hybrid_beats_physics"] and not out["hybrid_rollout_failures"]
    assert np.mean(out["hybrid_heldout_rmse"]) < 0.25 * np.mean(out["physics_heldout_rmse"])
    assert out["data_kinds"] == ["synthetic_reference"]
    assert out["fit_info"]["residual_rms_after"] < out["fit_info"]["residual_rms_before"]


def test_hybrid_refuses_partial_observation_and_unfitted_use() -> None:
    with pytest.raises(DataError, match="full-state"):
        HybridResidualModel(DampedOscillator(), [0.4, 9.0])
    model = HybridResidualModel(DampedOscillator(observe_velocity=True), [0.4, 9.0])
    with pytest.raises(DataError, match="fit"):
        model.correction(np.array([1.0, 0.0]), 0.0)
    with pytest.raises(DataError, match="held-out"):
        compare_hybrid_to_physics(DampedOscillator(observe_velocity=True), [0.4, 9.0], [], [])


def test_evaluation_report_and_discrepancy_verdicts() -> None:
    osc = DampedOscillator()
    train = [synthetic_reference(osc, [0.4, 9.0], [1.0, 0.0], T, noise_sigma=0.05, seed=0)]
    held = [synthetic_reference(osc, [0.4, 9.0], [0.0, 2.0], T, noise_sigma=0.05, seed=1)]
    rep = evaluate_twin(osc, [0.4, 9.0], train, held, noise_sigma=0.05)
    assert rep["data_kinds"] == ["synthetic_reference"]
    assert rep["heldout_rollout_rmse"][0] == pytest.approx(0.05, rel=0.3)
    assert rep["stability"][0]["bounded"] and rep["physical_checks"][0][0]["passed"]
    assert rep["discrepancy_heldout"]["verdict"] == "consistent with noise"
    wrong = discrepancy_summary(osc, [0.4, 12.0], held, noise_sigma=0.05)
    assert wrong["verdict"] == "structured discrepancy"
    assert discrepancy_summary(osc, [0.4, 9.0], held)["verdict"] == "not_judged"
    curve = error_vs_horizon(osc, [0.4, 12.0], held[0], [1.0, 3.0, 6.0])
    assert len(curve["rmse"]) == 3 and all(np.isfinite(curve["rmse"]))
    unstable = DampedOscillator(allow_negative_damping=True)
    assert not stability_check(unstable, [-1.0, 9.0], held[0])["bounded"]


def test_information_gain_and_lambda_mix() -> None:
    osc = DampedOscillator()
    t = tuple(np.linspace(0.0, 6.0, 31))
    cands = [CandidateExperiment((0.0, 0.0), t, _resonant, cost=1.0, label="resonant"),
             CandidateExperiment((0.0, 0.0), t, _off, cost=1.0, label="off-resonance"),
             CandidateExperiment((0.0, 0.0), t[:6], _resonant, cost=0.2, label="short")]
    theta = np.array([0.4, 9.0])
    f0 = expected_fisher_information(osc, theta, cands[1], 0.05)
    assert f0.shape == (2, 2) and np.allclose(f0, f0.T)
    assert information_gain(f0, f0) > 0 and information_gain(f0, np.zeros((2, 2))) == pytest.approx(0.0)
    info = score_candidates(osc, theta, f0, cands, 0.05, lam=0.0)
    assert info.chosen == int(np.argmax(info.information_gain)) == 0
    mixed = score_candidates(osc, theta, f0, cands, 0.05, outcome_fn=_peak, best_outcome=0.0, lam=0.5)
    assert mixed.acquisition.min() >= 0.0 and mixed.acquisition.max() <= 1.0
    expect = 0.5 * (mixed.improvement - mixed.improvement.min()) / np.ptp(mixed.improvement) + 0.5 * (
        mixed.information_gain - mixed.information_gain.min()) / np.ptp(mixed.information_gain)
    assert np.allclose(mixed.acquisition, expect)
    cost = score_candidates(osc, theta, f0, cands, 0.05, lam=0.0, use_cost=True)
    assert np.allclose(cost.acquisition, info.acquisition / np.array([1.0, 1.0, 0.2]))
    with pytest.raises(DataError, match="outcome_fn"):
        score_candidates(osc, theta, f0, cands, 0.05, lam=0.5)
    with pytest.raises(DataError):
        score_candidates(osc, theta, f0, [], 0.05, lam=0.0)


def test_design_loop_is_seeded_and_information_shrinks_ci_volume() -> None:
    osc = DampedOscillator(param_bounds=[[0.0, 2.0], [4.0, 16.0]])
    t = tuple(np.linspace(0.0, 4.0, 21))
    cands = [CandidateExperiment((0.0, 0.0), t, _resonant, label="resonant"),
             CandidateExperiment((0.0, 0.0), t, _off, label="off"),
             CandidateExperiment((1.0, 0.0), t, None, label="free")]
    kw = dict(sigma=0.05, n_rounds=2, seed=0, outcome_fn=_peak, fit_budget=40, theta0=[0.8, 10.0])
    a = run_design_loop(osc, [0.4, 9.0], cands, cands[1], strategy="information", **kw)
    b = run_design_loop(osc, [0.4, 9.0], cands, cands[1], strategy="information", **kw)
    assert a == b and a["data_kind"] == "synthetic_reference"
    assert len(a["param_rel_error"]) == 3 and len(a["chosen"]) == 2
    assert a["log_ci_volume"][-1] < a["log_ci_volume"][0]
    with pytest.raises(DataError):
        run_design_loop(osc, [0.4, 9.0], cands, cands[1], strategy="greedy", **kw)
