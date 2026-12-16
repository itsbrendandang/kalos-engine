"""Calibrators: recovery, exact budgets, determinism, provenance (all data synthetic)."""
from __future__ import annotations

import sys

import numpy as np
import pytest

from kalos.twins import (
    BudgetError,
    CalibrationProblem,
    DampedOscillator,
    DataError,
    ParameterError,
    calibrate,
    initial_design,
    simulate,
    synthetic_reference,
)

T = np.linspace(0.0, 6.0, 49)
TRUE = np.array([0.4, 9.0])
BOX = np.array([[0.0, 2.0], [4.0, 16.0]])


def _problem(sigma: float, seed: int = 0, **kw) -> CalibrationProblem:
    osc = DampedOscillator()
    data = [synthetic_reference(osc, TRUE, [1.0, 0.0], T, noise_sigma=sigma, seed=seed),
            synthetic_reference(osc, TRUE, [0.0, 2.0], T, noise_sigma=sigma, seed=seed + 100)]
    return CalibrationProblem(osc, data, param_bounds=BOX, theta0=np.array([1.5, 14.0]), rtol=1e-7, **kw)


def test_least_squares_recovers_noiseless_parameters() -> None:
    res = calibrate(_problem(0.0), 80, 0, method="least_squares")
    assert res.converged and res.theta_hat is not None
    assert res.theta_hat == pytest.approx(TRUE, rel=1e-4)
    assert res.loss < 1e-5


def test_least_squares_recovers_noisy_parameters_within_tolerance() -> None:
    res = calibrate(_problem(0.05, seed=1), 80, 1, method="least_squares")
    assert res.theta_hat is not None
    assert abs(res.theta_hat[0] - TRUE[0]) < 0.08 and abs(res.theta_hat[1] - TRUE[1]) / TRUE[1] < 0.03
    assert res.loss == pytest.approx(0.05, rel=0.25)  # at the noise floor, not below it by overfitting


@pytest.mark.parametrize("method", ["least_squares", "lbfgs", "differential_evolution", "random_search"])
def test_budget_is_never_exceeded_and_history_is_best_so_far(method: str) -> None:
    budget = 17
    res = calibrate(_problem(0.05), budget, 0, method=method)
    assert res.n_evals <= budget and res.budget == budget
    assert len(res.history) == res.n_evals
    assert all(b <= a for a, b in zip(res.history, res.history[1:], strict=False))
    assert res.loss == res.history[-1]
    if method in ("differential_evolution", "random_search"):
        assert res.n_evals == budget
    assert res.data_kinds == ["synthetic_reference"]


@pytest.mark.parametrize("method", ["least_squares", "lbfgs", "differential_evolution", "random_search"])
def test_seed_determinism(method: str) -> None:
    a = calibrate(_problem(0.05), 25, 7, method=method)
    b = calibrate(_problem(0.05), 25, 7, method=method)
    assert a.history == b.history
    assert np.array_equal(a.theta_hat, b.theta_hat)


def test_random_search_changes_with_seed() -> None:
    a = calibrate(_problem(0.05), 25, 1, method="random_search")
    b = calibrate(_problem(0.05), 25, 2, method="random_search")
    assert a.history != b.history


def test_initial_design_is_shared_and_starts_at_theta0() -> None:
    p = _problem(0.05)
    d1, d2 = initial_design(p, 8, 3), initial_design(p, 8, 3)
    assert np.array_equal(d1, d2) and d1.shape == (8, 2)
    assert np.array_equal(d1[0], [1.5, 14.0])
    assert ((d1 >= BOX[:, 0]) & (d1 <= BOX[:, 1])).all()
    # design-based methods evaluate exactly this design first: same best-so-far prefix
    rs = calibrate(p, 12, 3, method="random_search", n_init=8)
    de = calibrate(p, 12, 3, method="differential_evolution", n_init=8)
    assert rs.history[:8] == de.history[:8]


def test_invalid_problems_and_budgets_raise_typed_errors() -> None:
    osc = DampedOscillator()
    with pytest.raises(BudgetError):
        calibrate(_problem(0.05), 0, 0, method="random_search")
    with pytest.raises(BudgetError, match="unknown method"):
        calibrate(_problem(0.05), 10, 0, method="nelder")
    sim = simulate(osc, TRUE, [1.0, 0.0], T)
    with pytest.raises(DataError, match="cannot calibrate against a 'simulated'"):
        CalibrationProblem(osc, [sim])
    ref = synthetic_reference(osc, TRUE, [1.0, 0.0], T)
    with pytest.raises(ParameterError):
        CalibrationProblem(osc, [ref], theta0=np.array([99.0, 9.0]))
    with pytest.raises(DataError):
        CalibrationProblem(osc, [ref], loss="mae")


def test_nrmse_loss_is_scaled_rmse() -> None:
    p_r, p_n = _problem(0.05), _problem(0.05, loss="nrmse")
    th = [0.6, 10.0]
    sd = np.vstack([t.observations for t in p_n.trajectories_measured]).std()
    assert p_n.loss_value(th) == pytest.approx(p_r.loss_value(th) / sd, rel=1e-9)


def test_baybe_missing_returns_explicit_unavailable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "baybe", None)
    res = calibrate(_problem(0.05), 10, 0, method="baybe_bo")
    assert res.available is False and res.theta_hat is None and res.n_evals == 0
    assert "unavailable" in res.message and not res.converged


@pytest.mark.slow
def test_kalos_bo_respects_budget_and_improves_on_wrong_simulator() -> None:
    p = _problem(0.05)
    start = p.loss_value(p.theta0)
    res = calibrate(p, 30, 0, method="kalos_bo")
    assert res.n_evals == 30 and len(res.history) == 30, res.message
    assert res.converged, res.message
    assert res.loss < 0.5 * start
    again = calibrate(p, 30, 0, method="kalos_bo")
    assert again.history[:10] == res.history[:10]  # shared seeded initial design


@pytest.mark.slow
def test_baybe_bo_respects_budget_when_installed() -> None:
    pytest.importorskip("baybe")
    res = calibrate(_problem(0.05), 13, 0, method="baybe_bo", q=3)
    assert res.available and res.n_evals == 13 and len(res.history) == 13, res.message
