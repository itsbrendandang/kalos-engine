"""Differential evolution must distinguish convergence from using its budget."""
import numpy as np

from kalos.twins import (
    CalibrationProblem,
    DampedOscillator,
    calibrate,
    synthetic_reference,
)


def test_de_exhaustion_retains_best_point_without_claiming_convergence():
    system = DampedOscillator()
    reference = synthetic_reference(system, [0.4, 9.0], [1.0, 0.0], np.linspace(0, 6, 49), seed=7)
    problem = CalibrationProblem(system, [reference])
    result = calibrate(problem, budget=5, seed=7, method="differential_evolution", n_init=5)
    assert result.n_evals == result.budget
    assert result.theta_hat is not None and np.isfinite(result.loss)
    assert result.loss == result.history[-1]
    assert "budget exhausted" in result.message
    assert result.converged is False


def test_de_can_converge_on_the_last_allowed_evaluation():
    # Zero displacement with no forcing gives equal losses across the population.
    system = DampedOscillator()
    reference = synthetic_reference(system, [0.4, 9.0], [0.0, 0.0], np.linspace(0, 6, 49), seed=7)
    problem = CalibrationProblem(system, [reference])
    result = calibrate(problem, budget=10, seed=7, method="differential_evolution", n_init=5)
    assert result.n_evals == result.budget
    assert result.converged is True
