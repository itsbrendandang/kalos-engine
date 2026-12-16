"""Identifiability verdicts, intervals and uncertainty bands (all data synthetic)."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.twins import (
    CalibrationProblem,
    DampedOscillator,
    DataError,
    calibrate,
    synthetic_reference,
)
from kalos.twins.identifiability import (
    analyze_identifiability,
    parametric_bootstrap,
    profile_likelihood,
    propagate_uncertainty,
)

T = np.linspace(0.0, 6.0, 49)
TRUE = np.array([0.4, 9.0])
BOX = np.array([[0.0, 2.0], [4.0, 16.0]])


def _fit(seed: int, sigma: float = 0.05):
    osc = DampedOscillator()
    data = [synthetic_reference(osc, TRUE, [1.0, 0.0], T, noise_sigma=sigma, seed=seed)]
    p = CalibrationProblem(osc, data, param_bounds=BOX, theta0=np.array([0.8, 10.0]), rtol=1e-7)
    return p, calibrate(p, 60, seed, method="least_squares", n_starts=1)


def test_ratio_parametrisation_is_identifiable_with_finite_intervals() -> None:
    p, res = _fit(0)
    rep = analyze_identifiability(p, res.theta_hat)
    assert rep.verdict == "identifiable", rep.reason
    assert rep.covariance is not None and np.isfinite(rep.ci_lower).all()
    assert np.all(np.abs(res.theta_hat - TRUE) < 4.0 * rep.std_errors)
    assert rep.sigma2 == pytest.approx(0.05**2, rel=0.5)
    assert rep.correlation is not None and np.allclose(np.diag(rep.correlation), 1.0)
    assert "not validated coverage" in rep.caveat


def test_unforced_mck_is_not_identifiable() -> None:
    mck = DampedOscillator(parametrization="mck")
    data = [synthetic_reference(mck, [2.0, 0.8, 18.0], [1.0, 0.0], T, noise_sigma=0.02, seed=1)]
    p = CalibrationProblem(mck, data, rtol=1e-7)
    res = calibrate(p, 150, 0, method="least_squares")
    rep = analyze_identifiability(p, res.theta_hat)
    assert rep.verdict == "not identifiable"
    assert "does not change the fit" in rep.reason
    assert rep.covariance is None and np.isinf(rep.ci_upper).all()
    # the unidentifiable direction is the common scaling of (m, c, k)
    w = np.array(list(rep.weakest_direction.values()))
    assert np.allclose(np.abs(w), 1.0 / np.sqrt(3.0), atol=1e-2)
    with pytest.raises(DataError, match="no covariance"):
        propagate_uncertainty(mck, res.theta_hat, np.full((3, 3), np.nan), [1.0, 0.0], T, 10, 0)


def test_profile_likelihood_interval_contains_estimate_and_is_closed() -> None:
    p, res = _fit(0)
    prof = profile_likelihood(p, res.theta_hat, 1, grid=np.linspace(8.0, 10.0, 21))
    assert prof.ci_lower <= res.theta_hat[1] <= prof.ci_upper
    assert not prof.open_left and not prof.open_right
    assert prof.n_simulations > 0


def test_parametric_bootstrap_is_seeded_and_consistent_with_laplace() -> None:
    p, res = _fit(0)
    rep = analyze_identifiability(p, res.theta_hat)
    a = parametric_bootstrap(p, res.theta_hat, 0.05, n_boot=12, seed=0, budget=40)
    b = parametric_bootstrap(p, res.theta_hat, 0.05, n_boot=12, seed=0, budget=40)
    assert np.array_equal(a["samples"], b["samples"])
    ratio = np.sqrt(np.diag(a["covariance"])) / rep.std_errors
    assert ((ratio > 0.3) & (ratio < 3.0)).all()


@pytest.mark.slow
def test_bands_cover_the_noise_free_truth_at_about_the_nominal_rate() -> None:
    """Seeded Monte-Carlo over 20 noise realisations; pointwise 95 % parameter bands on an
    UNSEEN initial condition should contain the noise-free reference most of the time."""
    osc = DampedOscillator()
    t = np.linspace(0.0, 6.0, 31)
    clean = synthetic_reference(osc, TRUE, [-1.0, 1.0], t).observations
    cover, param_cover = [], []
    for seed in range(20):
        p, res = _fit(seed)
        rep = analyze_identifiability(p, res.theta_hat)
        band = propagate_uncertainty(osc, res.theta_hat, rep.covariance, [-1.0, 1.0], t, 80, seed)
        assert band.kind == "predicted" and band.central.kind == "predicted"
        cover.append(np.mean((clean >= band.lower) & (clean <= band.upper)))
        param_cover.append((rep.ci_lower <= TRUE) & (rep.ci_upper >= TRUE))
    assert 0.80 <= float(np.mean(cover)) <= 1.0
    assert 0.80 <= float(np.mean(param_cover)) <= 1.0
