"""Metric formulas against hand-computed values, and calibration behaviour on
simulated Gaussian data (synthetic, seeded)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from kalos.reliability import metrics as M


def test_coverage_width_and_interval_score_by_hand():
    y = [1.0, 2.0, 3.0, 4.0]
    lo = [0.0, 2.5, 2.0, 5.0]
    hi = [2.0, 3.0, 4.0, 6.0]
    assert M.empirical_coverage(y, lo, hi) == 0.5
    assert M.mean_interval_width(lo, hi) == pytest.approx(1.375)
    # widths 2, .5, 2, 1; penalties (2/0.2) * 0.5 = 5 and (2/0.2) * 1 = 10
    assert M.interval_score(y, lo, hi, alpha=0.2) == pytest.approx((2 + 5.5 + 2 + 11) / 4)


def test_wilson_interval_known_value_and_edges():
    lo, hi = M.wilson_interval(8, 10)
    assert lo == pytest.approx(0.4902, abs=1e-4)
    assert hi == pytest.approx(0.9433, abs=1e-4)
    lo0, hi0 = M.wilson_interval(0, 10)
    assert lo0 == pytest.approx(0.0, abs=1e-12) and 0.0 < hi0 < 0.35
    lo1, hi1 = M.wilson_interval(10, 10)
    assert hi1 == pytest.approx(1.0) and 0.65 < lo1 < 1.0
    with pytest.raises(ValueError):
        M.wilson_interval(11, 10)


def test_gaussian_nll_pit_and_interval_by_hand():
    nll = M.gaussian_nll([0.0, 1.0], [0.0, 0.0], [1.0, 2.0])
    expected = (0.5 * math.log(2 * math.pi) + (0.5 * math.log(2 * math.pi * 4) + 1 / 8)) / 2
    assert nll == pytest.approx(expected)
    assert M.pit_values([3.0], [3.0], [0.7])[0] == pytest.approx(0.5)
    lo, hi = M.gaussian_interval([0.0], [1.0], 0.9)
    assert hi[0] == pytest.approx(1.6448536, abs=1e-6) and lo[0] == pytest.approx(-hi[0])
    assert M.sharpness([1.0, 3.0]) == 2.0


def test_calibration_curve_and_ece_by_hand():
    mu = np.zeros(4)
    sd = np.ones(4)
    y = np.array([0.1, -0.5, 1.0, 2.0])
    cc = M.calibration_curve(y, mu, sd, levels=[0.5, 0.9])
    assert cc["empirical"] == [0.5, 0.75] and cc["n"] == 4
    assert M.expected_calibration_error(y, mu, sd, levels=[0.5, 0.9]) == pytest.approx(0.075)


def test_conditional_coverage_bins():
    y = np.array([0.0, 0.0, 0.0, 0.0, 9.0, 9.0])
    lo, hi = -np.ones(6), np.ones(6)
    by = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    bins = M.conditional_coverage(y, lo, hi, by, n_bins=2)
    assert [b["n"] for b in bins] == [3, 3]
    assert bins[0]["coverage"] == 1.0 and bins[1]["coverage"] == pytest.approx(1 / 3)
    assert bins[0]["by_max"] < bins[1]["by_min"]


@pytest.mark.parametrize("bad", [
    lambda: M.empirical_coverage([1, 2], [0], [3, 3]),
    lambda: M.empirical_coverage([1, np.nan], [0, 0], [3, 3]),
    lambda: M.empirical_coverage([1, 2], [5, 0], [3, 3]),
    lambda: M.gaussian_nll([1, 2], [0, 0], [1, 0]),
    lambda: M.interval_score([1], [0], [2], alpha=1.5),
    lambda: M.calibration_curve([1], [0], [1], levels=[0.0]),
    lambda: M.empirical_coverage([], [], []),
    lambda: M.pit_values([[1, 2], [3, 4]], [0, 0], [1, 1]),
])
def test_input_validation(bad):
    with pytest.raises(ValueError):
        bad()


def test_calibrated_gaussian_coverage_within_wilson_and_small_ece():
    rng = np.random.default_rng(0)
    n = 4000
    mu = rng.normal(size=n)
    sd = rng.uniform(0.5, 2.0, size=n)
    y = mu + sd * rng.standard_normal(n)
    lo, hi = M.gaussian_interval(mu, sd, 0.9)
    cov = M.coverage_with_ci(y, lo, hi)
    assert cov["ci_low"] <= 0.9 <= cov["ci_high"]
    ece = M.expected_calibration_error(y, mu, sd)
    assert ece < 0.02 and ece <= M.ece_null_quantile(n, q=0.999)
    pit = M.pit_values(y, mu, sd)
    assert abs(pit.mean() - 0.5) < 0.02


def test_over_and_under_confident_std_detected():
    rng = np.random.default_rng(1)
    n = 2000
    mu = rng.normal(size=n)
    y = mu + rng.standard_normal(n)
    for factor, side in ((0.5, "under"), (2.0, "over")):
        sd = np.full(n, factor)
        lo, hi = M.gaussian_interval(mu, sd, 0.9)
        cov = M.coverage_with_ci(y, lo, hi)
        if side == "under":
            assert cov["ci_high"] < 0.9
        else:
            assert cov["ci_low"] > 0.9
        assert M.expected_calibration_error(y, mu, sd) > 0.1 > M.ece_null_quantile(n)


def test_ece_null_quantile_shrinks_with_n_and_is_deterministic():
    assert M.ece_null_quantile(20) > M.ece_null_quantile(200) > M.ece_null_quantile(2000) > 0
    assert M.ece_null_quantile(50) == M.ece_null_quantile(50)
