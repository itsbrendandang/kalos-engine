"""Conformal intervals: coverage near nominal on exchangeable data over many
seeds, and the guarantee label is never claimed unless asserted."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.reliability import conformal as C
from kalos.reliability import metrics as M
from kalos.reliability.validation import grouped_kfold


def _data(rng, n):
    x = rng.uniform(0, 1, size=(n, 1))
    sd = 0.1 + 0.9 * x[:, 0]  # heteroscedastic, skewed noise: no Gaussian assumption
    return x, 2 * x[:, 0] + sd * (rng.exponential(size=n) - 1.0), sd


def test_guarantee_label_defaults_to_none_and_needs_assertion():
    rng = np.random.default_rng(0)
    _, y, sd = _data(rng, 60)
    mu = np.zeros(60)
    for res in (C.split_conformal_intervals(y, mu, mu[:5]),
                C.normalized_conformal_intervals(y, mu, sd, mu[:5], sd[:5])):
        assert res.guarantee == "none_adaptive_sampling" and res.guaranteed_coverage is None
        assert "No formal coverage guarantee" in res.caveat and "optimizer" in res.caveat
    res = C.split_conformal_intervals(y, mu, mu[:5], exchangeable=True)
    assert res.guarantee == "marginal_exchangeable" and res.guaranteed_coverage == pytest.approx(0.9)
    assert "PROVIDED" in res.caveat and "adaptively" in res.caveat
    assert set(res.to_dict()) >= {"guarantee", "caveat", "lower", "upper", "q"}


def test_split_conformal_matches_core_order_statistic():
    y = np.arange(1.0, 21.0)
    res = C.split_conformal_intervals(y, np.zeros(20), [10.0], alpha=0.1)
    assert res.q == 19.0  # rank ceil(21 * 0.9) = 19 of residuals 1..20
    assert res.lower[0] == -9.0 and res.upper[0] == 29.0


def test_unavailable_when_too_few_calibration_points_never_infinite():
    res = C.split_conformal_intervals(np.arange(5.0), np.zeros(5), [0.0], alpha=0.1, exchangeable=True)
    assert res.available is False and res.lower is None and res.q is None
    assert "at least 9" in res.reason and res.guaranteed_coverage is None
    deg = C.normalized_conformal_intervals(np.arange(30.0), np.zeros(30), np.r_[0.0, np.ones(29)], [0.0], [1.0])
    assert deg.available is False and "sd" in deg.reason


def test_coverage_near_nominal_on_exchangeable_data_over_many_seeds():
    split, norm = [], []
    for seed in range(200):
        rng = np.random.default_rng(seed)
        _, yc, sdc = _data(rng, 80)
        xt, yt, sdt = _data(rng, 200)
        _ = xt
        # a deliberately poor mean (constant) and the true sd shape: coverage must hold anyway
        s = C.split_conformal_intervals(yc, np.full(80, 1.0), np.full(200, 1.0), exchangeable=True)
        n = C.normalized_conformal_intervals(yc, np.full(80, 1.0), sdc, np.full(200, 1.0), sdt, exchangeable=True)
        split.append(M.empirical_coverage(yt, s.lower, s.upper))
        norm.append(M.empirical_coverage(yt, n.lower, n.upper))
    # marginal guarantee: mean coverage >= 0.9 and below 0.9 + 1/(n_cal + 1), up to Monte Carlo error
    for cov in (np.mean(split), np.mean(norm)):
        assert 0.89 <= cov <= 0.93, cov


def test_normalized_band_is_narrower_where_sd_is_small():
    rng = np.random.default_rng(1)
    _, yc, sdc = _data(rng, 200)
    res = C.normalized_conformal_intervals(yc, np.ones(200), sdc, [1.0, 1.0], [0.1, 1.0])
    assert (res.upper - res.lower)[0] < (res.upper - res.lower)[1]


def _ridge(X_tr, y_tr, X_te):
    A = np.column_stack([np.ones(len(X_tr)), X_tr])
    beta = np.linalg.solve(A.T @ A + 1e-6 * np.eye(A.shape[1]), A.T @ y_tr)
    return np.column_stack([np.ones(len(X_te)), X_te]) @ beta, np.ones(len(X_te))


def test_cv_plus_and_jackknife_plus_coverage():
    cv_cov, jk_cov = [], []
    for seed in range(40):
        rng = np.random.default_rng(1000 + seed)
        x, y, _ = _data(rng, 40)
        xt, yt, _ = _data(rng, 200)
        r = C.cv_plus_intervals(_ridge, x, y, xt, grouped_kfold(np.arange(40), 5, shuffle=True, seed=seed),
                                exchangeable=True)
        assert r.method == "cv_plus" and r.guaranteed_coverage == pytest.approx(0.8)
        cv_cov.append(M.empirical_coverage(yt, r.lower, r.upper))
        if seed < 10:
            j = C.jackknife_plus_intervals(_ridge, x, y, xt)
            assert j.method == "jackknife_plus" and j.guarantee == "none_adaptive_sampling"
            jk_cov.append(M.empirical_coverage(yt, j.lower, j.upper))
    assert np.mean(cv_cov) >= 0.86 and np.mean(jk_cov) >= 0.84  # theory: >= 0.8; typically ~0.9


def test_cv_plus_requires_a_partition_and_enough_rows():
    rng = np.random.default_rng(0)
    x, y, _ = _data(rng, 20)
    with pytest.raises(ValueError, match="partition"):
        C.cv_plus_intervals(_ridge, x, y, x[:2], [(np.arange(10), np.arange(10, 15))])
    small = C.jackknife_plus_intervals(_ridge, x[:6], y[:6], x[:2])
    assert small.available is False and small.lower is None
