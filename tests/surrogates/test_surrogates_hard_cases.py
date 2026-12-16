"""Numerical edge cases: every model either answers finitely or refuses with a typed error."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.surrogates import (
    InvalidInputError,
    SurrogateFitError,
    available_surrogates,
    get_surrogate,
)

NAMES = available_surrogates()
UNIT2 = np.array([[0.0, 0.0], [1.0, 1.0]])
FAST = ["gp", "gp_matern52", "bayesian_linear", "random_forest", "gradient_boosting"]


def _xy(n: int, d: int = 2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, d))
    return X, np.sin(3 * X[:, 0]) + X[:, -1]


@pytest.mark.parametrize("name", NAMES)
def test_nan_and_inf_inputs_are_rejected(name: str) -> None:
    X, y = _xy(12)
    for bad in (np.nan, np.inf, -np.inf):
        Xb, yb = X.copy(), y.copy()
        Xb[3, 1] = bad
        with pytest.raises(InvalidInputError, match=r"non-finite value.*row 3, column 1"):
            get_surrogate(name).fit(Xb, y)
        yb[5] = bad
        with pytest.raises(InvalidInputError, match="never impute a target"):
            get_surrogate(name).fit(X, yb)
    model = get_surrogate(name).fit(X, y)
    with pytest.raises(InvalidInputError, match="non-finite"):
        model.predict(np.array([[0.1, np.nan]]))
    with pytest.raises(InvalidInputError, match="columns"):
        model.predict(np.zeros((2, 3)))
    with pytest.raises(InvalidInputError, match="rows"):
        get_surrogate(name).fit(X, y[:-1])
    with pytest.raises(InvalidInputError, match="2-D"):
        get_surrogate(name).fit(X[:, 0], y)


@pytest.mark.parametrize("name", NAMES)
def test_constant_target(name: str) -> None:
    X, _ = _xy(10)
    y = np.full(10, 3.25)
    if name == "heteroscedastic_gp":
        with pytest.raises(SurrogateFitError, match="non-constant target"):
            get_surrogate(name).fit(X, y)
        return
    model = get_surrogate(name).fit(X, y, bounds=UNIT2)
    mean, std = model.predict(_xy(6, seed=1)[0])
    np.testing.assert_allclose(mean, 3.25, atol=1e-6)
    assert np.isfinite(std).all()
    assert model.fit_info["constant_target"] is True
    assert model.evaluate(X, y)["spearman"] is None  # rank correlation is undefined, not 0


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_tiny_n(name: str, n: int) -> None:
    X, y = _xy(n, seed=n)
    model = get_surrogate(name)
    if n < model.min_rows:
        with pytest.raises(InvalidInputError, match="at least"):
            model.fit(X, y)
        return
    mean, std = model.fit(X, y, bounds=UNIT2).predict(_xy(5, seed=9)[0])
    assert np.isfinite(mean).all() and np.isfinite(std).all()


@pytest.mark.parametrize("name", NAMES)
def test_duplicate_inputs_with_different_targets(name: str) -> None:
    rng = np.random.default_rng(4)
    base = rng.uniform(size=(6, 2))
    X = np.vstack([base, base, base])
    y = np.sin(3 * X[:, 0]) + 0.1 * rng.standard_normal(18)
    mean, std = get_surrogate(name).fit(X, y).predict(base)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    # Replicates disagree, so no model may reproduce all 18 targets exactly.
    assert np.abs(np.tile(mean, 3) - y).max() > 1e-3


@pytest.mark.parametrize("name", NAMES)
def test_highly_correlated_features(name: str) -> None:
    rng = np.random.default_rng(5)
    x = rng.uniform(size=20)
    X = np.column_stack([x, x + 1e-7 * rng.standard_normal(20), 2 * x])
    y = np.sin(3 * x)
    Xt = np.column_stack([np.linspace(0.1, 0.9, 7)] * 2 + [2 * np.linspace(0.1, 0.9, 7)])
    bounds = np.array([[-0.1, -0.1, -0.1], [1.1, 1.1, 2.1]])
    mean, std = get_surrogate(name).fit(X, y, bounds=bounds).predict(Xt)
    assert np.isfinite(mean).all() and np.isfinite(std).all()
    assert np.sqrt(np.mean((mean - np.sin(3 * Xt[:, 0])) ** 2)) < 0.35


@pytest.mark.parametrize("name", NAMES)
def test_extreme_input_scales(name: str) -> None:
    rng = np.random.default_rng(6)
    U = rng.uniform(size=(24, 2))
    X = np.column_stack([1e-6 * U[:, 0], 1e6 * U[:, 1]])
    y = np.sin(3 * U[:, 0]) + U[:, 1]
    bounds = np.array([[0.0, 0.0], [1e-6, 1e6]])
    Ut = rng.uniform(size=(30, 2))
    Xt = np.column_stack([1e-6 * Ut[:, 0], 1e6 * Ut[:, 1]])
    scaled = get_surrogate(name).fit(X, y, bounds=bounds).predict(Xt)[0]
    unit = get_surrogate(name).fit(U, y, bounds=np.array([[0.0, 0.0], [1.0, 1.0]])).predict(Ut)[0]
    # Rescaling the columns (with matching bounds) must not change the answer materially.
    assert np.abs(scaled - unit).max() < 1e-3 * (1 + np.abs(unit).max())


def test_gp_interpolates_noiseless_data() -> None:
    rng = np.random.default_rng(7)
    X = rng.uniform(size=(15, 2))
    y = np.sin(3 * X[:, 0]) * np.cos(2 * X[:, 1])
    for name in ("gp", "gp_matern52", "gp_rbf"):
        model = get_surrogate(name).fit(X, y, bounds=np.array([[0.0, 0.0], [1.0, 1.0]]))
        mean, _ = model.predict(X)
        _, latent = model.latent(X)  # type: ignore[attr-defined]
        # Inferred noise (LogNormal prior, 1e-4 floor) keeps a small nugget: close, not exact, interpolation.
        assert np.abs(mean - y).max() < 5e-2 * y.std(), name
        assert latent.max() < 0.1 * y.std(), name
    exact = get_surrogate("gp_matern52").fit(X, y, noise=1e-10)
    assert np.abs(exact.predict(X)[0] - y).max() < 1e-4


def test_singular_kernel_recovers_or_raises_typed_error() -> None:
    """Exact duplicates with conflicting targets and (near) zero known noise make K singular."""
    base = np.random.default_rng(8).uniform(size=(5, 2))
    X = np.vstack([base, base])
    y = np.concatenate([np.zeros(5), np.ones(5)])
    for name in ("gp", "gp_matern52"):
        try:
            mean, std = get_surrogate(name).fit(X, y, noise=1e-12).predict(base)
        except SurrogateFitError as exc:
            assert "jitter" in str(exc) or "positive definite" in str(exc)
        else:
            assert np.isfinite(mean).all() and np.isfinite(std).all()
            np.testing.assert_allclose(mean, 0.5, atol=0.2)  # the only consistent answer is the replicate mean


def test_bounds_validation_and_zero_width_dimension() -> None:
    X, y = _xy(10)
    with pytest.raises(InvalidInputError, match="bounds must have shape"):
        get_surrogate("bayesian_linear").fit(X, y, bounds=np.zeros((2, 5)))
    Xc = np.column_stack([X, np.full(10, 7.0)])  # a constant column: envelope has zero width
    for name in FAST:
        mean, _ = get_surrogate(name).fit(Xc, y).predict(Xc)
        assert np.isfinite(mean).all()


def test_ensemble_spread_is_declared_not_posterior() -> None:
    X, y = _xy(20)
    for name in ("random_forest", "extra_trees", "gradient_boosting"):
        post = get_surrogate(name).fit(X, y).posterior(X[:3])
        assert post.uncertainty_kind == "ensemble_spread"
        assert "not a posterior" in post.caveat
