"""Interface conformance for every registered surrogate (synthetic data only)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kalos.surrogates import (
    CapabilityError,
    InvalidInputError,
    Prediction,
    SerializationError,
    SurrogateFitError,
    SurrogateModel,
    available_surrogates,
    get_surrogate,
    load_surrogate,
    surrogate_class,
)
from kalos.surrogates.registry import NOT_IMPLEMENTED

NAMES = available_surrogates()
BOUNDS = np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])


def _f(X: np.ndarray) -> np.ndarray:
    return np.sin(4 * X[:, 0]) + X[:, 1] ** 2 + 0.5 * X[:, 2]


def _data(n: int = 24, seed: int = 0, noise: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 3))
    return X, _f(X) + noise * rng.standard_normal(n)


_CACHE: dict[str, SurrogateModel] = {}


def fitted(name: str) -> SurrogateModel:
    if name not in _CACHE:
        X, y = _data()
        _CACHE[name] = get_surrogate(name).fit(X, y, bounds=BOUNDS)
    return _CACHE[name]


X_NEW = np.random.default_rng(99).uniform(size=(15, 3))


def test_registry_lists_models_and_refuses_unimplemented() -> None:
    assert {"gp", "kernel_gp", "random_forest", "extra_trees", "gradient_boosting", "bayesian_linear"} <= set(NAMES)
    with pytest.raises(InvalidInputError, match="unknown surrogate"):
        get_surrogate("nope")
    for name in NOT_IMPLEMENTED:
        with pytest.raises(NotImplementedError):
            get_surrogate(name)


@pytest.mark.parametrize("name", NAMES)
def test_capabilities_are_declared(name: str) -> None:
    cls = surrogate_class(name)
    assert issubclass(cls, SurrogateModel)
    assert cls.uncertainty_kind in {"posterior", "ensemble_spread", "none"}
    assert cls.update_kind == "refit"
    for flag in ("supports_categorical", "supports_known_noise", "supports_sampling"):
        assert isinstance(getattr(cls, flag), bool)
    assert cls.caveat and "calibrated" not in cls.caveat.lower()


@pytest.mark.parametrize("name", NAMES)
def test_predict_and_posterior_shapes(name: str) -> None:
    model = fitted(name)
    mean, std = model.predict(X_NEW)
    assert mean.shape == std.shape == (15,)
    assert np.isfinite(mean).all() and np.isfinite(std).all() and (std >= 0).all()
    post = model.posterior(X_NEW, coverage=0.9)
    assert isinstance(post, Prediction)
    assert post.coverage == 0.9 and post.uncertainty_kind == model.uncertainty_kind
    np.testing.assert_allclose(post.upper - post.lower, 2 * 1.6448536269514722 * std, rtol=1e-10, atol=1e-12)
    wide = model.posterior(X_NEW, coverage=0.99)
    assert (wide.upper - wide.lower >= post.upper - post.lower).all()
    assert json.dumps(post.to_dict())
    with pytest.raises(InvalidInputError):
        model.posterior(X_NEW, coverage=1.0)


@pytest.mark.parametrize("name", NAMES)
def test_evaluate_reports_all_metrics(name: str) -> None:
    Xt, yt = _data(40, seed=5)
    out = fitted(name).evaluate(Xt, yt)
    for key in ("rmse", "mae", "spearman", "nlpd", "coverage", "interval_width", "interval_score"):
        assert out[key] is not None and np.isfinite(out[key]), key
    assert 0.0 <= out["coverage"] <= 1.0 and out["coverage_nominal"] == 0.9
    assert out["rmse"] < 0.6  # every model beats predicting the mean (sd of y ~ 0.6) on this easy function
    assert out["interval_score"] >= out["interval_width"] - 1e-12


@pytest.mark.parametrize("name", NAMES)
def test_serialize_load_round_trip(name: str) -> None:
    model = fitted(name)
    payload = json.loads(json.dumps(model.serialize(), allow_nan=False))
    clone = load_surrogate(payload)
    assert type(clone) is type(model)
    m0, s0 = model.predict(X_NEW)
    m1, s1 = clone.predict(X_NEW)
    np.testing.assert_allclose(m1, m0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(s1, s0, rtol=0, atol=1e-8)
    assert type(model).load(payload).predict(X_NEW)[0] == pytest.approx(m0, abs=1e-8)


def test_load_rejects_wrong_or_tampered_payload() -> None:
    payload = fitted("bayesian_linear").serialize()
    with pytest.raises(SerializationError, match="payload is for model"):
        surrogate_class("random_forest").load(payload)
    with pytest.raises(SerializationError, match="malformed"):
        load_surrogate({"model": "bayesian_linear", "schema": 1})
    tampered = json.loads(json.dumps(payload))
    tampered["train"]["y"][0] += 1.0
    with pytest.raises(SerializationError, match="deviates"):
        load_surrogate(tampered)


@pytest.mark.parametrize("name", NAMES)
def test_sample_shape_seed_and_mean(name: str) -> None:
    model = fitted(name)
    if not model.supports_sampling:
        with pytest.raises(CapabilityError, match="cannot draw joint function samples"):
            model.sample(X_NEW, 4, seed=0)
        return
    a = model.sample(X_NEW, 3000, seed=7)
    assert a.shape == (3000, 15)
    np.testing.assert_array_equal(a, model.sample(X_NEW, 3000, seed=7))
    assert not np.array_equal(a[:5], model.sample(X_NEW, 5, seed=8))
    mean, std = model.predict(X_NEW)
    # Monte-Carlo error of a mean of 3000 draws is sd/sqrt(3000); sd <= predictive std.
    assert np.abs(a.mean(axis=0) - mean).max() < 6 * std.max() / np.sqrt(3000) + 1e-9
    assert (a.std(axis=0) <= std * 1.1 + 1e-9).all()  # latent spread never exceeds predictive std


@pytest.mark.parametrize("name", ["gp", "gp_matern32", "bayesian_quadratic", "extra_trees"])
def test_update_refits_on_pooled_data(name: str) -> None:
    X, y = _data(30, seed=3)
    part = get_surrogate(name).fit(X[:20], y[:20], bounds=BOUNDS).update(X[20:], y[20:])
    full = get_surrogate(name).fit(X, y, bounds=BOUNDS)
    assert part.fit_info["n"] == 30
    np.testing.assert_allclose(part.predict(X_NEW)[0], full.predict(X_NEW)[0], atol=1e-8)


def test_unfitted_model_refuses() -> None:
    with pytest.raises(SurrogateFitError, match="not fitted"):
        get_surrogate("random_forest").predict(X_NEW)


def test_capability_refusals() -> None:
    X, y = _data()
    Xc = X.copy()
    Xc[:, 2] = np.arange(len(Xc)) % 3
    for name in ("gp_matern52", "bayesian_linear", "heteroscedastic_gp"):
        with pytest.raises(CapabilityError, match="categorical"):
            get_surrogate(name).fit(Xc, y, cat_dims=[2])
    for name in ("random_forest", "gradient_boosting", "bayesian_linear"):
        with pytest.raises(CapabilityError, match="known noise"):
            get_surrogate(name).fit(X, y, noise=0.01)
    with pytest.raises(InvalidInputError, match="integer level codes"):
        get_surrogate("gp").fit(X, y, cat_dims=[2])
    warped = fitted("gp_warped")
    with pytest.raises(CapabilityError, match="outside its fit bounds"):
        warped.predict(np.array([[1.5, 0.5, 0.5]]))


def test_gp_supports_categorical_and_known_noise() -> None:
    rng = np.random.default_rng(1)
    X = rng.uniform(size=(30, 3))
    X[:, 2] = rng.integers(0, 3, size=30)
    y = np.sin(5 * X[:, 0]) * (1 + X[:, 2]) + 0.05 * rng.standard_normal(30)
    box = np.array([[0, 0, 0], [1, 1, 2.0]])
    model = get_surrogate("gp").fit(X, y, bounds=box, cat_dims=[2])
    assert load_surrogate(model.serialize()).predict(X[:5])[0] == pytest.approx(model.predict(X[:5])[0], abs=1e-8)
    assert model.evaluate(X, y)["rmse"] < 0.3
    noisy = get_surrogate("gp_matern52").fit(X[:, :2], y, noise=0.25)
    free = get_surrogate("gp_matern52").fit(X[:, :2], y, noise=1e-6)
    # A larger known noise variance must widen the predictive band at the training rows.
    assert noisy.predict(X[:5, :2])[1].mean() > free.predict(X[:5, :2])[1].mean()
    assert noisy.fit_info["fixed_noise"] is True


def test_predictive_std_includes_noise_and_latent_does_not() -> None:
    X, y = _data(40, seed=2, noise=0.3)
    for name in ("gp", "gp_matern52", "bayesian_linear", "heteroscedastic_gp"):
        model = get_surrogate(name).fit(X, y, bounds=BOUNDS)
        _, pred = model.predict(X_NEW)
        _, lat = model.latent(X_NEW)  # type: ignore[attr-defined]
        assert (pred >= lat - 1e-12).all() and pred.mean() > lat.mean(), name
