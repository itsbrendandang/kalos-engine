"""Non-GP surrogates: tree ensembles and a Bayesian linear model (scikit-learn).

Tree ensembles report the SPREAD between ensemble members as `std`. That is a
heuristic disagreement measure, declared as `uncertainty_kind="ensemble_spread"`: it
is not a posterior, it contains no observation-noise term, and it collapses to zero
wherever all members agree (e.g. far outside the data, where trees predict a constant).
Inputs are scaled to the unit box before fitting because scikit-learn trees store
features as float32, which would otherwise lose resolution on columns of very large scale.

`serialize` stores the training data, configuration and seed; `load` refits. The fit is
deterministic (fixed seed, single thread), and `load` verifies the stored prediction
fingerprint, so a scikit-learn version that changes the fit is caught, not ignored.
"""
from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

from kalos.surrogates.base import InvalidInputError, SurrogateFitError, SurrogateModel

_SPREAD_CAVEAT = (
    "Interval from the spread between {what}: a heuristic disagreement measure, not a "
    "posterior. It has no observation-noise term and shrinks to zero where the members "
    "agree, including far from the data. Nominal level only: coverage is not measured here."
)


class _ForestBase(SurrogateModel):
    supports_categorical: ClassVar[bool] = True
    uncertainty_kind = "ensemble_spread"
    complexity: ClassVar[int] = 60
    _extra: ClassVar[bool] = False

    def __init__(self, n_estimators: int = 200, min_samples_leaf: int = 1, seed: int = 0) -> None:
        super().__init__()
        if n_estimators < 2:
            raise InvalidInputError("n_estimators must be >= 2 to form an ensemble spread")
        self.n_estimators = int(n_estimators)
        self.min_samples_leaf = int(min_samples_leaf)
        self.seed = int(seed)
        self._est: Any = None

    def _config(self) -> dict[str, Any]:
        return {"n_estimators": self.n_estimators, "min_samples_leaf": self.min_samples_leaf, "seed": self.seed}

    def _fit(self) -> None:
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

        X, y, _ = self._require_fit()
        cls = ExtraTreesRegressor if self._extra else RandomForestRegressor
        # Categorical columns are integer codes: trees split them as ORDERED thresholds,
        # which can separate any level given enough depth but is not a native
        # categorical split.
        self._est = cls(
            n_estimators=self.n_estimators, min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed, n_jobs=1,
        ).fit(self._scaled(X), y)

    def _predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._est is None:
            raise SurrogateFitError(f"{type(self).__name__} is not fitted")
        per_tree = np.stack([t.predict(self._scaled(X)) for t in self._est.estimators_])
        return per_tree.mean(axis=0), per_tree.std(axis=0)


class RandomForestSurrogate(_ForestBase):
    """Random forest (bootstrap + feature subsampling off: sklearn regression default).
    `std` is the standard deviation of the per-tree predictions."""

    name: ClassVar[str] = "random_forest"
    caveat: ClassVar[str] = _SPREAD_CAVEAT.format(what="the trees of a random forest")


class ExtraTreesSurrogate(_ForestBase):
    """Extremely randomized trees (random split thresholds, no bootstrap).
    `std` is the standard deviation of the per-tree predictions. Without bootstrap and
    with `min_samples_leaf=1` every tree interpolates the training rows, so the spread
    is exactly zero AT training inputs."""

    name: ClassVar[str] = "extra_trees"
    _extra: ClassVar[bool] = True
    caveat: ClassVar[str] = _SPREAD_CAVEAT.format(what="extremely randomized trees")


class GradientBoostingSurrogate(SurrogateModel):
    """A small seeded ensemble of gradient-boosted tree models.

    `n_members` `GradientBoostingRegressor`s are fit with seeds `seed, seed+1, ...` and
    row subsampling (`subsample < 1`), which is what makes the members differ. `mean` is
    the member average and `std` the member standard deviation (ensemble spread).
    Quantile-loss boosting is not used: it gives quantiles, not a mean and a spread.
    """

    name: ClassVar[str] = "gradient_boosting"
    supports_categorical: ClassVar[bool] = True
    uncertainty_kind = "ensemble_spread"
    complexity: ClassVar[int] = 65
    caveat: ClassVar[str] = _SPREAD_CAVEAT.format(what="seeded, row-subsampled gradient-boosting models")

    def __init__(
        self, n_members: int = 8, n_estimators: int = 100, learning_rate: float = 0.1,
        max_depth: int = 3, subsample: float = 0.8, seed: int = 0,
    ) -> None:
        super().__init__()
        if n_members < 2:
            raise InvalidInputError("n_members must be >= 2 to form an ensemble spread")
        if not 0.0 < subsample < 1.0:
            raise InvalidInputError("subsample must be in (0, 1): with 1.0 every member is identical")
        self.n_members, self.n_estimators = int(n_members), int(n_estimators)
        self.learning_rate, self.max_depth = float(learning_rate), int(max_depth)
        self.subsample, self.seed = float(subsample), int(seed)
        self._members: list[Any] = []

    def _config(self) -> dict[str, Any]:
        return {
            "n_members": self.n_members, "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate, "max_depth": self.max_depth,
            "subsample": self.subsample, "seed": self.seed,
        }

    def _fit(self) -> None:
        from sklearn.ensemble import GradientBoostingRegressor

        X, y, _ = self._require_fit()
        Z = self._scaled(X)
        self._members = [
            GradientBoostingRegressor(
                n_estimators=self.n_estimators, learning_rate=self.learning_rate,
                max_depth=self.max_depth, subsample=self.subsample, random_state=self.seed + m,
            ).fit(Z, y)
            for m in range(self.n_members)
        ]

    def _predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not self._members:
            raise SurrogateFitError("GradientBoostingSurrogate is not fitted")
        preds = np.stack([m.predict(self._scaled(X)) for m in self._members])
        return preds.mean(axis=0), preds.std(axis=0)


class BayesianLinearSurrogate(SurrogateModel):
    """Conjugate Bayesian linear regression with closed-form predictive variance.

    Model: `y = b + phi(x)^T w + eps`, `w ~ N(0, lambda^-1 I)`, `eps ~ N(0, alpha^-1)`,
    with `alpha`, `lambda` set by evidence maximisation (scikit-learn `BayesianRidge`,
    Gamma(1e-6, 1e-6) hyperpriors). `phi(x)` is `x` scaled to the unit box, plus all
    squares and pairwise products when `quadratic=True`. Given `alpha`, `lambda` the
    posterior of `w` is Gaussian, `N(m, S)`, and

        predictive variance = phi_c(x)^T S phi_c(x) + 1 / alpha,

    where `phi_c` is centred on the training mean (the intercept is not given a prior).
    Limitations: the mean is exactly linear (or quadratic) in `x`, so it cannot follow
    any other shape; hyperparameters are point estimates; noise is homoscedastic.
    A constant target is refused by scikit-learn's evidence step (zero variance), so it
    is handled explicitly: the mean is that constant and the variance is zero.
    """

    name: ClassVar[str] = "bayesian_linear"
    supports_sampling: ClassVar[bool] = True
    uncertainty_kind = "posterior"
    complexity: ClassVar[int] = 10
    caveat: ClassVar[str] = (
        "Bayesian linear-model predictive interval (weight posterior plus fitted homoscedastic "
        "noise); valid only as far as the response really is linear (or quadratic) in the inputs. "
        "Nominal level only: coverage is not measured here."
    )

    def __init__(self, quadratic: bool = False) -> None:
        super().__init__()
        self.quadratic = bool(quadratic)
        self._est: Any = None
        self._const: float | None = None
        self._y_mean, self._y_std = 0.0, 1.0

    def _config(self) -> dict[str, Any]:
        return {"quadratic": self.quadratic}

    def _features(self, X: np.ndarray) -> np.ndarray:
        Z = self._scaled(X)
        if not self.quadratic:
            return Z
        iu, ju = np.triu_indices(Z.shape[1])
        return np.hstack([Z, Z[:, iu] * Z[:, ju]])

    def _fit(self) -> None:
        from sklearn.linear_model import BayesianRidge

        X, y, _ = self._require_fit()
        self._est, self._const = None, None
        if np.ptp(y) == 0.0:
            self._const = float(y[0])
            return
        # Evidence maximisation starts from lambda = 1, which is only a sensible prior
        # scale when the target is O(1): fit on the standardized target and map back.
        self._y_mean, self._y_std = float(np.mean(y)), float(np.std(y))
        self._est = BayesianRidge(fit_intercept=True, compute_score=False).fit(
            self._features(X), (y - self._y_mean) / self._y_std
        )
        self.fit_info.update(
            noise_variance=float(self._y_std**2 / self._est.alpha_), weight_precision=float(self._est.lambda_)
        )

    def _centred(self, X: np.ndarray) -> np.ndarray:
        return self._features(X) - self._est.X_offset_

    def _predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self._const is not None:
            return np.full(X.shape[0], self._const), np.zeros(X.shape[0])
        if self._est is None:
            raise SurrogateFitError("BayesianLinearSurrogate is not fitted")
        mean, std = self._est.predict(self._features(X), return_std=True)
        return self._y_mean + self._y_std * np.asarray(mean, float), self._y_std * np.asarray(std, float)

    def latent(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """`(mean, std)` of the latent linear function (weight uncertainty only)."""
        from kalos.surrogates.base import as_matrix

        Xtr, _, _ = self._require_fit()
        Xa = as_matrix(X, d=Xtr.shape[1])
        mean, _ = self._predict(Xa)
        if self._const is not None:
            return mean, np.zeros(Xa.shape[0])
        phi = self._centred(Xa)
        var = np.einsum("ij,jk,ik->i", phi, self._est.sigma_, phi)
        return mean, self._y_std * np.sqrt(np.maximum(var, 0.0))

    def _sample(self, X: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """`f = mean + phi_c(x)^T (w - m)`, `w ~ N(m, S)`: exact joint samples of the
        latent linear function."""
        mean, _ = self._predict(X)
        if self._const is not None:
            return np.tile(mean, (n_samples, 1))
        w, v = np.linalg.eigh(self._est.sigma_)
        factor = v * np.sqrt(np.clip(w, 0.0, None))
        dw = rng.standard_normal((n_samples, factor.shape[1])) @ factor.T
        return mean + self._y_std * (dw @ self._centred(X).T)


__all__ = [
    "BayesianLinearSurrogate", "ExtraTreesSurrogate", "GradientBoostingSurrogate", "RandomForestSurrogate",
]
