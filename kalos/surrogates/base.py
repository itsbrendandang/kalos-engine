"""Surrogate-model interface: numpy in, numpy out, domain-agnostic.

Every model in `kalos.surrogates` implements `SurrogateModel`. The contract:

* `fit(X, y, *, bounds=None, noise=None, cat_dims=None)` trains on an `(n, d)` float
  matrix and an `(n,)` target. Non-finite inputs are rejected, never imputed.
* `predict(X) -> (mean, std)`. `std` is the PREDICTIVE standard deviation for a new
  measurement (latent uncertainty plus observation noise) wherever the model has a
  noise model. What `std` means is declared per class in `uncertainty_kind`:
  `"posterior"` (a probabilistic predictive distribution), `"ensemble_spread"`
  (disagreement between ensemble members: a heuristic, NOT a posterior) or `"none"`.
* `posterior(X, coverage)` adds a central Gaussian interval `mean +/- z * std` and a
  caveat string. The interval is nominal: nothing here measures its coverage, so it
  must never be described as calibrated. `evaluate` measures empirical coverage on
  data the caller supplies.
* A model that cannot do something (categorical inputs, known noise, joint sampling)
  raises `CapabilityError` (a `NotImplementedError`). It never returns a stand-in.

Serialization stores the training data, the configuration and, where a model has
them, the fitted hyperparameters. `load` rebuilds the model and then checks a stored
prediction fingerprint, raising `SerializationError` when the reloaded model does not
reproduce the original predictions.
"""
from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal, Self

import numpy as np

UncertaintyKind = Literal["posterior", "ensemble_spread", "none"]

SCHEMA_VERSION = 1
#: Reload tolerance, relative to the spread of the training target.
FINGERPRINT_RTOL = 1e-7
_FINGERPRINT_ROWS = 8


class InvalidInputError(ValueError):
    """The arrays handed to a surrogate cannot be used (shape, NaN/inf, too few rows)."""


class CapabilityError(NotImplementedError):
    """The model does not support the requested feature; it refuses rather than fakes it."""


class SurrogateFitError(RuntimeError):
    """The model could not be fit or evaluated numerically (e.g. a singular kernel
    matrix that the jitter ladder could not repair)."""


class SerializationError(RuntimeError):
    """A payload is malformed or the reloaded model does not reproduce its predictions."""


@dataclass(frozen=True)
class Prediction:
    """A prediction with a nominal central interval.

    `std` is the predictive standard deviation (noise included where the model has a
    noise model). `lower`/`upper` are `mean -/+ z * std` with
    `z = Phi^-1((1 + coverage) / 2)`: a Gaussian plug-in interval whose nominal level
    is `coverage`. Empirical coverage is a separate, measured quantity.
    """

    mean: np.ndarray
    std: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    coverage: float
    uncertainty_kind: UncertaintyKind
    caveat: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": self.mean.tolist(), "std": self.std.tolist(),
            "lower": self.lower.tolist(), "upper": self.upper.tolist(),
            "coverage": self.coverage, "uncertainty_kind": self.uncertainty_kind,
            "caveat": self.caveat,
        }


def normal_quantile(coverage: float) -> float:
    """`z` such that a standard normal has mass `coverage` in `[-z, z]`."""
    if not 0.0 < coverage < 1.0:
        raise InvalidInputError(f"coverage must be in (0, 1), got {coverage!r}")
    from scipy.stats import norm

    return float(norm.ppf(0.5 + coverage / 2.0))


def as_matrix(X: Any, *, d: int | None = None, name: str = "X") -> np.ndarray:
    """Validate and return `X` as a finite float64 `(n, d)` matrix."""
    try:
        arr = np.asarray(X, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"{name} must be numeric: {exc}") from exc
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise InvalidInputError(f"{name} must be a non-empty 2-D array (n x d), got shape {arr.shape}")
    if d is not None and arr.shape[1] != d:
        raise InvalidInputError(f"{name} has {arr.shape[1]} columns but the model was fit on {d}")
    bad = ~np.isfinite(arr)
    if bad.any():
        r, c = np.argwhere(bad)[0]
        raise InvalidInputError(
            f"{name} contains {int(bad.sum())} non-finite value(s) (first at row {int(r)}, "
            f"column {int(c)}); remove or measure those cells - surrogates never impute"
        )
    return arr


def as_target(y: Any, n: int, *, name: str = "y") -> np.ndarray:
    """Validate and return `y` as a finite float64 vector of length `n`."""
    try:
        arr = np.asarray(y, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as exc:
        raise InvalidInputError(f"{name} must be numeric: {exc}") from exc
    if arr.shape[0] != n:
        raise InvalidInputError(f"{name} has {arr.shape[0]} rows but X has {n}")
    bad = ~np.isfinite(arr)
    if bad.any():
        raise InvalidInputError(
            f"{name} contains {int(bad.sum())} non-finite value(s) (first at row "
            f"{int(np.argwhere(bad)[0][0])}); surrogates never impute a target"
        )
    return arr


def regression_metrics(
    y: np.ndarray, mean: np.ndarray, std: np.ndarray | None, *, coverage: float = 0.9
) -> dict[str, Any]:
    """Held-out scores for a predictive mean and (optionally) standard deviation.

    * `rmse`, `mae`: point error in target units.
    * `spearman`: rank correlation; `None` when either side is constant.
    * `nlpd`: mean negative log predictive density of the Gaussian `N(mean, std^2)`,
      `0.5 * log(2 pi std^2) + (y - mean)^2 / (2 std^2)` (nats; lower is better).
    * `coverage`: fraction of `y` inside `mean +/- z * std` at the nominal level.
    * `interval_width`: mean of `2 z std`.
    * `interval_score`: Gneiting-Raftery score
      `width + (2 / alpha) * (lower - y)_+ + (2 / alpha) * (y - upper)_+`, `alpha = 1 - coverage`.

    With `std=None` only the point metrics are computed and the rest are `None`.
    A zero `std` is floored at `1e-9 * max(spread(y), 1e-300)` for the NLPD only and
    counted in `n_zero_std`, so a model that claims certainty and is wrong is charged
    a very large (finite) NLPD.
    """
    y = np.asarray(y, float).reshape(-1)
    mean = np.asarray(mean, float).reshape(-1)
    err = y - mean
    out: dict[str, Any] = {
        "n": int(y.size),
        "rmse": float(np.sqrt(np.mean(err**2))),
        "mae": float(np.mean(np.abs(err))),
        "spearman": None, "nlpd": None, "nlpd_se": None, "coverage": None,
        "coverage_nominal": float(coverage), "coverage_error": None,
        "interval_width": None, "interval_score": None, "n_zero_std": None,
    }
    if y.size >= 3 and np.ptp(y) > 0 and np.ptp(mean) > 0:
        from scipy.stats import spearmanr

        rho = float(spearmanr(mean, y).statistic)
        out["spearman"] = rho if math.isfinite(rho) else None
    if std is None:
        return out
    std = np.asarray(std, float).reshape(-1)
    scale = float(np.std(y)) if np.std(y) > 0 else 1.0
    floor = 1e-9 * max(scale, 1e-300)
    s = np.maximum(std, floor)
    point_nlpd = 0.5 * np.log(2.0 * np.pi * s**2) + err**2 / (2.0 * s**2)
    z = normal_quantile(coverage)
    lower, upper = mean - z * std, mean + z * std
    alpha = 1.0 - coverage
    score = (upper - lower) + (2.0 / alpha) * np.maximum(lower - y, 0.0) + (2.0 / alpha) * np.maximum(y - upper, 0.0)
    cov = float(np.mean((y >= lower) & (y <= upper)))
    out.update(
        nlpd=float(np.mean(point_nlpd)),
        nlpd_se=float(np.std(point_nlpd, ddof=1) / np.sqrt(y.size)) if y.size > 1 else None,
        coverage=cov,
        coverage_error=abs(cov - coverage),
        interval_width=float(np.mean(upper - lower)),
        interval_score=float(np.mean(score)),
        n_zero_std=int(np.sum(std <= floor)),
    )
    return out


class SurrogateModel(ABC):
    """Base class for every surrogate. Subclasses implement `_fit`, `_predict`,
    `_config`, and optionally `_sample`, `_state`, `_restore`."""

    #: Registry name; also written into serialized payloads.
    name: ClassVar[str] = ""
    #: Integer-coded categorical columns (`cat_dims`) are accepted.
    supports_categorical: ClassVar[bool] = False
    #: A known observation-noise variance (`noise`) is accepted.
    supports_known_noise: ClassVar[bool] = False
    #: `sample` draws joint samples of the latent function.
    supports_sampling: ClassVar[bool] = False
    uncertainty_kind: ClassVar[UncertaintyKind] = "none"
    #: How `update` works: every model here refits from scratch on the pooled data.
    update_kind: ClassVar[Literal["refit", "incremental"]] = "refit"
    #: Ordering used only to break statistical ties in model selection (lower = simpler).
    complexity: ClassVar[int] = 50
    #: Caveat attached to every `Prediction`.
    caveat: ClassVar[str] = ""
    #: Minimum number of training rows.
    min_rows: ClassVar[int] = 2

    def __init__(self) -> None:
        self._X: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._bounds: np.ndarray | None = None
        self._bounds_source: str = "unset"
        self._noise: float | np.ndarray | None = None
        self._cat_dims: list[int] = []
        self.fit_info: dict[str, Any] = {}

    # ------------------------------------------------------------------ fit
    def fit(
        self, X: Any, y: Any, *, bounds: Any = None, noise: Any = None, cat_dims: Any = None
    ) -> Self:
        """Fit on `(X, y)`.

        `bounds` is a `(2, d)` array `[lower_row, upper_row]` of the design box used
        for input scaling. When omitted, the training-data envelope is used and
        `fit_info["bounds_source"]` records `"data_envelope"` (predictions outside the
        envelope are then extrapolation in scaled units too).
        `noise` is a known observation-noise VARIANCE in target units: a scalar or a
        length-`n` vector. `cat_dims` lists the integer-coded categorical columns.
        """
        Xa = as_matrix(X)
        ya = as_target(y, Xa.shape[0])
        n, d = Xa.shape
        if n < self.min_rows:
            raise InvalidInputError(
                f"{type(self).__name__} needs at least {self.min_rows} training rows, got {n}"
            )
        cats = sorted({int(i) for i in cat_dims}) if cat_dims is not None and len(cat_dims) else []
        if cats:
            if not self.supports_categorical:
                raise CapabilityError(
                    f"{type(self).__name__} does not support categorical columns (cat_dims={cats}); "
                    "use a model with supports_categorical=True (e.g. 'gp') or one-hot encode upstream"
                )
            if cats[0] < 0 or cats[-1] >= d:
                raise InvalidInputError(f"cat_dims {cats} out of range for d={d}")
            codes = Xa[:, cats]
            if not np.array_equal(codes, np.round(codes)) or (codes < 0).any():
                raise InvalidInputError("categorical columns must hold non-negative integer level codes")
        noise_val: float | np.ndarray | None = None
        if noise is not None:
            if not self.supports_known_noise:
                raise CapabilityError(
                    f"{type(self).__name__} cannot use a known noise variance; "
                    "use a model with supports_known_noise=True (e.g. 'gp')"
                )
            arr = np.asarray(noise, dtype=np.float64)
            if arr.ndim > 1 or (arr.ndim == 1 and arr.shape[0] != n):
                raise InvalidInputError("noise must be a scalar or a length-n vector of variances")
            if not np.isfinite(arr).all() or (arr < 0).any():
                raise InvalidInputError("noise variances must be finite and non-negative")
            noise_val = float(arr) if arr.ndim == 0 else arr.copy()
        if bounds is None:
            box = np.vstack([Xa.min(axis=0), Xa.max(axis=0)])
            source = "data_envelope"
        else:
            box = np.asarray(bounds, dtype=np.float64)
            if box.shape != (2, d):
                raise InvalidInputError(f"bounds must have shape (2, {d}) = [lower_row, upper_row], got {box.shape}")
            if not np.isfinite(box).all():
                raise InvalidInputError("bounds must be finite")
            source = "caller"
        lo, hi = np.minimum(box[0], box[1]), np.maximum(box[0], box[1])
        # A zero-width dimension would divide by zero in input scaling; widen it by a
        # relative epsilon (same guard as kalos.core.surrogate.sanitize_bounds).
        flat = hi - lo <= 0.0
        hi = np.where(flat, lo + 1e-6 * np.maximum(np.abs(lo), 1.0), hi)
        self._X, self._y = Xa.copy(), ya.copy()
        self._bounds, self._bounds_source = np.vstack([lo, hi]), source
        self._noise, self._cat_dims = noise_val, cats
        self.fit_info = {"n": n, "d": d, "bounds_source": source, "constant_target": bool(np.ptp(ya) == 0.0)}
        self._fit()
        return self

    @abstractmethod
    def _fit(self) -> None:
        """Train on `self._X`, `self._y` (already validated)."""

    @abstractmethod
    def _predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return `(mean, predictive std)` for validated `X`."""

    @abstractmethod
    def _config(self) -> dict[str, Any]:
        """JSON-safe constructor keyword arguments."""

    def _state(self) -> dict[str, Any]:
        """JSON-safe fitted state (hyperparameters). Empty = `load` refits deterministically."""
        return {}

    def _restore(self, state: dict[str, Any]) -> None:
        """Rebuild the fitted model from the training data and `state`."""
        self._fit()

    def _sample(self, X: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        raise CapabilityError(
            f"{type(self).__name__} cannot draw joint function samples "
            f"(uncertainty_kind={self.uncertainty_kind!r}); use a model with supports_sampling=True"
        )

    # -------------------------------------------------------------- helpers
    @property
    def is_fitted(self) -> bool:
        return self._X is not None

    def _require_fit(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self._X is None or self._y is None or self._bounds is None:
            raise SurrogateFitError(f"{type(self).__name__} is not fitted; call fit(X, y) first")
        return self._X, self._y, self._bounds

    def _scaled(self, X: np.ndarray) -> np.ndarray:
        """Inputs mapped to the unit box defined by the fit bounds."""
        _, _, box = self._require_fit()
        return (X - box[0]) / (box[1] - box[0])

    # ------------------------------------------------------------- predict
    def predict(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """`(mean, std)` in target units; see the class docstring for what `std` is."""
        Xtr, _, _ = self._require_fit()
        Xa = as_matrix(X, d=Xtr.shape[1])
        mean, std = self._predict(Xa)
        mean = np.asarray(mean, float).reshape(-1)
        std = np.asarray(std, float).reshape(-1)
        if not (np.isfinite(mean).all() and np.isfinite(std).all()):
            raise SurrogateFitError(f"{type(self).__name__} produced a non-finite prediction")
        return mean, np.maximum(std, 0.0)

    def posterior(self, X: Any, coverage: float = 0.9) -> Prediction:
        """Mean, std and the nominal central Gaussian interval at level `coverage`."""
        if self.uncertainty_kind == "none":
            raise CapabilityError(f"{type(self).__name__} has no uncertainty estimate; no interval is returned")
        z = normal_quantile(coverage)
        mean, std = self.predict(X)
        return Prediction(
            mean=mean, std=std, lower=mean - z * std, upper=mean + z * std,
            coverage=float(coverage), uncertainty_kind=self.uncertainty_kind, caveat=self.caveat,
        )

    def sample(self, X: Any, n_samples: int, seed: int) -> np.ndarray:
        """Joint samples of the latent function at `X`, shape `(n_samples, n)`.

        Observation noise is NOT added: these are draws of the function, which is
        what Thompson sampling needs. Deterministic in `seed`; no global RNG is touched.
        """
        Xtr, _, _ = self._require_fit()
        Xa = as_matrix(X, d=Xtr.shape[1])
        if int(n_samples) < 1:
            raise InvalidInputError("n_samples must be >= 1")
        out = self._sample(Xa, int(n_samples), np.random.default_rng(int(seed)))
        return np.asarray(out, float).reshape(int(n_samples), Xa.shape[0])

    def update(self, X_new: Any, y_new: Any, *, noise_new: Any = None) -> Self:
        """Add observations and refit from scratch on the pooled data (`update_kind="refit"`).

        No model here does a true incremental (rank-one) update; the cost is one full
        fit. Bounds and `cat_dims` are kept; data-envelope bounds are recomputed.
        """
        Xtr, ytr, box = self._require_fit()
        Xn = as_matrix(X_new, d=Xtr.shape[1], name="X_new")
        yn = as_target(y_new, Xn.shape[0], name="y_new")
        noise: Any = self._noise
        if isinstance(self._noise, np.ndarray):
            if noise_new is None:
                raise InvalidInputError(
                    "the model was fit with per-point noise variances; pass noise_new for the new rows"
                )
            noise = np.concatenate([self._noise, np.broadcast_to(np.asarray(noise_new, float), (Xn.shape[0],))])
        elif noise_new is not None:
            raise InvalidInputError("noise_new is only valid when the model was fit with per-point noise")
        return self.fit(
            np.vstack([Xtr, Xn]), np.concatenate([ytr, yn]),
            bounds=box if self._bounds_source == "caller" else None,
            noise=noise, cat_dims=self._cat_dims or None,
        )

    def evaluate(self, X: Any, y: Any, *, coverage: float = 0.9) -> dict[str, Any]:
        """Score predictions against observed `(X, y)`; see `regression_metrics`."""
        mean, std = self.predict(X)
        ya = as_target(y, mean.shape[0])
        out = regression_metrics(ya, mean, None if self.uncertainty_kind == "none" else std, coverage=coverage)
        out["uncertainty_kind"] = self.uncertainty_kind
        return out

    # ------------------------------------------------------- serialization
    def serialize(self) -> dict[str, Any]:
        """JSON-safe payload: training data, config, fitted state, prediction fingerprint."""
        X, y, box = self._require_fit()
        k = min(_FINGERPRINT_ROWS, X.shape[0])
        mean, std = self.predict(X[:k])
        noise: Any = self._noise.tolist() if isinstance(self._noise, np.ndarray) else self._noise
        return {
            "schema": SCHEMA_VERSION,
            "model": self.name,
            "config": self._config(),
            "train": {
                "X": X.tolist(), "y": y.tolist(), "bounds": box.tolist(),
                "bounds_source": self._bounds_source, "noise": noise, "cat_dims": list(self._cat_dims),
            },
            "state": self._state(),
            "fit_info": _json_safe(self.fit_info),
            "fingerprint": {"rows": k, "mean": mean.tolist(), "std": std.tolist()},
        }

    @classmethod
    def load(cls, payload: dict[str, Any]) -> Self:
        """Rebuild a fitted model from `serialize()` output and verify its predictions."""
        try:
            if payload["schema"] != SCHEMA_VERSION:
                raise SerializationError(f"unsupported surrogate payload schema {payload['schema']!r}")
            if payload["model"] != cls.name:
                raise SerializationError(f"payload is for model {payload['model']!r}, not {cls.name!r}")
            train = payload["train"]
            model = cls(**payload["config"])
            model._X = as_matrix(train["X"])
            model._y = as_target(train["y"], model._X.shape[0])
            model._bounds = np.asarray(train["bounds"], float)
            model._bounds_source = str(train["bounds_source"])
            noise = train["noise"]
            model._noise = np.asarray(noise, float) if isinstance(noise, list) else noise
            model._cat_dims = [int(i) for i in train["cat_dims"]]
            model.fit_info = dict(payload.get("fit_info", {}))
            state, fp = payload["state"], payload["fingerprint"]
        except (KeyError, TypeError) as exc:
            raise SerializationError(f"malformed surrogate payload: {exc!r}") from exc
        model._restore(state)
        k = int(fp["rows"])
        mean, std = model.predict(model._X[:k])
        scale = max(float(np.std(model._y)), 1e-12)
        dev = max(
            float(np.max(np.abs(mean - np.asarray(fp["mean"], float)), initial=0.0)),
            float(np.max(np.abs(std - np.asarray(fp["std"], float)), initial=0.0)),
        )
        if dev > FINGERPRINT_RTOL * scale + 1e-10:
            raise SerializationError(
                f"reloaded {cls.name!r} deviates from its stored predictions by {dev:.3e} "
                "(library version drift?); refit from the training data instead of trusting this payload"
            )
        return model


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    if isinstance(obj, str | int | float | bool) or obj is None:
        return obj
    return repr(obj)


__all__ = [
    "CapabilityError", "InvalidInputError", "Prediction", "SerializationError",
    "SurrogateFitError", "SurrogateModel", "UncertaintyKind", "normal_quantile", "regression_metrics",
]
