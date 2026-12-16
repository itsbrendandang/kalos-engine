"""Uncertainty metrics on plain arrays (numpy/scipy only, no torch).

Every function validates its inputs (same length, finite, positive sd) and
raises ``ValueError`` with the offending argument named. Nothing is imputed or
dropped silently. Formulas are stated in each docstring.

Notation: observations ``y_i``, predictive mean ``mu_i``, predictive standard
deviation ``sigma_i`` (of a NEW MEASUREMENT, i.e. including observation noise),
interval ``[l_i, u_i]`` at nominal coverage ``1 - alpha``.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm

DEFAULT_LEVELS: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def as_1d(name: str, x: ArrayLike, *, finite: bool = True) -> np.ndarray:
    """``x`` as a 1-D float64 array; raise ``ValueError`` naming ``name`` if it
    cannot be converted or (``finite=True``) holds NaN/inf."""
    try:
        a = np.asarray(x, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} is not numeric: {exc}") from exc
    if a.ndim == 2 and 1 in a.shape:
        a = a.reshape(-1)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if finite and not np.isfinite(a).all():
        bad = np.flatnonzero(~np.isfinite(a))
        raise ValueError(f"{name} has {bad.size} non-finite value(s), first at index {int(bad[0])}")
    return a


def _same_length(**arrays: np.ndarray) -> int:
    sizes = {k: int(v.size) for k, v in arrays.items()}
    if len(set(sizes.values())) != 1:
        raise ValueError(f"length mismatch: {sizes}")
    n = next(iter(sizes.values()))
    if n == 0:
        raise ValueError(f"empty input: {', '.join(sizes)} have no elements")
    return n


def _check_level(name: str, v: float) -> float:
    v = float(v)
    if not 0.0 < v < 1.0:
        raise ValueError(f"{name} must lie strictly between 0 and 1, got {v}")
    return v


def _interval_arrays(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ya, lo, hi = as_1d("y", y), as_1d("lower", lower), as_1d("upper", upper)
    _same_length(y=ya, lower=lo, upper=hi)
    if (lo > hi).any():
        i = int(np.flatnonzero(lo > hi)[0])
        raise ValueError(f"lower > upper at index {i} ({lo[i]} > {hi[i]})")
    return ya, lo, hi


def _gaussian_arrays(y: ArrayLike, mean: ArrayLike, std: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ya, mu, sd = as_1d("y", y), as_1d("mean", mean), as_1d("std", std)
    _same_length(y=ya, mean=mu, std=sd)
    if (sd <= 0).any():
        i = int(np.flatnonzero(sd <= 0)[0])
        raise ValueError(f"std must be strictly positive; std[{i}] = {sd[i]}")
    return ya, mu, sd


def wilson_interval(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion ``k / n``.

    With ``p = k/n`` and ``z = Phi^-1(1 - (1 - confidence)/2)``::

        centre = (p + z^2 / 2n) / (1 + z^2 / n)
        half   = z * sqrt(p(1-p)/n + z^2 / 4n^2) / (1 + z^2 / n)

    Returned as ``(centre - half, centre + half)`` clipped to [0, 1]. Assumes
    the ``n`` trials are independent; for correlated hits (several proposals of
    one fit, grouped folds) it is too narrow and a cluster bootstrap is needed.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= k <= n:
        raise ValueError(f"k must satisfy 0 <= k <= n, got k={k}, n={n}")
    z = float(norm.ppf(0.5 + _check_level("confidence", confidence) / 2.0))
    p = k / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / denom
    return max(0.0, float(centre - half)), min(1.0, float(centre + half))


def empirical_coverage(y: ArrayLike, lower: ArrayLike, upper: ArrayLike) -> float:
    """Fraction of observations inside their interval (closed):
    ``(1/n) * sum 1[l_i <= y_i <= u_i]``."""
    ya, lo, hi = _interval_arrays(y, lower, upper)
    return float(np.mean((ya >= lo) & (ya <= hi)))


def coverage_with_ci(
    y: ArrayLike, lower: ArrayLike, upper: ArrayLike, *, confidence: float = 0.95,
) -> dict[str, Any]:
    """Empirical coverage with its Wilson interval:
    ``{"coverage", "n", "hits", "ci_low", "ci_high", "confidence"}``.

    A nominal level is "consistent with the data" when it lies inside
    ``[ci_low, ci_high]``; that is a statement about sampling error under
    independent points, not a guarantee.
    """
    ya, lo, hi = _interval_arrays(y, lower, upper)
    hits = int(np.sum((ya >= lo) & (ya <= hi)))
    n = int(ya.size)
    ci = wilson_interval(hits, n, confidence)
    return {"coverage": hits / n, "n": n, "hits": hits, "ci_low": ci[0], "ci_high": ci[1],
            "confidence": float(confidence)}


def mean_interval_width(lower: ArrayLike, upper: ArrayLike) -> float:
    """Mean width ``(1/n) * sum (u_i - l_i)`` in the target's units."""
    lo, hi = as_1d("lower", lower), as_1d("upper", upper)
    _same_length(lower=lo, upper=hi)
    if (lo > hi).any():
        raise ValueError("lower > upper for at least one interval")
    return float(np.mean(hi - lo))


def interval_score(y: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float) -> float:
    """Mean interval (Winkler) score of a central ``1 - alpha`` interval
    (Gneiting & Raftery 2007, eq. 43); lower is better, proper for the
    ``alpha/2`` and ``1 - alpha/2`` quantiles::

        S_i = (u_i - l_i) + (2/alpha) (l_i - y_i)_+ + (2/alpha) (y_i - u_i)_+
    """
    a = _check_level("alpha", alpha)
    ya, lo, hi = _interval_arrays(y, lower, upper)
    s = (hi - lo) + (2.0 / a) * np.clip(lo - ya, 0, None) + (2.0 / a) * np.clip(ya - hi, 0, None)
    return float(np.mean(s))


def gaussian_nll(y: ArrayLike, mean: ArrayLike, std: ArrayLike) -> float:
    """Mean negative log predictive density under ``N(mu_i, sigma_i^2)``::

        NLL = (1/n) * sum [ 0.5 log(2 pi sigma_i^2) + (y_i - mu_i)^2 / (2 sigma_i^2) ]

    In nats; depends on the target's units (adding log c when y is scaled by c).
    """
    ya, mu, sd = _gaussian_arrays(y, mean, std)
    return float(np.mean(0.5 * np.log(2 * np.pi * sd * sd) + (ya - mu) ** 2 / (2 * sd * sd)))


def gaussian_interval(mean: ArrayLike, std: ArrayLike, coverage: float = 0.9) -> tuple[np.ndarray, np.ndarray]:
    """Central Gaussian interval ``mu +/- z * sigma``, ``z = Phi^-1((1 + coverage)/2)``.
    Its coverage is nominal only if the predictive distribution really is
    ``N(mu, sigma^2)``; measure it, do not assume it."""
    mu, sd = as_1d("mean", mean), as_1d("std", std)
    _same_length(mean=mu, std=sd)
    if (sd <= 0).any():
        raise ValueError("std must be strictly positive")
    z = float(norm.ppf(0.5 + _check_level("coverage", coverage) / 2.0))
    return mu - z * sd, mu + z * sd


def pit_values(y: ArrayLike, mean: ArrayLike, std: ArrayLike) -> np.ndarray:
    """Probability integral transform ``u_i = Phi((y_i - mu_i) / sigma_i)``.
    Uniform on [0, 1] iff the Gaussian predictive distributions are calibrated."""
    ya, mu, sd = _gaussian_arrays(y, mean, std)
    return np.asarray(norm.cdf((ya - mu) / sd), dtype=float)


def calibration_curve(
    y: ArrayLike, mean: ArrayLike, std: ArrayLike,
    levels: ArrayLike = DEFAULT_LEVELS, *, confidence: float = 0.95,
) -> dict[str, Any]:
    """Nominal vs empirical coverage of central Gaussian intervals.

    For each nominal level ``p`` the empirical coverage is the fraction of
    points with ``|y_i - mu_i| / sigma_i <= Phi^-1((1 + p)/2)``. Returns lists
    ``nominal``, ``empirical``, ``ci_low``, ``ci_high`` (Wilson, per level; the
    levels share the same points, so the intervals are not independent) and ``n``.
    """
    ya, mu, sd = _gaussian_arrays(y, mean, std)
    lv = as_1d("levels", levels)
    if lv.size == 0 or ((lv <= 0) | (lv >= 1)).any():
        raise ValueError("levels must be a non-empty set of values strictly between 0 and 1")
    z = np.abs(ya - mu) / sd
    n = int(z.size)
    emp, lo, hi = [], [], []
    for p in lv:
        k = int(np.sum(z <= norm.ppf(0.5 + p / 2.0)))
        ci = wilson_interval(k, n, confidence)
        emp.append(k / n)
        lo.append(ci[0])
        hi.append(ci[1])
    return {"nominal": [float(p) for p in lv], "empirical": emp, "ci_low": lo, "ci_high": hi, "n": n}


def expected_calibration_error(
    y: ArrayLike, mean: ArrayLike, std: ArrayLike, levels: ArrayLike = DEFAULT_LEVELS,
) -> float:
    """Regression ECE over central-interval levels:
    ``ECE = (1/L) * sum_p |empirical_coverage(p) - p|``.

    0 for perfectly calibrated Gaussian predictions as n -> infinity; at finite
    n it is positive by sampling noise alone (see ``ece_null_quantile``).
    Symmetric: it does not say whether the model is over- or under-confident;
    read the calibration curve for the sign.
    """
    cc = calibration_curve(y, mean, std, levels)
    return float(np.mean(np.abs(np.asarray(cc["empirical"]) - np.asarray(cc["nominal"]))))


@lru_cache(maxsize=256)
def _ece_null_quantile_cached(n: int, levels: tuple[float, ...], q: float, n_sim: int, seed: int) -> float:
    rng = np.random.default_rng(seed)
    z = np.abs(rng.standard_normal((n_sim, n)))
    cuts = norm.ppf(0.5 + np.asarray(levels) / 2.0)
    emp = (z[:, :, None] <= cuts[None, None, :]).mean(axis=1)
    ece = np.abs(emp - np.asarray(levels)[None, :]).mean(axis=1)
    return float(np.quantile(ece, q))


def ece_null_quantile(
    n: int, levels: ArrayLike = DEFAULT_LEVELS, *, q: float = 0.95, n_sim: int = 2000, seed: int = 0,
) -> float:
    """The ``q`` quantile of ECE for a PERFECTLY calibrated Gaussian model
    scored on ``n`` independent points (seeded Monte Carlo, ``n_sim`` draws).

    This is the sampling-noise floor: an observed ECE below it is not evidence
    of miscalibration. Deterministic for fixed arguments.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    lv = tuple(float(v) for v in as_1d("levels", levels))
    return _ece_null_quantile_cached(int(n), lv, _check_level("q", q), int(n_sim), int(seed))


def sharpness(std: ArrayLike) -> float:
    """Mean predictive standard deviation ``(1/n) * sum sigma_i`` (target units).
    Smaller is sharper; only meaningful alongside calibration."""
    sd = as_1d("std", std)
    if sd.size == 0:
        raise ValueError("std is empty")
    if (sd < 0).any():
        raise ValueError("std must be non-negative")
    return float(np.mean(sd))


def conditional_coverage(
    y: ArrayLike, lower: ArrayLike, upper: ArrayLike, by: ArrayLike,
    *, n_bins: int = 4, confidence: float = 0.95,
) -> list[dict[str, Any]]:
    """Coverage within quantile bins of a conditioning variable ``by`` (the
    predicted sd, or any feature).

    Points are sorted by ``by`` and cut into ``n_bins`` near-equal-count bins
    (ties in ``by`` never straddle a bin edge; fewer bins are returned when
    ``by`` has too few distinct values). Each bin reports ``by_min``,
    ``by_max``, ``n``, ``coverage`` and its Wilson interval. Marginal coverage
    can be nominal while a bin is far off; this exposes it.
    """
    ya, lo, hi = _interval_arrays(y, lower, upper)
    b = as_1d("by", by)
    _same_length(y=ya, by=b)
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1")
    hit = (ya >= lo) & (ya <= hi)
    edges = np.unique(np.quantile(b, np.linspace(0, 1, n_bins + 1)[1:-1])) if n_bins > 1 else np.array([])
    bin_id = np.searchsorted(edges, b, side="left")
    out: list[dict[str, Any]] = []
    for j in np.unique(bin_id):
        m = bin_id == j
        n, k = int(m.sum()), int(hit[m].sum())
        ci = wilson_interval(k, n, confidence)
        out.append({"by_min": float(b[m].min()), "by_max": float(b[m].max()), "n": n,
                    "coverage": k / n, "ci_low": ci[0], "ci_high": ci[1]})
    return out


__all__ = [
    "DEFAULT_LEVELS", "as_1d", "calibration_curve", "conditional_coverage", "coverage_with_ci",
    "ece_null_quantile", "empirical_coverage", "expected_calibration_error", "gaussian_interval",
    "gaussian_nll", "interval_score", "mean_interval_width", "pit_values", "sharpness",
    "wilson_interval",
]
