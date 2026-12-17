"""Conformal prediction intervals with an explicit statement of the guarantee.

Built on ``kalos.core.conformal`` (the finite-sample order statistic and the
normalised scores are reused, not re-implemented). Three constructions:

split conformal        ``mu(x) +/- q``, ``q`` = k-th smallest ``|y_i - mu_i|`` on a
                       calibration set the model was NOT fitted on,
                       ``k = ceil((n + 1)(1 - alpha))``.
normalised conformal   ``mu(x) +/- q * sigma(x)``, ``q`` = k-th smallest
                       ``|y_i - mu_i| / sigma_i`` (Lei et al. 2018; Papadopoulos 2008).
CV+ / jackknife+       Barber, Candes, Ramdas & Tibshirani (2021): intervals from
                       out-of-fold residuals and the fold models' predictions.

WHAT IS GUARANTEED. If calibration and test points are exchangeable (for
example i.i.d. from one distribution), split and normalised conformal cover a
new point with probability >= 1 - alpha, MARGINALLY (averaged over the
calibration draw and the test point, not conditional on x); CV+/jackknife+
guarantee >= 1 - 2*alpha. NOTHING is guaranteed when the test point is chosen
by looking at the model - which is exactly what Bayesian optimization does when
it proposes the next run. Every result therefore carries ``guarantee``:

``"marginal_exchangeable"``   only when the caller passes ``exchangeable=True``,
                              asserting that assumption for their data;
``"none_adaptive_sampling"``  otherwise (the default), with caveat text.

The library cannot verify exchangeability; the flag records who asserted it.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kalos.core.conformal import (
    finite_sample_rank,
    min_n_for_alpha,
    normalized_conformal_quantile,
    normalized_scores,
)

from .metrics import as_1d
from .validation import FitPredict, Split

GUARANTEE_EXCHANGEABLE = "marginal_exchangeable"
GUARANTEE_NONE = "none_adaptive_sampling"

CAVEAT_NONE = (
    "No formal coverage guarantee is claimed. Conformal coverage requires the calibration and "
    "test points to be exchangeable; points proposed by an optimizer (Bayesian optimization, "
    "any sequential or adaptive design) are selected using the model and are not exchangeable "
    "with past runs. Treat the stated level as nominal and check measured coverage."
)
CAVEAT_EXCHANGEABLE = (
    "Marginal coverage >= {level:.0%} holds on average over calibration sets and test points, "
    "PROVIDED calibration and test points are exchangeable, as the caller asserted. It is not "
    "conditional on x and does not extend to points chosen adaptively."
)


@dataclass
class ConformalResult:
    """Intervals plus the provenance of their guarantee.

    ``available`` is False when the calibration set is too small for the level
    (``lower`` / ``upper`` are then None and ``reason`` says how many points
    are needed); no infinite or guessed half-width is ever returned.
    ``guaranteed_coverage`` is the level the theory gives under
    exchangeability, or None when no guarantee is claimed.
    """

    method: str
    alpha: float
    available: bool
    lower: np.ndarray | None
    upper: np.ndarray | None
    q: float | None
    n_calibration: int
    guarantee: str
    guaranteed_coverage: float | None
    caveat: str
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "method": self.method, "alpha": self.alpha, "available": self.available,
            "lower": None if self.lower is None else self.lower.tolist(),
            "upper": None if self.upper is None else self.upper.tolist(),
            "q": self.q, "n_calibration": self.n_calibration, "guarantee": self.guarantee,
            "guaranteed_coverage": self.guaranteed_coverage, "caveat": self.caveat, "reason": self.reason,
        }


def _guarantee(exchangeable: bool, level: float) -> tuple[str, float | None, str]:
    if exchangeable:
        return GUARANTEE_EXCHANGEABLE, level, CAVEAT_EXCHANGEABLE.format(level=level)
    return GUARANTEE_NONE, None, CAVEAT_NONE


def _unavailable(method: str, alpha: float, n: int, exchangeable: bool, reason: str) -> ConformalResult:
    g, _, caveat = _guarantee(exchangeable, 1 - alpha)
    return ConformalResult(method, alpha, False, None, None, None, n, g, None, caveat, reason)


def split_conformal_intervals(
    y_cal: ArrayLike, mean_cal: ArrayLike, mean_test: ArrayLike, *, alpha: float = 0.1,
    exchangeable: bool = False,
) -> ConformalResult:
    """Split conformal: ``mean_test +/- q`` with ``q`` the
    ``ceil((n + 1)(1 - alpha))``-th smallest ``|y_cal - mean_cal|``.

    ``mean_cal`` must come from a model that did not train on the calibration
    rows. One half-width for every point: valid on average, but too wide where
    the model is accurate and too narrow where it is not.
    """
    yc, mc, mt = as_1d("y_cal", y_cal), as_1d("mean_cal", mean_cal), as_1d("mean_test", mean_test)
    if yc.size != mc.size:
        raise ValueError(f"y_cal has {yc.size} values but mean_cal has {mc.size}")
    qd = normalized_conformal_quantile(np.abs(yc - mc), alpha)
    if not qd["available"]:
        return _unavailable("split_conformal", alpha, int(yc.size), exchangeable, str(qd["reason"]))
    q = float(qd["q"])
    g, level, caveat = _guarantee(exchangeable, 1 - alpha)
    return ConformalResult("split_conformal", alpha, True, mt - q, mt + q, q, int(yc.size), g, level, caveat)


def normalized_conformal_intervals(
    y_cal: ArrayLike, mean_cal: ArrayLike, std_cal: ArrayLike, mean_test: ArrayLike, std_test: ArrayLike,
    *, alpha: float = 0.1, exchangeable: bool = False,
) -> ConformalResult:
    """Normalised (sd-scaled) conformal: ``mean_test +/- q * std_test`` with
    ``q`` the ``ceil((n + 1)(1 - alpha))``-th smallest ``|y - mu| / sigma`` on
    the calibration set.

    The sd only shapes the band; under exchangeability coverage holds for any
    positive sd. A degenerate calibration sd (non-positive, or ~0 relative to
    the median) makes the result unavailable with the core's reason - points
    are never dropped to make the quantile computable.
    """
    mt, st = as_1d("mean_test", mean_test), as_1d("std_test", std_test)
    if mt.size != st.size:
        raise ValueError(f"mean_test has {mt.size} values but std_test has {st.size}")
    if (st <= 0).any():
        raise ValueError("std_test must be strictly positive")
    sc = normalized_scores(y_cal, mean_cal, std_cal)
    n = int(sc["n"])
    if not sc["ok"]:
        return _unavailable("normalized_conformal", alpha, n, exchangeable, str(sc["reason"]))
    qd = normalized_conformal_quantile(sc["scores"], alpha)
    if not qd["available"]:
        return _unavailable("normalized_conformal", alpha, n, exchangeable, str(qd["reason"]))
    q = float(qd["q"])
    g, level, caveat = _guarantee(exchangeable, 1 - alpha)
    return ConformalResult("normalized_conformal", alpha, True, mt - q * st, mt + q * st, q, n, g, level, caveat)


def cv_plus_intervals(
    fit_predict: FitPredict, X: ArrayLike, y: ArrayLike, X_test: ArrayLike, splits: Sequence[Split],
    *, alpha: float = 0.1, exchangeable: bool = False,
) -> ConformalResult:
    """CV+ intervals (Barber et al. 2021, eq. 10-11).

    ``splits`` must partition the rows (every row tested exactly once). With
    ``mu_-k`` the model fitted without fold ``k``, ``k(i)`` the fold of row
    ``i`` and ``R_i = |y_i - mu_-k(i)(x_i)|``::

        lower(x) = the floor(alpha (n + 1))-th smallest of  { mu_-k(i)(x) - R_i }
        upper(x) = the ceil((1 - alpha)(n + 1))-th smallest of { mu_-k(i)(x) + R_i }

    Under exchangeability coverage is >= 1 - 2*alpha - sqrt(2 / n)-order terms
    for K-fold and >= 1 - 2*alpha for jackknife+ (leave-one-out); the level
    recorded in ``guaranteed_coverage`` is 1 - 2*alpha. In practice coverage is
    usually near 1 - alpha. Only the mean returned by ``fit_predict`` is used.
    Costs one fit per fold. Unavailable when n is too small for the ranks.
    """
    Xa, Xt = np.asarray(X, dtype=float), np.asarray(X_test, dtype=float)
    ya = as_1d("y", y)
    if Xa.ndim != 2 or Xt.ndim != 2 or Xa.shape[1] != Xt.shape[1]:
        raise ValueError("X and X_test must be 2-D with the same number of columns")
    n = int(ya.size)
    if Xa.shape[0] != n:
        raise ValueError(f"X has {Xa.shape[0]} rows but y has {n}")
    tested = np.concatenate([np.asarray(te, dtype=int) for _, te in splits]) if len(splits) else np.array([], int)
    if tested.size != n or not np.array_equal(np.sort(tested), np.arange(n)):
        raise ValueError("CV+ needs splits that test every row exactly once (a partition)")
    if not 0.0 < alpha < 0.5:
        raise ValueError("CV+ needs 0 < alpha < 0.5: its coverage level 1 - 2*alpha is not positive otherwise")
    for k, (tr, te) in enumerate(splits):
        tra = np.asarray(tr, dtype=int)
        if tra.size and (tra.min() < 0 or tra.max() >= n):
            raise ValueError(f"fold {k}: a training index is outside 0..{n - 1}")
        if np.intersect1d(tra, np.asarray(te, dtype=int)).size:
            raise ValueError(f"fold {k}: a row is in both the training and the test part; CV+ residuals "
                             "must come from a model that did not see the row")
    k_hi = finite_sample_rank(n, alpha)
    k_lo = math.floor(alpha * (n + 1) + 1e-9)
    method = "jackknife_plus" if len(splits) == n else "cv_plus"
    if k_hi > n or k_lo < 1:
        return _unavailable(method, alpha, n, exchangeable,
                            f"{n} rows cannot support a {1 - alpha:.0%} CV+ interval; at least "
                            f"{min_n_for_alpha(alpha)} are needed")
    lo_terms = np.empty((n, Xt.shape[0]))
    hi_terms = np.empty((n, Xt.shape[0]))
    for k, (tr, te) in enumerate(splits):
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        mean, _ = fit_predict(Xa[tr], ya[tr], np.vstack([Xa[te], Xt]))
        m = np.asarray(mean, dtype=float).reshape(-1)
        if m.size != te.size + Xt.shape[0] or not np.isfinite(m).all():
            raise ValueError(f"fold {k}: fit_predict returned missing or non-finite means")
        resid = np.abs(ya[te] - m[:te.size])
        lo_terms[te] = m[te.size:][None, :] - resid[:, None]
        hi_terms[te] = m[te.size:][None, :] + resid[:, None]
    lower = np.sort(lo_terms, axis=0)[k_lo - 1]
    upper = np.sort(hi_terms, axis=0)[k_hi - 1]
    g, level, caveat = _guarantee(exchangeable, 1 - 2 * alpha)
    return ConformalResult(method, alpha, True, lower, np.maximum(upper, lower), None, n, g, level, caveat)


def jackknife_plus_intervals(
    fit_predict: FitPredict, X: ArrayLike, y: ArrayLike, X_test: ArrayLike,
    *, alpha: float = 0.1, exchangeable: bool = False,
) -> ConformalResult:
    """Jackknife+ = CV+ with leave-one-out splits (n fits)."""
    n = int(as_1d("y", y).size)
    idx = np.arange(n)
    splits = [(np.delete(idx, i), idx[i:i + 1]) for i in range(n)]
    return cv_plus_intervals(fit_predict, X, y, X_test, splits, alpha=alpha, exchangeable=exchangeable)


__all__ = [
    "CAVEAT_EXCHANGEABLE", "CAVEAT_NONE", "GUARANTEE_EXCHANGEABLE", "GUARANTEE_NONE", "ConformalResult",
    "cv_plus_intervals", "jackknife_plus_intervals", "normalized_conformal_intervals",
    "split_conformal_intervals",
]
