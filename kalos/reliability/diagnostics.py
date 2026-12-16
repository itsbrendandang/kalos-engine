"""Diagnostics that explain WHY a validation result looks the way it does.

All functions take plain arrays, are deterministic given their ``seed``, and
return JSON-friendly dicts. They report; they never drop or repair data.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import ks_2samp, shapiro, spearmanr

from kalos.core.replicates import aggregate_replicates

from .metrics import as_1d

# 1 / Phi^-1(0.75): scales the MAD to the sd of a normal distribution.
MAD_TO_SIGMA = 1.4826


def _matrix(name: str, X: ArrayLike) -> np.ndarray:
    a = np.asarray(X, dtype=float)
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty 2-D array (n x d)")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} has non-finite values")
    return a


def _unique_rows(a: np.ndarray) -> np.ndarray:
    """Rows of ``a`` with exact duplicates removed, first occurrences kept in
    their original order."""
    _, first = np.unique(a, axis=0, return_index=True)
    return a[np.sort(first)]


def outlier_report(standardized_residuals: ArrayLike, *, threshold: float = 3.5, max_listed: int = 20) -> dict[str, Any]:
    """Robust outliers among leave-one-out / out-of-fold standardized residuals.

    With ``z_i = (y_i - mu_i) / sigma_i``, ``m = median(z)`` and
    ``MAD = median(|z - m|)``, the robust score is ``r_i = (z_i - m) / (1.4826 * MAD)``
    and a point is flagged when ``|r_i| > threshold`` (3.5, Iglewicz & Hoaglin).
    Median and MAD are not moved by the outliers themselves, unlike mean and sd.
    When MAD is 0 (more than half the residuals identical) nothing can be
    scored and ``available`` is False. Flagging is not deletion: an outlier may
    be the most informative run of the campaign.
    """
    z = as_1d("standardized_residuals", standardized_residuals)
    if z.size < 3:
        return {"available": False, "reason": "fewer than 3 residuals", "n": int(z.size),
                "n_flagged": 0, "fraction_flagged": float("nan"), "indices": [], "robust_z": []}
    med = float(np.median(z))
    mad = float(np.median(np.abs(z - med)))
    if mad == 0.0:
        return {"available": False, "reason": "MAD of the residuals is 0; robust z-scores are undefined",
                "n": int(z.size), "n_flagged": 0, "fraction_flagged": float("nan"), "indices": [], "robust_z": []}
    r = (z - med) / (MAD_TO_SIGMA * mad)
    idx = np.flatnonzero(np.abs(r) > threshold)
    idx = idx[np.argsort(-np.abs(r[idx]), kind="stable")]
    return {"available": True, "n": int(z.size), "threshold": float(threshold), "median": med, "mad": mad,
            "n_flagged": int(idx.size), "fraction_flagged": float(idx.size / z.size),
            "indices": [int(i) for i in idx[:max_listed]], "robust_z": [float(r[i]) for i in idx[:max_listed]]}


def residual_analysis(y: ArrayLike, mean: ArrayLike, std: ArrayLike) -> dict[str, Any]:
    """Bias, heteroscedasticity and normality of held-out residuals.

    * bias: mean residual ``mean(y - mu)``, its standard error ``sd / sqrt(n)``
      and the t-like ratio; mean standardized residual.
    * heteroscedasticity: Spearman correlation of ``|y - mu|`` with the
      prediction ``mu`` (error growing with the predicted level) and with the
      predicted ``sigma`` (should be clearly positive if sigma is informative),
      each with its p-value.
    * normality of ``z = (y - mu) / sigma``: Shapiro-Wilk statistic and p-value
      (computed for 3 <= n <= 5000), plus sd(z) (1 if sigma is the right size;
      > 1 overconfident, < 1 underconfident).

    p-values assume independent residuals; they are descriptive, not a gate.
    """
    ya, mu, sd = as_1d("y", y), as_1d("mean", mean), as_1d("std", std)
    if not (ya.size == mu.size == sd.size):
        raise ValueError("y, mean and std must be the same length")
    if ya.size < 3:
        raise ValueError("residual analysis needs at least 3 points")
    if (sd <= 0).any():
        raise ValueError("std must be strictly positive")
    res = ya - mu
    z = res / sd
    n = int(ya.size)
    se = float(np.std(res, ddof=1) / np.sqrt(n))

    def corr(a: np.ndarray, b: np.ndarray) -> tuple[float | None, float | None]:
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            return None, None
        r = spearmanr(a, b)
        return float(r.statistic), float(r.pvalue)

    r_mu, p_mu = corr(np.abs(res), mu)
    r_sd, p_sd = corr(np.abs(res), sd)
    sw: tuple[float | None, float | None] = (None, None)
    if 3 <= n <= 5000 and np.ptp(z) > 0:
        s = shapiro(z)
        sw = (float(s.statistic), float(s.pvalue))
    return {
        "n": n,
        "bias": {"mean_residual": float(res.mean()), "standard_error": se,
                 "t_ratio": float(res.mean() / se) if se > 0 else None,
                 "mean_standardized_residual": float(z.mean())},
        "heteroscedasticity": {"spearman_abs_resid_vs_prediction": r_mu, "p_value_prediction": p_mu,
                               "spearman_abs_resid_vs_std": r_sd, "p_value_std": p_sd},
        "normality": {"shapiro_w": sw[0], "shapiro_p": sw[1], "std_standardized_residual": float(np.std(z, ddof=1))},
    }


def replicate_summary(X: ArrayLike, y: ArrayLike, *, decimals: int = 6) -> dict[str, Any]:
    """Pure-error noise estimate from exact-duplicate input rows.

    Rows equal after rounding to ``decimals`` are replicates
    (``kalos.core.replicates.aggregate_replicates``). The pooled pure-error
    variance is ``sum_g (n_g - 1) s_g^2 / sum_g (n_g - 1)`` over groups with
    ``n_g >= 2``, with ``sum_g (n_g - 1)`` degrees of freedom. This is the
    noise no model of X can explain. With no replicated row ``available`` is
    False and no number is guessed.
    """
    Xa = _matrix("X", X)
    ya = as_1d("y", y)
    _, _, y_var, n_reps = aggregate_replicates(Xa, ya, decimals=decimals)
    rep = n_reps >= 2
    dof = int((n_reps[rep] - 1).sum())
    base = {"n_rows": int(ya.size), "n_unique": int(n_reps.size), "n_replicated_groups": int(rep.sum()),
            "degrees_of_freedom": dof}
    if dof == 0:
        return {**base, "available": False, "pure_error_variance": None, "pure_error_sd": None,
                "reason": "no input row is replicated; pure error cannot be estimated"}
    var = float(((n_reps[rep] - 1) * y_var[rep]).sum() / dof)
    total = float(np.var(ya, ddof=1)) if ya.size > 1 else float("nan")
    return {**base, "available": True, "pure_error_variance": var, "pure_error_sd": float(np.sqrt(var)),
            "fraction_of_total_variance": float(var / total) if total > 0 else None}


def distribution_shift(
    X_train: ArrayLike, X_new: ArrayLike, *, feature_names: Sequence[str] | None = None,
    n_splits: int = 5, seed: int = 0,
) -> dict[str, Any]:
    """Is ``X_new`` distributed like ``X_train``?

    * per feature: two-sample Kolmogorov-Smirnov statistic and p-value, with a
      Bonferroni-adjusted minimum p-value over features;
    * jointly: the cross-validated ROC AUC of a domain classifier (random
      forest, stratified ``n_splits``-fold, seeded) trained to tell training
      rows from new rows. AUC ~ 0.5 means indistinguishable; near 1 means the
      new rows are easy to recognise, so validation on the training
      distribution may not transfer. The AUC is reported as measured, so
      values below 0.5 (sampling noise) stay visible.

    Exact duplicate rows within each set are collapsed first (replicates say
    nothing more about WHERE the design sits, and a classifier can memorise
    them across folds, which inflates the AUC). ``auc`` is None (with
    ``reason``) when either set has fewer unique rows than ``n_splits``. The AUC has sampling error of order 1/sqrt(min(n)); small
    sets give noisy values.
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict

    A, B = _matrix("X_train", X_train), _matrix("X_new", X_new)
    if A.shape[1] != B.shape[1]:
        raise ValueError("X_train and X_new must have the same number of columns")
    n_rows = (int(A.shape[0]), int(B.shape[0]))
    A, B = _unique_rows(A), _unique_rows(B)
    d = A.shape[1]
    names = list(feature_names) if feature_names is not None else [f"x{j}" for j in range(d)]
    if len(names) != d:
        raise ValueError("feature_names must have one name per column")
    feats: list[dict[str, Any]] = []
    pvals: list[float] = []
    stats: list[float] = []
    for j in range(d):
        ks = ks_2samp(A[:, j], B[:, j])
        stats.append(float(ks.statistic))
        pvals.append(float(ks.pvalue))
        feats.append({"feature": names[j], "ks_statistic": stats[-1], "p_value": pvals[-1]})
    out: dict[str, Any] = {
        "n_train": n_rows[0], "n_new": n_rows[1],
        "n_train_unique": int(A.shape[0]), "n_new_unique": int(B.shape[0]), "features": feats,
        "min_p_value_bonferroni": float(min(1.0, min(pvals) * d)),
        "max_ks_statistic": float(max(stats)),
    }
    if min(A.shape[0], B.shape[0]) < n_splits:
        return {**out, "auc": None, "reason": f"fewer than {n_splits} unique rows in one set; domain classifier not run"}
    Xall = np.vstack([A, B])
    lab = np.r_[np.zeros(A.shape[0], dtype=int), np.ones(B.shape[0], dtype=int)]
    clf = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1,
                                 class_weight="balanced")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    proba = cross_val_predict(clf, Xall, lab, cv=cv, method="predict_proba")[:, 1]
    return {**out, "auc": float(roc_auc_score(lab, proba)), "classifier": "RandomForestClassifier(100)",
            "n_splits": int(n_splits), "seed": int(seed)}


def extrapolation_score(
    X_train: ArrayLike, X_query: ArrayLike, bounds: ArrayLike | None = None,
    *, nn_quantile: float = 0.95, mahalanobis_quantile: float = 0.99,
) -> dict[str, Any]:
    """How far outside the training support are the query points?

    Three views, per query point:

    * ``out_of_box``: any coordinate outside ``bounds`` (2 x d: lower row,
      upper row); when ``bounds`` is None the training min/max box is used.
      Pass the declared design box whenever there is one: the training min/max
      box shrinks with small n, and an i.i.d. point from the same distribution
      falls outside it with probability about ``1 - (1 - 2/(n + 1))^d`` (12%
      at n = 60, d = 4), which inflates the flagged fraction.
    * ``nn_ratio``: distance to the nearest training row divided by the
      ``nn_quantile`` quantile of the training rows' own nearest-neighbour
      distances, with every column scaled by the box width. A ratio > 1 means
      the point is lonelier than ``nn_quantile`` of the training rows are.
      The reference uses DISTINCT training rows (replicates would make every
      nearest-neighbour distance 0 and flag everything).
    * ``mahalanobis``: ``sqrt((x - m)^T S^+ (x - m))`` with the training mean
      and (pseudo-inverse) covariance; flagged when above the
      ``mahalanobis_quantile`` quantile of the TRAINING rows' own distances
      (an empirical cut, no chi-square assumption).

    A point is ``flagged`` when it is out of the box or its ``nn_ratio`` > 1.
    Mahalanobis is reported but does not flag by itself (it assumes one
    elliptical cloud, which a space-filling design is not). Distances lose
    contrast in high dimension; with d large relative to n treat this as a
    coarse screen.
    """
    A, Q = _matrix("X_train", X_train), _matrix("X_query", X_query)
    if A.shape[1] != Q.shape[1]:
        raise ValueError("X_train and X_query must have the same number of columns")
    if A.shape[0] < 3:
        raise ValueError("extrapolation scoring needs at least 3 training rows")
    if bounds is None:
        lo, hi = A.min(0), A.max(0)
    else:
        b = np.asarray(bounds, dtype=float)
        if b.shape != (2, A.shape[1]) or not np.isfinite(b).all() or (b[0] > b[1]).any():
            raise ValueError("bounds must be a finite (2, d) array [lower_row, upper_row] with lower <= upper")
        lo, hi = b[0], b[1]
    width = np.where(hi > lo, hi - lo, 1.0)
    out_box = ((lo > Q) | (hi < Q)).any(axis=1)
    An, Qn = (A - lo) / width, (Q - lo) / width
    Au = _unique_rows(An)
    if Au.shape[0] < 3:
        raise ValueError("extrapolation scoring needs at least 3 distinct training rows")
    dtt = np.sqrt(((Au[:, None, :] - Au[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(dtt, np.inf)
    ref = float(np.quantile(dtt.min(1), nn_quantile))
    dq = np.sqrt(((Qn[:, None, :] - An[None, :, :]) ** 2).sum(-1)).min(1)
    ratio = dq / ref if ref > 0 else np.where(dq > 0, np.inf, 0.0)
    m = A.mean(0)
    s_inv = np.linalg.pinv(np.atleast_2d(np.cov(A, rowvar=False)))

    def maha(Z: np.ndarray) -> np.ndarray:
        c = Z - m
        return np.sqrt(np.clip(np.einsum("ij,jk,ik->i", c, s_inv, c), 0, None))

    cut = float(np.quantile(maha(A), mahalanobis_quantile))
    mq = maha(Q)
    flagged = out_box | (ratio > 1.0)
    return {
        "n_query": int(Q.shape[0]), "n_train": int(A.shape[0]),
        "fraction_flagged": float(flagged.mean()), "fraction_out_of_box": float(out_box.mean()),
        "fraction_nn_beyond_reference": float((ratio > 1.0).mean()),
        "fraction_mahalanobis_beyond_reference": float((mq > cut).mean()),
        "nn_reference_distance": ref, "mahalanobis_reference": cut,
        "flagged": flagged.tolist(), "out_of_box": out_box.tolist(),
        "nn_ratio": [float(v) for v in ratio], "mahalanobis": [float(v) for v in mq],
    }


def model_disagreement(predictions: Sequence[tuple[ArrayLike, ArrayLike]]) -> dict[str, Any]:
    """Disagreement between several models' predictions at the same points.

    ``predictions`` is a list of ``(mean, std)``. Per point: the between-model
    sd of the means (``ddof=1``), the root-mean-square of the models' own sds
    ("within"), and their ratio. A ratio well above 1 means the models disagree
    by more than any of them admits, i.e. the stated uncertainty leaves out
    model-form uncertainty. Also returns the largest pairwise standardized
    difference ``|mu_a - mu_b| / sqrt(sigma_a^2 + sigma_b^2)`` per point.
    """
    if len(predictions) < 2:
        raise ValueError("model disagreement needs at least 2 models")
    means = [as_1d(f"mean[{i}]", p[0]) for i, p in enumerate(predictions)]
    stds = [as_1d(f"std[{i}]", p[1]) for i, p in enumerate(predictions)]
    n = means[0].size
    if n == 0 or any(a.size != n for a in (*means, *stds)):
        raise ValueError("every model must give one mean and one std per point (same non-zero length)")
    if any((s <= 0).any() for s in stds):
        raise ValueError("std must be strictly positive")
    Mu, Sd = np.vstack(means), np.vstack(stds)
    between = Mu.std(axis=0, ddof=1)
    within = np.sqrt((Sd ** 2).mean(axis=0))
    ratio = between / within
    k = Mu.shape[0]
    pair = np.zeros(n)
    for a in range(k):
        for b in range(a + 1, k):
            pair = np.maximum(pair, np.abs(Mu[a] - Mu[b]) / np.sqrt(Sd[a] ** 2 + Sd[b] ** 2))
    return {
        "n_models": int(k), "n_points": int(n),
        "between_model_sd": between.tolist(), "within_model_sd": within.tolist(), "ratio": ratio.tolist(),
        "max_pairwise_standardized_difference": pair.tolist(),
        "mean_ratio": float(ratio.mean()), "max_ratio": float(ratio.max()),
        "fraction_ratio_above_1": float((ratio > 1.0).mean()),
    }


__all__ = [
    "MAD_TO_SIGMA", "distribution_shift", "extrapolation_score", "model_disagreement", "outlier_report",
    "replicate_summary", "residual_analysis",
]
