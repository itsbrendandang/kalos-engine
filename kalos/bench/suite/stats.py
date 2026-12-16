"""Statistics for the benchmark suite. Lower is better everywhere (regret, log-regret AUC).

All metric definitions here were fixed before the main tier was launched
(docs/benchmark_methodology.md, "Pre-registered metrics"):

- final simple regret  r_T = best true value found - f*;
- normalised AUC of the log-regret curve: mean over BO rounds of log10(max(r_t, 1e-8))
  (trapezoid rule over t divided by the horizon), so it reads as "average log10 regret";
- evaluations-to-target: the first BO evaluation at which
  r_t <= TARGET_FRACTION * (regret of the shared initial design). The target depends on
  (problem, seed) only, so it is identical for every method;
- paired comparisons on shared seeds: bootstrap CI of the median paired difference,
  Wilcoxon signed-rank p (two-sided), Holm across problems, matched-pairs rank-biserial
  effect size, Cliff's delta, win/tie/loss.

Limitation: with fewer than ~6 untied pairs the Wilcoxon p-value cannot go below 0.03
and the bootstrap CI of a median is coarse; the report prints N next to every row.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

REGRET_FLOOR = 1e-8
TIE_ATOL = 1e-9


def describe(values: Sequence[float]) -> dict[str, float | int]:
    """n, median, mean, sample std (ddof=1; 0 for n=1), IQR (q75 - q25), q25, q75."""
    x = np.asarray(list(values), float)
    if x.size == 0:
        nan = float("nan")
        return {"n": 0, "median": nan, "mean": nan, "std": nan, "iqr": nan, "q25": nan, "q75": nan}
    q25, q75 = np.percentile(x, [25, 75])
    return {"n": int(x.size), "median": float(np.median(x)), "mean": float(x.mean()),
            "std": float(x.std(ddof=1)) if x.size > 1 else 0.0, "iqr": float(q75 - q25),
            "q25": float(q25), "q75": float(q75)}


def log_regret_auc(regret_curve: Sequence[float], floor: float = REGRET_FLOOR) -> float:
    """Normalised area under log10(max(regret, floor)) over the BO rounds.

    Trapezoid rule over rounds 1..T divided by (T - 1); for T = 1 the single value.
    Equals the time-averaged log10 regret, so 1 unit = one order of magnitude.
    """
    r = np.log10(np.maximum(np.asarray(list(regret_curve), float), floor))
    if r.size == 0:
        return float("nan")
    if r.size == 1:
        return float(r[0])
    return float(((r[:-1] + r[1:]) / 2).sum() / (r.size - 1))


def evals_to_target(regret_curve: Sequence[float], init_regret: float, fraction: float, q: int = 1) -> int | None:
    """Evaluations (after the initial design) until regret <= fraction * init_regret; None if never.

    The curve has one entry per round of q evaluations, so the answer is a multiple of q.
    """
    target = fraction * init_regret
    for t, r in enumerate(regret_curve, 1):
        if r <= target + 1e-15:
            return t * q
    return None


def paired_bootstrap_median_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 10_000,
                                 seed: int = 0, level: float = 0.95) -> tuple[float, float, float]:
    """(median of a_i - b_i, CI low, CI high) by resampling PAIRS with replacement (percentile CI)."""
    d = np.asarray(list(a), float) - np.asarray(list(b), float)
    if d.size == 0:
        return float("nan"), float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, d.size, size=(n_boot, d.size))
    meds = np.median(d[idx], axis=1)
    lo, hi = np.percentile(meds, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    return float(np.median(d)), float(lo), float(hi)


def wilcoxon_p(a: Sequence[float], b: Sequence[float]) -> float:
    """Two-sided Wilcoxon signed-rank p on paired samples; 1.0 when every difference is a tie."""
    from scipy.stats import wilcoxon

    d = np.asarray(list(a), float) - np.asarray(list(b), float)
    d = d[np.abs(d) > TIE_ATOL]
    if d.size == 0:
        return 1.0
    return float(wilcoxon(d, alternative="two-sided").pvalue)


def rank_biserial(a: Sequence[float], b: Sequence[float]) -> float:
    """Matched-pairs rank-biserial correlation (W+ - W-) / (W+ + W-) of d = a - b.

    Ties (|d| <= 1e-9) are dropped. With lower-is-better metrics, a NEGATIVE value means
    `a` tends to be better than `b`. Returns 0.0 when no untied pair remains.
    """
    from scipy.stats import rankdata

    d = np.asarray(list(a), float) - np.asarray(list(b), float)
    d = d[np.abs(d) > TIE_ATOL]
    if d.size == 0:
        return 0.0
    ranks = rankdata(np.abs(d))
    w_pos, w_neg = ranks[d > 0].sum(), ranks[d < 0].sum()
    return float((w_pos - w_neg) / (w_pos + w_neg))


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Cliff's delta = P(a > b) - P(a < b) over all cross pairs (unpaired effect size)."""
    x, y = np.asarray(list(a), float), np.asarray(list(b), float)
    if x.size == 0 or y.size == 0:
        return float("nan")
    diff = x[:, None] - y[None, :]
    return float(((diff > TIE_ATOL).sum() - (diff < -TIE_ATOL).sum()) / diff.size)


def win_tie_loss(a: Sequence[float], b: Sequence[float], atol: float = TIE_ATOL) -> tuple[int, int, int]:
    """Counts of (a better, tie, a worse) with lower = better."""
    d = np.asarray(list(a), float) - np.asarray(list(b), float)
    return int((d < -atol).sum()), int((np.abs(d) <= atol).sum()), int((d > atol).sum())


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


def hypervolume_2d(points: Any, ref: Sequence[float]) -> float:
    """Exact hypervolume dominated by `points` (minimisation, 2 objectives) w.r.t. `ref`.

    Points that do not strictly dominate the reference contribute nothing.
    """
    P = np.atleast_2d(np.asarray(points, float))
    if P.size == 0:
        return 0.0
    if P.shape[1] != 2:
        raise ValueError("hypervolume_2d handles exactly 2 objectives")
    P = P[(P[:, 0] < ref[0]) & (P[:, 1] < ref[1])]
    if len(P) == 0:
        return 0.0
    P = P[np.lexsort((P[:, 1], P[:, 0]))]
    hv, best_f2 = 0.0, float(ref[1])
    for f1, f2 in P:
        if f2 < best_f2:
            hv += (ref[0] - f1) * (best_f2 - f2)
            best_f2 = float(f2)
    return float(hv)


def paired(a_by_seed: dict[int, float], b_by_seed: dict[int, float], boot_seed: int = 0) -> dict[str, Any]:
    """Every paired statistic for metric dicts keyed by seed, on the shared seeds only."""
    seeds = sorted(set(a_by_seed) & set(b_by_seed))
    a = [a_by_seed[s] for s in seeds]
    b = [b_by_seed[s] for s in seeds]
    if not seeds:
        return {"n": 0}
    med, lo, hi = paired_bootstrap_median_diff(a, b, seed=boot_seed)
    w, t, lo_ = win_tie_loss(a, b)
    return {"n": len(seeds), "median_diff": med, "ci_low": lo, "ci_high": hi, "wilcoxon_p": wilcoxon_p(a, b),
            "rank_biserial": rank_biserial(a, b), "cliffs_delta": cliffs_delta(a, b),
            "win": w, "tie": t, "loss": lo_}


def is_finite(x: Any) -> bool:
    return isinstance(x, int | float) and math.isfinite(x)
