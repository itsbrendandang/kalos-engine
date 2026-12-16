"""Selective prediction accounting: a system must not look better just by
refusing the hard cases.

``risk`` is the mean error over the cases that were answered, ``coverage`` the
fraction answered. A risk number is only honest next to its coverage and next
to the risk of answering everything; ``abstention_report`` always returns all
three, plus a random-abstention baseline at the same coverage.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .decision import ReliabilityDecision
from .metrics import as_1d


def risk_coverage_curve(errors: ArrayLike, confidence: ArrayLike) -> dict[str, Any]:
    """Risk as a function of coverage when cases are answered in order of
    decreasing ``confidence``.

    With errors sorted by decreasing confidence ``e_(1), ..., e_(n)``::

        coverage_k = k / n,    risk_k = (1/k) * sum_{j<=k} e_(j),   k = 1..n

    Ties in confidence are handled in expectation over a random order within
    the tie block (each tied case contributes the block's mean error), so the
    curve does not depend on input order. ``errors`` are any non-negative
    per-case losses (0/1 misses, absolute errors, ...). ``risk[-1]`` is the
    always-answer risk.
    """
    e, c = as_1d("errors", errors), as_1d("confidence", confidence)
    if e.size != c.size:
        raise ValueError(f"errors has {e.size} values but confidence has {c.size}")
    if e.size == 0:
        raise ValueError("errors is empty")
    if (e < 0).any():
        raise ValueError("errors must be non-negative losses")
    order = np.argsort(-c, kind="stable")
    es, cs = e[order].copy(), c[order]
    start = 0
    for stop in [*(np.flatnonzero(np.diff(cs) != 0) + 1).tolist(), cs.size]:
        es[start:stop] = es[start:stop].mean()
        start = stop
    k = np.arange(1, e.size + 1)
    return {"coverage": (k / e.size).tolist(), "risk": (np.cumsum(es) / k).tolist(), "n": int(e.size)}


def aurc(errors: ArrayLike, confidence: ArrayLike) -> float:
    """Area under the risk-coverage curve: ``(1/n) * sum_k risk_k``. Lower is
    better. A confidence unrelated to the error gives, in expectation, the mean
    error; the oracle (``confidence = -errors``) gives the minimum."""
    return float(np.mean(risk_coverage_curve(errors, confidence)["risk"]))


def aurc_reference(errors: ArrayLike) -> dict[str, float]:
    """The two reference AURCs for a set of errors: ``oracle`` (answer the
    smallest errors first) and ``random`` (expected AURC of an uninformative
    confidence, which equals the mean error)."""
    e = as_1d("errors", errors)
    return {"oracle": aurc(e, -e), "random": float(np.mean(e))}


def _answered_mask(decisions: Sequence[Any], answered_states: Sequence[str]) -> np.ndarray:
    out = []
    for d in decisions:
        if isinstance(d, ReliabilityDecision):
            out.append(d.state in answered_states)
        elif isinstance(d, str):
            out.append(d in answered_states)
        elif isinstance(d, (bool, np.bool_)):
            out.append(bool(d))
        else:
            raise ValueError(f"decision of unsupported type {type(d).__name__}; pass a ReliabilityDecision, "
                             "a state string or a bool (True = answered)")
    return np.asarray(out, dtype=bool)


def abstention_report(
    decisions: Sequence[Any], errors: ArrayLike, *, answered_states: Sequence[str] = ("reliable",),
    n_random: int = 2000, seed: int = 0,
) -> dict[str, Any]:
    """What abstaining bought, and what it cost.

    ``decisions`` are ``ReliabilityDecision`` objects, state strings, or bools
    (True = answered). A case is answered when its state is in
    ``answered_states``. Returns:

      ``coverage``              fraction answered;
      ``risk_answered``         mean error on answered cases (None if none);
      ``risk_abstained``        mean error on the cases not answered (None if none);
      ``risk_always_answer``    mean error over ALL cases - the baseline a system
                                that never abstains would score;
      ``selective_gain``        risk_always_answer - risk_answered;
      ``random_abstention``     the risk of abstaining on the same NUMBER of
                                cases chosen at random: its expectation (equal
                                to risk_always_answer) and the 5th / 95th
                                percentiles over ``n_random`` seeded draws;
      ``p_random_at_least_as_good``  share of random draws whose answered risk
                                is <= risk_answered (small = the abstention is
                                informative, not luck);
      ``beats_random_abstention``    risk_answered below the 5th percentile.

    Abstaining is only credited when ``risk_answered`` beats random abstention
    at equal coverage; the abstained cases still exist and still cost
    ``1 - coverage`` of the workload.
    """
    e = as_1d("errors", errors)
    if (e < 0).any():
        raise ValueError("errors must be non-negative losses")
    mask = _answered_mask(decisions, answered_states)
    if mask.size != e.size:
        raise ValueError(f"{mask.size} decisions but {e.size} errors")
    n, k = int(e.size), int(mask.sum())
    base = float(e.mean())
    out: dict[str, Any] = {
        "n": n, "n_answered": k, "coverage": k / n, "answered_states": list(answered_states),
        "risk_always_answer": base,
        "risk_answered": float(e[mask].mean()) if k else None,
        "risk_abstained": float(e[~mask].mean()) if k < n else None,
        "selective_gain": None, "random_abstention": None,
        "p_random_at_least_as_good": None, "beats_random_abstention": None,
    }
    if k == 0:
        out["note"] = "nothing was answered: risk on answered cases is undefined, coverage is 0"
        return out
    out["selective_gain"] = base - out["risk_answered"]
    rng = np.random.default_rng(seed)
    draws = np.array([e[rng.choice(n, size=k, replace=False)].mean() for _ in range(int(n_random))])
    out["random_abstention"] = {"expected_risk": base, "p05": float(np.quantile(draws, 0.05)),
                                "p95": float(np.quantile(draws, 0.95)), "n_random": int(n_random), "seed": int(seed)}
    out["p_random_at_least_as_good"] = float(np.mean(draws <= out["risk_answered"]))
    out["beats_random_abstention"] = bool(k < n and out["risk_answered"] < out["random_abstention"]["p05"])
    return out


__all__ = ["abstention_report", "aurc", "aurc_reference", "risk_coverage_curve"]
