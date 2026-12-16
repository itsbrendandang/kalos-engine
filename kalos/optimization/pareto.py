"""Pareto utilities: non-dominated filtering and exact hypervolume.

`directions[i]` is `"maximize"` or `"minimize"` for objective column i.
Dominance: a dominates b when a is at least as good in every objective and
strictly better in at least one. Duplicated non-dominated rows are all kept.
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

DEFAULT_REFERENCE_MARGIN = 0.1


def _signed(Y: Any, directions: Sequence[str]) -> np.ndarray:
    Ya = np.asarray(Y, dtype=float)
    if Ya.ndim != 2 or Ya.shape[0] == 0:
        raise ValueError("Y must be a non-empty (n, m) array of objective values")
    if len(directions) != Ya.shape[1]:
        raise ValueError(f"{len(directions)} directions given for {Ya.shape[1]} objective columns")
    if not np.isfinite(Ya).all():
        raise ValueError("Y contains NaN/inf; drop failed evaluations before Pareto analysis")
    signs = []
    for d in directions:
        if d not in ("maximize", "minimize"):
            raise ValueError(f"direction must be 'maximize' or 'minimize', got {d!r}")
        signs.append(1.0 if d == "maximize" else -1.0)
    return Ya * np.asarray(signs)[None, :]


def is_pareto_efficient(Y: Any, directions: Sequence[str]) -> np.ndarray:
    """Boolean mask of the non-dominated rows of `Y` (O(n^2 m))."""
    Z = _signed(Y, directions)
    n = len(Z)
    mask = np.ones(n, dtype=bool)
    for i in range(n):
        dominated_by = np.all(Z[i] <= Z, axis=1) & np.any(Z[i] < Z, axis=1)
        mask[i] = not dominated_by.any()
    return mask


def pareto_front(Y: Any, directions: Sequence[str]) -> np.ndarray:
    """The non-dominated rows of `Y`, in input order, original units and sign."""
    return np.asarray(Y, dtype=float)[is_pareto_efficient(Y, directions)]


def default_reference_point(
    Y: Any, directions: Sequence[str], margin: float = DEFAULT_REFERENCE_MARGIN
) -> np.ndarray:
    """Default rule (same as `kalos.core.multiobjective.default_ref_point`): per
    objective, the WORST observed value moved a further `margin` (10 %) of the
    observed span away from the front. Data-dependent: hypervolumes computed with
    it are comparable only for the same data, so fix an explicit reference point
    to track progress across rounds."""
    Z = _signed(Y, directions)
    span = np.maximum(Z.max(axis=0) - Z.min(axis=0), 1e-9)
    signs = np.asarray([1.0 if d == "maximize" else -1.0 for d in directions])
    return (Z.min(axis=0) - margin * span) * signs


def hypervolume(Y: Any, reference_point: Sequence[float], directions: Sequence[str]) -> float:
    """Exact hypervolume dominated by `Y` relative to `reference_point` (both in
    the objectives' own units and sign), via BoTorch's box-decomposition
    `Hypervolume`. Raises `ValueError` when no point strictly dominates the
    reference point (the hypervolume would be a meaningless 0)."""
    Z = _signed(Y, directions)
    ref = _signed(np.asarray(reference_point, float).reshape(1, -1), directions)[0]
    dominating = np.all(ref[None, :] < Z, axis=1)
    if not dominating.any():
        raise ValueError(
            f"reference_point {list(np.asarray(reference_point, float))} is not dominated by any "
            "observed point, so the hypervolume is undefined here; choose a reference point worse "
            "than at least one observation in every objective (see default_reference_point)"
        )
    import torch
    from botorch.utils.multi_objective.hypervolume import Hypervolume

    front = Z[dominating]
    front = front[is_pareto_efficient(front, ["maximize"] * front.shape[1])]
    hv = Hypervolume(ref_point=torch.as_tensor(ref, dtype=torch.float64))
    return float(hv.compute(torch.as_tensor(front, dtype=torch.float64)))
