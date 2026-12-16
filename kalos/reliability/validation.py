"""Leakage-checked splitters and a surrogate-agnostic cross-validation loop.

Splitters return a list of ``(train_idx, test_idx)`` integer-array pairs and
assert, before returning, that no group sits on both sides of any split
(``kalos.core.splits.assert_no_group_leakage``). ``cross_validate`` takes a
callable ``fit_predict(X_train, y_train, X_test) -> (mean, std)`` so it works
with any model; it never fits anything itself.
"""
from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from kalos.core.splits import assert_no_group_leakage, make_splits

from .metrics import as_1d

Split = tuple[np.ndarray, np.ndarray]
FitPredict = Callable[[np.ndarray, np.ndarray, np.ndarray], tuple[ArrayLike, ArrayLike]]


def _group_labels(groups: ArrayLike) -> np.ndarray:
    g = np.asarray(groups)
    if g.ndim != 1 or g.size == 0:
        raise ValueError("groups must be a non-empty one-dimensional sequence")
    return np.asarray([str(v) for v in g.tolist()], dtype=str)


def grouped_kfold(
    groups: ArrayLike, n_splits: int = 5, *, shuffle: bool = False, seed: int = 0,
) -> list[Split]:
    """Grouped K-fold: every group lies wholly in one test fold.

    Delegates to ``kalos.core.splits.make_splits`` (the engine's single grouped
    splitter). Raises ``ValueError`` when there are fewer than 2 groups or
    ``n_splits`` exceeds the number of groups (the core splitter would reduce
    it with a warning; here the caller is told instead).
    """
    g = _group_labels(groups)
    n_groups = int(np.unique(g).size)
    if n_groups < 2:
        raise ValueError(f"grouped K-fold needs at least 2 groups, got {n_groups}")
    if not 2 <= n_splits <= n_groups:
        raise ValueError(f"n_splits must satisfy 2 <= n_splits <= n_groups ({n_groups}), got {n_splits}")
    n = g.size
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splits = make_splits(np.zeros((n, 1)), np.zeros(n), g, n_splits=n_splits, stratify=False,
                             shuffle=shuffle, random_state=seed)
    assert_no_group_leakage(splits, g)
    return splits


def leave_one_group_out(groups: ArrayLike) -> list[Split]:
    """One split per distinct group (in first-occurrence order): that group is
    the test set, every other row trains. Needs at least 2 groups."""
    g = _group_labels(groups)
    _, first = np.unique(g, return_index=True)
    labels = g[np.sort(first)]
    if labels.size < 2:
        raise ValueError(f"leave-one-group-out needs at least 2 groups, got {labels.size}")
    idx = np.arange(g.size)
    splits = [(idx[g != lab], idx[g == lab]) for lab in labels]
    assert_no_group_leakage(splits, g)
    return splits


def forward_chaining(
    time: ArrayLike, n_splits: int = 5, *, min_train: int = 1, groups: ArrayLike | None = None,
) -> list[Split]:
    """Time-aware expanding-window splits: each test block is strictly later
    than every row of its training set.

    The distinct time values are sorted and cut into ``n_splits + 1``
    consecutive blocks; split ``k`` trains on blocks ``0..k`` and tests on
    block ``k + 1``. Rows with equal time are never separated. With ``groups``,
    training rows whose group also appears in the test block are dropped from
    that split's training set (a group measured on both sides of the cut would
    leak), and the result is asserted leakage-free. Splits whose training set
    would be smaller than ``min_train`` are skipped; if none remain a
    ``ValueError`` is raised.
    """
    t = as_1d("time", time)
    uniq = np.unique(t)
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1")
    if uniq.size < n_splits + 1:
        raise ValueError(
            f"forward chaining with n_splits={n_splits} needs at least {n_splits + 1} distinct "
            f"time values, got {uniq.size}")
    g = _group_labels(groups) if groups is not None else None
    if g is not None and g.size != t.size:
        raise ValueError("groups and time must have the same length")
    blocks = np.array_split(uniq, n_splits + 1)
    idx = np.arange(t.size)
    splits: list[Split] = []
    for k in range(1, n_splits + 1):
        test = idx[np.isin(t, blocks[k])]
        train = idx[t < blocks[k][0]]
        if g is not None:
            train = train[~np.isin(g[train], g[test])]
        if train.size >= max(1, min_train) and test.size:
            splits.append((train, test))
    if not splits:
        raise ValueError("no forward-chaining split has a non-empty training set of the requested size")
    for tr, te in splits:
        if t[tr].max() >= t[te].min():
            raise AssertionError("forward-chaining split trains on the future")
    if g is not None:
        assert_no_group_leakage(splits, g)
    return splits


def detect_leakage(
    X: ArrayLike, groups: ArrayLike | None, train_idx: ArrayLike, test_idx: ArrayLike,
    *, near_tol: float = 1e-3, max_examples: int = 10,
) -> dict[str, Any]:
    """Find rows that make a train/test split optimistic.

    Reports three things for one split:
      * ``index_overlap``: row indices present on both sides;
      * ``shared_groups``: group labels present on both sides (when ``groups`` is given);
      * ``exact_duplicates`` / ``near_duplicates``: test rows whose nearest
        training row is at distance 0 / at most ``near_tol``, where distance is
        the Euclidean norm after scaling each column by its range over the
        rows of this split (constant columns contribute 0), divided by sqrt(d).

    ``leak`` is True if any of the four is non-empty. Pairs are listed as
    ``(test_index, train_index, distance)``, at most ``max_examples`` each
    (counts are always complete). Cost is O(n_test * n_train * d) memory-chunked.
    """
    Xa = np.asarray(X, dtype=float)
    if Xa.ndim != 2:
        raise ValueError("X must be a 2-D array (n x d)")
    if not np.isfinite(Xa).all():
        raise ValueError("X has non-finite values; leakage cannot be assessed on them")
    tr = np.asarray(train_idx, dtype=int).reshape(-1)
    te = np.asarray(test_idx, dtype=int).reshape(-1)
    if tr.size == 0 or te.size == 0:
        raise ValueError("train_idx and test_idx must both be non-empty")
    n = Xa.shape[0]
    if tr.min() < 0 or te.min() < 0 or tr.max() >= n or te.max() >= n:
        raise ValueError("split indices fall outside the rows of X")
    overlap = sorted(int(i) for i in set(tr.tolist()) & set(te.tolist()))
    shared: list[str] = []
    if groups is not None:
        g = _group_labels(groups)
        if g.size != n:
            raise ValueError("groups must have one entry per row of X")
        shared = sorted(set(g[tr].tolist()) & set(g[te].tolist()))
    rows = np.concatenate([tr, te])
    span = np.ptp(Xa[rows], axis=0)
    scale = np.where(span > 0, span, 1.0)
    A, B = Xa[te] / scale, Xa[tr] / scale
    d = max(1, Xa.shape[1])
    nearest = np.empty(te.size)
    arg = np.empty(te.size, dtype=int)
    step = max(1, int(2_000_000 // max(1, B.shape[0] * d)))
    for s in range(0, te.size, step):
        diff = A[s:s + step, None, :] - B[None, :, :]
        dist = np.sqrt((diff * diff).sum(-1) / d)
        arg[s:s + step] = dist.argmin(1)
        nearest[s:s + step] = dist.min(1)
    exact = np.flatnonzero(nearest == 0.0)
    near = np.flatnonzero((nearest > 0.0) & (nearest <= near_tol))

    def pairs(which: np.ndarray) -> list[tuple[int, int, float]]:
        return [(int(te[i]), int(tr[arg[i]]), float(nearest[i])) for i in which[:max_examples]]

    return {
        "leak": bool(overlap or shared or exact.size or near.size),
        "index_overlap": overlap[:max_examples], "n_index_overlap": len(overlap),
        "shared_groups": shared[:max_examples], "n_shared_groups": len(shared),
        "exact_duplicates": pairs(exact), "n_exact_duplicates": int(exact.size),
        "near_duplicates": pairs(near), "n_near_duplicates": int(near.size),
        "near_tol": float(near_tol), "n_train": int(tr.size), "n_test": int(te.size),
    }


@dataclass
class CVResult:
    """Pooled out-of-fold predictions. ``index`` maps each entry back to its
    row of the input; a row tested in several splits appears once per split."""

    y_true: np.ndarray
    mean: np.ndarray
    std: np.ndarray
    index: np.ndarray
    fold: np.ndarray
    n_folds: int
    n_groups: int | None = None
    leakage: list[dict[str, Any]] = field(default_factory=list)

    @property
    def standardized_residuals(self) -> np.ndarray:
        """``(y - mean) / std`` per out-of-fold prediction."""
        return (self.y_true - self.mean) / self.std


def cross_validate(
    fit_predict: FitPredict, X: ArrayLike, y: ArrayLike,
    splitter: Sequence[Split] | Callable[[], Sequence[Split]],
    *, groups: ArrayLike | None = None, check_leakage: bool = True,
) -> CVResult:
    """Run ``fit_predict`` on each split and pool the out-of-fold predictions.

    ``fit_predict(X_train, y_train, X_test)`` must return ``(mean, std)`` with
    one finite value per test row and ``std > 0`` (the predictive sd of a new
    measurement). A violation raises ``ValueError`` naming the fold: a model
    that returns NaN is reported, never patched. An exception raised by
    ``fit_predict`` propagates unchanged (no fallback model).

    ``splitter`` is a list of index pairs or a zero-argument callable returning
    one. With ``groups`` the splits are asserted group-disjoint. With
    ``check_leakage`` each split is also run through ``detect_leakage`` and the
    reports are stored on the result (they do not raise: exact replicate rows
    are legitimate when the caller splits by a coarser group).
    """
    Xa = np.asarray(X, dtype=float)
    if Xa.ndim != 2:
        raise ValueError("X must be a 2-D array (n x d)")
    ya = as_1d("y", y)
    if Xa.shape[0] != ya.size:
        raise ValueError(f"X has {Xa.shape[0]} rows but y has {ya.size}")
    if not np.isfinite(Xa).all():
        raise ValueError("X has non-finite values")
    splits = list(splitter() if callable(splitter) else splitter)
    if not splits:
        raise ValueError("splitter produced no splits")
    g = None
    if groups is not None:
        g = _group_labels(groups)
        if g.size != ya.size:
            raise ValueError("groups must have one entry per row of X")
        assert_no_group_leakage(splits, g)
    ys, ms, ss, idxs, folds, leaks = [], [], [], [], [], []
    for k, (tr, te) in enumerate(splits):
        tr, te = np.asarray(tr, dtype=int), np.asarray(te, dtype=int)
        if tr.size == 0 or te.size == 0:
            raise ValueError(f"fold {k} has an empty train or test set")
        if np.intersect1d(tr, te).size:
            raise ValueError(f"fold {k} has rows in both train and test")
        mean, std = fit_predict(Xa[tr], ya[tr], Xa[te])
        m = np.asarray(mean, dtype=float).reshape(-1)
        s = np.asarray(std, dtype=float).reshape(-1)
        if m.size != te.size or s.size != te.size:
            raise ValueError(f"fold {k}: fit_predict returned {m.size} means / {s.size} sds for {te.size} test rows")
        if not (np.isfinite(m).all() and np.isfinite(s).all()):
            raise ValueError(f"fold {k}: fit_predict returned non-finite predictions")
        if (s <= 0).any():
            raise ValueError(f"fold {k}: fit_predict returned a non-positive std")
        ys.append(ya[te])
        ms.append(m)
        ss.append(s)
        idxs.append(te)
        folds.append(np.full(te.size, k))
        if check_leakage:
            leaks.append(detect_leakage(Xa, g, tr, te))
    return CVResult(
        y_true=np.concatenate(ys), mean=np.concatenate(ms), std=np.concatenate(ss),
        index=np.concatenate(idxs), fold=np.concatenate(folds), n_folds=len(splits),
        n_groups=int(np.unique(g).size) if g is not None else None, leakage=leaks,
    )


__all__ = [
    "CVResult", "FitPredict", "Split", "cross_validate", "detect_leakage", "forward_chaining",
    "grouped_kfold", "leave_one_group_out",
]
