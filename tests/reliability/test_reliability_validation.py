"""Splitters never leak groups or the future; the leakage detector catches a
planted duplicate; cross_validate is surrogate-agnostic and refuses bad output."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.reliability.validation import (
    cross_validate,
    detect_leakage,
    forward_chaining,
    grouped_kfold,
    leave_one_group_out,
)


def _mean_model(X_tr, y_tr, X_te):
    return np.full(len(X_te), y_tr.mean()), np.full(len(X_te), y_tr.std() + 1e-9)


@pytest.mark.parametrize("seed", range(25))
def test_grouped_splitters_never_leak_groups(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(12, 80))
    n_groups = int(rng.integers(3, min(n, 15)))
    groups = rng.integers(0, n_groups, size=n)
    groups[:n_groups] = np.arange(n_groups)  # every group present
    k = int(rng.integers(2, n_groups + 1))
    for splits in (grouped_kfold(groups, k, shuffle=bool(seed % 2), seed=seed), leave_one_group_out(groups)):
        tested = np.concatenate([te for _, te in splits])
        assert sorted(tested.tolist()) == list(range(n))  # a partition of the rows
        for tr, te in splits:
            assert not set(groups[tr]) & set(groups[te])
            assert len(tr) and len(te) and not set(tr) & set(te)
    assert len(leave_one_group_out(groups)) == n_groups


def test_grouped_kfold_rejects_impossible_requests():
    with pytest.raises(ValueError, match="at least 2 groups"):
        grouped_kfold(["a"] * 6, 2)
    with pytest.raises(ValueError, match="n_splits"):
        grouped_kfold(["a", "b", "c"], 5)
    with pytest.raises(ValueError):
        leave_one_group_out(["a", "a"])


@pytest.mark.parametrize("seed", range(15))
def test_forward_chaining_never_trains_on_the_future(seed):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(20, 90))
    time = rng.integers(0, 12, size=n).astype(float)  # many ties
    groups = rng.integers(0, 10, size=n) if seed % 2 else None
    try:
        splits = forward_chaining(time, n_splits=3, groups=groups)
    except ValueError:
        pytest.skip("too few distinct times for this draw")
    assert splits
    for tr, te in splits:
        assert time[tr].max() < time[te].min()
        if groups is not None:
            assert not set(groups[tr]) & set(groups[te])
    sizes = [len(tr) for tr, _ in splits]
    if groups is None:
        assert sizes == sorted(sizes)  # expanding window


def test_forward_chaining_needs_enough_distinct_times():
    with pytest.raises(ValueError, match="distinct"):
        forward_chaining([1.0, 1.0, 2.0], n_splits=3)


def test_detect_leakage_catches_planted_duplicate_and_near_duplicate():
    rng = np.random.default_rng(0)
    X = rng.random((40, 3))
    tr, te = np.arange(30), np.arange(30, 40)
    clean = detect_leakage(X, None, tr, te)
    assert clean["leak"] is False and clean["n_exact_duplicates"] == 0
    X[33] = X[7]
    X[35] = X[2] + 1e-5
    rep = detect_leakage(X, None, tr, te)
    assert rep["leak"] is True
    assert rep["n_exact_duplicates"] == 1 and rep["exact_duplicates"][0][:2] == (33, 7)
    assert rep["n_near_duplicates"] == 1 and rep["near_duplicates"][0][:2] == (35, 2)


def test_detect_leakage_reports_shared_groups_and_index_overlap():
    X = np.arange(20, dtype=float).reshape(10, 2)
    groups = ["a", "a", "b", "b", "c", "c", "d", "d", "e", "e"]
    rep = detect_leakage(X, groups, [0, 1, 2, 3, 4], [5, 6, 7])
    assert rep["shared_groups"] == ["c"] and rep["leak"]
    rep = detect_leakage(X, None, [0, 1, 2], [2, 3])
    assert rep["index_overlap"] == [2] and rep["leak"]


def test_cross_validate_pools_out_of_fold_predictions():
    rng = np.random.default_rng(3)
    X = rng.random((30, 2))
    y = X[:, 0] + rng.normal(0, 0.1, 30)
    groups = np.repeat(np.arange(10), 3)
    cv = cross_validate(_mean_model, X, y, grouped_kfold(groups, 5), groups=groups)
    assert cv.n_folds == 5 and cv.n_groups == 10
    assert sorted(cv.index.tolist()) == list(range(30))
    np.testing.assert_allclose(cv.y_true, y[cv.index])
    assert cv.standardized_residuals.shape == (30,)
    assert len(cv.leakage) == 5 and not any(r["leak"] for r in cv.leakage)


def test_cross_validate_refuses_bad_model_output_and_leaky_splits():
    X = np.random.default_rng(0).random((12, 2))
    y = np.arange(12.0)
    splits = grouped_kfold(np.arange(12), 3)
    with pytest.raises(ValueError, match="non-finite"):
        cross_validate(lambda a, b, c: (np.full(len(c), np.nan), np.ones(len(c))), X, y, splits)
    with pytest.raises(ValueError, match="non-positive"):
        cross_validate(lambda a, b, c: (np.zeros(len(c)), np.zeros(len(c))), X, y, splits)
    with pytest.raises(ValueError, match="returned"):
        cross_validate(lambda a, b, c: (np.zeros(1), np.ones(1)), X, y, splits)
    with pytest.raises(AssertionError, match="leakage"):
        cross_validate(_mean_model, X, y, splits, groups=["g"] * 6 + ["h"] * 6)

    def boom(a, b, c):
        raise RuntimeError("fit failed")

    with pytest.raises(RuntimeError, match="fit failed"):  # no silent fallback model
        cross_validate(boom, X, y, splits)
