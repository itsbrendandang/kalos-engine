"""Cross-validation fold fits in worker processes give the same numbers as in
this process, so `KALOS_CV_WORKERS` changes only how long CV takes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalos.config.env import ConfigError
from kalos.config.settings import check_env_settings
from kalos.core import evaluation
from kalos.core.evaluation import cv_workers, grouped_cv_report


@pytest.fixture(autouse=True)
def _shut_the_fold_pool():
    yield
    evaluation._reset_fold_pool()


def _data(n=36, seed=0):
    rng = np.random.default_rng(seed)
    X = np.column_stack([rng.uniform(0, 4, n), rng.uniform(5, 7, n), rng.integers(0, 3, n)])
    y = 1.5 * X[:, 0] - 0.8 * (X[:, 1] - 6) ** 2 + 0.4 * X[:, 2] + rng.normal(0, 0.3, n)
    return X, y


def _sheet(n=40, seed=0):
    rng = np.random.default_rng(seed)
    methanol, ph = rng.uniform(0, 4, n), rng.uniform(5, 7, n)
    return pd.DataFrame({
        "medium": rng.choice(["A", "B", "C"], n),
        "Methanol": methanol.round(3),
        "pH": ph.round(2),
        "lipase_titer": (1.5 * methanol - 0.8 * (ph - 6) ** 2 + rng.normal(0, 0.3, n)).round(3),
    })


def _report(monkeypatch, workers, **kw):
    monkeypatch.setenv("KALOS_CV_WORKERS", str(workers))
    X, y = _data()
    bounds = np.vstack([X.min(0), X.max(0)])
    return grouped_cv_report(X, y, bounds=bounds, n_boot=200, n_repeats=2, **kw)


@pytest.mark.parametrize("cat_dims", [None, [2]])
def test_parallel_folds_match_serial_exactly(monkeypatch, cat_dims):
    serial = _report(monkeypatch, 1, cat_dims=cat_dims)
    parallel = _report(monkeypatch, 3, cat_dims=cat_dims)
    assert parallel["oof_pred"] == serial["oof_pred"]
    assert parallel["oof_std"] == serial["oof_std"]
    assert parallel["oof_index"] == serial["oof_index"]
    for key in ("spearman", "ci95", "spearman_per_repeat", "n_folds", "n_groups", "n_repeats"):
        assert parallel[key] == serial[key], key


@pytest.mark.parametrize("threads", [1, 2])
def test_parallel_folds_match_serial_at_the_callers_thread_count(monkeypatch, threads):
    import torch

    prev = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        serial = _report(monkeypatch, 1)
        parallel = _report(monkeypatch, 3)
    finally:
        torch.set_num_threads(prev)
    assert parallel["oof_pred"] == serial["oof_pred"] and parallel["oof_std"] == serial["oof_std"]


def test_a_fold_that_draws_from_the_rng_gives_the_serial_numbers(monkeypatch):
    """A retry that draws from the torch RNG shifts what the next folds start from
    in a serial run; the parallel path refits those folds so the result and the
    RNG state it leaves both match the serial run."""
    import torch

    real_fit = evaluation._fit_fold

    def drawing_fit(*fold):
        mean, std = real_fit(*fold)
        return mean + torch.rand(1).item(), std

    class InProcessPool:
        def map(self, fn, tasks):
            out = []
            prev = torch.get_num_threads()
            with torch.random.fork_rng():
                for task in tasks:
                    out.append(fn(task))
            torch.set_num_threads(prev)
            return out

    monkeypatch.setattr(evaluation, "_fit_fold", drawing_fit)
    monkeypatch.setattr(evaluation, "_fold_pool", lambda: InProcessPool())
    torch.manual_seed(7)
    serial = _report(monkeypatch, 1)
    serial_state = torch.get_rng_state()
    torch.manual_seed(7)
    parallel = _report(monkeypatch, 3)
    assert parallel["oof_pred"] == serial["oof_pred"]
    assert torch.equal(torch.get_rng_state(), serial_state)


def test_broken_pool_falls_back_to_serial(monkeypatch):
    from concurrent.futures.process import BrokenProcessPool

    class Broken:
        def map(self, *_a, **_k):
            raise BrokenProcessPool("worker died")

    serial = _report(monkeypatch, 1)
    monkeypatch.setattr(evaluation, "_fold_pool", lambda: Broken())
    assert _report(monkeypatch, 3)["oof_pred"] == serial["oof_pred"]


def test_cv_workers_env(monkeypatch):
    import os

    import torch

    monkeypatch.delenv("KALOS_CV_WORKERS", raising=False)
    assert cv_workers() == max(1, (os.cpu_count() or 1) // torch.get_num_threads())
    check_env_settings()
    for ok in ("1", "64"):
        monkeypatch.setenv("KALOS_CV_WORKERS", ok)
        assert cv_workers() == int(ok)
        check_env_settings()
    for bad in ("0", "-2", "65", "many"):
        monkeypatch.setenv("KALOS_CV_WORKERS", bad)
        with pytest.raises(ConfigError, match="KALOS_CV_WORKERS"):
            check_env_settings()
        with pytest.raises(ConfigError, match="KALOS_CV_WORKERS"):
            cv_workers()


def test_analysis_numbers_do_not_change_with_parallel_cv(monkeypatch):
    from kalos.portal.analysis import _analyze

    keys = ("cv_spearman", "cv_ci95", "cv_spearman_per_repeat", "conformal_q", "reliability",
            "proposals", "oof", "best", "gp_shapes")
    monkeypatch.setenv("KALOS_CV_WORKERS", "1")
    serial = _analyze(_sheet())
    monkeypatch.setenv("KALOS_CV_WORKERS", "3")
    parallel = _analyze(_sheet())
    for key in keys:
        assert parallel[key] == serial[key], key


def test_fold_labels_name_each_fold(monkeypatch):
    from kalos.core.splits import make_splits, row_hash_groups

    rep = _report(monkeypatch, 3)
    X, y = _data()
    expected = []
    for k, (_tr, te) in enumerate(make_splits(X, y, row_hash_groups(X), n_splits=5)):
        expected.extend([k] * len(te))
    assert rep["oof_repeats"][0]["fold"] == expected
    assert len(set(expected)) == rep["n_folds"] > 1


def test_daemon_process_fits_folds_here(monkeypatch):
    import multiprocessing as mp

    class Daemon:
        daemon = True

    serial = _report(monkeypatch, 1)
    monkeypatch.setattr(mp, "current_process", lambda: Daemon())
    monkeypatch.setattr(evaluation, "_fold_pool", lambda: pytest.fail("pool started in a daemon"))
    assert _report(monkeypatch, 3)["oof_pred"] == serial["oof_pred"]


@pytest.mark.parametrize("workers", [1, 3])
def test_cv_leaves_linear_algebra_settings_as_they_were(monkeypatch, workers):
    import linear_operator
    import torch

    def settings():
        s = linear_operator.settings
        return (s.cholesky_max_tries.value(), s.cholesky_jitter.value(torch.float64),
                s.cholesky_jitter.value(torch.float32))

    before = settings()
    _report(monkeypatch, workers)
    assert settings() == before
