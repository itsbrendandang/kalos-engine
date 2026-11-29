"""Concurrency, determinism, and global-RNG isolation tests.

Verifies that:
1. Process-global `_RNG_LOCK` serialization is gone and concurrent `_analyze`
   calls overlap in time inside the ML stages without deadlocking on a lock.
2. Identical explicit seeds produce deterministic outputs in `propose_batch`,
   `SparseVariationalSurrogate.fit`, `propose_multiobjective`, and `_analyze`.
3. Calling `_analyze`, `propose_batch(..., seed=...)`, `SparseVariationalSurrogate.fit`,
   or `propose_multiobjective(..., seed=...)` does not mutate process-global
   `torch` or `numpy` RNG state.
"""
from __future__ import annotations

import json
import threading

import numpy as np
import pandas as pd
import pytest
import torch

import kalos.analysis.run as analysis_run
from kalos.analysis.run import _analyze
from kalos.core.multiobjective import MultiObjectiveSurrogate, propose_multiobjective
from kalos.core.optimize import propose_batch
from kalos.core.surrogate import Surrogate
from kalos.core.svgp import SparseVariationalSurrogate

pytest.importorskip("torch")
pytest.importorskip("botorch")


def _sheet(seed: int = 3, n: int = 24) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    ph = rng.uniform(6.0, 7.5, n).round(3)
    glu = rng.uniform(5.0, 20.0, n).round(2)
    titer = (8.0 - 2.0 * (ph - 6.8) ** 2 + 0.05 * glu + rng.normal(0, 0.1, n)).round(4)
    return pd.DataFrame({"pH": ph, "Glucose_g_L": glu, "titer": titer})


def _stable_analysis(result: dict) -> str:
    trimmed = {k: v for k, v in result.items() if k != "timestamp"}
    diag = trimmed.get("model_diagnostics")
    if isinstance(diag, dict) and "fit_seconds" in diag:
        trimmed["model_diagnostics"] = {**diag, "fit_seconds": None}
    return json.dumps(trimmed, sort_keys=True, default=str)


def _fitted_single(seed: int = 0, d: int = 2, n: int = 12) -> tuple[Surrogate, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    optimum = np.linspace(0.3, 0.7, d)
    y = -np.sum((X - optimum) ** 2, axis=1) + 0.05 * rng.standard_normal(n)
    bounds = np.vstack([np.zeros(d), np.ones(d)])
    return Surrogate().fit(X, y, bounds=bounds, restarts=2, restart_seed=seed), bounds


def _fitted_mixed(seed: int = 0, n: int = 16) -> tuple[Surrogate, np.ndarray]:
    rng = np.random.default_rng(seed)
    x0 = rng.random(n)
    cat = rng.integers(0, 3, size=n).astype(float)
    X = np.column_stack([x0, cat])
    y = -((x0 - 0.6) ** 2) + 0.2 * cat + 0.03 * rng.standard_normal(n)
    bounds = np.array([[0.0, 0.0], [1.0, 2.0]])
    return Surrogate().fit(X, y, bounds=bounds, cat_dims=[1]), bounds


def _fitted_multi(seed: int = 0, d: int = 2, n: int = 12) -> tuple[MultiObjectiveSurrogate, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    Y = np.stack([-((X[:, 0] - 0.7) ** 2), -((X[:, 0] - 0.2) ** 2)], axis=-1)
    bounds = np.vstack([np.zeros(d), np.ones(d)])
    return MultiObjectiveSurrogate().fit(X, Y, bounds=bounds, restarts=2, restart_seed=seed), bounds


def _assert_global_rng_unchanged(fn) -> None:
    torch.manual_seed(2026)
    np.random.seed(2026)
    torch_state_before = torch.get_rng_state().clone()
    np_state_before = np.random.get_state()[1].copy()

    fn()

    assert torch.equal(torch.get_rng_state(), torch_state_before), (
        "global torch RNG state was mutated"
    )
    assert np.array_equal(np.random.get_state()[1], np_state_before), (
        "global numpy RNG state was mutated"
    )


# --- 1. Zero global _RNG_LOCK serialization ---------------------------------- #


def test_no_global_rng_lock_symbol():
    assert not hasattr(analysis_run, "_RNG_LOCK")


def _stable_non_proposal(result: dict) -> str:
    trimmed = {
        k: v
        for k, v in result.items()
        if k not in ("timestamp", "proposals", "batch_diversity", "proposal_provenance")
    }
    diag = trimmed.get("model_diagnostics")
    if isinstance(diag, dict) and "fit_seconds" in diag:
        trimmed["model_diagnostics"] = {**diag, "fit_seconds": None}
    return json.dumps(trimmed, sort_keys=True, default=str)


def test_concurrent_analyses_overlap_in_ml_stages(monkeypatch):
    """Two threads inside `_analyze` must reach `run_proposals` simultaneously.

    If a process-global lock serialized the ML stages, the 2-party barrier inside
    `run_proposals` would time out and raise `BrokenBarrierError`.
    """
    df = _sheet()
    barrier = threading.Barrier(2, timeout=30.0)
    real_run_proposals = analysis_run.run_proposals
    overlap_reached = 0
    count_lock = threading.Lock()

    def wrapped_run_proposals(*args, **kwargs):
        nonlocal overlap_reached
        barrier.wait()
        with count_lock:
            overlap_reached += 1
        return real_run_proposals(*args, **kwargs)

    monkeypatch.setattr(analysis_run, "run_proposals", wrapped_run_proposals)

    outputs: list[dict | None] = [None, None]
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            outputs[i] = _analyze(df.copy(), target="titer")
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    assert overlap_reached == 2
    assert outputs[0] is not None and outputs[1] is not None
    assert _stable_non_proposal(outputs[0]) == _stable_non_proposal(outputs[1])
    assert len(outputs[0]["proposals"]) == 5
    assert len(outputs[1]["proposals"]) == 5


def test_concurrent_propose_batch_deterministic():
    """Two threads running `propose_batch` concurrently on independent surrogates
    do not corrupt each other's RNG streams and match the sequential optimum."""
    s0, bounds = _fitted_single(seed=1)
    s1, _ = _fitted_single(seed=1)
    expected = propose_batch(s0, bounds, q=3, num_restarts=4, raw_samples=32, seed=77).X

    barrier = threading.Barrier(2, timeout=15.0)
    results: list[np.ndarray | None] = [None, None]
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            surr = s0 if i == 0 else s1
            barrier.wait()
            results[i] = propose_batch(
                surr, bounds, q=3, num_restarts=4, raw_samples=32, seed=77
            ).X
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, errors
    assert results[0] is not None and np.allclose(results[0], expected, atol=1e-2)
    assert results[1] is not None and np.allclose(results[1], expected, atol=1e-2)


# --- 2. Determinism for identical seeds -------------------------------------- #


def test_optimize_propose_batch_deterministic_continuous_and_mixed():
    s_cont, b_cont = _fitted_single(seed=2)
    a = propose_batch(s_cont, b_cont, q=3, num_restarts=4, raw_samples=32, seed=42).X
    b = propose_batch(s_cont, b_cont, q=3, num_restarts=4, raw_samples=32, seed=42).X
    assert np.array_equal(a, b)

    s_mix, b_mix = _fitted_mixed(seed=2)
    m1 = propose_batch(
        s_mix, b_mix, q=2, num_restarts=4, raw_samples=32,
        cat_dims=[1], cat_cardinalities=[3], seed=42,
    ).X
    m2 = propose_batch(
        s_mix, b_mix, q=2, num_restarts=4, raw_samples=32,
        cat_dims=[1], cat_cardinalities=[3], seed=42,
    ).X
    assert np.array_equal(m1, m2)


def test_svgp_fit_deterministic():
    rng = np.random.default_rng(10)
    X = rng.random((40, 3))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, 1] - 0.3 * X[:, 2] + 0.05 * rng.standard_normal(40)
    bounds = np.vstack([np.zeros(3), np.ones(3)])
    X_test = rng.random((10, 3))

    m1 = SparseVariationalSurrogate().fit(X, y, bounds=bounds, num_inducing=16, max_iter=20, seed=123)
    m2 = SparseVariationalSurrogate().fit(X, y, bounds=bounds, num_inducing=16, max_iter=20, seed=123)
    mean1, std1 = m1.posterior(X_test)
    mean2, std2 = m2.posterior(X_test)
    assert np.array_equal(mean1, mean2)
    assert np.array_equal(std1, std2)
    assert m1.fit_diagnostics["final_elbo"] == m2.fit_diagnostics["final_elbo"]


def test_multiobjective_propose_deterministic():
    s, bounds = _fitted_multi(seed=5)
    a = propose_multiobjective(
        s, bounds, q=2, num_restarts=4, raw_samples=32, mc_samples=32, seed=321
    )
    b = propose_multiobjective(
        s, bounds, q=2, num_restarts=4, raw_samples=32, mc_samples=32, seed=321
    )
    assert np.allclose(a, b)


def test_analyze_deterministic():
    df = _sheet(seed=9)
    r1 = _stable_analysis(_analyze(df.copy(), target="titer"))
    r2 = _stable_analysis(_analyze(df.copy(), target="titer"))
    assert r1 == r2


# --- 3. Global torch / numpy RNG state is NOT mutated ------------------------ #


def test_propose_batch_does_not_mutate_global_rng():
    s_cont, b_cont = _fitted_single(seed=3)
    _assert_global_rng_unchanged(
        lambda: propose_batch(s_cont, b_cont, q=3, num_restarts=4, raw_samples=32, seed=55)
    )

    s_mix, b_mix = _fitted_mixed(seed=3)
    _assert_global_rng_unchanged(
        lambda: propose_batch(
            s_mix, b_mix, q=2, num_restarts=4, raw_samples=32,
            cat_dims=[1], cat_cardinalities=[3], seed=55,
        )
    )


def test_svgp_fit_does_not_mutate_global_rng():
    rng = np.random.default_rng(11)
    X = rng.random((32, 2))
    y = -np.sum((X - 0.5) ** 2, axis=1)
    bounds = np.vstack([np.zeros(2), np.ones(2)])
    _assert_global_rng_unchanged(
        lambda: SparseVariationalSurrogate().fit(
            X, y, bounds=bounds, num_inducing=12, max_iter=15, seed=99
        )
    )


def test_propose_multiobjective_does_not_mutate_global_rng():
    s, bounds = _fitted_multi(seed=4)
    _assert_global_rng_unchanged(
        lambda: propose_multiobjective(
            s, bounds, q=2, num_restarts=4, raw_samples=32, mc_samples=32, seed=88
        )
    )


def test_analyze_does_not_mutate_global_rng():
    df = _sheet(seed=7)
    _assert_global_rng_unchanged(lambda: _analyze(df.copy(), target="titer"))
