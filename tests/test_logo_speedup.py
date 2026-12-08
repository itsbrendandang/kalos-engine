"""Tests for ML evaluation speedups: pre-indexed bootstrap, parallel LOGO, and OOF reuse."""
from __future__ import annotations

import numpy as np
import pandas as pd

from kalos.analysis import run as analysis_run
from kalos.core import evaluation
from kalos.domains import ColumnRoles


def test_logo_report_n_workers_matches_single_worker() -> None:
    rng = np.random.default_rng(7)
    n_groups = 6
    n_per = 3
    X = rng.uniform(0.0, 1.0, size=(n_groups * n_per, 2))
    groups = np.repeat([f"g{i}" for i in range(n_groups)], n_per)
    y = 2.0 * X[:, 0] - 0.5 * X[:, 1] + 0.05 * rng.normal(size=len(X))

    seq = evaluation.logo_report(X, y, groups, n_workers=1)
    par = evaluation.logo_report(X, y, groups, n_workers=2)
    assert par == seq


def test_grouped_cv_report_preindexed_bootstrap_is_deterministic() -> None:
    rng = np.random.default_rng(11)
    X = rng.uniform(0.0, 1.0, size=(18, 2))
    groups = np.repeat([f"r{i}" for i in range(6)], 3)
    y = X[:, 0] + 0.3 * X[:, 1]

    r1 = evaluation.grouped_cv_report(X, y, groups=groups, n_splits=5, n_repeats=2, random_state=42)
    r2 = evaluation.grouped_cv_report(X, y, groups=groups, n_splits=5, n_repeats=2, random_state=42)
    assert r1["spearman"] == r2["spearman"]
    assert r1["ci95"] == r2["ci95"]


def test_trust_reuses_repeat0_oof_for_logo_when_groups_le_5(monkeypatch) -> None:
    batches = np.repeat(["B1", "B2", "B3", "B4"], 4)
    idx = np.arange(16, dtype=float)
    pH = 6.0 + 0.1 * idx
    temp = 28.0 + 0.8 * (idx % 4)
    df = pd.DataFrame({
        "batch": batches,
        "pH": pH,
        "temp": temp,
        "titer": 1.5 * pH - 0.2 * temp + 5.0,
    })

    # Spy on evaluation.logo_report (lazy-imported in trust stage) to verify 0 calls
    called = 0
    orig_logo = evaluation.logo_report

    def _spy_logo(*args, **kwargs):
        nonlocal called
        called += 1
        return orig_logo(*args, **kwargs)

    monkeypatch.setattr(evaluation, "logo_report", _spy_logo)
    res = analysis_run._analyze(
        df, "titer", roles=ColumnRoles.from_dict({"target": "titer", "features": ["pH", "temp"], "groups": "batch"})
    )
    assert called == 0
    cv_logo = res["cv_logo"]
    assert cv_logo["n_groups"] == 4
    assert cv_logo["spearman"] == res["reliability"]["spearman"]
    assert cv_logo["reason"] is None

    # Verify it matches explicit logo_report on the same arrays
    explicit = orig_logo(df[["pH", "temp"]].to_numpy(float), df["titer"].to_numpy(float), df["batch"].tolist())
    assert cv_logo["n_oof"] == explicit["n_oof"]
    assert cv_logo["spearman"] == round(float(explicit["spearman"]), 3)
