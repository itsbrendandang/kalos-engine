"""Focused regression tests for P0 ML correctness & frontier CV calibration fixes."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalos.core.evaluation import grouped_cv_report
from kalos.core.feasibility import FeasibilityClassifier, feasibility_cv_report
from kalos.core.frontier import WarpedSparseGP

# --- 1. FeasibilityClassifier prior-odds calibration ------------------------- #


def test_feasibility_classifier_calibrated_to_imbalanced_base_rate() -> None:
    """Bayes prior-odds intercept correction restores empirical base rate under imbalance."""
    rng = np.random.default_rng(101)
    n = 400
    X = rng.normal(0.0, 1.0, size=(n, 3))
    # Pure 85% feasible / 15% infeasible (weak/no feature signal):
    # unbalanced-corrected P(feasible) should average ~0.85, NOT ~0.50.
    y_bin = (rng.random(n) < 0.85).astype(int)
    empirical_rate = float(np.mean(y_bin))

    clf = FeasibilityClassifier().fit(X, y_bin)
    assert clf.fitted
    p = clf.predict_proba(X)
    assert abs(float(np.mean(p)) - empirical_rate) < 0.04

    # Mixed continuous + categorical path must also match empirical base rate
    X_mix = np.column_stack([X[:, :2], rng.integers(0, 3, size=n)])
    clf_mix = FeasibilityClassifier(cat_dims=[2], cat_cardinalities=[3]).fit(X_mix, y_bin)
    assert clf_mix.fitted
    p_mix = clf_mix.predict_proba(X_mix)
    assert abs(float(np.mean(p_mix)) - empirical_rate) < 0.04


def test_feasibility_classifier_torch_gate_parity_under_imbalance() -> None:
    """`torch_gate_params()` and `torch_gate_spec()` stay exact with calibrated `predict_proba()`."""
    torch = pytest.importorskip("torch")
    from kalos.core.optimize import _FeasibilityGate

    rng = np.random.default_rng(202)
    n = 120
    x0 = rng.uniform(0.0, 10.0, size=n)
    x1 = rng.uniform(-2.0, 2.0, size=n)
    # ~80% feasible with real signal
    logit = 1.6 + 0.8 * (x0 - 5.0) - 0.5 * x1
    y_bin = (logit + rng.normal(0.0, 0.5, size=n) > 0.0).astype(int)
    assert 0.65 < float(np.mean(y_bin)) < 0.90

    # Continuous-only parity
    X_cont = np.column_stack([x0, x1])
    clf_cont = FeasibilityClassifier().fit(X_cont, y_bin)
    mean, scale, coef, intercept = clf_cont.torch_gate_params()
    gate_cont = _FeasibilityGate(mean, scale, coef, intercept)
    p_torch = torch.exp(gate_cont.log_p_feasible(torch.tensor(X_cont, dtype=torch.double))).numpy()
    assert np.allclose(p_torch, clf_cont.predict_proba(X_cont), atol=1e-12)

    # Mixed continuous + categorical parity
    cat = rng.integers(0, 3, size=n)
    X_mix = np.column_stack([x0, cat, x1])
    clf_mix = FeasibilityClassifier(cat_dims=[1], cat_cardinalities=[3]).fit(X_mix, y_bin)
    gate_mix = _FeasibilityGate.from_spec(clf_mix.torch_gate_spec())
    p_mix_torch = torch.exp(
        gate_mix.log_p_feasible(torch.tensor(X_mix, dtype=torch.double))
    ).numpy()
    assert np.allclose(p_mix_torch, clf_mix.predict_proba(X_mix), atol=1e-12)

    # CV ECE on imbalanced data should be well-calibrated (low ECE)
    rep = feasibility_cv_report(X_cont, y_bin.astype(float), n_splits=5, seed=0)
    assert rep["evaluable"] is True
    assert rep["auc"] > 0.80
    assert rep["ece"] < 0.15


# --- 2. propose_multiobjective pending clamping & alternating constraints --- #


def test_propose_multiobjective_does_not_clip_pending_to_fixed_features(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """In-flight pending points on another clone must not be clipped to fixed_features."""
    pytest.importorskip("torch")
    pytest.importorskip("botorch")
    import kalos.core.multiobjective as mo_mod
    from kalos.core.multiobjective import (
        MultiObjectiveSurrogate,
        propose_multiobjective,
    )

    rng = np.random.default_rng(7)
    X = np.column_stack([rng.uniform(0.0, 1.0, 12), np.array([0.0] * 6 + [1.0] * 6)])
    Y = np.column_stack([X[:, 0] + 0.5 * X[:, 1], 1.0 - X[:, 0] + 0.2 * X[:, 1]])
    bounds = np.array([[0.0, 0.0], [1.0, 1.0]])
    s = MultiObjectiveSurrogate().fit(X, Y, bounds=bounds, cat_dims=[1])

    seen_pending: list[np.ndarray | None] = []
    orig = mo_mod.qLogNoisyExpectedHypervolumeImprovement

    class _SpyAcq(orig):  # type: ignore[misc, valid-type]
        def __init__(self, *args, **kwargs):
            xp = kwargs.get("X_pending")
            seen_pending.append(None if xp is None else xp.detach().cpu().numpy().copy())
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(mo_mod, "qLogNoisyExpectedHypervolumeImprovement", _SpyAcq)
    pending = np.array([[0.42, 1.0]])  # in-flight on clone 1 while proposing for fixed clone 0
    propose_multiobjective(
        s,
        bounds,
        q=1,
        num_restarts=2,
        raw_samples=16,
        mc_samples=16,
        cat_dims=[1],
        cat_cardinalities=[2],
        fixed_features={1: 0.0},
        pending=pending,
        seed=0,
    )
    assert seen_pending and seen_pending[0] is not None
    assert seen_pending[0][0, 1] == pytest.approx(1.0)


def test_propose_multiobjective_rejects_inequality_constraints_on_alternating_path() -> None:
    """When free categorical combos > MAX_MIXED_COMBOS, inequality_constraints raises ValueError."""
    pytest.importorskip("torch")
    pytest.importorskip("botorch")
    from kalos.core.multiobjective import (
        MultiObjectiveSurrogate,
        propose_multiobjective,
    )

    rng = np.random.default_rng(13)
    n = 16
    # 2 categorical dims with cardinalities 9 x 9 = 81 > MAX_MIXED_COMBOS (64)
    X = np.column_stack([
        rng.uniform(0.0, 1.0, n),
        rng.integers(0, 9, n).astype(float),
        rng.integers(0, 9, n).astype(float),
    ])
    Y = np.column_stack([X[:, 0] + 0.1 * X[:, 1], 1.0 - X[:, 0] + 0.1 * X[:, 2]])
    bounds = np.array([[0.0, 0.0, 0.0], [1.0, 8.0, 8.0]])
    s = MultiObjectiveSurrogate().fit(X, Y, bounds=bounds, cat_dims=[1, 2])

    with pytest.raises(ValueError, match="MAX_MIXED_COMBOS"):
        propose_multiobjective(
            s,
            bounds,
            q=1,
            cat_dims=[1, 2],
            cat_cardinalities=[9, 9],
            inequality_constraints=[([0], [-1.0], -0.8)],
            seed=0,
        )


# --- 3. WarpedSparseGP fixed-noise predictive std --------------------------- #


@pytest.mark.parametrize("use_output_warp", [False, True])
def test_warped_sparse_gp_fixed_noise_observation_std(use_output_warp: bool) -> None:
    """Fitted with fixed assay noise, observation_noise=True includes that variance."""
    rng = np.random.default_rng(31)
    d = 2
    n = 28
    bounds = np.array([[0.0, 0.0], [1.0, 1.0]])
    X = rng.uniform(0.0, 1.0, size=(n, d))
    sigma_true = 0.6
    noise_var = np.full(n, sigma_true**2, dtype=float)
    y = 5.0 + 2.0 * np.sin(np.pi * X[:, 0]) + 1.5 * X[:, 1] + rng.normal(0.0, sigma_true, size=n)

    gp = WarpedSparseGP(
        use_input_warp=False, use_output_warp=use_output_warp, robust=False
    ).fit(X, y, bounds, noise=noise_var, seed=31)

    _, std_lat = gp.posterior(X[:6], observation_noise=False)
    mean_obs, std_obs = gp.posterior(X[:6], observation_noise=True)
    mean_cov, cov_obs = gp.posterior_cov(X[:6], observation_noise=True)

    # Predictive std with observation noise must be strictly larger and reflect ~sigma_true
    assert np.all(std_obs > std_lat + 0.15)
    assert float(np.median(std_obs)) >= 0.75 * sigma_true
    assert np.allclose(mean_obs, mean_cov, atol=1e-10)
    assert np.allclose(cov_obs, cov_obs.T, atol=1e-12)
    assert np.all(np.linalg.eigvalsh(cov_obs) >= -1e-10)


# --- 4. KALOS_FRONTIER_ENGINE=1 CV-vs-proposal surrogate alignment ---------- #


def test_grouped_cv_report_uses_custom_surrogate_factory() -> None:
    """`grouped_cv_report` delegates fold fitting to `surrogate_factory` when supplied."""
    rng = np.random.default_rng(5)
    n = 20
    X = rng.uniform(0.0, 1.0, size=(n, 2))
    y = 3.0 * X[:, 0] - 2.0 * X[:, 1] + rng.normal(0.0, 0.05, size=n)
    groups = np.arange(n)
    bounds = np.array([[0.0, 0.0], [1.0, 1.0]])

    calls = 0

    class _DummySurrogate:
        def fit(self, X_tr, y_tr, *, bounds=None, cat_dims=None):
            nonlocal calls
            calls += 1
            self._coef = np.linalg.lstsq(
                np.column_stack([X_tr, np.ones(len(X_tr))]), y_tr, rcond=None
            )[0]
            return self

        def posterior(self, X_te, *, observation_noise=False):
            _ = observation_noise
            pred = np.column_stack([X_te, np.ones(len(X_te))]) @ self._coef
            return pred, np.full(len(X_te), 0.1)

    rep = grouped_cv_report(
        X,
        y,
        groups=groups,
        n_splits=4,
        bounds=bounds,
        n_boot=20,
        surrogate_factory=_DummySurrogate,
    )
    assert calls == 4
    assert rep["spearman"] > 0.95


def test_analyze_frontier_engine_uses_warped_sparse_gp_for_cv(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When KALOS_FRONTIER_ENGINE=1 is eligible, trust CV calibrates WarpedSparseGP."""
    import kalos.core.evaluation as eval_mod
    from kalos.portal.analysis import _analyze

    rng = np.random.default_rng(42)
    n = 18
    x1 = rng.uniform(1.0, 10.0, size=n)
    x2 = rng.uniform(6.0, 8.0, size=n)
    y = 2.0 + 0.5 * x1 - 0.8 * (x2 - 7.0) ** 2 + rng.normal(0.0, 0.1, size=n)
    df = pd.DataFrame({
        "glucose": np.round(x1, 3),
        "ph": np.round(x2, 3),
        "titer": np.round(np.maximum(y, 0.2), 3),
    })

    seen_factories: list[object] = []
    orig_cv = eval_mod.grouped_cv_report

    def _spy_cv(*args, **kwargs):
        seen_factories.append(kwargs.get("surrogate_factory"))
        return orig_cv(*args, **kwargs)

    monkeypatch.setattr(eval_mod, "grouped_cv_report", _spy_cv)

    # Frontier enabled: CV must receive a WarpedSparseGP-backed factory
    monkeypatch.setenv("KALOS_FRONTIER_ENGINE", "1")
    out_f = _analyze(df, "titer")
    assert out_f["model_diagnostics"]["surrogate_kind"] == "warped_sparse_gp"
    assert seen_factories and seen_factories[0] is not None
    probe = seen_factories[0]()
    probe.fit(
        np.column_stack([x1, x2]),
        y,
        bounds=np.array([[1.0, 6.0], [10.0, 8.0]]),
    )
    assert isinstance(probe._model, WarpedSparseGP)

    # Default (frontier off): CV receives surrogate_factory=None
    seen_factories.clear()
    monkeypatch.delenv("KALOS_FRONTIER_ENGINE", raising=False)
    _analyze(df, "titer")
    assert seen_factories and all(f is None for f in seen_factories)
