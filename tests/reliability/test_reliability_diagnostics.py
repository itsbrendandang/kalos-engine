"""Diagnostics: outliers, residuals, replicates, shift, extrapolation, disagreement."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.reliability.diagnostics import (
    distribution_shift,
    extrapolation_score,
    model_disagreement,
    outlier_report,
    replicate_summary,
    residual_analysis,
)


def test_outlier_report_flags_planted_outliers_only():
    rng = np.random.default_rng(0)
    z = rng.standard_normal(200)
    z[[17, 101]] = [9.0, -12.0]
    rep = outlier_report(z)
    assert rep["available"] and set(rep["indices"][:2]) == {17, 101}
    assert rep["indices"][0] == 101 and rep["n_flagged"] <= 4
    assert outlier_report(np.zeros(10))["available"] is False
    assert outlier_report([0.1, 0.2])["available"] is False


def test_residual_analysis_detects_bias_and_heteroscedasticity():
    rng = np.random.default_rng(1)
    mu = rng.uniform(1, 10, 400)
    clean = residual_analysis(mu + rng.standard_normal(400), mu, np.ones(400))
    assert abs(clean["bias"]["t_ratio"]) < 3
    assert clean["heteroscedasticity"]["p_value_prediction"] > 0.001
    assert clean["normality"]["std_standardized_residual"] == pytest.approx(1.0, abs=0.15)
    assert clean["heteroscedasticity"]["spearman_abs_resid_vs_std"] is None  # constant sd
    biased = residual_analysis(mu + 1.0 + rng.standard_normal(400), mu, np.ones(400))
    assert biased["bias"]["t_ratio"] > 8
    het = residual_analysis(mu + mu * rng.standard_normal(400), mu, np.ones(400))
    assert het["heteroscedasticity"]["spearman_abs_resid_vs_prediction"] > 0.3
    assert het["heteroscedasticity"]["p_value_prediction"] < 1e-6
    heavy = residual_analysis(mu + rng.standard_t(1.5, 400), mu, np.ones(400))
    assert heavy["normality"]["shapiro_p"] < 1e-6
    with pytest.raises(ValueError):
        residual_analysis([1, 2, 3], [1, 2, 3], [1, 0, 1])


def test_replicate_summary_pure_error_by_hand():
    X = np.array([[0.0, 1.0], [0.0, 1.0], [2.0, 3.0], [2.0, 3.0], [2.0, 3.0], [5.0, 5.0]])
    y = np.array([1.0, 3.0, 4.0, 6.0, 8.0, 0.0])
    rep = replicate_summary(X, y)
    # group variances 2 (dof 1) and 4 (dof 2): pooled (1*2 + 2*4) / 3
    assert rep["available"] and rep["degrees_of_freedom"] == 3 and rep["n_replicated_groups"] == 2
    assert rep["pure_error_variance"] == pytest.approx(10 / 3)
    none = replicate_summary(np.arange(8.0).reshape(4, 2), np.arange(4.0))
    assert none["available"] is False and none["pure_error_variance"] is None


def test_distribution_shift_fires_on_shift_and_not_on_iid():
    rng = np.random.default_rng(2)
    X = rng.random((120, 3))
    same = distribution_shift(X, rng.random((120, 3)), seed=0)
    assert same["auc"] < 0.65 and same["min_p_value_bonferroni"] > 0.01
    X_new = rng.random((120, 3))
    X_new[:, 1] += 0.6
    moved = distribution_shift(X, X_new, feature_names=["a", "b", "c"], seed=0)
    assert moved["auc"] > 0.9 and moved["min_p_value_bonferroni"] < 1e-6
    worst = max(moved["features"], key=lambda f: f["ks_statistic"])
    assert worst["feature"] == "b"
    assert distribution_shift(X, X_new, seed=0)["auc"] == moved["auc"]  # deterministic
    tiny = distribution_shift(X, X_new[:3])
    assert tiny["auc"] is None and "reason" in tiny


def test_extrapolation_flags_out_of_box_and_far_points():
    rng = np.random.default_rng(3)
    X = rng.random((80, 2))
    bounds = [[0.0, 0.0], [1.0, 1.0]]
    inside = extrapolation_score(X, rng.random((200, 2)), bounds)
    assert inside["fraction_out_of_box"] == 0.0 and inside["fraction_flagged"] < 0.2
    q = np.array([[0.5, 0.5], [1.5, 0.5], [0.5, -0.2], [3.0, 3.0]])
    rep = extrapolation_score(X, q, bounds)
    assert rep["out_of_box"] == [False, True, True, True]
    assert rep["flagged"][1:] == [True, True, True] and rep["fraction_out_of_box"] == 0.75
    assert rep["nn_ratio"][3] > rep["nn_ratio"][1] > rep["nn_ratio"][0]
    assert rep["mahalanobis"][3] > rep["mahalanobis_reference"] > rep["mahalanobis"][0]
    # a hole inside the box: in-bounds but far from every training row
    ring = X[np.linalg.norm(X - 0.5, axis=1) > 0.3]
    hole = extrapolation_score(ring, np.array([[0.5, 0.5]]), bounds)
    assert hole["out_of_box"] == [False] and hole["flagged"] == [True]
    with pytest.raises(ValueError):
        extrapolation_score(X, q, [[0, 0, 0], [1, 1, 1]])


def test_model_disagreement():
    mean_a, mean_b = np.array([0.0, 0.0, 0.0]), np.array([0.1, 0.0, 5.0])
    sd = np.ones(3)
    rep = model_disagreement([(mean_a, sd), (mean_b, sd)])
    assert rep["n_models"] == 2 and rep["ratio"][1] == 0.0
    assert rep["ratio"][2] == pytest.approx(5.0 / np.sqrt(2))
    assert rep["max_pairwise_standardized_difference"][2] == pytest.approx(5.0 / np.sqrt(2))
    assert rep["fraction_ratio_above_1"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        model_disagreement([(mean_a, sd)])
    with pytest.raises(ValueError):
        model_disagreement([(mean_a, sd), (mean_b[:2], sd[:2])])


def test_replicated_designs_do_not_trigger_false_shift_or_extrapolation():
    rng = np.random.default_rng(7)
    recipes = rng.random((40, 3))
    X = np.repeat(recipes, 3, axis=0)  # every recipe measured three times
    X_new = rng.random((60, 3))
    ext = extrapolation_score(X, X_new, bounds=[[0, 0, 0], [1, 1, 1]])
    assert np.isfinite(ext["nn_ratio"]).all() and ext["fraction_flagged"] < 0.25
    shift = distribution_shift(X, X_new, seed=0)
    assert shift["n_train"] == 120 and shift["n_train_unique"] == 40 and shift["auc"] < 0.7
