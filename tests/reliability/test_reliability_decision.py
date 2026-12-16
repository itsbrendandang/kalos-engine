"""The four decision states, the reasons list, JSON round-trip and the mapping
from the existing promotion gates (which are not modified)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kalos.core.gates import GatesConfig, check_gates
from kalos.reliability import (
    Reason,
    ReliabilityConfig,
    ReliabilityDecision,
    assess,
    assess_predictions,
    cross_validate,
    from_promotion_result,
    grouped_kfold,
)
from kalos.reliability.diagnostics import extrapolation_score, outlier_report


def _calibrated(n=300, seed=0, noise=0.5):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=n)
    sd = np.full(n, noise)
    return mu + noise * rng.standard_normal(n), mu, sd


def _codes(decision, passed):
    return {r.code for r in decision.reasons if r.passed is passed}


def test_reliable_when_every_check_passes():
    y, mu, sd = _calibrated()
    d = assess_predictions(y, mu, sd, n_groups=30, extrapolation=0.05)
    assert d.state == "reliable" and d.gate_status == "passed"
    assert not d.failed and not d.not_judged
    assert {"inputs_valid", "min_points", "min_groups", "rank_skill", "rank_skill_ci",
            "coverage_not_below_nominal", "coverage_not_above_nominal", "calibration_ece",
            "extrapolation"} == _codes(d, True)
    assert d.metrics["coverage_ci_low"] <= 0.9 <= d.metrics["coverage_ci_high"]
    assert "No action needed" in d.actionable_fix


def test_false_alarm_rate_on_calibrated_data_is_small():
    states = [assess_predictions(*_calibrated(n=60, seed=200 + s)).state for s in range(100)]
    assert states.count("reliable") >= 85


def test_exploratory_for_overconfident_underconfident_and_unskilled():
    y, mu, sd = _calibrated()
    over = assess_predictions(y, mu, sd * 0.4)
    assert over.state == "exploratory" and "coverage_not_below_nominal" in _codes(over, False)
    assert "too narrow" in over.actionable_fix
    under = assess_predictions(y, mu, sd * 3.0)
    assert under.state == "exploratory" and "coverage_not_above_nominal" in _codes(under, False)
    assert "calibration_ece" in _codes(under, False)
    lenient = assess_predictions(y, mu, sd * 3.0, config=ReliabilityConfig(flag_overcoverage=False, max_ece=1.0))
    assert lenient.state == "reliable"
    rng = np.random.default_rng(5)
    noise = assess_predictions(rng.normal(size=300), rng.normal(size=300), np.ones(300) * 1.4)
    assert noise.state == "exploratory" and "rank_skill" in _codes(noise, False)
    const = assess_predictions(y, np.zeros_like(y), np.full_like(y, y.std()))
    assert const.state == "exploratory" and const.metrics["spearman"] is None
    extr = assess_predictions(y, mu, sd, extrapolation={"fraction_flagged": 0.6})
    assert extr.state == "exploratory" and _codes(extr, False) == {"extrapolation"}


def test_insufficient_evidence_lists_checks_as_not_judged():
    y, mu, sd = _calibrated(n=8)
    d = assess_predictions(y, mu, sd)
    assert d.state == "insufficient_evidence" and d.gate_status == "not_judged"
    assert _codes(d, False) == {"min_points"}
    assert {"rank_skill", "coverage_not_below_nominal", "calibration_ece"} <= _codes(d, None)
    assert "at least 20" in d.actionable_fix
    y, mu, sd = _calibrated(n=100)
    few_groups = assess_predictions(y, mu, sd, n_groups=3)
    assert few_groups.state == "insufficient_evidence" and _codes(few_groups, False) == {"min_groups"}
    assert assess_predictions([], [], []).state == "insufficient_evidence"


@pytest.mark.parametrize(("mutate", "code"), [
    (lambda y, mu, sd: (np.where(np.arange(len(y)) == 3, np.nan, y), mu, sd), "non_finite_input"),
    (lambda y, mu, sd: (y, np.where(np.arange(len(y)) == 0, np.inf, mu), sd), "non_finite_input"),
    (lambda y, mu, sd: (y, mu, np.where(np.arange(len(y)) == 1, -np.inf, sd)), "non_finite_input"),
    (lambda y, mu, sd: (y, mu[:5], sd), "length_mismatch"),
    (lambda y, mu, sd: (np.ones_like(y), mu, sd), "constant_target"),
    (lambda y, mu, sd: (y, mu, np.zeros_like(sd)), "non_positive_std"),
    (lambda y, mu, sd: (np.column_stack([y, y]), mu, sd), "not_one_dimensional"),
    (lambda y, mu, sd: (["<LOD"] * len(y), mu, sd), "not_numeric"),
])
def test_refused_for_invalid_inputs(mutate, code):
    d = assess_predictions(*mutate(*_calibrated(n=50)))
    assert d.state == "refused" and d.gate_status == "refused"
    assert [r.code for r in d.failed] == [code]
    assert d.failed[0].kind == "input" and d.actionable_fix
    json.dumps(d.to_dict())


def test_bad_arguments_raise():
    y, mu, sd = _calibrated(n=30)
    with pytest.raises(ValueError):
        assess_predictions(y, mu, sd, coverage=1.0)
    with pytest.raises(ValueError):
        assess_predictions(y, mu, sd, extrapolation=1.7)
    with pytest.raises(ValueError):
        ReliabilityConfig(min_points=2)


def test_to_dict_json_round_trip():
    y, mu, sd = _calibrated()
    for d in (assess_predictions(y, mu, sd, n_groups=12), assess_predictions(y, mu, sd * 0.3),
              assess_predictions(y[:5], mu[:5], sd[:5]), assess_predictions(y, mu[:5], sd)):
        payload = json.loads(json.dumps(d.to_dict(), allow_nan=False))
        back = ReliabilityDecision.from_dict(payload)
        assert back.state == d.state and back.actionable_fix == d.actionable_fix
        assert [r.code for r in back.reasons] == [r.code for r in d.reasons]
        assert back.to_dict() == payload
        assert all(isinstance(r, Reason) for r in back.reasons)
        for r in payload["reasons"]:
            assert set(r) == {"code", "message", "metric", "value", "threshold", "passed", "kind", "fix"}


def test_assess_on_cv_output_with_diagnostics():
    rng = np.random.default_rng(2)
    X = rng.random((80, 2))
    y = 3 * X[:, 0] + rng.normal(0, 0.2, 80)

    def linear(X_tr, y_tr, X_te):
        A = np.column_stack([np.ones(len(X_tr)), X_tr])
        beta, *_ = np.linalg.lstsq(A, y_tr, rcond=None)
        resid = y_tr - A @ beta
        return np.column_stack([np.ones(len(X_te)), X_te]) @ beta, np.full(len(X_te), resid.std(ddof=3))

    groups = np.repeat(np.arange(16), 5)
    cv = cross_validate(linear, X, y, grouped_kfold(groups, 4), groups=groups)
    inside = extrapolation_score(X, rng.random((50, 2)) * 0.8 + 0.1, bounds=[[0, 0], [1, 1]])
    d = assess(cv, extrapolation=inside, shift={"auc": 0.52}, outliers=outlier_report(cv.standardized_residuals))
    assert d.state == "reliable", [r.code for r in d.failed]
    assert d.metrics["n_folds"] == 4 and d.metrics["n_split_overlaps"] == 0
    outside = extrapolation_score(X, rng.random((50, 2)) + 2.0, bounds=[[0, 0], [1, 1]])
    d2 = assess(cv, extrapolation=outside, shift={"auc": 0.99})
    assert d2.state == "exploratory"
    assert {"extrapolation", "distribution_shift"} == {r.code for r in d2.failed}
    assert "outliers" in {r.code for r in d2.not_judged}


def test_assess_refuses_when_a_split_leaks():
    rng = np.random.default_rng(4)
    X = rng.random((60, 2))
    y = X[:, 0] + rng.normal(0, 0.1, 60)
    cv = cross_validate(lambda a, b, c: (np.full(len(c), b.mean()), np.full(len(c), b.std())),
                        X, y, grouped_kfold(np.arange(60), 5))
    cv.leakage[0]["n_index_overlap"] = 2  # a split that shares rows
    d = assess(cv)
    assert d.state == "refused" and "split_integrity" in {r.code for r in d.failed}
    assert "grouped splitter" in d.actionable_fix


def test_assess_flags_duplicate_rows_when_no_groups_declared():
    rng = np.random.default_rng(6)
    base = rng.random((40, 2))
    X = np.vstack([base, base])  # every row replicated, split at random
    y = 2 * X[:, 0] + rng.normal(0, 0.1, 80)

    def model(a, b, c):
        return np.full(len(c), b.mean()) + 2 * (c[:, 0] - a[:, 0].mean()), np.full(len(c), 0.12)

    cv = cross_validate(model, X, y, grouped_kfold(np.arange(80), 5, shuffle=True, seed=0))
    d = assess(cv)
    assert "duplicate_rows_across_split" in {r.code for r in d.failed} and d.state == "exploratory"


def test_from_promotion_result_preserves_gate_verdicts():
    cfg = GatesConfig()
    good = check_gates({"surrogate_spearman": 0.6, "feasibility_auc": 0.8, "ece": 0.05, "brier": 0.1}, cfg)
    d = from_promotion_result(good)
    assert good.passed and d.state == "reliable" and d.gate_status == "passed"
    assert {r.metric for r in d.reasons if r.passed} == set(good.metrics)

    bad = check_gates({"surrogate_spearman": 0.05, "feasibility_auc": 0.8, "ece": 0.05, "brier": 0.1,
                       "ece_n": 10}, cfg)
    d = from_promotion_result(bad)
    assert not bad.passed and bad.status == "failed" and d.state == "exploratory"
    assert [r.metric for r in d.failed] == ["surrogate_spearman"]
    assert any(r.code == "gate_not_judged" and r.metric == "ece" for r in d.not_judged)

    unmeasured = check_gates({"surrogate_spearman": float("nan"), "feasibility_not_applicable": "not applicable when minimizing"}, cfg)
    d = from_promotion_result(unmeasured)
    assert unmeasured.status == "not_measurable" and d.state == "insufficient_evidence"
    assert d.failed[0].code == "gate_unmeasured" and d.gate_status == "not_judged"
    json.dumps(d.to_dict(), allow_nan=False)
    # the gates themselves are untouched
    assert check_gates({}, cfg).passed is False
