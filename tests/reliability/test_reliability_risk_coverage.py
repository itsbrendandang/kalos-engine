"""Selective-prediction accounting."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.reliability.risk_coverage import (
    abstention_report,
    aurc,
    aurc_reference,
    risk_coverage_curve,
)


def test_curve_by_hand_and_ties():
    c = risk_coverage_curve([0, 1, 0, 1], [4, 3, 2, 1])
    assert c["coverage"] == [0.25, 0.5, 0.75, 1.0]
    np.testing.assert_allclose(c["risk"], [0, 0.5, 1 / 3, 0.5])
    assert aurc([0, 1, 0, 1], [4, 3, 2, 1]) == pytest.approx((0 + 0.5 + 1 / 3 + 0.5) / 4)
    tied = risk_coverage_curve([0, 1, 0, 1], [1, 1, 1, 1])
    np.testing.assert_allclose(tied["risk"], [0.5] * 4)
    # order of tied inputs does not matter
    assert aurc([1, 0, 0, 1], [1, 1, 2, 2]) == aurc([0, 1, 1, 0], [1, 1, 2, 2])


@pytest.mark.parametrize("seed", range(10))
def test_monotonic_properties_and_oracle_beats_random(seed):
    rng = np.random.default_rng(seed)
    e = rng.exponential(size=60)
    oracle = risk_coverage_curve(e, -e)
    assert np.all(np.diff(oracle["risk"]) >= -1e-12)  # oracle risk is non-decreasing in coverage
    assert np.all(np.diff(oracle["coverage"]) > 0)
    anyc = risk_coverage_curve(e, rng.random(60))
    assert anyc["risk"][-1] == pytest.approx(e.mean())  # full coverage = always-answer risk
    ref = aurc_reference(e)
    assert ref["oracle"] <= ref["random"]
    assert ref["oracle"] <= aurc(e, rng.random(60)) + 1e-12
    worst = aurc(e, e)
    assert worst >= ref["random"] >= ref["oracle"]
    # mean AURC of random confidences approaches the mean error
    sims = np.mean([aurc(e, rng.random(60)) for _ in range(400)])
    assert sims == pytest.approx(ref["random"], rel=0.05)


def test_abstention_report_does_not_credit_refusing_at_random():
    rng = np.random.default_rng(0)
    e = rng.random(400)
    informative = ["reliable" if v < 0.4 else "exploratory" for v in e]
    rep = abstention_report(informative, e)
    assert rep["risk_answered"] < rep["risk_always_answer"] < rep["risk_abstained"]
    assert rep["beats_random_abstention"] is True and rep["p_random_at_least_as_good"] < 0.01
    assert rep["coverage"] == pytest.approx(np.mean(e < 0.4))
    assert rep["random_abstention"]["expected_risk"] == rep["risk_always_answer"]
    uninformative = rng.choice(["reliable", "exploratory"], size=400).tolist()
    rep2 = abstention_report(uninformative, e)
    assert rep2["beats_random_abstention"] is False or rep2["p_random_at_least_as_good"] > 0.01
    assert abs(rep2["selective_gain"]) < 0.06


def test_abstention_report_edge_cases():
    e = [0.1, 0.9, 0.5]
    none = abstention_report(["refused"] * 3, e)
    assert none["coverage"] == 0 and none["risk_answered"] is None and none["risk_always_answer"] == pytest.approx(0.5)
    everything = abstention_report([True, True, True], e)
    assert everything["coverage"] == 1 and everything["selective_gain"] == pytest.approx(0)
    assert everything["beats_random_abstention"] is False
    with pytest.raises(ValueError):
        abstention_report(["reliable"], e)
    with pytest.raises(ValueError):
        abstention_report([1.5, 2, 3], e)
    with pytest.raises(ValueError):
        risk_coverage_curve([-1.0], [1.0])
