"""Bioprocess twin: model invariants, provenance, refusals and next-run prediction (SYNTHETIC data)."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.twins import (
    BioprocessTwin,
    DataError,
    FedBatchBioreactor,
    constant_feed,
    exponential_feed,
    run_from_measurements,
    simulate,
)

THETA = np.array([0.35, 0.4, 0.5, 0.25, 0.008])
T = np.arange(0.0, 24.1, 2.0)


def _run(s0, feed, seed, label, *, sigma=0.02, t=T):
    truth = FedBatchBioreactor(s_feed=400.0)
    y = simulate(truth, THETA, s0, t, feed, kind="synthetic_reference", method="LSODA").observations
    rng = np.random.default_rng(seed)
    y = np.clip(y + (sigma * np.abs(y) + 0.01) * rng.standard_normal(y.shape), 0.0, None)
    return run_from_measurements(t, y[:, 0], y[:, 1], y[:, 2], v0=s0[3], kind="synthetic_reference",
                                 feed=feed, label=label)


@pytest.fixture(scope="module")
def twin() -> BioprocessTwin:
    runs = [_run((0.2, 15.0, 0.0, 2.0), constant_feed(0.010, start=10.0), 1, "r1"),
            _run((0.3, 20.0, 0.0, 2.0), constant_feed(0.020, start=10.0), 2, "r2"),
            _run((0.4, 10.0, 0.0, 2.0), constant_feed(0.030, start=8.0), 3, "r3")]
    return BioprocessTwin(s_feed=400.0, seed=0, n_samples=80).fit(runs, budget=300)


def test_model_conserves_substrate_and_stays_non_negative():
    sys_ = FedBatchBioreactor(s_feed=400.0)
    tr = simulate(sys_, THETA, (0.3, 20.0, 0.0, 2.0), np.linspace(0, 30, 61), constant_feed(0.02, start=8.0),
                  method="LSODA")
    checks = {c.name: c for c in sys_.physical_checks(tr.t, tr.states, THETA, forced=True)}
    assert all(c.passed for c in checks.values()), [c.detail for c in checks.values() if not c.passed]
    assert tr.states[-1, 3] == pytest.approx(2.0 + 0.02 * 22.0, rel=1e-5)  # volume = V0 + fed volume
    # Batch phase with no feed: biomass can only rise while substrate falls.
    batch = simulate(sys_, THETA, (0.3, 20.0, 0.0, 2.0), np.linspace(0, 6, 13), None, method="LSODA")
    assert (np.diff(batch.states[:, 0]) > 0).all() and (np.diff(batch.states[:, 1]) < 0).all()


def test_feed_profiles():
    f = constant_feed(0.02, start=5.0, stop=10.0)
    assert (f(4.9), f(5.0), f(9.9), f(10.0)) == (0.0, 0.02, 0.02, 0.0)
    g = exponential_feed(0.01, 0.1, start=2.0, max_rate=0.015)
    assert g(1.0) == 0.0 and g(2.0) == pytest.approx(0.01) and g(30.0) == 0.015
    with pytest.raises(DataError):
        constant_feed(-1.0)


def test_runs_need_an_explicit_kind_and_refuse_missing_values():
    with pytest.raises(TypeError):
        run_from_measurements(T, T, T, T, v0=2.0)  # type: ignore[call-arg]
    bad = np.ones(len(T))
    bad[3] = np.nan
    with pytest.raises(DataError, match=r"substrate.*row\(s\) \[3\].*nothing is imputed"):
        run_from_measurements(T, np.ones(len(T)), bad, np.ones(len(T)), v0=2.0, kind="measured")
    r = run_from_measurements(T, np.ones(len(T)), np.ones(len(T)), np.ones(len(T)), v0=2.0,
                              kind="synthetic_reference")
    with pytest.raises(DataError, match="refusing to relabel"):
        r.relabel("measured")


def test_fit_recovers_parameters_and_reports_provenance(twin: BioprocessTwin):
    st = twin.status()
    assert st["fitted"] and st["can_predict"] and st["data_kinds"] == ["synthetic_reference"]
    assert st["wet_lab_verified"] is False
    est = np.array([st["parameters"][n]["estimate"] for n in FedBatchBioreactor.param_names])
    # mu_max, Yxs, alpha are well determined by these runs; Ks and beta are looser.
    assert est[[0, 2, 3]] == pytest.approx(THETA[[0, 2, 3]], rel=0.15)
    assert st["identifiability"] in ("identifiable", "weakly identifiable")
    assert all(isinstance(v["at_bound"], bool) for v in st["parameters"].values())


def test_prediction_of_an_unseen_run_is_labelled_and_close(twin: BioprocessTwin):
    s0, feed = (0.3, 15.0, 0.0, 2.0), constant_feed(0.015, start=9.0)
    pred = twin.predict_run(s0, T, feed, label="next")
    assert pred.status == "predicted" and pred.kind == "predicted" and pred.wet_lab_verified is False
    assert "not a calibrated interval" in pred.caveat and pred.extrapolation == []
    truth = simulate(FedBatchBioreactor(s_feed=400.0), THETA, s0, T, feed, method="LSODA").observations
    f = pred.final["P"]
    assert f["lower"] < f["central"] < f["upper"]
    assert abs(f["central"] - truth[-1, 2]) < 0.15 * truth[-1, 2]
    assert pred.lower.shape == pred.upper.shape == (len(T), 3) and (pred.lower <= pred.upper).all()
    d = pred.to_dict()
    assert d["kind"] == "predicted" and d["wet_lab_verified"] is False and d["status"] == "predicted"
    # Deterministic for a fixed seed.
    again = twin.predict_run(s0, T, feed, label="next")
    assert np.array_equal(again.median, pred.median)


def test_a_run_outside_the_fitted_range_is_flagged(twin: BioprocessTwin):
    pred = twin.predict_run((0.3, 60.0, 0.0, 2.0), np.arange(0.0, 40.1, 2.0), constant_feed(0.2, start=9.0))
    text = " ".join(pred.extrapolation)
    assert "initial S" in text and "peak feed rate" in text and "duration" in text


def test_ranking_orders_predicted_candidates_by_final_product(twin: BioprocessTwin):
    cands = [{"label": "low", "s0": (0.3, 15.0, 0.0, 2.0), "t_eval": T, "feed": constant_feed(0.010, start=9.0)},
             {"label": "high", "s0": (0.3, 15.0, 0.0, 2.0), "t_eval": T, "feed": constant_feed(0.028, start=9.0)}]
    ranked = twin.rank_candidates(cands)
    assert [p.label for p in ranked] == ["high", "low"]
    assert ranked[0].final["P"]["central"] > ranked[1].final["P"]["central"]
    with pytest.raises(DataError):
        twin.rank_candidates(cands, by="V")


def test_too_little_data_is_not_judged_with_a_reason_and_a_fix():
    short = _run((0.2, 15.0, 0.0, 2.0), None, 5, "short", t=np.array([0.0, 4.0, 8.0]))
    t = BioprocessTwin(s_feed=400.0).fit([short])
    st = t.status()
    assert st["can_predict"] is False and "at least 15" in st["reason"] and st["fix"]
    pred = t.predict_run((0.2, 15.0, 0.0, 2.0), T)
    assert pred.status == "not_judged" and pred.median is None and pred.final == {} and pred.fix
    val = t.validate()
    assert val.status == "not_judged" and "at least 3" in val.reason


def test_unfitted_twin_and_bad_inputs():
    t = BioprocessTwin()
    assert t.predict_run((0.2, 15.0, 0.0, 2.0), T).status == "not_judged"
    with pytest.raises(DataError):
        t.predict_run((0.2, 15.0, 0.0, 0.0), T)
    with pytest.raises(DataError):
        t.fit([])


@pytest.mark.slow
def test_leave_one_run_out_reports_measured_hit_rate(twin: BioprocessTwin):
    val = twin.validate(budget=200)
    assert val.status == "measured" and val.n_runs == 3 and val.n_points == 3 * (len(T) - 1)
    assert 0.6 <= val.band_hit_rate <= 1.0  # a 90% band: a band that covers little must fail this
    assert 0.0 <= val.band_hit_rate <= 1.0 and set(val.nrmse_by_channel) == {"X", "S", "P"}
    assert len(val.per_run) == 3 and val.data_kinds == ["synthetic_reference"]
