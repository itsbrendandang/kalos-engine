"""Regression tests for defects found in the December 2026 review (SYNTHETIC data only)."""
from __future__ import annotations

from dataclasses import replace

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
from kalos.twins.evaluate import discrepancy_summary
from kalos.twins.service import sampled_feed
from kalos.twins.simulate import IntegrationError, add_measurement_noise

THETA = np.array([0.35, 0.4, 0.5, 0.25, 0.008])
T = np.arange(0.0, 24.1, 2.0)


@pytest.mark.parametrize("method", ["RK45", "LSODA"])
def test_a_short_feed_pulse_between_output_times_is_not_stepped_over(method):
    # No biomass or substrate: nothing moves except the volume, so the solver takes huge steps.
    sys_ = FedBatchBioreactor(s_feed=400.0)
    s0, t = (0.0, 0.0, 0.0, 2.0), np.array([0.0, 100.0, 200.0, 300.0])
    for feed in (constant_feed(1.0, start=150.0, stop=151.0),
                 sampled_feed([0.0, 150.0, 151.0], [0.0, 1.0, 0.0])):
        tr = simulate(sys_, THETA, s0, t, feed, method=method)
        assert tr.states[:, 3] == pytest.approx([2.0, 2.0, 3.0, 3.0], rel=1e-6)


def test_feed_window_and_cap_are_validated():
    with pytest.raises(DataError, match="must be after"):
        constant_feed(0.01, start=10.0, stop=5.0)
    with pytest.raises(DataError, match="must be after"):
        exponential_feed(0.01, 0.1, start=10.0, stop=10.0)
    with pytest.raises(DataError, match="cap"):
        exponential_feed(0.01, 0.1, max_rate=-1.0)


def test_a_state_above_the_limit_is_refused_even_without_a_crossing():
    with pytest.raises(IntegrationError, match="state limit"):
        simulate(FedBatchBioreactor(), THETA, (0.1, 1.0, 0.0, 2e12), np.array([0.0, 1.0]), None)


def test_simulated_noise_cannot_be_added_to_measured_data():
    run = run_from_measurements(T, np.linspace(1, 2, len(T)), np.linspace(9, 1, len(T)),
                                np.linspace(0, 1, len(T)), v0=2.0, kind="measured")
    with pytest.raises(DataError, match="measured"):
        add_measurement_noise(run, 0.1, seed=0)


def _run(s0, feed, seed, label, t=T):
    y = simulate(FedBatchBioreactor(s_feed=400.0), THETA, s0, t, feed, kind="synthetic_reference",
                 method="LSODA").observations
    rng = np.random.default_rng(seed)
    y = np.clip(y + (0.02 * np.abs(y) + 0.01) * rng.standard_normal(y.shape), 0.0, None)
    return run_from_measurements(t, y[:, 0], y[:, 1], y[:, 2], v0=s0[3], kind="synthetic_reference",
                                 feed=feed, label=label)


def _runs(t=T, shift=0.0):
    return [_run((0.2, 15.0, 0.0, 2.0), constant_feed(0.010, start=10.0 + shift), 1, "r1", t),
            _run((0.3, 20.0, 0.0, 2.0), constant_feed(0.020, start=10.0 + shift), 2, "r2", t),
            _run((0.4, 10.0, 0.0, 2.0), constant_feed(0.030, start=8.0 + shift), 3, "r3", t)]


def test_a_fit_that_runs_out_of_budget_is_refused_not_used():
    twin = BioprocessTwin(s_feed=400.0, seed=0, n_samples=40).fit(_runs(), budget=30)
    st = twin.status()
    assert st["can_predict"] is False and "did not converge" in st["reason"] and "budget" in st["fix"]
    pred = twin.predict_run((0.3, 15.0, 0.0, 2.0), T, constant_feed(0.02, start=10.0))
    assert pred.status == "not_judged"


def test_the_first_sample_is_an_input_and_is_not_counted_as_noise_information():
    twin = BioprocessTwin(s_feed=400.0, seed=0, n_samples=40).fit(_runs(), budget=300)
    assert twin.report is not None
    # 3 runs x 13 times x 3 channels = 117 residuals, 9 of them zero by construction, 5 parameters
    assert twin.report.dof == 117 - 9 - 5


def test_duration_warning_uses_elapsed_time_not_the_clock():
    t_late = T + 100.0  # the same 24 h runs, logged from clock time 100 h
    twin = BioprocessTwin(s_feed=400.0, seed=0, n_samples=40).fit(_runs(t_late, 100.0), budget=300)
    pred = twin.predict_run((0.3, 15.0, 0.0, 2.0), np.arange(0.0, 48.1, 2.0), constant_feed(0.02, start=10.0))
    assert any("duration 48 h exceeds the longest fitted run (24 h)" in n for n in pred.extrapolation)


def test_a_short_feed_peak_is_seen_by_the_extrapolation_check():
    twin = BioprocessTwin(s_feed=400.0, seed=0, n_samples=40).fit(_runs(), budget=300)
    spike = sampled_feed([0.0, 10.0, 10.01], [0.0, 1.0, 0.0])  # 36 s at 1 L/h, between the 200 samples
    pred = twin.predict_run((0.3, 15.0, 0.0, 2.0), T, spike)
    assert any("peak feed rate 1 L/h" in n for n in pred.extrapolation)


def test_an_offset_in_one_channel_is_structured_discrepancy():
    sys_ = FedBatchBioreactor(s_feed=400.0)
    ref = simulate(sys_, THETA, (0.3, 20.0, 0.0, 2.0), T, None, kind="synthetic_reference", method="LSODA")
    obs = ref.observations.copy()
    obs[:, 2] += 5.0  # product only; biomass and substrate fit exactly
    shifted = replace(ref, observations=obs)  # the initial state stays the true one
    out = discrepancy_summary(sys_, THETA, [shifted], noise_sigma=0.01)
    assert out["verdict"] == "structured discrepancy"


def _body():
    from test_twins_vessels import _body as body
    return body()


def test_route_refuses_unit_errors_booleans_and_flat_channels():
    import copy

    from fastapi.testclient import TestClient

    from kalos.api.app import app
    client = TestClient(app, raise_server_exceptions=False)
    base = _body()

    def post(change):
        b = copy.deepcopy(base)
        change(b)
        return client.post("/api/twin/bioprocess", json=b)

    def flat(b):
        n = len(b["runs"][0]["t_h"])
        for r in b["runs"]:
            r["product_g_l"] = [0.0] * n
        b["runs"][0]["product_g_l"][-1] = 1e-155

    def huge(b):
        b["runs"][0]["biomass_g_l"][0] = 1e308

    def boolean(b):
        b["s_feed_g_l"] = True

    for change in (huge, boolean):
        r = post(change)
        assert r.status_code == 422, (change.__name__, r.status_code, r.text[:200])
        assert set(r.json()) >= {"error", "code"}
    r = post(flat)  # was a 500 with a traceback
    assert r.status_code in (200, 422), r.text[:200]
    if r.status_code == 200:
        assert all(p["status"] == "not_judged" for p in r.json()["predictions"])
