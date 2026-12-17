"""The work bound on the two optional checks, and the zero floor on prediction bands.

SYNTHETIC data only. Timings behind the bounds are in docs/digital_twins.md 3.6; these
tests pin behaviour, not seconds, so they run with a small budget.
"""
from __future__ import annotations

import time

import numpy as np
import pytest

from kalos.twins import (
    BioprocessTwin,
    FedBatchBioreactor,
    constant_feed,
    run_from_measurements,
    simulate,
)
from kalos.twins import bioprocess as bp
from kalos.twins.service import (
    MAX_WORK_SCALE_UP,
    MAX_WORK_VALIDATE,
    bioprocess_twin_report,
)

THETA = np.array([0.35, 0.4, 0.5, 0.25, 0.008])


def _spec(i: int, s0, rate: float, start: float, vessel: str, t: np.ndarray) -> dict:
    feed = constant_feed(rate, start=start)
    y = simulate(FedBatchBioreactor(s_feed=400.0), THETA, s0, t, feed, kind="synthetic_reference",
                 method="LSODA").observations
    rng = np.random.default_rng(300 + i)
    y = np.clip(y + (0.02 * np.abs(y) + 0.01) * rng.standard_normal(y.shape), 0.0, None)
    return {"label": f"run-{i}", "kind": "synthetic_reference", "v0_l": s0[3], "t_h": t.tolist(),
            "biomass_g_l": y[:, 0].tolist(), "substrate_g_l": y[:, 1].tolist(),
            "product_g_l": y[:, 2].tolist(), "vessel": vessel,
            "feed": {"profile": "constant", "rate_l_h": rate, "start_h": start}}


def _work(n_runs: int, n_points: int) -> int:
    """`CHECK_WORK_METRIC`: runs x total time points."""
    return n_runs * n_runs * n_points


def _body(n_runs: int, n_points: int, **over) -> dict:
    t = np.linspace(0.0, 24.0, n_points)
    runs = []
    for i in range(n_runs):
        vessel = "shake_flask" if i < max(2, n_runs - 2) else "bench_bioreactor"
        v0 = 0.1 if vessel == "shake_flask" else 2.0
        s0 = (0.2 + 0.05 * i, 10.0 + 2.0 * i, 0.0, v0)
        rate = (0.0005 + 0.0005 * i) if vessel == "shake_flask" else (0.015 + 0.005 * i)
        runs.append(_spec(i, s0, rate, 8.0, vessel, t))
    body = {"s_feed_g_l": 400.0, "runs": runs, "candidates": [], "validate": True, "scale_up_check": True}
    body.update(over)
    return body


# ----------------------------------------------------------------- work bound


def test_a_request_above_the_bound_still_fits_and_says_the_check_was_not_run():
    # 8 runs x 60 points is the largest request the route accepts: work 3840, above both bounds.
    body = _body(8, 60)
    assert _work(8, 60) == 3840 > MAX_WORK_SCALE_UP
    started = time.perf_counter()
    out = bioprocess_twin_report(body, budget=60, n_samples=20)
    elapsed = time.perf_counter() - started

    work = out["check_work"]
    assert work["work"] == 8 * 480 and work["n_runs"] == 8 and work["n_points"] == 480
    assert work["validate_within_bound"] is False and work["scale_up_check_within_bound"] is False
    assert work["bound_validate"] == MAX_WORK_VALIDATE and work["bound_scale_up"] == MAX_WORK_SCALE_UP

    assert out["validation_requested"] is True and out["scale_up_check_requested"] is True
    for key, bound in (("validation", MAX_WORK_VALIDATE), ("scale_up_check", MAX_WORK_SCALE_UP)):
        chk = out[key]
        assert chk["status"] == "not_judged"
        assert "requested and not run" in chk["reason"]
        assert str(bound) in chk["reason"] and "3840" in chk["reason"] and "480 time points" in chk["reason"]
        assert "fewer runs" in chk["fix"] and "Python API" in chk["fix"]
        assert chk["band_hit_rate"] is None
    # the fit itself is still reported, and the refusal costs no extra fits
    assert out["twin"]["fitted"] is True
    assert elapsed < 90.0  # with the real budget the two checks alone measured 190 s at this size


def test_just_below_the_bound_the_checks_still_run():
    body = _body(3, 16)  # work = 3 runs x 48 time points = 144, just inside MAX_WORK_VALIDATE
    assert _work(3, 16) == 144 <= MAX_WORK_VALIDATE
    out = bioprocess_twin_report(body, budget=150, n_samples=40)
    assert out["check_work"]["validate_within_bound"] is True
    assert out["check_work"]["scale_up_check_within_bound"] is True
    assert out["validation"]["status"] == "measured" and out["validation"]["n_points"] > 0
    assert out["scale_up_check"]["status"] == "measured"
    assert "requested and not run" not in out["validation"]["reason"]


def test_the_scale_up_check_has_the_looser_bound_because_it_refits_once():
    # 5 x 16 (work 400): over the leave-one-run-out bound, inside the scale-up bound.
    # 8 x 30 (work 1920): over both.
    assert MAX_WORK_VALIDATE < _work(5, 16) <= MAX_WORK_SCALE_UP < _work(8, 30)
    body = _body(8, 30)
    out = bioprocess_twin_report(_body(5, 16), budget=60, n_samples=20)
    assert out["check_work"]["validate_within_bound"] is False
    assert out["check_work"]["scale_up_check_within_bound"] is True
    assert out["validation"]["status"] == "not_judged" and "requested and not run" in out["validation"]["reason"]
    assert out["scale_up_check"]["status"] in ("measured", "not_judged")
    assert "requested and not run" not in out["scale_up_check"]["reason"]
    out_big = bioprocess_twin_report(body, budget=60, n_samples=20)
    assert out_big["scale_up_check"]["status"] == "not_judged"
    assert "requested and not run" in out_big["scale_up_check"]["reason"]


def test_an_unrequested_check_is_not_reported_as_refused():
    out = bioprocess_twin_report(_body(8, 60, validate=False, scale_up_check=False), budget=60, n_samples=20)
    assert out["validation"] is None and out["scale_up_check"] is None
    assert out["validation_requested"] is False and out["scale_up_check_requested"] is False
    assert out["check_work"]["validate_within_bound"] is False  # still stated, so the caller can see why


# ------------------------------------------------------------- zero floor


def _twin_near_zero() -> BioprocessTwin:
    """Runs whose substrate is nearly exhausted: the band's lower edge wants to go below 0."""
    t = np.arange(0.0, 24.1, 2.0)
    runs = []
    for i, (s0, rate) in enumerate((((0.2, 8.0, 0.0, 2.0), 0.004), ((0.3, 6.0, 0.0, 2.0), 0.006),
                                    ((0.4, 5.0, 0.0, 2.0), 0.008))):
        feed = constant_feed(rate, start=10.0)
        y = simulate(FedBatchBioreactor(s_feed=400.0), THETA, s0, t, feed, kind="synthetic_reference",
                     method="LSODA").observations
        rng = np.random.default_rng(700 + i)
        y = np.clip(y + (0.03 * np.abs(y) + 0.02) * rng.standard_normal(y.shape), 0.0, None)
        runs.append(run_from_measurements(t, y[:, 0], y[:, 1], y[:, 2], v0=s0[3],
                                          kind="synthetic_reference", feed=feed, label=f"r{i}"))
    return BioprocessTwin(s_feed=400.0, seed=0, n_samples=80).fit(runs, budget=300)


def test_a_concentration_band_is_cut_at_zero_and_says_so():
    twin = _twin_near_zero()
    t = np.arange(0.0, 24.1, 2.0)
    pred = twin.predict_run((0.3, 6.0, 0.0, 2.0), t, constant_feed(0.006, start=10.0), label="near zero")
    assert pred.status == "predicted"
    assert pred.lower is not None and pred.median is not None and pred.upper is not None
    assert (pred.lower >= 0.0).all() and (pred.median >= 0.0).all() and (pred.upper >= 0.0).all()
    for v in pred.final.values():
        assert v["lower"] >= 0.0 and v["median"] >= 0.0 and v["upper"] >= 0.0
    assert pred.floored_at_zero is True and pred.floored_channels  # this fixture does hit the floor
    assert set(pred.floored_channels) <= {"X", "S", "P"}
    assert "cannot be negative" in pred.caveat and "not a calibrated interval" in pred.caveat
    d = pred.to_dict()
    assert d["floored_at_zero"] is True and d["floored_channels"] == pred.floored_channels
    # the central (noise-free) trajectory is not touched by the floor
    central = simulate(twin.system, twin.result.theta_hat, (0.3, 6.0, 0.0, 2.0), t,
                       constant_feed(0.006, start=10.0), method="LSODA").observations
    assert pred.final["S"]["central"] == pytest.approx(float(central[-1, 1]))


def test_a_band_that_never_goes_negative_is_not_flagged(monkeypatch):
    twin = _twin_near_zero()
    monkeypatch.setattr(bp, "_floor_at_zero", lambda m, lo, hi: (m, lo, hi, []))
    pred = twin.predict_run((0.3, 6.0, 0.0, 2.0), np.arange(0.0, 24.1, 2.0),
                            constant_feed(0.006, start=10.0), label="unfloored")
    assert pred.floored_at_zero is False and pred.floored_channels == []
    assert "cannot be negative" not in pred.caveat


def test_the_floor_changes_no_measured_hit_rate(monkeypatch):
    """Run data is non-negative, so an observation is inside the floored band exactly when it
    was inside the unfloored one. Measured on the fixtures, floor on vs floor off."""
    twin = _twin_near_zero()
    with_floor_val = twin.validate(budget=200)
    with_floor_chk = _scale_up_fixture().validate_scale_up(budget=200)

    monkeypatch.setattr(bp, "_floor_at_zero", lambda m, lo, hi: (m, lo, hi, []))
    without_val = twin.validate(budget=200)
    without_chk = _scale_up_fixture().validate_scale_up(budget=200)

    assert with_floor_val.status == without_val.status == "measured"
    assert with_floor_val.band_hit_rate == without_val.band_hit_rate
    assert with_floor_val.band_hit_rate_by_channel == without_val.band_hit_rate_by_channel
    assert with_floor_chk.status == without_chk.status == "measured"
    assert with_floor_chk.band_hit_rate == without_chk.band_hit_rate
    assert with_floor_chk.band_hit_rate_by_channel == without_chk.band_hit_rate_by_channel


def _scale_up_fixture() -> BioprocessTwin:
    """The vessel fixture of tests/twins/test_twins_vessels.py, built directly."""
    from tests.twins.test_twins_vessels import DESIGNS, _run

    runs = []
    for i, (s0, rate, start, vessel) in enumerate(DESIGNS):
        spec = _run(i, s0, rate, start, vessel)
        runs.append(run_from_measurements(
            spec["t_h"], spec["biomass_g_l"], spec["substrate_g_l"], spec["product_g_l"],
            v0=spec["v0_l"], kind="synthetic_reference",
            feed=bp_sampled(spec["feed"]), label=spec["label"], vessel=vessel))
    return BioprocessTwin(s_feed=400.0, level=0.9, n_samples=80, seed=0).fit(runs, budget=300)


def bp_sampled(feed_spec: dict):
    from kalos.twins.service import sampled_feed

    return sampled_feed(feed_spec["t_h"], feed_spec["rates_l_h"])
