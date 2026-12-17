"""Vessel type, the plate-to-clinic progression and the scale-up check of the
bioprocess twin (SYNTHETIC data only)."""
from __future__ import annotations

import itertools
import typing

import numpy as np
import pytest

from kalos.twins import (
    VESSEL_KEYS,
    BioprocessTwin,
    DataError,
    FedBatchBioreactor,
    constant_feed,
    run_from_measurements,
    simulate,
)
from kalos.twins.bioprocess import scale_up_check_blocker
from kalos.twins.service import bioprocess_twin_report
from kalos.twins.vessels import CLINICAL_KEY, VESSELS, vessel_names, vessel_order

THETA = np.array([0.35, 0.4, 0.5, 0.25, 0.008])
T = np.arange(0.0, 24.1, 2.0)
# (X0, S0, P0, V0), feed rate L/h, feed start h, vessel. Flask runs are the bench designs at 1/20 volume.
DESIGNS = [
    ((0.2, 15.0, 0.0, 0.1), 0.0005, 10.0, "shake_flask"),
    ((0.3, 20.0, 0.0, 0.1), 0.0010, 10.0, "shake_flask"),
    ((0.4, 10.0, 0.0, 0.1), 0.0015, 8.0, "shake_flask"),
    ((0.25, 18.0, 0.0, 2.0), 0.015, 9.0, "bench_bioreactor"),
    ((0.35, 12.0, 0.0, 2.0), 0.025, 9.0, "bench_bioreactor"),
]


def _run(i: int, s0, rate: float, start: float, vessel: str | None) -> dict:
    y = simulate(FedBatchBioreactor(s_feed=400.0), THETA, s0, T, constant_feed(rate, start=start),
                 kind="synthetic_reference", method="LSODA").observations
    rng = np.random.default_rng(100 + i)
    y = np.clip(y + (0.02 * np.abs(y) + 0.01) * rng.standard_normal(y.shape), 0.0, None)
    out = {"label": f"run-{i}", "kind": "synthetic_reference", "v0_l": s0[3], "t_h": T.tolist(),
           "biomass_g_l": y[:, 0].tolist(), "substrate_g_l": y[:, 1].tolist(), "product_g_l": y[:, 2].tolist(),
           "feed": {"profile": "sampled", "t_h": T.tolist(), "rates_l_h": [rate if t >= start else 0.0 for t in T]}}
    if vessel is not None:
        out["vessel"] = vessel
    return out


def _candidate(label: str, v0: float, rate: float, vessel: str | None) -> dict:
    out = {"label": label, "x0_g_l": 0.3, "s0_g_l": 15.0, "p0_g_l": 0.0, "v0_l": v0, "duration_h": 24.0,
           "feed": {"profile": "constant", "rate_l_h": rate, "start_h": 9.0}}
    if vessel is not None:
        out["vessel"] = vessel
    return out


def _body(**over) -> dict:
    body = {"s_feed_g_l": 400.0, "runs": [_run(i, *d) for i, d in enumerate(DESIGNS)],
            "candidates": [_candidate("bench", 2.0, 0.018, "bench_bioreactor"),
                           _candidate("pilot", 200.0, 1.8, "pilot_bioreactor"),
                           _candidate("unstated", 2.0, 0.018, None)]}
    body.update(over)
    return body


@pytest.fixture(scope="module")
def report() -> dict:
    return bioprocess_twin_report(_body(scale_up_check=True), budget=300, n_samples=80)


def test_route_literal_matches_the_vessel_definition():
    from kalos.api.routers import twin as twin_router

    assert typing.get_args(twin_router._Vessel) == VESSEL_KEYS
    assert [k for k, _ in VESSELS] == list(VESSEL_KEYS)
    assert vessel_order("well_plate_6") < vessel_order("microbioreactor") < vessel_order("shake_flask")
    assert vessel_order("shake_flask") < vessel_order("bench_bioreactor") < vessel_order("production_bioreactor")
    assert vessel_names(["bench_bioreactor", "well_plate_6"]) == "6-well plate, bench bioreactor"


def test_progression_lists_every_stage_with_counts_from_the_request(report):
    prog = report["progression"]
    stages = prog["stages"]
    assert [s["key"] for s in stages] == [*VESSEL_KEYS, CLINICAL_KEY]
    by = {s["key"]: s for s in stages}
    assert by["shake_flask"]["n_runs"] == 3 and by["shake_flask"]["runs"] == ["run-0", "run-1", "run-2"]
    assert (by["shake_flask"]["v0_l_min"], by["shake_flask"]["v0_l_max"]) == (0.1, 0.1)
    assert by["bench_bioreactor"]["n_runs"] == 2 and by["bench_bioreactor"]["proposed"] == ["bench"]
    assert by["pilot_bioreactor"]["n_runs"] == 0 and by["pilot_bioreactor"]["v0_l_min"] is None
    assert by["pilot_bioreactor"]["proposed"] == ["pilot"]
    assert prog["fitted_vessels"] == ["shake_flask", "bench_bioreactor"]
    assert prog["n_runs_unstated"] == 0 and prog["proposed_unstated"] == ["unstated"]
    assert prog["scale_up_check"] == {"possible": True, "reason": "", "fix": "",
                                      "held_out_vessel": "bench_bioreactor"}
    assert [r["vessel"] for r in report["runs"]] == [d[3] for d in DESIGNS]


def test_the_clinical_stage_is_listed_and_never_modelled(report):
    last = report["progression"]["stages"][-1]
    assert last["key"] == CLINICAL_KEY and last["kind"] == "clinical" and last["modelled"] is False
    assert last["n_runs"] == 0 and last["proposed"] == [] and "Not modelled" in last["note"]


def test_a_vessel_with_no_fitted_run_is_flagged_and_changes_no_number(report):
    preds = {p["label"]: p for p in report["predictions"]}
    assert preds["bench"]["vessel"] == "bench_bioreactor" and preds["unstated"]["vessel"] is None
    assert not any("vessel" in n for n in preds["bench"]["extrapolation"])
    assert any("pilot bioreactor is not among the fitted runs' vessels (shake flask, bench bioreactor)" in n
               for n in preds["pilot"]["extrapolation"])
    # Same start, same schedule, no vessel stated: the vessel label is not an input of the model.
    assert preds["bench"]["final"] == preds["unstated"]["final"]
    assert all(p["wet_lab_verified"] is False and p["kind"] == "predicted" for p in preds.values())


def test_prediction_carries_the_volume_trajectory_of_the_central_run(report):
    for p in report["predictions"]:
        v = p["volume_l"]
        assert len(v) == len(p["t"]) and v[-1] == p["final_volume_l"]
        assert all(b >= a - 1e-9 for a, b in itertools.pairwise(v))  # feeding only adds volume
    pilot = next(p for p in report["predictions"] if p["label"] == "pilot")
    assert pilot["volume_l"][0] == pytest.approx(200.0)


def test_scale_up_check_holds_out_the_latest_vessel(report):
    chk = report["scale_up_check"]
    assert report["scale_up_check_requested"] is True
    assert chk["status"] == "measured"
    assert chk["held_out_vessel"] == "bench_bioreactor" and chk["fitted_vessels"] == ["shake_flask"]
    assert (chk["n_runs_fitted"], chk["n_runs_held_out"]) == (3, 2)
    assert chk["n_points"] == 2 * (len(T) - 1)
    # Pinned, seeded value for THIS fixture (seed 0, budget 300, 80 samples): 13 of 24 held-out
    # points inside the nominal 90 % band. It is far below the nominal level because the two bench
    # runs declare a feed the model cannot match: their feed starts at 9 h, which is not one of the
    # 2-hourly sample times, so the `sampled` profile the request states only starts feeding at
    # 10 h - one hour of 0.015-0.025 L/h feed that the data have and the model is not told about.
    # test_the_bench_shortfall_is_the_declared_feed_not_the_band isolates that cause.
    assert chk["band_hit_rate"] == pytest.approx(0.5417, abs=0.01)
    assert chk["band_hit_rate"] < 0.7  # well below the nominal 0.90
    assert [r["run"] for r in chk["per_run"]] == ["run-3", "run-4"]
    for row in chk["per_run"]:
        assert row["status"] == "predicted"
        assert any("bench bioreactor is not among the fitted runs' vessels (shake flask)" in n
                   for n in row["extrapolation"])
    assert "calibrated" not in chk["note"]


def test_the_bench_shortfall_is_the_declared_feed_not_the_band(report):
    """Why the fixture scores 0.54 against a 90 % band, with the same runs as evidence.

    The five runs are simulated from ONE parameter set (THETA), so there is no kinetic
    mismatch between the vessels. What differs is the feed the request declares: the bench
    designs start feeding at 9 h, off the 2-hourly sampling grid, so the `sampled` profile
    begins at 10 h. Declaring the same data's feed exactly as it was generated - changing
    nothing about the model, the band or the fit - puts the hit rate back at the nominal
    level, so the band is not too narrow on these matched runs.
    """
    specs = _body()["runs"]
    bench = next(s for s in specs if s["vessel"] == "bench_bioreactor")
    rates = dict(zip(bench["feed"]["t_h"], bench["feed"]["rates_l_h"], strict=True))
    assert rates[8.0] == 0.0 and rates[10.0] > 0.0  # declared: no feed before 10 h
    assert [d[2] for d in DESIGNS if d[3] == "bench_bioreactor"] == [9.0, 9.0]  # generated: from 9 h

    matched = []
    for spec, (_, rate, start, _vessel) in zip(specs, DESIGNS, strict=True):
        matched.append({**spec, "feed": {"profile": "constant", "rate_l_h": rate, "start_h": start}})
    out = bioprocess_twin_report({"s_feed_g_l": 400.0, "runs": matched, "candidates": [],
                                  "scale_up_check": True}, budget=300, n_samples=80)
    chk = out["scale_up_check"]
    assert chk["status"] == "measured" and chk["n_points"] == 2 * (len(T) - 1)
    # Floor for the matched-input case: measured 0.9167 at this seed, nominal level 0.90.
    assert chk["band_hit_rate"] >= 0.85
    assert chk["band_hit_rate"] > report["scale_up_check"]["band_hit_rate"] + 0.3


def test_a_zero_width_band_scores_zero_in_both_checks(monkeypatch):
    """Pins the direction of the hit rate: a band that covers nothing must score 0.0."""
    runs = []
    for i, (s0, rate, start, vessel) in enumerate(DESIGNS):
        spec = _run(i, s0, rate, start, vessel)
        runs.append(run_from_measurements(spec["t_h"], spec["biomass_g_l"], spec["substrate_g_l"],
                                          spec["product_g_l"], v0=spec["v0_l"], kind="synthetic_reference",
                                          feed=constant_feed(rate, start=start), vessel=vessel))
    twin = BioprocessTwin(s_feed=400.0, n_samples=40, seed=0).fit(runs, budget=150)
    real_predict = twin._predict

    def zero_width(*args, **kwargs):
        pred = real_predict(*args, **kwargs)
        if pred.status != "predicted":
            return pred
        # Zero width AND below every observation: run data is validated non-negative.
        flat = np.full_like(np.asarray(pred.median, float), -1.0)
        pred.median, pred.lower, pred.upper = flat, flat.copy(), flat.copy()
        return pred

    monkeypatch.setattr(twin, "_predict", zero_width)
    val = twin.validate(budget=150)
    chk = twin.validate_scale_up(budget=150)
    assert val.status == "measured" and val.band_hit_rate == 0.0
    assert all(v == 0.0 for v in val.band_hit_rate_by_channel.values())
    assert chk.status == "measured" and chk.band_hit_rate == 0.0
    assert all(v == 0.0 for v in chk.band_hit_rate_by_channel.values())


def test_scale_up_check_is_not_run_unless_asked():
    out = bioprocess_twin_report(_body(candidates=[]), budget=150, n_samples=40)
    assert out["scale_up_check"] is None and out["scale_up_check_requested"] is False


@pytest.mark.parametrize(("vessels", "needle", "possible_reason"), [
    (["bench_bioreactor"] * 3, "every run is in one vessel type (bench bioreactor)", "earlier or a later vessel"),
    (["shake_flask", None, "bench_bioreactor"], "1 of 3 run(s) do not state a vessel type", "every run"),
    ([None, None], "2 of 2 run(s) do not state a vessel type", "every run"),
])
def test_scale_up_check_blocker_gives_a_reason_and_a_fix(vessels, needle, possible_reason):
    reason, fix = scale_up_check_blocker(vessels)
    assert needle in reason and possible_reason in fix


def test_scale_up_check_is_not_judged_for_one_vessel_without_fitting(monkeypatch):
    runs = []
    for i, (s0, rate, start, _) in enumerate(DESIGNS[:3]):
        spec = _run(i, s0, rate, start, "shake_flask")
        runs.append(run_from_measurements(spec["t_h"], spec["biomass_g_l"], spec["substrate_g_l"],
                                          spec["product_g_l"], v0=spec["v0_l"], kind="synthetic_reference",
                                          feed=constant_feed(rate, start=start), vessel="shake_flask"))
    twin = BioprocessTwin(n_samples=40)
    twin.runs = runs
    monkeypatch.setattr(twin, "_fit", lambda *a, **k: pytest.fail("a blocked check must not fit"))
    chk = twin.validate_scale_up()
    assert chk.status == "not_judged" and chk.band_hit_rate is None and chk.fix


def test_unstated_vessels_are_counted_not_guessed():
    body = _body(candidates=[_candidate("pilot", 200.0, 1.8, "pilot_bioreactor")])
    for r in body["runs"]:
        r.pop("vessel")
    out = bioprocess_twin_report(body, budget=150, n_samples=40)
    prog = out["progression"]
    assert prog["n_runs_unstated"] == 5 and prog["fitted_vessels"] == []
    assert all(s["n_runs"] == 0 for s in prog["stages"])
    assert prog["scale_up_check"]["possible"] is False and prog["scale_up_check"]["fix"]
    assert any("the fitted runs do not state a vessel type" in n for n in out["predictions"][0]["extrapolation"])


@pytest.mark.parametrize("where", ["runs", "candidates"])
def test_an_unknown_vessel_is_refused_by_position(where):
    body = _body()
    body[where][0]["vessel"] = "bathtub"
    with pytest.raises(DataError, match="run 1: 'vessel' must be one of"):
        bioprocess_twin_report(body, budget=50, n_samples=20)


def test_route_accepts_vessels_and_rejects_unknown_ones(monkeypatch):
    import functools

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import kalos.api.routers.twin as twin_router
    from kalos.api.app import app

    monkeypatch.setattr(twin_router, "bioprocess_twin_report",
                        functools.partial(bioprocess_twin_report, budget=150, n_samples=40))
    client = TestClient(app)
    r = client.post("/api/twin/bioprocess", json=_body(candidates=_body()["candidates"][1:2]))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["predictions"][0]["vessel"] == "pilot_bioreactor"
    assert out["progression"]["stages"][-1]["modelled"] is False
    bad = _body()
    bad["runs"][0]["vessel"] = "bathtub"
    r = client.post("/api/twin/bioprocess", json=bad)
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
    bad = _body(scale_up_check="yes")
    assert client.post("/api/twin/bioprocess", json=bad).status_code == 422
