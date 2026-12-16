"""`POST /api/twin/bioprocess` and `kalos.twins.service` (SYNTHETIC data only)."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

import kalos.api.routers.twin as twin_router
from kalos.api.app import app
from kalos.twins import DataError, FedBatchBioreactor, constant_feed, simulate
from kalos.twins.service import (
    MAX_RUNS,
    PREDICTION_POINTS,
    bioprocess_twin_report,
    json_safe,
    sampled_feed,
)

THETA = np.array([0.35, 0.4, 0.5, 0.25, 0.008])
T = np.arange(0.0, 24.1, 2.0)
DESIGNS = [((0.2, 15.0, 0.0, 2.0), 0.010, 10.0), ((0.3, 20.0, 0.0, 2.0), 0.020, 10.0),
           ((0.4, 10.0, 0.0, 2.0), 0.030, 8.0)]


def _run(i: int, s0, rate: float, start: float, *, kind: str = "synthetic_reference") -> dict:
    y = simulate(FedBatchBioreactor(s_feed=400.0), THETA, s0, T, constant_feed(rate, start=start),
                 kind="synthetic_reference", method="LSODA").observations
    rng = np.random.default_rng(i)
    y = np.clip(y + (0.02 * np.abs(y) + 0.01) * rng.standard_normal(y.shape), 0.0, None)
    return {"label": f"secret-label-{i}", "kind": kind, "v0_l": s0[3], "t_h": T.tolist(),
            "biomass_g_l": y[:, 0].tolist(), "substrate_g_l": y[:, 1].tolist(), "product_g_l": y[:, 2].tolist(),
            "feed": {"profile": "sampled", "t_h": T.tolist(),
                     "rates_l_h": [rate if t >= start else 0.0 for t in T]}}


def _body(**over) -> dict:
    body = {
        "s_feed_g_l": 400.0,
        "runs": [_run(i, *d) for i, d in enumerate(DESIGNS)],
        "candidates": [
            {"label": "inside", "x0_g_l": 0.3, "s0_g_l": 15.0, "p0_g_l": 0.0, "v0_l": 2.0, "duration_h": 24.0,
             "feed": {"profile": "constant", "rate_l_h": 0.018, "start_h": 9.0}},
            {"label": "outside", "x0_g_l": 0.3, "s0_g_l": 15.0, "p0_g_l": 0.0, "v0_l": 2.0, "duration_h": 24.0,
             "feed": {"profile": "constant", "rate_l_h": 0.09, "start_h": 9.0}},
        ],
    }
    body.update(over)
    return body


@pytest.fixture(scope="module")
def report() -> dict:
    return bioprocess_twin_report(_body(), budget=300, n_samples=80)


def test_report_is_json_safe_and_labelled(report):
    json.dumps(report, allow_nan=False)  # raises on NaN / inf
    assert report["data_kinds"] == ["synthetic_reference"]
    assert report["twin"]["wet_lab_verified"] is False
    assert report["twin"]["can_predict"] is True
    assert report["validation"] is None and report["validation_requested"] is False
    assert [r["n_points"] for r in report["runs"]] == [len(T)] * 3
    assert len(report["fitted"]) == 3 and len(report["fitted"][0]["fit"]) == len(T)


def test_predictions_carry_provenance_and_flag_extrapolation(report):
    preds = {p["label"]: p for p in report["predictions"]}
    assert set(preds) == {"inside", "outside"}
    for p in preds.values():
        assert p["status"] == "predicted" and p["kind"] == "predicted" and p["wet_lab_verified"] is False
        assert p["level"] == 0.9 and p["method"] and "not a calibrated interval" in p["caveat"]
        assert len(p["t"]) == PREDICTION_POINTS == len(p["median"]) == len(p["lower"])
        f = p["final"]["P"]
        assert f["lower"] <= f["central"] <= f["upper"]
    assert preds["inside"]["extrapolation"] == []
    assert any("peak feed rate" in n for n in preds["outside"]["extrapolation"])
    finals = [p["final"]["P"]["central"] for p in report["predictions"]]
    assert finals == sorted(finals, reverse=True)  # ranked by predicted final product


def test_measured_runs_are_reported_as_measured():
    body = _body(candidates=[], runs=[_run(i, *d, kind="measured") for i, d in enumerate(DESIGNS)])
    out = bioprocess_twin_report(body, budget=200, n_samples=40)
    assert out["data_kinds"] == ["measured"] and out["twin"]["wet_lab_verified"] is True
    assert out["predictions"] == []


def test_too_little_data_is_not_judged_with_a_fix():
    runs = [_run(0, *DESIGNS[0])]
    for k in ("t_h", "biomass_g_l", "substrate_g_l", "product_g_l"):
        runs[0][k] = runs[0][k][:4]
    runs[0]["feed"] = {"profile": "none"}
    out = bioprocess_twin_report(_body(runs=runs), budget=200, n_samples=40)
    assert out["twin"]["can_predict"] is False and out["twin"]["reason"] and out["twin"]["fix"]
    for p in out["predictions"]:
        assert p["status"] == "not_judged" and p["reason"] and p["fix"]
        assert p["median"] is None and p["final"] == {}


@pytest.mark.parametrize(("mutate", "needle"), [
    (lambda b: b["runs"][1].pop("kind"), "run 2: 'kind' must be stated"),
    (lambda b: b["runs"][0]["biomass_g_l"].__setitem__(3, float("nan")), "run 1: biomass is missing"),
    (lambda b: b["runs"][2].__setitem__("t_h", [0.0, 2.0, 2.0] + T.tolist()[3:]), "run 3: times must be"),
    (lambda b: b["runs"][0].pop("feed"), "run 1: 'feed' is required"),
    (lambda b: b["runs"][0].__setitem__("substrate_g_l", [-1.0] * len(T)), "run 1: concentrations must be >= 0"),
    (lambda b: b["candidates"][0].__setitem__("duration_h", 0.0), "proposed run 1: 'duration_h'"),
    (lambda b: b.__setitem__("s_feed_g_l", 0.0), "'s_feed_g_l'"),
    (lambda b: b.__setitem__("runs", b["runs"] * 3), f"between 1 and {MAX_RUNS} runs"),
])
def test_bad_input_raises_naming_the_position_not_the_label(mutate, needle):
    body = _body()
    mutate(body)
    with pytest.raises(DataError) as err:
        bioprocess_twin_report(body, budget=50, n_samples=20)
    assert needle in str(err.value) and "secret-label" not in str(err.value)


def test_sampled_feed_holds_the_last_sample():
    feed = sampled_feed([0.0, 4.0, 8.0], [0.0, 0.02, 0.05])
    assert [feed(t) for t in (-1.0, 0.0, 3.9, 4.0, 7.9, 8.0, 100.0)] == [0.0, 0.0, 0.0, 0.02, 0.02, 0.05, 0.05]
    with pytest.raises(DataError):
        sampled_feed([0.0, 1.0], [0.0, -0.1])


def test_json_safe_turns_non_finite_into_null():
    assert json_safe({"a": np.array([1.0, np.nan]), "b": np.float64("inf"), "c": np.bool_(True), "d": np.int64(3)}) \
        == {"a": [1.0, None], "b": None, "c": True, "d": 3}


# ---------------------------------------------------------------- HTTP route
@pytest.fixture
def fast(monkeypatch):
    """The route with a small fit budget, so the HTTP tests stay quick."""
    import functools

    monkeypatch.setattr(twin_router, "bioprocess_twin_report",
                        functools.partial(bioprocess_twin_report, budget=150, n_samples=40))
    return TestClient(app)


def test_route_returns_the_report(fast):
    r = fast.post("/api/twin/bioprocess", json=_body(candidates=_body()["candidates"][:1]))
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["predictions"][0]["wet_lab_verified"] is False
    assert out["model"]["level"] == 0.9


def test_route_refuses_unusable_data_without_echoing_labels(fast):
    body = _body()
    body["runs"][0]["substrate_g_l"] = [-1.0] * len(T)
    r = fast.post("/api/twin/bioprocess", json=body)
    assert r.status_code == 422
    assert r.json()["code"] == "invalid_runs" and "run 1" in r.json()["error"]
    assert "secret-label" not in r.text


@pytest.mark.parametrize("mutate", [
    lambda b: b["runs"][0].pop("kind"),
    lambda b: b["runs"][0].__setitem__("kind", "wet"),
    lambda b: b.__setitem__("extra", 1),
    lambda b: b.__setitem__("runs", []),
    lambda b: b.__setitem__("candidates", b["candidates"] * 4),
    lambda b: b["runs"][0].__setitem__("t_h", list(range(200))),
])
def test_route_validates_the_body_shape(fast, mutate):
    body = _body()
    mutate(body)
    r = fast.post("/api/twin/bioprocess", json=body)
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
    assert "secret-label" not in r.text


def test_route_needs_the_write_scope(monkeypatch, fast):
    def sha(t: str) -> str:
        return hashlib.sha256(t.encode()).hexdigest()

    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps([
        {"token_sha256": sha("reader"), "subject": "r", "tenant": "acme", "scopes": ["read"]},
        {"token_sha256": sha("writer"), "subject": "w", "tenant": "acme", "scopes": ["read", "write"]}]))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    body = _body(candidates=[])
    assert fast.post("/api/twin/bioprocess", json=body).status_code == 401
    assert fast.post("/api/twin/bioprocess", json=body,
                     headers={"Authorization": "Bearer reader"}).status_code == 403
    assert fast.post("/api/twin/bioprocess", json=body,
                     headers={"Authorization": "Bearer writer"}).status_code == 200
