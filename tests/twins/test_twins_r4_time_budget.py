"""The wall-clock budget of `POST /api/twin/bioprocess` (SYNTHETIC data only).

Time is read through an injected clock, so nothing here sleeps and every refusal lands
in the same stage on every machine. Measured seconds are in docs/digital_twins.md 3.6, "Wall-clock budget".
"""
from __future__ import annotations

import functools
import hashlib
import json
import logging

import pytest
from test_twins_vessels import _body as _vessel_body
from test_twins_work_bound_and_floor import _body

from kalos.twins.service import (
    ROUTE_TIME_BUDGET_S,
    STAGES,
    TwinTimeBudgetExceeded,
    bioprocess_twin_report,
)

FAST = {"budget": 150, "n_samples": 20}


def _request(**over) -> dict:
    """3 runs (two shake flasks, one bench bioreactor), one proposed run, both checks."""
    return _body(3, 10, candidates=_vessel_body()["candidates"][:1], **over)


def _sha(report: dict) -> str:
    return hashlib.sha256(json.dumps(report, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


class _Ticks:
    """A clock that reads 0 s for the first `free` reads and `jump` s after; counts its reads."""

    def __init__(self, free: int = 10**9, jump: float = 1e6) -> None:
        self.free, self.jump, self.reads = free, jump, 0

    def __call__(self) -> float:
        self.reads += 1
        return 0.0 if self.reads <= self.free else self.jump


def _never() -> float:
    raise AssertionError("the clock was read without a time budget")


@pytest.fixture(scope="module")
def unbudgeted() -> dict:
    return bioprocess_twin_report(_request(), **FAST, clock=_never)


@pytest.fixture(scope="module")
def reads_without_checks() -> int:
    """Clock reads of the same request with neither optional check (fit, curves, predictions)."""
    clock = _Ticks()
    bioprocess_twin_report(_request(validate=False, scale_up_check=False), **FAST, time_budget_s=1.0, clock=clock)
    return clock.reads


def test_library_callers_are_not_timed(unbudgeted):
    # `_never` raises if read: no budget means no clock read at all.
    assert unbudgeted["validation"]["status"] == "measured"
    assert unbudgeted["scale_up_check"]["status"] == "measured"


def test_a_report_that_finishes_in_time_is_bit_identical(unbudgeted):
    clock = _Ticks()
    timed = bioprocess_twin_report(_request(), **FAST, time_budget_s=ROUTE_TIME_BUDGET_S, clock=clock)
    assert clock.reads > 100  # checked between units of work, not once at the end
    assert _sha(timed) == _sha(unbudgeted)


def test_the_route_budget_is_above_the_largest_measured_request():
    # docs/digital_twins.md 3.6 "Wall-clock budget": the slowest accepted request measured there took
    # 72.2 s (7 runs x 3 points, both checks). The budget keeps at least 2x headroom over it.
    assert ROUTE_TIME_BUDGET_S >= 72.2 * 2


def test_out_of_time_in_the_fit_refuses_with_the_size_to_cut():
    with pytest.raises(TwinTimeBudgetExceeded) as info:
        bioprocess_twin_report(_request(), **FAST, time_budget_s=30.0, clock=_Ticks(free=3))
    exc = info.value
    assert exc.stage == "fit" and exc.budget_s == 30.0 and exc.elapsed_s > 30.0
    assert "3 run(s) with 30 time points" in exc.reason and "Nothing was returned" in exc.reason
    assert "leave out 'validate' and 'scale_up_check'" in exc.fix
    assert "fewer runs or fewer time points per run than this request's 3 run(s) and 30 time points" in exc.fix
    assert "run-0" not in exc.reason + exc.fix  # never the caller's labels


def test_out_of_time_does_not_ask_to_drop_a_check_that_would_not_run():
    # 4 runs x 10 points: work 160, over the validate bound (150), under the scale-up bound.
    with pytest.raises(TwinTimeBudgetExceeded) as info:
        bioprocess_twin_report(_body(4, 10), **FAST, time_budget_s=30.0, clock=_Ticks(free=3))
    assert "leave out 'scale_up_check' (each refits the model)" in info.value.fix
    assert "'validate'" not in info.value.fix


def test_out_of_time_in_a_check_names_the_check_to_drop(reads_without_checks):
    # Same request with only the scale-up check: the fit, curves and predictions read the clock
    # exactly as often as without it. Entering the check reads it twice (the time the earlier
    # stages took, then the deadline); the second of those is the first to run out.
    clock = _Ticks(free=reads_without_checks + 1)
    with pytest.raises(TwinTimeBudgetExceeded) as info:
        bioprocess_twin_report(_request(validate=False), **FAST, time_budget_s=30.0, clock=clock)
    exc = info.value
    assert exc.stage == "scale_up_check"
    assert exc.fix.startswith("send the request again with 'scale_up_check' false: the fit and the "
                              "predictions finished inside the budget (they took 0.0 s of the 30 s here)")
    assert "fewer runs" not in exc.fix


def test_out_of_time_in_validate_mentions_the_other_check(reads_without_checks):
    clock = _Ticks(free=reads_without_checks + 1)
    with pytest.raises(TwinTimeBudgetExceeded) as info:
        bioprocess_twin_report(_request(), **FAST, time_budget_s=30.0, clock=clock)
    assert info.value.stage == "validate"
    assert "with 'validate' false" in info.value.fix and "'scale_up_check' was also requested" in info.value.fix


def test_out_of_time_in_the_predictions_names_the_proposed_runs(reads_without_checks):
    # The last read before the checks belongs to the predictions stage (one band simulation).
    clock = _Ticks(free=reads_without_checks - 1)
    with pytest.raises(TwinTimeBudgetExceeded) as info:
        bioprocess_twin_report(_request(validate=False, scale_up_check=False), **FAST, time_budget_s=30.0,
                               clock=clock)
    assert info.value.stage == "predictions"
    assert "fewer proposed runs than 1" in info.value.fix
    assert set(STAGES) >= {info.value.stage}


# ---------------------------------------------------------------- HTTP route
pytest.importorskip("fastapi")


@pytest.fixture
def client(monkeypatch):
    from fastapi.testclient import TestClient

    import kalos.api.routers.twin as twin_router
    from kalos.api.app import app

    seen: dict = {}

    def report(request, **kw):
        seen.update(kw)
        return bioprocess_twin_report(request, **FAST, **kw)

    monkeypatch.setattr(twin_router, "bioprocess_twin_report", report)
    return TestClient(app), twin_router, seen


def test_route_passes_its_budget_and_answers_in_time(client):
    http, _router, seen = client
    r = http.post("/api/twin/bioprocess", json=_request(validate=False, scale_up_check=False))
    assert r.status_code == 200, r.text
    assert seen["time_budget_s"] == ROUTE_TIME_BUDGET_S


def test_route_refuses_out_of_time_as_a_client_error(client, monkeypatch, caplog):
    http, router, _seen = client
    monkeypatch.setattr(router, "_clock", _Ticks(free=3))
    with caplog.at_level(logging.WARNING, logger="kalos.portal"):
        r = http.post("/api/twin/bioprocess", json=_request())
    assert r.status_code == 422, r.text
    out = r.json()
    assert out["code"] == "time_budget_exceeded" and out["stage"] == "fit"
    assert out["budget_s"] == ROUTE_TIME_BUDGET_S and out["elapsed_s"] > ROUTE_TIME_BUDGET_S
    assert "Nothing was returned" in out["error"] and "fewer runs" in out["fix"]
    assert "run-0" not in r.text
    logged = [rec.getMessage() for rec in caplog.records if rec.module == "twin"]
    assert logged == ["bioprocess twin refused: TwinTimeBudgetExceeded"]  # the type only, no size or value


def test_route_partial_still_accepts_the_budget_keywords():
    # tests/twins/test_twins_api.py wraps the report in functools.partial; the route's keywords pass through.
    out = functools.partial(bioprocess_twin_report, **FAST)(
        _request(validate=False, scale_up_check=False), time_budget_s=ROUTE_TIME_BUDGET_S, clock=_Ticks())
    assert out["twin"]["fitted"] is True
