"""Instrument reference metadata on the bioprocess twin: stated by the caller, never a driver."""
from __future__ import annotations

import copy
import typing

import pytest
from test_twins_vessels import (
    _body,  # the two-vessel synthetic request (same directory)
)

from kalos.twins.instruments import (
    HARDWARE_EVIDENCE_LABEL,
    INSTRUMENT_KEYS,
    INSTRUMENTS,
    NO_ROUTE_NOTE,
    ROUTE_LISTED_NOTE,
    SOFTWARE_ACCESS_LABEL,
    instrument_record,
    vessel_mismatch,
)
from kalos.twins.service import bioprocess_twin_report
from kalos.twins.systems import DataError
from kalos.twins.vessels import VESSEL_KEYS

AMBR250 = "sartorius_ambr_250_high_throughput"
AMBR15 = "sartorius_ambr_15_cell_culture"


def _named() -> dict:
    body = _body()
    body["runs"][3]["instrument"] = AMBR250       # a bench run, filed under bench: no note
    body["runs"][0]["instrument"] = AMBR15        # a shake-flask run named as a microbioreactor: a note
    body["candidates"][0]["instrument"] = AMBR250
    return body


@pytest.fixture(scope="module")
def reports() -> tuple[dict, dict]:
    plain = bioprocess_twin_report(_body(), budget=300, n_samples=80)
    named = bioprocess_twin_report(_named(), budget=300, n_samples=80)
    return plain, named


def test_route_literal_matches_the_instrument_definition():
    from kalos.api.routers import twin as twin_router

    assert typing.get_args(twin_router._Instrument) == INSTRUMENT_KEYS
    assert len(set(INSTRUMENT_KEYS)) == len(INSTRUMENTS) == 6


def test_every_entry_uses_known_classes_and_a_known_vessel():
    for i in INSTRUMENTS:
        assert i["vessel"] in VESSEL_KEYS
        assert i["software_access"] in SOFTWARE_ACCESS_LABEL
        assert i["hardware_evidence"] in HARDWARE_EVIDENCE_LABEL
        assert i["source_url"].startswith("https://")
        assert i["key"] == i["catalogue_id"].replace("-", "_")


def test_handoff_note_follows_the_catalogue_access_class():
    assert instrument_record(AMBR250)["route_listed"] is True
    assert instrument_record(AMBR250)["handoff_note"] == ROUTE_LISTED_NOTE
    assert instrument_record(AMBR15)["route_listed"] is False
    assert instrument_record(AMBR15)["handoff_note"] == NO_ROUTE_NOTE
    assert "has not tested" in ROUTE_LISTED_NOTE and "by hand" in NO_ROUTE_NOTE


def test_naming_an_instrument_changes_no_number(reports):
    plain, named = reports
    strip = copy.deepcopy(named)
    for p in strip["predictions"]:
        assert "instrument" in p
        p["instrument"] = None
    for r in strip["runs"]:
        r["instrument"] = None
    strip["instruments"] = plain["instruments"]
    assert strip == plain


def test_report_lists_only_the_instruments_named_with_who_named_them(reports):
    plain, named = reports
    assert plain["instruments"]["stated"] == []
    assert plain["instruments"]["n_runs_unstated"] == len(plain["runs"])
    block = named["instruments"]
    assert [i["key"] for i in block["stated"]] == [AMBR15, AMBR250]
    by = {i["key"]: i for i in block["stated"]}
    assert by[AMBR250]["runs"] == ["run-3"] and by[AMBR250]["proposed"] == ["bench"]
    assert by[AMBR250]["vessel_notes"] == []
    assert len(by[AMBR15]["vessel_notes"]) == 1 and "shake flask" in by[AMBR15]["vessel_notes"][0]
    assert block["n_runs_unstated"] == len(named["runs"]) - 2
    assert block["proposed_unstated"] == ["pilot", "unstated"]
    assert block["catalogue"]["license"] == "MIT" and "not been checked by Kalos" in block["note"]
    assert {p["label"]: p["instrument"] for p in named["predictions"]}["bench"] == AMBR250


def test_the_vessel_is_never_filled_in_from_the_instrument():
    body = _body()
    body["candidates"][2]["instrument"] = AMBR250  # the candidate with no vessel stated
    out = bioprocess_twin_report(body, budget=150, n_samples=40)
    pred = next(p for p in out["predictions"] if p["label"] == "unstated")
    assert pred["vessel"] is None and pred["instrument"] == AMBR250
    assert "does not fill the vessel in" in out["instruments"]["stated"][0]["vessel_notes"][0]
    assert vessel_mismatch(AMBR250, "bench_bioreactor") == ""


@pytest.mark.parametrize("where", ["runs", "candidates"])
def test_an_unknown_instrument_is_refused_by_position(where):
    body = _body()
    body[where][0]["instrument"] = "kettle"
    with pytest.raises(DataError, match="run 1: 'instrument' must be one of"):
        bioprocess_twin_report(body, budget=50, n_samples=20)


def test_route_accepts_instruments_and_rejects_unknown_ones(monkeypatch):
    import functools

    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    import kalos.api.routers.twin as twin_router
    from kalos.api.app import app

    monkeypatch.setattr(twin_router, "bioprocess_twin_report",
                        functools.partial(bioprocess_twin_report, budget=150, n_samples=40))
    client = TestClient(app)
    body = _named()
    body["candidates"] = body["candidates"][:1]
    r = client.post("/api/twin/bioprocess", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["predictions"][0]["instrument"] == AMBR250
    assert [i["key"] for i in r.json()["instruments"]["stated"]] == [AMBR15, AMBR250]
    body["runs"][0]["instrument"] = "kettle"
    r = client.post("/api/twin/bioprocess", json=body)
    assert r.status_code == 422 and r.json()["code"] == "validation_error"
