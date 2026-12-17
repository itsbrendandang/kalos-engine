"""Contract between the static feed map, its exporter and the main synthetic demo."""
import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest

SITE = Path(__file__).resolve().parents[2] / "site"
MAIN = json.loads((SITE / "bioprocess-twin.json").read_text())


def test_sweep_document():
    doc = json.loads((SITE / "bioprocess-sweep.json").read_bytes())
    json.dumps(doc, allow_nan=False)
    assert doc.keys() == {"generated_by", "data", "note", "datasets"}
    assert doc["generated_by"] == "scripts/export_site_sweep.py"
    assert doc["data"] == MAIN["data"] == "synthetic_reference: simulated cultures, not lab data"
    assert doc["note"] and "calibrated" not in doc["note"].lower()
    assert [d["id"] for d in doc["datasets"]] == [d["id"] for d in MAIN["datasets"]]
    for dataset, source in zip(doc["datasets"], MAIN["datasets"], strict=True):
        check_dataset(dataset, source)


def check_dataset(d, source):
    request, report = source["request"], source["report"]
    first = request["candidates"][0]
    assert d.keys() == {
        "id", "level", "can_predict", "reason", "fix", "base", "x", "y",
        "cells", "fitted_points", "proposed_points",
    }
    assert d["level"] == report["model"]["level"]
    assert d["can_predict"] is report["twin"]["can_predict"]
    assert d["base"] == {
        **{k: first[k] for k in ("label", "x0_g_l", "s0_g_l", "p0_g_l", "v0_l", "duration_h", "vessel")},
        "s_feed_g_l": request["s_feed_g_l"],
    }
    for name, runs in (("fitted_points", request["runs"]), ("proposed_points", request["candidates"])):
        expected = []
        for run in runs:
            feed = run["feed"]
            if feed["profile"] == "constant" and feed.get("stop_h") is None:
                point = {"label": run["label"], "start_h": feed["start_h"], "rate_l_h": feed["rate_l_h"]}
                if name == "fitted_points":
                    point["final_product_observed"] = run["product_g_l"][-1]
                expected.append(point)
        assert d[name] == expected

    x, y = d["x"]["values"], d["y"]["values"]
    assert d["x"] == {"key": "start_h", "label": "Feed start", "unit": "h", "values": x}
    assert d["y"] == {"key": "rate_l_h", "label": "Feed rate", "unit": "L/h", "values": y}
    for axis in (x, y):
        assert len(axis) == 9 and sorted(set(axis)) == axis and axis[0] >= 0
    assert x[-1] < first["duration_h"]
    for run in request["runs"]:
        feed = run["feed"]
        if feed["profile"] == "sampled":
            start = next(t for t, r in zip(feed["t_h"], feed["rates_l_h"], strict=True) if r > 0)
            rate = max(feed["rates_l_h"])
        else:
            start, rate = feed["start_h"], feed["rate_l_h"]
        assert x[0] < start < x[-1] and y[0] < rate < y[-1]

    if not d["can_predict"]:
        assert d["cells"] == [] and d["reason"] and d["fix"]
        return
    assert d["reason"] is d["fix"] is None
    cells = {(c["i"], c["j"]): c for c in d["cells"]}
    assert len(d["cells"]) == 81 and cells.keys() == set(product(range(9), repeat=2))
    for c in cells.values():
        assert c.keys() == {"i", "j", "status", "reason", "final_product", "final_volume_l", "extrapolation"}
        assert isinstance(c["extrapolation"], list) and all(isinstance(s, str) for s in c["extrapolation"])
        p = c["final_product"]
        if c["status"] == "not_judged":
            assert c["reason"] and p is c["final_volume_l"] is None
        else:
            assert c["status"] == "predicted" and c["reason"] is None
            assert p.keys() == {"central", "median", "lower", "upper"}
            assert all(type(v) in (float, int) for v in p.values())
            assert p["lower"] <= p["median"] <= p["upper"]
            assert c["final_volume_l"] > 0

    # The report ranks by output. The map starts with the first *request*.
    original = next(p for p in report["predictions"] if p["label"] == first["label"])
    anchor = cells[x.index(first["feed"]["start_h"]), y.index(first["feed"]["rate_l_h"])]
    assert anchor["status"] == original["status"]
    assert anchor["final_product"] == original["final"].get("P")
    assert anchor["final_volume_l"] == original["final_volume_l"]
    assert anchor["extrapolation"] == original["extrapolation"]


@pytest.mark.parametrize("source", MAIN["datasets"], ids=lambda d: d["id"])
def test_fit_matches_main_export(source):
    from scripts import export_site_sweep as sweep

    request = sweep.REQUESTS[source["id"]]()
    assert request == source["request"]
    twin = sweep.fit(request)
    status, expected = twin.status(), source["report"]["twin"]
    model = source["report"]["model"]
    assert (twin.level, twin.n_samples, twin.seed) == (model["level"], model["n_samples"], model["seed"])
    assert status["can_predict"] is expected["can_predict"]
    assert status["wet_lab_verified"] is False
    if "parameters" in expected:
        assert status["parameters"].keys() == expected["parameters"].keys()
        for key, param in expected["parameters"].items():
            assert status["parameters"][key]["estimate"] == pytest.approx(param["estimate"], rel=1e-9, abs=0)


def test_repeated_small_sweep_identical():
    from scripts import export_site_sweep as sweep

    key = MAIN["datasets"][0]["id"]
    small = sweep.dataset(key, size=2)
    assert len(small["cells"]) == 4
    assert sweep.encode([small]) == sweep.encode([sweep.dataset(key, size=2)])


@pytest.mark.parametrize("can_predict", [False, True])
def test_refusals_keep_engine_reasons_and_no_numbers(monkeypatch, can_predict):
    from scripts import export_site_sweep as sweep

    # The current demo has no refusals. Exercise both paths without another fit.
    refusal = {"reason": "insufficient data", "fix": "check inputs"}
    status = {"can_predict": can_predict}
    if not can_predict:
        status.update(refusal)
    prediction = SimpleNamespace(status="not_judged", final={}, final_volume_l=None, extrapolation=[], **refusal)
    twin = SimpleNamespace(status=lambda: status, predict_run=lambda *args, **kwargs: prediction)
    monkeypatch.setattr(sweep, "fit", lambda request: twin)
    d = sweep.dataset(MAIN["datasets"][0]["id"], size=2)
    if not can_predict:
        assert d["cells"] == []
        assert d["reason"] == refusal["reason"] and d["fix"] == refusal["fix"]
    else:
        assert len(d["cells"]) == 4
        for cell in d["cells"]:
            assert cell["status"] == "not_judged" and cell["reason"] == refusal["reason"]
            assert cell["final_product"] is cell["final_volume_l"] is None
