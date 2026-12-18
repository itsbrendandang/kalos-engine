"""Contract between site/explorer.json, its exporter and the engine that produced it."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[2]
DOC = json.loads((ROOT / "site" / "explorer.json").read_bytes())
DATASETS = {d["id"]: d for d in DOC["datasets"]}
SETTING_SOURCES = {"setting", "measured", "predicted", "derived"}
PREDICTED = ("pred_mean", "pred_std", "pred_lo", "pred_hi", "acquisition")


def fields(d):
    return {f["key"]: f for f in d["fields"]}


def groups(d):
    return {g["key"]: g for g in d["groups"]}


def kinds(d):
    g = groups(d)["kind"]
    return np.array([g["levels"][c]["key"] for c in g["codes"]])


def settings(d):
    """Decoded settings of every point, as the exporter recorded them."""
    f, g = fields(d), groups(d)
    out = {}
    for p in d["params"]:
        if p["kind"] == "categorical":
            out[p["key"]] = [g[p["key"]]["levels"][c]["key"] for c in g[p["key"]]["codes"]]
        else:
            out[p["key"]] = f[p["key"]]["values"]
    return pd.DataFrame(out)


def measured_rows(d, spec):
    kind = kinds(d)
    rows = settings(d)[kind == "measured"].reset_index(drop=True)
    rows[spec.objective] = [v for v, k in zip(fields(d)["measured"]["values"], kind) if k == "measured"]
    rnd = groups(d)["round"]
    rows["round"] = [rnd["levels"][c]["key"] for c, k in zip(rnd["codes"], kind) if k == "measured"]
    return rows


def test_document():
    json.dumps(DOC, allow_nan=False)
    assert DOC.keys() == {"schema", "generated_by", "synthetic", "engine", "datasets"}
    assert DOC["schema"] == 1 and DOC["synthetic"] is True
    assert DOC["generated_by"] == "scripts/export_site_explorer.py"
    assert DOC["engine"].keys() == {"commit", "python", "seed"}
    assert len(DOC["datasets"]) >= 2
    assert (ROOT / "site" / "explorer.json").stat().st_size < 1_500_000


@pytest.mark.parametrize("d", DOC["datasets"], ids=lambda d: d["id"])
def test_dataset_contract(d):
    n = d["n"]
    assert d["objective"]["direction"] in ("maximize", "minimize")
    f, g = fields(d), groups(d)
    kind = kinds(d)
    measured, model = kind == "measured", d["trust"]["interval"] is not None
    assert {"measured", *PREDICTED, "nearest_measured_distance"} <= f.keys()
    assert {"kind", "round"} <= g.keys()
    assert [lv["key"] for lv in g["kind"]["levels"]] == ["measured", "proposed", "candidate"]
    assert g["round"]["levels"][-1]["key"] == "not_run"

    for p in d["params"]:
        if p["kind"] == "continuous":
            assert f[p["key"]]["source"] == "setting"
            assert all(p["low"] <= v <= p["high"] for v in f[p["key"]]["values"])
        else:
            assert p["kind"] == "categorical" and [lv["key"] for lv in g[p["key"]]["levels"]] == p["levels"]

    for field in d["fields"]:
        values = field["values"]
        assert len(values) == n and field["source"] in SETTING_SOURCES
        assert field["scale"] in ("sequential", "uncertainty")
        finite = [v for v in values if v is not None]
        assert field["n_finite"] == len(finite)
        assert (field["min"], field["max"]) == ((min(finite), max(finite)) if finite else (None, None))
        present = np.array([v is not None for v in values])
        key = field["key"]
        if key == "measured":
            assert (present == measured).all()  # measured values exist only on measured points
        elif key in PREDICTED:
            assert (present == (~measured if model else np.zeros(n, bool))).all()
            if not model:
                assert field["caveat"] and field["caveat"].startswith("Not predicted: ")
        else:
            assert present.all()
    nearest = np.array(f["nearest_measured_distance"]["values"])
    assert (nearest[measured] == 0).all() and (nearest >= 0).all()

    if model:
        lo, mean, hi, sd = (np.array(f[k]["values"], dtype=float)[~measured]
                            for k in ("pred_lo", "pred_mean", "pred_hi", "pred_std"))
        assert (lo <= mean).all() and (mean <= hi).all() and (sd > 0).all()

    for group in d["groups"]:
        codes = group["codes"]
        assert len(codes) == n and all(0 <= c < len(group["levels"]) for c in codes)
        assert [lv["count"] for lv in group["levels"]] == [codes.count(i) for i in range(len(group["levels"]))]
    rounds = np.array(g["round"]["codes"])
    assert ((rounds == len(g["round"]["levels"]) - 1) == ~measured).all()

    pca = d["coords"]["pca"]
    assert pca["label"] == "PCA of recipe settings" and pca["method"]
    assert all(len(pca[a]) == n for a in "xyz")
    shares = [ax["variance_share"] for ax in pca["axes"]]
    assert len(shares) == 3 and all(0 < s <= 1 for s in shares) and sum(shares) <= 1 + 1e-3
    assert shares == sorted(shares, reverse=True)

    assert len(d["rows"]["id"]) == len(set(d["rows"]["id"])) == len(d["rows"]["label"]) == n
    trust = d["trust"]
    assert trust["outcome"] in ("reliable", "exploratory", "not_judged", "refused")
    for r in trust["reasons"]:
        assert r.keys() == {"code", "plain", "passed", "fix"} and r["code"] and r["plain"]
        assert r["passed"] in (False, None) and (r["fix"] is None or r["passed"] is False)
    if model:
        assert trust["interval"]["level"] == 0.9 and trust["interval"]["method"]
    # The exporter's own text never calls an interval calibrated (the engine's check
    # messages in `reasons` are quoted verbatim and are not scanned here).
    text = json.dumps([d["notes"], trust["interval"], pca["method"], [x["caveat"] for x in d["fields"]]]).lower()
    assert "calibrated" not in text
    assert any("nothing here is a lab measurement" in s for s in d["notes"])


def test_thin_dataset_is_not_judged_and_unscored():
    d = DATASETS["thin"]
    assert d["trust"]["outcome"] == "not_judged" and d["trust"]["interval"] is None
    assert all(fields(d)[k]["n_finite"] == 0 for k in PREDICTED)


@pytest.fixture(scope="module")
def exporter():
    from scripts import export_site_explorer as ex

    return ex


@pytest.fixture(scope="module")
def replayed(exporter):
    """Each dataset's campaign rebuilt from its stored measured rows (no recommend loop)."""
    out = {}
    for spec in exporter.SPECS:
        d = DATASETS[spec.id]
        rows = measured_rows(d, spec)
        rows["round"] = rows["round"].str.removeprefix("round_").astype(int)
        out[spec.id] = exporter.replay(spec, rows)
    return out


@pytest.mark.parametrize("key", list(DATASETS))
def test_candidates_are_the_seeded_design(exporter, key):
    spec, d = exporter.SPEC[key], DATASETS[key]
    space = exporter.space_of(spec)
    expected = exporter.record(spec, space.sample(spec.candidates, "sobol", seed=spec.seed + 1000))
    got = settings(d)[kinds(d) == "candidate"].reset_index(drop=True)
    pd.testing.assert_frame_equal(got, expected, check_dtype=False)


@pytest.mark.parametrize("key", list(DATASETS))
def test_spot_check_predictions(exporter, replayed, key):
    """Refit the engine's model on the stored runs; 20 sampled rows reproduce the stored numbers."""
    d = DATASETS[key]
    model = exporter.fitted_model(replayed[key])
    if d["trust"]["interval"] is None:
        assert model is None
        return
    assert model is not None
    kind = kinds(d)
    rows = np.random.default_rng(0).choice(np.flatnonzero(kind != "measured"), 20, replace=False)
    got = exporter.predict(model, replayed[key].search_space, settings(d).iloc[rows].reset_index(drop=True))
    f = fields(d)
    for k in PREDICTED:
        stored = [f[k]["values"][i] for i in rows]
        assert exporter.column(got[k]) == pytest.approx(stored, rel=1e-3, abs=1e-9), k


@pytest.mark.parametrize("key", list(DATASETS))
def test_proposed_points_are_the_engine_batch(exporter, replayed, key):
    spec, d = exporter.SPEC[key], DATASETS[key]
    batch = exporter.record(spec, replayed[key].recommend(batch_size=spec.proposed))
    got = settings(d)[kinds(d) == "proposed"].reset_index(drop=True)
    pd.testing.assert_frame_equal(got, batch, check_dtype=False)


@pytest.mark.slow
def test_check_mode_passes():
    """Regenerates all three campaigns (about two minutes), hence `slow`."""
    proc = subprocess.run([sys.executable, "-W", "ignore", "scripts/export_site_explorer.py", "--check"],
                          cwd=ROOT, capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "is up to date" in proc.stdout
