"""HTTP and end-to-end behavioral tests for CQA-constrained & multi-objective BO."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("torch")
from fastapi.testclient import TestClient  # noqa: E402

from kalos.analysis.run import _analyze  # noqa: E402
from kalos.analysis.setup_settings import (  # noqa: E402
    DEFAULT_SETUP_HASH,
    analysis_setup,
    normalize_setup,
    setup_hash,
)
from kalos.campaigns.setup import setup_for_analysis  # noqa: E402
from kalos.portal import app as portal_module  # noqa: E402
from kalos.portal import campaign as campaign_module  # noqa: E402
from kalos.portal.app import app  # noqa: E402
from kalos.portal.campaign import CampaignStore, get_campaign_store  # noqa: E402


def _sha(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


TOKENS = [
    {
        "token_sha256": _sha("a-write"),
        "subject": "bob@acme",
        "tenant": "acme",
        "scopes": ["read", "write"],
    },
    {
        "token_sha256": _sha("a-read"),
        "subject": "carol@acme",
        "tenant": "acme",
        "scopes": ["read"],
    },
]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    store = CampaignStore(tmp_path)
    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setattr(portal_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(portal_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)
    app.dependency_overrides[get_campaign_store] = lambda: store
    try:
        yield TestClient(app), store
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)


def _cqa_sheet(seed: int = 12) -> pd.DataFrame:
    """Synthetic CHO dataset where high temp causes HMW > 5% and extreme feed/pH hurts viability."""
    rng = np.random.default_rng(seed)
    n = 30
    temp = rng.uniform(31.0, 39.0, n)
    ph = rng.uniform(6.4, 7.4, n)
    feed = rng.uniform(1.0, 10.0, n)

    # Titer rises strongly with temp and feed
    titer = (
        1.5
        + 0.8 * (temp - 31.0)
        + 0.6 * feed
        - 3.0 * (ph - 7.0) ** 2
        + rng.normal(0.0, 0.15, n)
    )
    # HMW aggregates (%) rises sharply above temp=35 C (<= 5% when temp <= 35)
    hmw = (
        2.0
        + 0.7 * np.maximum(temp - 31.0, 0.0)
        + 1.8 * np.maximum(temp - 35.0, 0.0)
        + rng.normal(0.0, 0.1, n)
    )
    # Viability (%) drops below 85% when feed > 7.0 or pH < 6.7
    viability = (
        96.0
        - 4.5 * np.maximum(feed - 7.0, 0.0)
        - 25.0 * np.maximum(6.7 - ph, 0.0)
        + rng.normal(0.0, 0.3, n)
    )
    return pd.DataFrame({
        "temp_c": np.round(temp, 3),
        "ph": np.round(ph, 3),
        "feed_pct": np.round(feed, 3),
        "HMW_pct": np.round(np.clip(hmw, 0.5, 25.0), 3),
        "viability_pct": np.round(np.clip(viability, 40.0, 100.0), 3),
        "titer_g_l": np.round(np.maximum(titer, 0.2), 3),
    })


def test_http_setup_accepts_cqa_constraints_and_rejects_operating_bounds(env) -> None:
    """PUT /api/campaigns/{id}/setup validates, stores, and returns CQA bounds, lod, and cqa_min_prob."""
    tc, store = env
    df = _cqa_sheet()
    cid = store.create_campaign(tenant="acme", name="cqa-bo", created_by="bob")["id"]
    initial = _analyze(df, target="titer_g_l")
    store.seed(df, "titer_g_l", ["temp_c", "ph", "feed_pct"], tenant="acme", campaign_id=cid, analysis=initial)

    # Backward compatibility: default setup hash unchanged
    r_def = tc.get(f"/api/campaigns/{cid}/setup", headers=_headers("a-read"))
    assert r_def.status_code == 200
    assert r_def.json()["hash"] == DEFAULT_SETUP_HASH

    # Redundant operating_bounds field is rejected (use `bounds` instead).
    r_ob = tc.put(
        f"/api/campaigns/{cid}/setup",
        json={"bounds": {"ph": {"lo": 6.5, "hi": 7.3}}, "operating_bounds": {"temp_c": [31.5, 37.5]}},
        headers=_headers("a-write"),
    )
    assert r_ob.status_code == 400

    payload = {
        "goal": "maximize",
        "bounds": {"ph": {"lo": 6.5, "hi": 7.3}, "temp_c": {"lo": 31.5, "hi": 37.5}},
        "cqa_constraints": [
            {"column": "HMW_pct", "upper": 5.0, "hard": True},
            {"column": "viability_pct", "lower": 85.0, "upper": 100.0, "hard": True},
        ],
        "lod": 0.25,
        "cqa_min_prob": 0.55,
    }
    r_put = tc.put(f"/api/campaigns/{cid}/setup", json=payload, headers=_headers("a-write"))
    assert r_put.status_code == 200, r_put.text
    body = r_put.json()
    assert body["setup"]["cqa_constraints"] == [
        {"column": "HMW_pct", "lower": None, "upper": 5.0, "hard": True},
        {"column": "viability_pct", "lower": 85.0, "upper": 100.0, "hard": True},
    ]
    assert body["setup"]["lod"] == 0.25
    assert body["setup"]["cqa_min_prob"] == 0.55
    assert body["hash"] == setup_hash(normalize_setup(payload))
    assert tc.get(f"/api/campaigns/{cid}/setup", headers=_headers("a-read")).json() == body

    # Validation errors on invalid CQA constraints & cqa_min_prob
    for bad_payload in (
        {"cqa_constraints": [{"column": "HMW_pct"}]},
        {"cqa_constraints": [{"column": "HMW_pct", "lower": 10.0, "upper": 5.0}]},
        {"cqa_constraints": [{"column": "titer_g_l", "lower": 2.0}]},
        {"cqa_constraints": [{"column": "no_such_col", "upper": 36.0}]},
        {"bounds": {"temp_c": {"lo": 32.0, "hi": 37.0}}, "cqa_constraints": [{"column": "temp_c", "upper": 36.0}]},
        {"cqa_constraints": [{"column": "HMW_pct", "upper": 5.0}, {"column": "HMW_pct", "lower": 1.0}]},
        {"cqa_min_prob": 0.0},
        {"cqa_min_prob": 1.5},
    ):
        r_bad = tc.put(
            f"/api/campaigns/{cid}/setup",
            json=bad_payload,
            headers=_headers("a-write"),
        )
        assert r_bad.status_code == 400


def test_cqa_upper_and_lower_bounds_enforced_in_analyze_via_http_setup(env, tmp_path) -> None:
    """Setup stored via HTTP drives CQA-constrained BO respecting upper HMW cap and lower viability floor."""
    tc, store = env
    df = _cqa_sheet()
    cid = store.create_campaign(tenant="acme", name="cqa-enforced", created_by="bob")["id"]
    baseline = _analyze(df, target="titer_g_l", cache_dir=tmp_path)
    store.seed(df, "titer_g_l", ["temp_c", "ph", "feed_pct"], tenant="acme", campaign_id=cid, analysis=baseline)

    # Unconstrained baseline seeks high temp (> 36.5) and high feed (> 7.5), violating HMW/viability.
    unconstrained_temps = [float(p["recipe"]["temp_c"]) for p in baseline["proposals"]]
    assert max(unconstrained_temps) > 36.0

    r_put = tc.put(
        f"/api/campaigns/{cid}/setup",
        json={
            "goal": "maximize",
            "cqa_constraints": [
                {"column": "HMW_pct", "upper": 5.0, "hard": True},
                {"column": "viability_pct", "lower": 85.0, "upper": 100.0, "hard": True},
            ],
        },
        headers=_headers("a-write"),
    )
    assert r_put.status_code == 200, r_put.text

    loaded_setup = setup_for_analysis(store, tenant="acme", campaign_id=cid)
    assert loaded_setup is not None
    constrained = _analyze(df, target="titer_g_l", setup=loaded_setup, cache_dir=tmp_path)

    assert len(constrained["proposals"]) >= 1
    cqa_report = {c["column"]: c for c in constrained["cqa_constraints"]}
    assert cqa_report["HMW_pct"]["applied"] is True
    assert cqa_report["HMW_pct"]["upper"] == 5.0
    assert cqa_report["viability_pct"]["applied"] is True
    assert cqa_report["viability_pct"]["lower"] == 85.0

    for p in constrained["proposals"]:
        assert p["pred_HMW_pct"]["mean"] <= 5.2
        assert p["pred_viability_pct"]["mean"] >= 84.5
        assert p["pred_HMW_pct"]["p_feasible"] >= 0.5
        assert p["pred_viability_pct"]["p_feasible"] >= 0.5
        # Oracle check on temp_c: feasible HMW region has temp_c <= ~35.2
        assert float(p["recipe"]["temp_c"]) < 36.0


def test_multiobjective_soft_cqa_and_direct_analyze_params(tmp_path) -> None:
    """Soft CQA constraints wire MultiObjectiveSurrogate (qLogNEHVI) and direct _analyze params work."""
    df = _cqa_sheet(seed=5)
    setup_mo = analysis_setup(normalize_setup({
        "goal": "maximize",
        "cqa_constraints": [
            {"column": "HMW_pct", "upper": 5.0, "hard": False},
        ],
        "multi_objective": True,
    }))
    res_mo = _analyze(df, target="titer_g_l", setup=setup_mo, cache_dir=tmp_path)
    assert res_mo["multiobjective"]["enabled"] is True
    assert res_mo["multiobjective"]["objectives"] == ["titer_g_l", "HMW_pct"]
    assert res_mo["multiobjective"]["maximize"] == [True, False]
    assert res_mo["multiobjective"]["pareto_count"] >= 1
    assert len(res_mo["proposals"]) >= 1
    assert "pred_HMW_pct" in res_mo["proposals"][0]

    # Direct parameter forwarding (Wave 2 pipeline.py hook)
    res_direct = _analyze(
        df,
        target="titer_g_l",
        cqa_constraints=[{"column": "HMW_pct", "upper": 5.0, "hard": True}],
        calibration_mode="selection_aware",
        cache_dir=tmp_path,
    )
    assert res_direct["cqa_constraints"][0]["column"] == "HMW_pct"
    assert res_direct["interval_method"]["method_by_level"]["0.9"] == "conformal_selection_aware"
