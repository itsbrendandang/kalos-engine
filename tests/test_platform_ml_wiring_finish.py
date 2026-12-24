"""Tests for opt-in KALOS_SVGP_THRESHOLD wiring, research_run gate evidence,
and advisory prospective calibration_drift on track records."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from kalos.analysis.run import _analyze
from kalos.campaigns.track_record import build_track_record, calibration_drift
from kalos.config.env import ConfigError
from kalos.config.settings import check_env_settings, svgp_threshold_setting

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from kalos.api import app as portal_module  # noqa: E402
from kalos.api.app import app  # noqa: E402
from kalos.campaigns import campaign as campaign_module  # noqa: E402
from kalos.campaigns.campaign import CampaignStore, get_campaign_store  # noqa: E402


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


TOKENS = [
    {
        "token_sha256": _sha("a-admin"),
        "subject": "alice@acme",
        "tenant": "acme",
        "scopes": ["read", "write", "admin"],
    },
    {
        "token_sha256": _sha("a-read"),
        "subject": "carol@acme",
        "tenant": "acme",
        "scopes": ["read"],
    },
    {
        "token_sha256": _sha("a-write"),
        "subject": "wally@acme",
        "tenant": "acme",
        "scopes": ["write"],
    },
]


def _h(token: str) -> dict[str, str]:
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
        store.close()


def test_svgp_threshold_setting_validation(monkeypatch):
    monkeypatch.delenv("KALOS_SVGP_THRESHOLD", raising=False)
    assert svgp_threshold_setting() == 0
    check_env_settings()

    for raw, expected in [("0", 0), ("100", 100), ("2000", 2000)]:
        monkeypatch.setenv("KALOS_SVGP_THRESHOLD", raw)
        assert svgp_threshold_setting() == expected
        check_env_settings()

    for bad in ("50", "abc", "-1"):
        monkeypatch.setenv("KALOS_SVGP_THRESHOLD", bad)
        with pytest.raises(ConfigError):
            svgp_threshold_setting()
        with pytest.raises(ConfigError):
            check_env_settings()


@pytest.mark.slow
def test_analyze_uses_svgp_above_threshold_for_continuous_only(monkeypatch):
    rng = np.random.default_rng(11)
    n = 110
    x1 = rng.uniform(0.0, 4.0, n)
    x2 = rng.uniform(5.0, 9.0, n)
    y = 2.0 * x1 - 0.5 * (x2 - 7.0) ** 2 + rng.normal(0.0, 0.1, n)
    df_cont = pd.DataFrame({"feed": x1, "pH": x2, "titer": y})

    monkeypatch.setenv("KALOS_SVGP_THRESHOLD", "100")
    monkeypatch.delenv("KALOS_FRONTIER_ENGINE", raising=False)
    out = _analyze(df_cont, target="titer")
    assert out["model_diagnostics"]["surrogate_kind"] == "svgp"
    proposals = out["proposals"]
    assert proposals
    for p in proposals:
        assert np.isfinite(float(p["pred"]))
        assert np.isfinite(float(p["std"]))

    # Mixed categorical sheet stays on exact GP.
    n_mix = 110
    medium = np.tile(["MedA", "MedB"], n_mix // 2)
    off = np.where(medium == "MedA", 0.0, 0.8)
    df_mix = pd.DataFrame({
        "feed": x1[:n_mix],
        "pH": x2[:n_mix],
        "medium": medium,
        "titer": y[:n_mix] + off,
    })
    out_mix = _analyze(df_mix, target="titer")
    assert out_mix["model_diagnostics"].get("surrogate_kind") != "svgp"


def test_gate_accepts_research_run_evidence_kind(env):
    tc, store = env
    cid = store.create_campaign(tenant="acme", name="research-gate")["id"]
    put = tc.put(
        f"/api/campaigns/{cid}/gates/S1",
        headers=_h("a-write"),
        json={
            "decision": "go",
            "note": "Supported by literature pack",
            "evidence": [{"kind": "research_run", "id": "run_2026_01", "label": "PaperQA run"}],
        },
    )
    assert put.status_code == 200, put.text
    recorded = put.json()["recorded"]
    assert recorded["evidence_linked"] == [
        {"kind": "research_run", "id": "run_2026_01", "label": "PaperQA run"}
    ]
    got = tc.get(f"/api/campaigns/{cid}/gates", headers=_h("a-read"))
    assert got.status_code == 200, got.text
    s1 = next(g for g in got.json()["gates"] if g["key"] == "S1")
    assert s1["current"]["evidence_linked"] == recorded["evidence_linked"]


def _make_pred_row(
    idx: int, *, pred: float, lo: float, hi: float, value: float
) -> dict[str, object]:
    return {
        "id": idx + 1,
        "seed_id": "seed-1",
        "round": 0,
        "run_id": f"run_{idx}",
        "recorded_at": 100.0 + idx,
        "available": 1,
        "pred": pred,
        "std": 0.5,
        "lo_90": lo,
        "hi_90": hi,
        "method_90": "conformal_normalized",
        "basis_90": "held_out_past_runs",
        "caveat_code_90": "ok",
        "caveat_90": "caveat",
        "value": value,
        "n_versions": 1,
        "first_result_at": 200.0 + idx,
        "folded_in_round": 1,
    }


def test_calibration_drift_states_and_multiplier():
    # Insufficient data (< MIN_JUDGED_N)
    few = [_make_pred_row(i, pred=5.0, lo=4.0, hi=6.0, value=5.2) for i in range(5)]
    rec_few = build_track_record(few, coverage=0.9, band="proposal", state={"seed_id": "seed-1", "round": 1})
    drift_few = rec_few["calibration_drift"]
    assert drift_few["status"] == "insufficient_data"
    assert drift_few["advisory"] is True
    assert drift_few["recommended_width_multiplier"] is None

    # ok: 18/20 = 0.9 inside Wilson CI
    ok_rows = [
        _make_pred_row(i, pred=5.0, lo=4.0, hi=6.0, value=(5.2 if i < 18 else 7.0))
        for i in range(20)
    ]
    rec_ok = build_track_record(ok_rows, coverage=0.9, band="proposal", state={"seed_id": "seed-1", "round": 1})
    assert rec_ok["calibration_drift"]["status"] == "ok"
    assert rec_ok["calibration_drift"]["recommended_width_multiplier"] is None

    # under_covering: 5/20 = 0.25, Wilson upper bound < 0.9
    under_rows = [
        _make_pred_row(i, pred=5.0, lo=4.0, hi=6.0, value=(5.1 if i < 5 else 7.0))
        for i in range(20)
    ]
    rec_under = build_track_record(
        under_rows, coverage=0.9, band="proposal", state={"seed_id": "seed-1", "round": 1}
    )
    drift_under = rec_under["calibration_drift"]
    assert drift_under["status"] == "under_covering"
    assert drift_under["advisory"] is True
    assert drift_under["recommended_width_multiplier"] is not None
    assert 1.0 <= drift_under["recommended_width_multiplier"] <= 3.0
    assert drift_under["recent_mean_error"] == pytest.approx(2.0, abs=1e-6)

    # over_conservative: 50/50 = 1.0, Wilson lower bound > 0.9
    over_cov = {
        "judged": True,
        "n": 50,
        "observed": 1.0,
        "wilson_95": [0.9287, 1.0],
    }
    drift_over = calibration_drift(over_cov, [], [0.1] * 12, nominal=0.9)
    assert drift_over["status"] == "over_conservative"
    assert drift_over["recommended_width_multiplier"] is None


def test_track_record_endpoint_includes_calibration_drift(env):
    tc, store = env
    cid = store.create_campaign(tenant="acme", name="drift-http")["id"]
    resp = tc.get(f"/api/campaigns/{cid}/track-record", headers=_h("a-read"))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    drift = body["calibration_drift"]
    assert drift["status"] == "insufficient_data"
    assert drift["basis"] == "prospective"
    assert drift["advisory"] is True
    assert drift["n_scored"] == 0
    assert drift["nominal"] == 0.9
    assert drift["recommended_width_multiplier"] is None
