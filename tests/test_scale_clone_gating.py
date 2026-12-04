"""Integration and unit tests for categorical `clone` support in `/api/scale/*`,
Clone x Scale rank-reversal detection, stage `[min_L, max_L]` evidence scoping,
`strain_block` & passage/PDL drift surfacing, and `PUT /gates/{gate}` `go`
blocking vs explicit override logging.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kalos.api import app as app_module
from kalos.api.app import app, get_campaign_store
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign_settings import put_setting
from kalos.campaigns.clone_registry import append_titer, put_clone
from kalos.campaigns.stages import computed_evidence
from kalos.scale.evaluation import leave_one_scale_out_report
from kalos.scale.readout import (
    NUMBER_WITH_WARNING,
    TargetSpec,
    build_readout,
    compute_clone_scale_divergence,
)
from kalos.scale.transfer import ScaleUpTransferModel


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


def _headers(token: str = "a-write") -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture
def client_env(tmp_path, monkeypatch):
    store = campaign_module.CampaignStore(tmp_path)
    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setattr(app_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(app_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)
    app.dependency_overrides[get_campaign_store] = lambda: store
    try:
        yield TestClient(app), store
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)
        store.close()


def _make_clone_multiscale_df(*, invert: bool = False, seed: int = 42) -> pd.DataFrame:
    """Synthetic CHO multi-scale run sheet with categorical `clone` across 4 scales."""
    rng = np.random.default_rng(seed)
    scales = [0.25, 2.0, 10.0, 50.0]
    clones = ["Clone_A", "Clone_B", "Clone_C"]
    small_effects = {"Clone_A": 1.4, "Clone_B": 0.4, "Clone_C": -0.6}
    large_effects = (
        {"Clone_A": -0.8, "Clone_B": 0.3, "Clone_C": 1.6}
        if invert
        else small_effects
    )
    rows: list[dict[str, object]] = []
    for s in scales:
        eff_map = large_effects if (invert and s >= 10.0) else small_effects
        for cl in clones:
            for ph in (6.95, 7.15):
                rpm = 140.0 if s >= 10.0 else 200.0
                airflow = float(s * 0.05)
                titer = (
                    4.2
                    - 0.15 * float(np.log10(s))
                    + eff_map[cl]
                    - 1.5 * (ph - 7.05) ** 2
                    + float(rng.normal(0.0, 0.04))
                )
                rows.append(
                    {
                        "scale_L": s,
                        "clone": cl,
                        "agitation_rpm": rpm,
                        "airflow_L_per_min": airflow,
                        "ph_setpoint": ph,
                        "temperature_C": 36.8,
                        "titer_g_per_L": round(titer, 4),
                    }
                )
    return pd.DataFrame(rows)


def _cid(store: campaign_module.CampaignStore, tenant: str = "acme", name: str = "c") -> str:
    return store.create_campaign(tenant=tenant, name=name, created_by="bob@acme")["id"]


# --- 1. Categorical `clone` in ScaleUpTransferModel, LOGO & /api/scale/* ----- #


def test_categorical_clone_supported_in_transfer_and_logo():
    df = _make_clone_multiscale_df(invert=False)
    train = df[df["scale_L"] < 50.0].copy()
    test = df[df["scale_L"] == 50.0].copy()
    proc_cols = ["clone", "ph_setpoint", "temperature_C"]

    for cand in ("v0", "multi_scale_gp"):
        model = ScaleUpTransferModel(proc_cols, "titer_g_per_L", candidate=cand)
        model.fit(train)
        mean, std = model.predict(test)
        assert mean.shape == (len(test),)
        assert std.shape == (len(test),)
        assert np.isfinite(mean).all()
        assert np.all(std > 0)

        rep = leave_one_scale_out_report(df, "titer_g_per_L", proc_cols, candidate=cand)
        assert np.isfinite(rep["overall"]["mae"])
        assert rep["overall"]["n"] == len(df)


def test_scale_readout_endpoints_accept_categorical_clone(client_env):
    tc, _store = client_env
    df = _make_clone_multiscale_df(invert=False)
    csv_bytes = df.to_csv(index=False).encode("utf-8")

    target_json = json.dumps(
        {
            "scale_L": 100.0,
            "agitation_rpm": 140.0,
            "airflow_L_per_min": 5.0,
            "target_column": "titer_g_per_L",
            "process_params": {
                "clone": "Clone_A",
                "ph_setpoint": 7.05,
                "temperature_C": 36.8,
            },
        }
    )

    r_json = tc.post(
        "/api/scale/readout.json",
        headers=_headers(),
        data={"target": target_json},
        files={"file": ("cho_runs.csv", csv_bytes, "text/csv")},
    )
    assert r_json.status_code == 200, r_json.text
    payload = r_json.json()
    assert payload["decision"] in ("NUMBER", "NUMBER_WITH_WARNING")
    assert isinstance(payload["prediction"], float)
    assert payload["interval"] is not None
    assert payload["target_inputs"]["process_params"]["clone"] == "Clone_A"
    assert payload["divergence"]["clone_scale"]["available"] is True
    assert payload["divergence"]["clone_scale"]["diverges"] is False

    # HTML rendering also succeeds cleanly with string `clone` in process_params.
    r_html = tc.post(
        "/api/scale/readout",
        headers=_headers(),
        data={"target": target_json},
        files={"file": ("cho_runs.csv", csv_bytes, "text/csv")},
    )
    assert r_html.status_code == 200, r_html.text
    assert "Clone_A" in r_html.text

    # Selectable candidate `multi_scale_gp` via query param works cleanly.
    r_msgp = tc.post(
        "/api/scale/readout.json?candidate=multi_scale_gp",
        headers=_headers(),
        data={"target": target_json},
        files={"file": ("cho_runs.csv", csv_bytes, "text/csv")},
    )
    assert r_msgp.status_code == 200, r_msgp.text
    assert r_msgp.json()["provenance"]["candidate"] == "multi_scale_gp"
    assert isinstance(r_msgp.json()["prediction"], float)


def test_unseen_clone_in_target_warns_instead_of_crashing(client_env):
    tc, _store = client_env
    df = _make_clone_multiscale_df(invert=False)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    target_json = json.dumps(
        {
            "scale_L": 100.0,
            "agitation_rpm": 140.0,
            "airflow_L_per_min": 5.0,
            "target_column": "titer_g_per_L",
            "process_params": {
                "clone": "Clone_Unseen",
                "ph_setpoint": 7.05,
                "temperature_C": 36.8,
            },
        }
    )
    r = tc.post(
        "/api/scale/readout.json",
        headers=_headers(),
        data={"target": target_json},
        files={"file": ("cho_runs.csv", csv_bytes, "text/csv")},
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["decision"] == NUMBER_WITH_WARNING
    assert "clone" in body["out_of_range_params"]


# --- 2. Clone x Scale rank-reversal divergence detection --------------------- #


def test_clone_scale_divergence_detects_rank_reversal_vs_monotonic():
    df_mono = _make_clone_multiscale_df(invert=False)
    div_mono = compute_clone_scale_divergence(df_mono, target_column="titer_g_per_L")
    assert div_mono["available"] is True
    assert div_mono["diverges"] is False
    assert div_mono["critical"] is False
    assert div_mono["top_clone_inverted"] is False
    assert div_mono["min_spearman"] == pytest.approx(1.0)

    df_inv = _make_clone_multiscale_df(invert=True)
    div_inv = compute_clone_scale_divergence(df_inv, target_column="titer_g_per_L")
    assert div_inv["available"] is True
    assert div_inv["diverges"] is True
    assert div_inv["critical"] is True
    assert div_inv["top_clone_inverted"] is True
    assert div_inv["min_spearman"] < 0.0
    assert "clone_scale_rank_reversal" in div_inv["codes"]
    assert "top_clone_inverted" in div_inv["codes"]
    assert any(
        p["top_clone_small"] == "Clone_A" and p["top_clone_large"] == "Clone_C"
        for p in div_inv["scale_pairs"]
    )

    readout = build_readout(
        df_inv,
        "titer_g_per_L",
        ["clone", "ph_setpoint", "temperature_C"],
        TargetSpec(
            scale_L=100.0,
            agitation_rpm=140.0,
            airflow_L_per_min=5.0,
            process_params={"clone": "Clone_C", "ph_setpoint": 7.05, "temperature_C": 36.8},
        ),
    )
    assert readout["divergence"]["clone_scale"]["diverges"] is True
    assert readout["decision"] in (NUMBER_WITH_WARNING, "REFUSAL")
    assert any("Clone x Scale" in msg for msg in readout["reasons"])

    # Also verify that when the ladder otherwise passes, Clone x Scale divergence
    # escalates the readout decision to NUMBER_WITH_WARNING.
    df_mild = _make_clone_multiscale_df(invert=False)
    # Invert only at the smallest scale (0.25 L) so the 10 L and 50 L ladder rungs
    # remain well-predicted while 0.25 L vs 50 L exhibits Clone x Scale inversion.
    mask_025_a = (df_mild["scale_L"] == 0.25) & (df_mild["clone"] == "Clone_A")
    mask_025_c = (df_mild["scale_L"] == 0.25) & (df_mild["clone"] == "Clone_C")
    df_mild.loc[mask_025_a, "titer_g_per_L"] = 2.0
    df_mild.loc[mask_025_c, "titer_g_per_L"] = 6.5
    mild_readout = build_readout(
        df_mild,
        "titer_g_per_L",
        ["clone", "ph_setpoint", "temperature_C"],
        TargetSpec(
            scale_L=100.0,
            agitation_rpm=140.0,
            airflow_L_per_min=5.0,
            process_params={"clone": "Clone_A", "ph_setpoint": 7.05, "temperature_C": 36.8},
        ),
    )
    assert mild_readout["divergence"]["clone_scale"]["diverges"] is True
    assert mild_readout["decision"] == NUMBER_WITH_WARNING
    assert any("Clone x Scale" in msg for msg in mild_readout["reasons"])


# --- 3. Stage [min_L, max_L] scoping, strain_block, PDL drift & gate blocking #


def test_computed_evidence_scopes_runs_to_stage_volume_window():
    state = {
        "target": "titer_g_per_L",
        "base_rows": [
            {"volume_L": 0.002, "clone": "Clone_A", "titer_g_per_L": 3.1},
            {"volume_mL": 200.0, "clone": "Clone_A", "titer_g_per_L": 4.4},
            {"scale_label": "800 mL", "clone": "Clone_B", "titer_g_per_L": 4.8},
            {"scale_L": 10.0, "clone": "Clone_A", "titer_g_per_L": 5.2},
            {"volume_L": 50.0, "clone": "Clone_B", "titer_g_per_L": 5.9},
        ],
        "pending": [],
    }
    analysis = {"target": "titer_g_per_L", "n": 5, "best": 5.9}

    s3 = {"key": "S3", "label": "Flask", "min_L": 0.05, "max_L": 0.25}
    ev3 = computed_evidence(analysis, stage=s3, state=state)
    assert ev3["scope"] == "stage"
    assert ev3["stage_scope"]["n_in_window"] == 1
    assert ev3["stage_scope"]["n_excluded_outside_window"] == 4
    assert ev3["stage_scope"]["volumes_L"] == [0.2]
    assert ev3["stage_scope"]["best_measured"] == pytest.approx(4.4)

    s5 = {"key": "S5", "label": "Bioreactor", "min_L": 2.0, "max_L": 50.0}
    ev5 = computed_evidence(analysis, stage=s5, state=state)
    assert ev5["stage_scope"]["n_in_window"] == 2
    assert ev5["stage_scope"]["volumes_L"] == [10.0, 50.0]
    assert ev5["stage_scope"]["clones"] == ["Clone_A", "Clone_B"]
    assert ev5["stage_scope"]["best_measured"] == pytest.approx(5.9)


def test_gate_blocks_go_on_clone_scale_divergence_and_records_override(client_env):
    tc, store = client_env
    cid = _cid(store)
    df_inv = _make_clone_multiscale_df(invert=True)
    # Seed campaign with inverted Clone x Scale data across 0.25 L -> 50 L.
    store.seed(
        df_inv,
        "titer_g_per_L",
        ["clone", "ph_setpoint", "temperature_C"],
        tenant="acme",
        campaign_id=cid,
        analysis={"target": "titer_g_per_L", "n": len(df_inv), "best": float(df_inv["titer_g_per_L"].max())},
    )

    # S3 (max_L=0.25) only sees 0.25 L -> single scale -> no divergence blocker.
    r_s3 = tc.put(
        f"/api/campaigns/{cid}/gates/S3",
        headers=_headers(),
        json={"decision": "go", "note": "flask screen passed"},
    )
    assert r_s3.status_code == 200, r_s3.text

    # S5 (min_L=2.0, max_L=50.0) sees 0.25 -> 50 L rank reversal -> blocks unacknowledged go with 409.
    r_blocked = tc.put(
        f"/api/campaigns/{cid}/gates/S5",
        headers=_headers(),
        json={"decision": "go", "note": "advance to pilot"},
    )
    assert r_blocked.status_code == 409, r_blocked.text
    err = r_blocked.json()
    assert err["code"] == "gate_blocked"
    assert any(b["code"] == "top_clone_inverted" for b in err["blockers"])
    assert err["divergence_flags"]

    # Verify nothing was written to gate_decisions for S5 yet.
    gates_before = {
        g["key"]: g for g in tc.get(f"/api/campaigns/{cid}/gates", headers=_headers("a-read")).json()["gates"]
    }
    assert gates_before["S5"]["history_count"] == 0
    assert gates_before["S5"]["computed_evidence"]["can_go_without_override"] is False

    # no_go is allowed without override.
    r_nogo = tc.put(
        f"/api/campaigns/{cid}/gates/S5",
        headers=_headers(),
        json={"decision": "no_go", "note": "holding due to rank reversal"},
    )
    assert r_nogo.status_code == 200, r_nogo.text

    # override=True without override_reason is rejected (400).
    r_bad_ovr = tc.put(
        f"/api/campaigns/{cid}/gates/S5",
        headers=_headers(),
        json={"decision": "go", "note": "advance anyway", "override": True},
    )
    assert r_bad_ovr.status_code == 400
    assert r_bad_ovr.json()["code"] == "override_reason_required"

    # Explicit override=True + override_reason succeeds and logs into append-only gate_decisions.
    r_ovr = tc.put(
        f"/api/campaigns/{cid}/gates/S5",
        headers=_headers(),
        json={
            "decision": "go",
            "note": "advance Clone_C to 50L verification",
            "override": True,
            "override_reason": "Clone_C outperforms Clone_A at 10L/50L; switching lead clone",
        },
    )
    assert r_ovr.status_code == 200, r_ovr.text
    rec = r_ovr.json()["recorded"]
    assert rec["decision"] == "go"
    assert rec["override"] is True
    assert "switching lead clone" in rec["override_reason"]
    assert "top_clone_inverted" in rec["acknowledged_blockers"]

    hist = tc.get(f"/api/campaigns/{cid}/gates/S5/history", headers=_headers("a-read")).json()
    assert [i["decision"] for i in hist["items"]] == ["go", "no_go"]
    assert hist["items"][0]["override"] is True
    assert hist["items"][0]["override_reason"] == rec["override_reason"]

    # Append-only DB triggers remain enforced.
    with pytest.raises(sqlite3.DatabaseError, match="append-only"), store._txn(write=True) as conn:
        conn.execute("UPDATE gate_decisions SET decision = 'no_go' WHERE tenant = ?", ("acme",))


def test_gate_blocks_on_strain_confounding_and_pdl_drift(client_env):
    tc, store = client_env
    cid = _cid(store)

    # Strain summary with confounding + method disagreement.
    analysis = {
        "target": "titer_g_per_L",
        "n": 12,
        "best": 5.0,
        "strain_summary": {
            "available": True,
            "column": "clone",
            "confounded_with": ["scale_L"],
            "refusals": [
                {"code": "clone_effect_not_separable", "level": "Clone_A", "message": "confounded"}
            ],
            "levels": [
                {"label": "Clone_A", "flags": ["clone_confounded_with:scale_L"]},
                {"label": "Clone_B", "flags": ["clone_effect_methods_disagree"]},
            ],
        },
    }
    store.save_analysis(analysis, "runs.csv", tenant="acme", campaign_id=cid)

    # Register Clone_A and add PDL drift history (>30% titer drop across PDL 10 -> 40 -> 70).
    put_clone(
        store, tenant="acme", campaign_id=cid, label="Clone_A", status="lead",
        fields={}, updated_by="bob@acme",
    )
    for pdl, titer in ((10.0, 5.0), (40.0, 4.1), (70.0, 3.1)):
        append_titer(
            store, tenant="acme", campaign_id=cid, label="Clone_A",
            row={"basis": "harvest_titer", "value": titer, "unit": "g/L", "age_kind": "pdl", "age_value": pdl},
            actor="bob@acme",
        )

    gates = tc.get(f"/api/campaigns/{cid}/gates", headers=_headers("a-read")).json()["gates"]
    ce = gates[0]["computed_evidence"]
    blocker_codes = {b["code"] for b in ce["blockers"]}
    assert {"strain_confounded", "strain_effect_methods_disagree", "clone_passage_drift"} <= blocker_codes
    assert ce["passage_drift"]["flagged"] is True
    assert ce["passage_drift"]["flagged_clones"] == ["Clone_A"]
    assert ce["strain_flags"]["has_critical_flags"] is True

    # Unacknowledged go is blocked with 409 naming all three blocker types.
    r_block = tc.put(
        f"/api/campaigns/{cid}/gates/S1",
        headers=_headers(),
        json={"decision": "go", "note": "screen go"},
    )
    assert r_block.status_code == 409
    assert {b["code"] for b in r_block.json()["blockers"]} >= {
        "strain_confounded",
        "strain_effect_methods_disagree",
        "clone_passage_drift",
    }

    # Explicit override succeeds.
    r_ovr = tc.put(
        f"/api/campaigns/{cid}/gates/S1",
        headers=_headers(),
        json={
            "decision": "go",
            "note": "screen go with caveat",
            "override": True,
            "override_reason": "Replacing Clone_A banking lot in S2",
        },
    )
    assert r_ovr.status_code == 200
    assert set(r_ovr.json()["recorded"]["acknowledged_blockers"]) >= {
        "strain_confounded",
        "strain_effect_methods_disagree",
        "clone_passage_drift",
    }


def test_minimize_goal_clone_scale_gating_and_stage_best(client_env):
    """Minimize-goal campaigns treat lower target as better across Clone x Scale and stage_scope."""
    tc, store = client_env

    # Consistent minimize ordering (Clone_A < Clone_B < Clone_C at 0.25 L and 50 L) -> no inversion.
    consistent_runs = [
        {"scale_L": 0.25, "clone": "Clone_A", "aggregate_pct": 0.5},
        {"scale_L": 0.25, "clone": "Clone_B", "aggregate_pct": 1.6},
        {"scale_L": 0.25, "clone": "Clone_C", "aggregate_pct": 2.8},
        {"scale_L": 50.0, "clone": "Clone_A", "aggregate_pct": 0.6},
        {"scale_L": 50.0, "clone": "Clone_B", "aggregate_pct": 1.8},
        {"scale_L": 50.0, "clone": "Clone_C", "aggregate_pct": 3.1},
    ]
    ev_ok = computed_evidence(
        {
            "target": "aggregate_pct",
            "goal": "minimize",
            "n": len(consistent_runs),
            "best": 0.5,
            "updated": 100.0,
        },
        stage={"key": "S5", "label": "Bioreactor", "min_L": 0.1, "max_L": 100.0},
        state={"target": "aggregate_pct", "base_rows": consistent_runs, "pending": []},
    )
    assert ev_ok["stage_scope"]["best_measured"] == pytest.approx(0.5)
    assert ev_ok["clone_scale_divergence"]["scale_pairs"][0]["top_clone_small"] == "Clone_A"
    assert ev_ok["clone_scale_divergence"]["scale_pairs"][0]["top_clone_large"] == "Clone_A"
    assert ev_ok["clone_scale_divergence"]["top_clone_inverted"] is False
    assert ev_ok["can_go_without_override"] is True

    # Inverted best-clone under minimize, where maximize would falsely see Clone_C staying on top.
    inverted_runs = [
        {"scale_L": 0.25, "clone": "Clone_A", "aggregate_pct": 0.4},
        {"scale_L": 0.25, "clone": "Clone_B", "aggregate_pct": 1.5},
        {"scale_L": 0.25, "clone": "Clone_C", "aggregate_pct": 2.5},
        {"scale_L": 50.0, "clone": "Clone_A", "aggregate_pct": 1.6},
        {"scale_L": 50.0, "clone": "Clone_B", "aggregate_pct": 0.3},
        {"scale_L": 50.0, "clone": "Clone_C", "aggregate_pct": 3.0},
    ]
    cid = _cid(store)
    analysis_inv = {
        "target": "aggregate_pct",
        "n": len(inverted_runs),
        "best": 0.3,
        "updated": 100.0,
    }
    store.seed(
        pd.DataFrame(inverted_runs),
        "aggregate_pct",
        ["clone", "scale_L"],
        tenant="acme",
        campaign_id=cid,
        analysis=analysis_inv,
    )
    # Persist minimize goal in campaign setup settings; analysis lacks explicit goal to verify setup loading.
    put_setting(
        store,
        tenant="acme",
        campaign_id=cid,
        kind="setup",
        value={"goal": "minimize"},
        updated_by="bob@acme",
    )

    r_block = tc.put(
        f"/api/campaigns/{cid}/gates/S5",
        headers=_headers(),
        json={"decision": "go", "note": "advance minimize campaign"},
    )
    assert r_block.status_code == 409, r_block.text
    body = r_block.json()
    assert body["code"] == "gate_blocked"
    assert "top_clone_inverted" in {b["code"] for b in body["blockers"]}

    ev_inv = computed_evidence(
        analysis_inv,
        stage={"key": "S5", "label": "Bioreactor", "min_L": 0.1, "max_L": 100.0},
        state={"target": "aggregate_pct", "base_rows": inverted_runs, "pending": []},
        setup={"value": {"goal": "minimize"}},
    )
    assert ev_inv["stage_scope"]["best_measured"] == pytest.approx(0.3)
    assert ev_inv["clone_scale_divergence"]["scale_pairs"][0]["top_clone_small"] == "Clone_A"
    assert ev_inv["clone_scale_divergence"]["scale_pairs"][0]["top_clone_large"] == "Clone_B"
    assert ev_inv["clone_scale_divergence"]["top_clone_inverted"] is True


def test_minimize_goal_applied_by_analysis_blocks_inverted_clone_gate(client_env):
    """A minimize campaign whose uploaded analysis applied the goal must judge the
    best clone as the LOWEST mean. Worked example: at 0.25 L Clone_A (0.4) is best,
    at 50 L Clone_B (0.3) is best, so go is blocked. Ranking by the highest mean
    would see Clone_C on top at both scales and wrongly let go through."""
    tc, store = client_env
    cid = _cid(store)
    put = tc.put(f"/api/campaigns/{cid}/setup", headers=_headers(), json={"goal": "minimize"})
    assert put.status_code == 200, put.text
    means = {
        ("Clone_A", 0.25): 0.4, ("Clone_B", 0.25): 1.5, ("Clone_C", 0.25): 2.5,
        ("Clone_A", 50.0): 1.6, ("Clone_B", 50.0): 0.3, ("Clone_C", 50.0): 3.0,
    }
    lines = ["clone,scale_L,aggregate_pct"] + [
        f"{clone},{scale},{value + 0.03 * rep:.3f}"
        for (clone, scale), value in means.items()
        for rep in range(2)
    ]
    up = tc.post(
        f"/api/campaigns/{cid}/upload",
        headers=_headers(),
        files={"file": ("clones.csv", ("\n".join(lines) + "\n").encode(), "text/csv")},
        data={"target": "aggregate_pct"},
    )
    assert up.status_code == 200, up.text
    assert up.json()["setup"]["goal"] == "minimize"

    r = tc.put(f"/api/campaigns/{cid}/gates/S5", headers=_headers(), json={"decision": "go", "note": "advance"})
    assert r.status_code == 409, r.text
    assert "top_clone_inverted" in {b["code"] for b in r.json()["blockers"]}


def test_passage_drift_separates_scale_labels_no_false_positive(client_env):
    """Cross-scale titer shifts with distinct scale_labels must not trigger passage drift."""
    tc, store = client_env
    cid = _cid(store)

    store.save_analysis(
        {"target": "titer", "n": 4, "best": 4.5, "updated": 100.0},
        "runs.csv",
        tenant="acme",
        campaign_id=cid,
    )
    put_clone(
        store, tenant="acme", campaign_id=cid, label="Clone_A", status="lead",
        fields={}, updated_by="bob@acme",
    )
    # Stable within 250 mL (4.5 -> 4.4) and stable within 50 L (2.8 -> 2.75); shift is strictly cross-scale.
    for scale_label, pdl, titer in (
        ("250 mL", 10.0, 4.5),
        ("250 mL", 20.0, 4.4),
        ("50 L", 55.0, 2.8),
        ("50 L", 65.0, 2.75),
    ):
        append_titer(
            store,
            tenant="acme",
            campaign_id=cid,
            label="Clone_A",
            row={
                "basis": "harvest_titer",
                "value": titer,
                "unit": "g/L",
                "age_kind": "pdl",
                "age_value": pdl,
                "scale_label": scale_label,
            },
            actor="bob@acme",
        )

    gates = tc.get(f"/api/campaigns/{cid}/gates", headers=_headers("a-read")).json()["gates"]
    ce = gates[0]["computed_evidence"]
    assert ce["passage_drift"]["available"] is True
    assert ce["passage_drift"]["flagged"] is False
    assert ce["passage_drift"]["flagged_clones"] == []
    assert {s["scale_label"] for s in ce["passage_drift"]["series"]} == {"250 mL", "50 L"}
    assert "clone_passage_drift" not in {b["code"] for b in ce["blockers"]}

    r_ok = tc.put(
        f"/api/campaigns/{cid}/gates/S1",
        headers=_headers(),
        json={"decision": "go", "note": "stable within each scale"},
    )
    assert r_ok.status_code == 200

    # Now record an actual >35% drop within the 50 L scale; this must trigger drift and block go.
    append_titer(
        store,
        tenant="acme",
        campaign_id=cid,
        label="Clone_A",
        row={
            "basis": "harvest_titer",
            "value": 1.8,
            "unit": "g/L",
            "age_kind": "pdl",
            "age_value": 85.0,
            "scale_label": "50 L",
        },
        actor="bob@acme",
    )
    gates_after = tc.get(f"/api/campaigns/{cid}/gates", headers=_headers("a-read")).json()["gates"]
    ce_after = gates_after[0]["computed_evidence"]
    assert ce_after["passage_drift"]["flagged"] is True
    assert ce_after["passage_drift"]["flagged_clones"] == ["Clone_A"]
    by_scale = {s["scale_label"]: s for s in ce_after["passage_drift"]["series"]}
    assert by_scale["250 mL"]["unacceptable_drift"] is False
    assert by_scale["50 L"]["unacceptable_drift"] is True

    r_block = tc.put(
        f"/api/campaigns/{cid}/gates/S1",
        headers=_headers(),
        json={"decision": "go", "note": "should block on 50 L drift"},
    )
    assert r_block.status_code == 409
    assert "clone_passage_drift" in {b["code"] for b in r_block.json()["blockers"]}


def _scoped_evidence(base_rows, titer_history):
    analysis = {
        "target": "titer",
        "n": 6,
        "best": 3.0,
        "strain_summary": {
            "available": True,
            "column": "clone",
            "levels": [{"label": "C2", "flags": ["clone_confounded_with:media"]}],
            "refusals": [],
        },
    }
    return computed_evidence(
        analysis,
        stage={"key": "S4", "label": "Bench bioreactor", "min_L": 0.5, "max_L": 1.0},
        state={"target": "titer", "base_rows": base_rows, "pending": []},
        titer_history=titer_history,
    )


def _drift_rows(label, scale_label):
    return [
        {"id": i, "label": label, "basis": "harvest_titer", "value": v, "unit": "g/L",
         "age_kind": "pdl", "age_value": a, "scale_label": scale_label, "previous_id": None}
        for i, (a, v) in enumerate(((10.0, 5.0), (40.0, 3.0)), start=1)
    ]


def test_stage_scoping_stays_campaign_wide_when_runs_have_no_volume():
    """A windowed stage whose runs carry no volume cannot place any clone in its window, so
    the not-separable clone and the unscaled 40% drift must still block `go`."""
    ev = _scoped_evidence(
        [{"clone": "C2", "titer": 3.0}, {"clone": "C1", "titer": 2.0}], _drift_rows("C2", None)
    )
    codes = {b["code"] for b in ev["blockers"]}
    assert {"strain_confounded", "clone_passage_drift"} <= codes
    assert ev["can_go_without_override"] is False


def test_stage_scoping_exempts_only_clones_and_scales_outside_the_window():
    in_window = [{"clone": "C1", "volume_L": 0.75, "titer": 2.0}]
    dropped = _scoped_evidence(in_window, _drift_rows("C2", "1 L"))
    assert not {"strain_confounded", "clone_passage_drift"} & {b["code"] for b in dropped["blockers"]}

    other_scale = _scoped_evidence(in_window, _drift_rows("C1", "2000 L"))
    assert "clone_passage_drift" not in {b["code"] for b in other_scale["blockers"]}

    unscaled = _scoped_evidence(in_window, _drift_rows("C1", None))
    assert "clone_passage_drift" in {b["code"] for b in unscaled["blockers"]}


def test_stage_scoping_keeps_blocking_clones_whose_runs_have_no_volume():
    """Clone C2's runs carry no volume, so they could belong to this stage: its
    confounding and drift still block even though C1 has an in-window run."""
    rows = [{"clone": "C1", "volume_L": 0.75, "titer": 2.0}, {"clone": "C2", "titer": 3.0}]
    ev = _scoped_evidence(rows, _drift_rows("C2", None))
    assert {"strain_confounded", "clone_passage_drift"} <= {b["code"] for b in ev["blockers"]}
