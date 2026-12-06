"""Tests for Stage-6 CMC package export, NOR/PAR joint multi-CQA operating ranges,
calibrated uncertainty, and per-scale breakdown.
"""
from __future__ import annotations

import hashlib
import io
import json
import uuid
import zipfile

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kalos.analysis.operating_ranges import build_plan, fit_and_score
from kalos.api import app as portal_module
from kalos.api.app import app
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign import CampaignStore, get_campaign_store
from kalos.campaigns.campaign_settings import put_setting
from kalos.campaigns.clone_registry import append_titer, put_clone
from kalos.campaigns.stages import record_decision
from kalos.storage.blob_store import LocalBlobStore


def _sha(t: str) -> str:
    return hashlib.sha256(t.encode()).hexdigest()


TOKENS = [
    {"token_sha256": _sha("a-admin"), "subject": "alice@acme", "tenant": "acme",
     "scopes": ["read", "write", "admin"]},
    {"token_sha256": _sha("a-read"), "subject": "carol@acme", "tenant": "acme",
     "scopes": ["read"]},
    {"token_sha256": _sha("a-write"), "subject": "wally@acme", "tenant": "acme",
     "scopes": ["write"]},
    {"token_sha256": _sha("b-admin"), "subject": "gina@globex", "tenant": "globex",
     "scopes": ["read", "write", "admin"]},
]


def _hdr(tok: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture
def env(tmp_path, monkeypatch):
    store = CampaignStore(tmp_path)
    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setenv("KALOS_BLOB_STORE", "local")
    monkeypatch.setattr(portal_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(portal_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)
    app.dependency_overrides[get_campaign_store] = lambda: store
    try:
        yield TestClient(app), store, tmp_path
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)


def _multiscale_cqa_df(n: int = 36, seed: int = 7) -> pd.DataFrame:
    """Synthetic multi-scale dataset:
    - titer rises with glucose and peaks around temp=34
    - hmw_pct (CQA) rises sharply above temp=35
    - scale_L in {2.0, 10.0, 50.0} with mild scale effect
    """
    rng = np.random.default_rng(seed)
    scales = np.tile(np.array([2.0, 10.0, 50.0]), n // 3)
    glucose = rng.uniform(2.0, 10.0, len(scales))
    temp = rng.uniform(30.0, 38.0, len(scales))
    titer = 4.0 + 1.2 * glucose - 0.1 * (temp - 34.0) ** 2 - 0.02 * scales + rng.normal(0, 0.15, len(scales))
    hmw = 0.8 + 0.55 * np.maximum(0.0, temp - 34.0) + 0.03 * glucose + rng.normal(0, 0.05, len(scales))
    return pd.DataFrame({
        "glucose_gL": glucose.round(3),
        "temperature_C": temp.round(3),
        "scale_L": scales,
        "titer": titer.round(3),
        "hmw_pct": hmw.round(3),
    })


def _analysis_for(df: pd.DataFrame, *, z_std: float | None = None) -> dict:
    feats = ["glucose_gL", "temperature_C", "scale_L"]
    rel: dict = {
        "spearman": 0.94,
        "ci95": [0.88, 0.98],
        "spearman_floor": 0.2,
        "clears_floor": True,
        "ci_excludes_zero": True,
    }
    if z_std is not None:
        rel["calibration"] = {"z_std": z_std}
    return {
        "target": "titer",
        "features": feats,
        "categorical_features": [],
        "feature_ranges": {c: [float(df[c].min()), float(df[c].max())] for c in feats},
        "n": len(df),
        "best": round(float(df["titer"].max()), 4),
        "reliability": rel,
        "run": {
            "anonymize": False,
            "kind": "upload",
            "input_sha256": "ab" * 32,
            "sheet_hash": "cd" * 32,
        },
        "proposal_provenance": {"provenance_sha256": "ef" * 32},
        "promotion": {"passed": True},
        "engine_version": "0.1.0",
    }


def test_nor_vs_par_joint_cqa_and_per_scale_operating_ranges() -> None:
    df = _multiscale_cqa_df()
    analysis = _analysis_for(df, z_std=1.4)
    state = {
        "target": "titer",
        "features": ["glucose_gL", "temperature_C", "scale_L"],
        "base_rows": json.loads(df.to_json(orient="records")),
        "generation": "gen1",
        "round": 0,
    }
    col_map = {c: c for c in df.columns}

    # 1. Single-target plan (no CQA constraint, default calibrate_uncertainty=False)
    plan_single = build_plan(
        state,
        analysis,
        threshold=10.0,
        probability=0.85,
        nor_probability=0.95,
        goal="maximize",
        goal_source="default",
        column_for=col_map,
        display_level=lambda _c, lbl: lbl,
    )
    res_single = fit_and_score(plan_single)
    assert res_single["model"]["calibration_opt_in"] is False
    assert res_single["model"]["calibration_applied"] is False
    assert res_single["model"]["calibration_scale_factor"] == 1.0
    assert res_single["anchor"]["calibrated_sd"] == pytest.approx(res_single["anchor"]["predictive_sd"])

    # 2. Joint multi-CQA plan adding hmw_pct <= 1.8 with explicit calibrate_uncertainty=True
    plan_joint = build_plan(
        state,
        analysis,
        threshold=10.0,
        probability=0.85,
        nor_probability=0.95,
        goal="maximize",
        goal_source="default",
        column_for=col_map,
        display_level=lambda _c, lbl: lbl,
        cqa_constraints=[{"column": "hmw_pct", "op": "<=", "threshold": 1.8}],
        calibrate_uncertainty=True,
    )
    res_joint = fit_and_score(plan_joint)

    assert res_joint["status"] == "computed"
    assert res_joint["joint_feasibility"]["n_objectives"] == 2
    assert res_joint["joint_feasibility"]["joint_method"] == "product_of_independent_marginals"
    assert "independent marginal" in res_joint["joint_feasibility"]["independence_caveat"].lower()
    assert len(res_joint["cqa_constraints"]) == 1
    assert res_joint["cqa_constraints"][0]["column"] == "hmw_pct"

    # Calibrated uncertainty scaled by z_std=1.4 only when opted in
    assert res_joint["model"]["calibration_opt_in"] is True
    assert res_joint["model"]["calibration_applied"] is True
    assert res_joint["model"]["calibration_z_std"] == 1.4
    assert res_joint["model"]["calibration_scale_factor"] == 1.4
    assert res_joint["anchor"]["calibrated_sd"] > res_joint["anchor"]["predictive_sd"]
    assert res_joint["anchor"]["predictive_sd"] >= res_joint["anchor"]["latent_sd"]

    # NOR strictly nested inside PAR for every feature
    assert res_joint["nor"]["nested_in_par"] is True
    for r in res_joint["ranges"]:
        assert r["par_low"] == r["low"] and r["par_high"] == r["high"]
        assert r["par_low"] <= r["nor_low"] <= r["nor_high"] <= r["par_high"]

    # Adding hmw_pct <= 1.8 tightens joint feasible fraction vs single-target
    assert (
        res_joint["fraction_of_design_space_meeting_rule"]
        <= res_single["fraction_of_design_space_meeting_rule"]
    )
    temp_single = next(x for x in res_single["ranges"] if x["feature"] == "temperature_C")
    temp_joint = next(x for x in res_joint["ranges"] if x["feature"] == "temperature_C")
    assert temp_joint["high"] <= temp_single["high"] + 1e-6

    # Per-scale breakdown covers 2.0, 10.0, 50.0 L
    assert res_joint["scale_column"] == "scale_L"
    by_scale = {entry["scale_L"]: entry for entry in res_joint["by_scale"]}
    assert set(by_scale) == {2.0, 10.0, 50.0}
    for _lv, entry in by_scale.items():
        assert entry["n_measured_runs"] == 12
        if entry["status"] == "computed":
            assert entry["par"]["probability"] == 0.85
            assert entry["nor"]["probability"] == 0.95
            for sr in entry["ranges"]:
                assert sr["par_low"] <= sr["nor_low"] <= sr["nor_high"] <= sr["par_high"]


def test_cmc_package_export_immutable_blob_and_integrity(env) -> None:
    tc, store, tmp_path = env
    df = _multiscale_cqa_df()
    cid = store.create_campaign(tenant="acme", name="mAb-Stage6")["id"]
    store.seed(
        df,
        "titer",
        ["glucose_gL", "temperature_C", "scale_L"],
        tenant="acme",
        campaign_id=cid,
        analysis=_analysis_for(df, z_std=1.2),
        dataset="multiscale_packet.csv",
    )

    # Populate setup, clones + titer history, stages + gate decisions, and a run
    from kalos.analysis.setup_settings import normalize_setup, setup_hash

    setup_doc = {"goal": "maximize", "bounds": {}, "linear_constraints": [], "target_unit": "g/L"}
    put_setting(
        store,
        tenant="acme",
        campaign_id=cid,
        kind="setup",
        value=setup_doc,
        updated_by="alice@acme",
        audit_action="campaign.setup",
    )
    put_clone(
        store,
        tenant="acme",
        campaign_id=cid,
        label="CL-101",
        status="lead",
        fields={"host": "CHO-K1"},
        updated_by="alice@acme",
    )
    append_titer(
        store,
        tenant="acme",
        campaign_id=cid,
        label="CL-101",
        row={"basis": "harvest_titer", "value": 5.4, "unit": "g/L", "scale_label": "10L"},
        actor="alice@acme",
    )
    record_decision(
        store,
        tenant="acme",
        campaign_id=cid,
        gate="S5",
        decision="go",
        note="2L/10L/50L comparability confirmed",
        evidence=[],
        decided_by="alice@acme",
        auth_method="static",
    )
    run = store.start(
        [{"recipe": {"glucose_gL": 8.0, "temperature_C": 34.0, "scale_L": 10.0}}],
        tenant="acme",
        campaign_id=cid,
    )[0]
    store.set_result(run["id"], 12.1, tenant="acme", campaign_id=cid, actor="alice@acme", audit=True)
    harmonize_spec_payload = {
        "schema_version": "kalos-harmonize/1",
        "primary_target": "titer",
        "cqa_columns": ["hmw_pct"],
        "tables": [
            {
                "table_id": "meta.csv",
                "kind": "run_metadata",
                "join_key": "run_id",
                "columns": [
                    {"raw_name": "run_id", "canonical_name": "run_id", "semantic_role": "run_id"},
                    {"raw_name": "titer", "canonical_name": "titer", "semantic_role": "target"},
                ],
            }
        ],
    }
    caller_spec_payload = {
        "schema_version": "kalos-harmonize/1",
        "primary_target": "titer",
        "cqa_columns": [],
        "tables": [
            {
                "table_id": "caller_override.csv",
                "kind": "run_metadata",
                "join_key": "run_id",
                "columns": [
                    {"raw_name": "run_id", "canonical_name": "run_id", "semantic_role": "run_id"},
                    {"raw_name": "titer", "canonical_name": "titer", "semantic_role": "target"},
                ],
            }
        ],
    }

    # Keep analysis synced with current generation, setup hash, and engine harmonize provenance
    synced_analysis = _analysis_for(df, z_std=1.2)
    synced_analysis["setup"] = {
        "status": "applied",
        "goal": "maximize",
        "hash": setup_hash(normalize_setup(setup_doc)),
        "bounds_applied": {},
        "constraints_applied": [],
        "warnings": [],
        "refusal": None,
    }
    synced_analysis["harmonize"] = {
        "provenance": {
            "source_hashes": {
                "engine_meta.csv": "aa" * 32,
                "engine_assays.xlsx": "bb" * 32,
            }
        },
        "harmonize_spec": harmonize_spec_payload,
    }
    store.save_analysis(
        synced_analysis,
        "multiscale_packet.csv",
        tenant="acme",
        campaign_id=cid,
        campaign_generation=store.generation_of(tenant="acme", campaign_id=cid),
    )

    req_body = {
        "threshold": 10.0,
        "probability": 0.85,
        "nor_probability": 0.95,
        "cqa_constraints": [{"column": "hmw_pct", "op": "<=", "threshold": 1.8}],
        "calibrate_uncertainty": True,
        "format": "zip",
        "harmonize_spec": caller_spec_payload,
        "source_hashes": {"meta.csv": "11" * 32, "assays.xlsx": "22" * 32},
    }

    r = tc.post(f"/api/campaigns/{cid}/export/cmc-package", json=req_body, headers=_hdr("a-write"))
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["campaign_id"] == cid
    assert body["bundle_id"].startswith("cmc_")
    assert body["immutable"] is True
    assert body["format"] == "zip"
    assert body["audit_verification"]["valid"] is True
    manifest = body["manifest"]
    assert manifest["audit_chain_valid"] is True
    assert "sections/harmonize_spec.json" in manifest["file_digests"]
    assert "sections/caller_supplied_harmonize_spec.json" in manifest["file_digests"]
    assert "sections/operating_ranges.json" in manifest["file_digests"]

    # Download ZIP and verify SHA-256 + internal section digests
    dl = tc.get(body["download_path"], headers=_hdr("a-read"))
    assert dl.status_code == 200
    assert dl.headers["content-type"] == "application/zip"
    assert dl.headers["x-kalos-content-sha256"] == body["sha256"]
    assert hashlib.sha256(dl.content).hexdigest() == body["sha256"]

    with zipfile.ZipFile(io.BytesIO(dl.content), "r") as zf:
        names = set(zf.namelist())
        assert {
            "manifest.json",
            "dossier.json",
            "sections/source_hashes.json",
            "sections/harmonize_spec.json",
            "sections/caller_supplied_harmonize_spec.json",
            "sections/operating_ranges.json",
            "sections/clones.json",
            "sections/stages_gates.json",
            "sections/track_record.json",
            "sections/audit_verification.json",
        } <= names
        dossier = json.loads(zf.read("dossier.json"))
        # Engine-computed harmonize spec & hashes remain verified and isolated from caller inputs
        assert dossier["harmonize_spec"]["spec"]["primary_target"] == "titer"
        assert dossier["harmonize_spec"]["spec"]["tables"][0]["table_id"] == "meta.csv"
        assert dossier["harmonize_spec"]["caller_supplied"] is False
        assert dossier["harmonize_spec"]["unverified"] is False
        assert dossier["caller_supplied_harmonize_spec"]["caller_supplied"] is True
        assert dossier["caller_supplied_harmonize_spec"]["unverified"] is True
        assert dossier["caller_supplied_harmonize_spec"]["spec"]["tables"][0]["table_id"] == "caller_override.csv"

        assert dossier["source_hashes"]["packet_source_hashes"] == {
            "engine_assays.xlsx": "bb" * 32,
            "engine_meta.csv": "aa" * 32,
        }
        assert dossier["source_hashes"]["packet_source_hashes_verified"] is True
        assert "meta.csv" not in dossier["source_hashes"]["packet_source_hashes"]
        caller_hashes = dossier["source_hashes"]["caller_supplied_source_hashes"]
        assert caller_hashes == {
            "caller_supplied": True,
            "unverified": True,
            "hashes": {"assays.xlsx": "22" * 32, "meta.csv": "11" * 32},
        }
        assert dossier["operating_ranges"]["status"] == "computed"
        assert dossier["operating_ranges"]["nor"]["nested_in_par"] is True
        assert dossier["operating_ranges"]["model"]["calibration_applied"] is True
        assert dossier["clones_and_history"]["n_clones"] == 1
        assert dossier["stages_and_gates"]["gate_decisions"]["S5"]["latest"][0]["decision"] == "go"
        assert dossier["audit_verification"]["valid"] is True

    # Without stored harmonize provenance, caller-supplied fields remain strictly unverified
    bare_cid = store.create_campaign(tenant="acme", name="mAb-Unverified")["id"]
    r_bare = tc.post(
        f"/api/campaigns/{bare_cid}/export/cmc-package",
        json={
            "format": "json",
            "harmonize_spec": caller_spec_payload,
            "source_hashes": {"caller.csv": "99" * 32},
        },
        headers=_hdr("a-write"),
    )
    assert r_bare.status_code == 200
    bare_dl = tc.get(r_bare.json()["download_path"], headers=_hdr("a-read"))
    bare_dossier = bare_dl.json()
    assert bare_dossier["harmonize_spec"] is None
    assert bare_dossier["caller_supplied_harmonize_spec"]["caller_supplied"] is True
    assert bare_dossier["caller_supplied_harmonize_spec"]["unverified"] is True
    assert bare_dossier["source_hashes"]["packet_source_hashes"] == {}
    assert bare_dossier["source_hashes"]["packet_source_hashes_verified"] is False
    assert bare_dossier["source_hashes"]["caller_supplied_source_hashes"]["unverified"] is True

    # Download JSON view from the same bundle
    dl_json = tc.get(
        f"/api/campaigns/{cid}/export/cmc-package/{body['bundle_id']}?format=json",
        headers=_hdr("a-read"),
    )
    assert dl_json.status_code == 200
    assert dl_json.json()["bundle_id"] == body["bundle_id"]

    # Audit row emitted & audit chain remains valid
    ver = tc.get(f"/api/audit/verify?campaign_id={cid}", headers=_hdr("a-read"))
    assert ver.status_code == 200 and ver.json()["valid"] is True
    audit_actions = [e["action"] for e in store.audit_entries(tenant="acme")]
    assert "campaign.export_cmc_package" in audit_actions

    # Blob tamper detection: corrupt stored ZIP bytes on disk -> 409 integrity failure
    bs = LocalBlobStore(tmp_path / "blobs")
    data_path, _ = bs._resolve_paths("acme", body["blob_key"])
    data_path.write_bytes(b"corrupted-zip-bytes")
    tampered_dl = tc.get(body["download_path"], headers=_hdr("a-read"))
    assert tampered_dl.status_code == 409
    assert tampered_dl.json()["code"] == "bundle_integrity_failed"


def test_cmc_package_cross_tenant_and_scope_enforcement(env) -> None:
    tc, store, _ = env
    b_cid = store.create_campaign(tenant="globex", name="secret")["id"]
    foreign = tc.post(f"/api/campaigns/{b_cid}/export/cmc-package", json={}, headers=_hdr("a-admin"))
    missing = tc.post(
        f"/api/campaigns/cmp_{uuid.uuid4().hex}/export/cmc-package",
        json={},
        headers=_hdr("a-admin"),
    )
    malformed = tc.post("/api/campaigns/cmp_bad/export/cmc-package", json={}, headers=_hdr("a-admin"))
    assert foreign.status_code == missing.status_code == malformed.status_code == 404
    assert foreign.content == missing.content == malformed.content

    a_cid = store.create_campaign(tenant="acme", name="pub")["id"]
    assert tc.post(f"/api/campaigns/{a_cid}/export/cmc-package", json={}, headers=_hdr("a-read")).status_code == 403
    assert tc.post(f"/api/campaigns/{a_cid}/export/cmc-package", json={}).status_code == 401
    assert tc.get(f"/api/campaigns/{a_cid}/export/cmc-package/cmc_{'0'*32}", headers=_hdr("a-write")).status_code == 403
