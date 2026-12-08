"""Tests for GET /api/audit/verify tamper detection and setup/stages append-only audit deltas."""
from __future__ import annotations

import hashlib
import json
import uuid

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kalos.api import app as portal_module
from kalos.api.app import app
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign import CampaignStore, get_campaign_store
from kalos.storage.audit_chain import GENESIS_HASH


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
    monkeypatch.setattr(portal_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(portal_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)
    app.dependency_overrides[get_campaign_store] = lambda: store
    try:
        yield TestClient(app), store
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)


# --- 1. GET /api/audit/verify & tamper detection ------------------------------ #


def test_audit_verify_valid_and_detects_tamper(env) -> None:
    tc, store = env
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
    cid_a = store.create_campaign(tenant="acme", name="c1")["id"]
    store.seed(df, "y", ["a"], tenant="acme", campaign_id=cid_a)
    cid_b = store.create_campaign(tenant="globex", name="g1")["id"]
    store.record_audit(tenant="globex", action="campaign.create", outcome="ok", campaign_id=cid_b)

    # Generate multiple chained audit entries for acme
    r1 = tc.put(
        f"/api/campaigns/{cid_a}/setup",
        json={"goal": "minimize", "bounds": {"a": {"lo": 0.5, "hi": 2.5}}, "target_unit": "g/L"},
        headers=_hdr("a-write"),
    )
    assert r1.status_code == 200
    r2 = tc.put(
        f"/api/campaigns/{cid_a}/stages",
        json={"stages": [{"key": "S1", "label": "Screen"}], "current_stage": "S1"},
        headers=_hdr("a-write"),
    )
    assert r2.status_code == 200

    ver = tc.get("/api/audit/verify", headers=_hdr("a-read"))
    assert ver.status_code == 200
    body = ver.json()
    assert body["valid"] is True
    assert body["checked"] == body["total_rows"] >= 4
    assert body["broken_sequence_id"] is None
    assert body["failed_index"] is None
    assert len(body["head_hash"]) == 64 and body["head_hash"] != GENESIS_HASH

    ver_c = tc.get(f"/api/audit/verify?campaign_id={cid_a}", headers=_hdr("a-read"))
    assert ver_c.status_code == 200
    assert ver_c.json()["valid"] is True
    assert ver_c.json()["campaign_id"] == cid_a
    assert ver_c.json()["campaign_audit_count"] >= 4
    assert ver_c.json()["campaign_broken"] is False

    # Tamper with the second audit_log row for acme directly in SQLite
    with store._txn(write=True) as conn:
        ids = [
            int(r[0])
            for r in conn.execute(
                "SELECT id FROM audit_log WHERE tenant = 'acme' ORDER BY id ASC"
            ).fetchall()
        ]
        target_id = ids[1]
        conn.execute("DROP TRIGGER audit_log_no_update")
        conn.execute("UPDATE audit_log SET outcome = 'forged' WHERE id = ?", (target_id,))

    tampered = tc.get(f"/api/audit/verify?campaign_id={cid_a}", headers=_hdr("a-read"))
    assert tampered.status_code == 200
    tbody = tampered.json()
    assert tbody["valid"] is False
    assert tbody["failed_index"] == 1
    assert tbody["broken_sequence_id"] == target_id
    assert tbody["campaign_broken"] is True
    assert "entry_hash mismatch" in tbody["reason"]

    # Globex tenant chain remains valid and unaffected
    other = tc.get("/api/audit/verify", headers=_hdr("b-admin"))
    assert other.status_code == 200 and other.json()["valid"] is True


def test_audit_verify_scope_and_cross_tenant_isolation(env) -> None:
    tc, store = env
    cid_b = store.create_campaign(tenant="globex", name="secret")["id"]

    assert tc.get("/api/audit/verify").status_code == 401
    assert tc.get("/api/audit/verify", headers=_hdr("a-write")).status_code == 403

    foreign = tc.get(f"/api/audit/verify?campaign_id={cid_b}", headers=_hdr("a-read"))
    missing = tc.get(f"/api/audit/verify?campaign_id=cmp_{uuid.uuid4().hex}", headers=_hdr("a-read"))
    malformed = tc.get("/api/audit/verify?campaign_id=cmp_bad", headers=_hdr("a-read"))
    assert foreign.status_code == missing.status_code == malformed.status_code == 404
    assert foreign.content == missing.content == malformed.content


# --- 2. Append-only audit deltas on setup & stages ---------------------------- #


def test_setup_and_stages_mutations_record_append_only_audit_deltas(env) -> None:
    tc, store = env
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "y": [2.0, 4.0, 6.0]})
    cid = store.create_campaign(tenant="acme", name="delta-test")["id"]
    store.seed(df, "y", ["a"], tenant="acme", campaign_id=cid)

    # First setup PUT -> create delta
    assert tc.put(
        f"/api/campaigns/{cid}/setup",
        json={"goal": "maximize", "bounds": {"a": {"lo": 1.0, "hi": 2.5}}, "target_unit": "g/L"},
        headers=_hdr("a-write"),
    ).status_code == 200

    # Second setup PUT -> update delta
    assert tc.put(
        f"/api/campaigns/{cid}/setup",
        json={"goal": "minimize", "bounds": {"a": {"lo": 1.2, "hi": 2.8}}, "target_unit": "mg/L"},
        headers=_hdr("a-write"),
    ).status_code == 200

    # First stages PUT -> create delta
    assert tc.put(
        f"/api/campaigns/{cid}/stages",
        json={
            "stages": [
                {"key": "S1", "label": "Screen"},
                {"key": "S2", "label": "Micro", "min_L": 0.001, "max_L": 0.003},
            ],
            "current_stage": "S1",
        },
        headers=_hdr("a-write"),
    ).status_code == 200

    # Second stages PUT -> update delta (adds S3, moves current_stage to S2)
    assert tc.put(
        f"/api/campaigns/{cid}/stages",
        json={
            "stages": [
                {"key": "S1", "label": "Screen"},
                {"key": "S2", "label": "Micro", "min_L": 0.001, "max_L": 0.005},
                {"key": "S3", "label": "Flask", "min_L": 0.05, "max_L": 0.25},
            ],
            "current_stage": "S2",
        },
        headers=_hdr("a-write"),
    ).status_code == 200

    entries = list(reversed(store.audit_entries(tenant="acme")))
    setup_deltas = [json.loads(e["detail"]) for e in entries if e["action"] == "campaign.setup.delta"]
    assert len(setup_deltas) == 2
    assert setup_deltas[0]["operation"] == "create"
    assert setup_deltas[0]["old_sha256"] is None
    assert setup_deltas[0]["new_goal"] == "maximize"
    assert setup_deltas[1]["operation"] == "update"
    assert setup_deltas[1]["old_sha256"] == setup_deltas[0]["new_sha256"]
    assert setup_deltas[1]["old_goal"] == "maximize"
    assert setup_deltas[1]["new_goal"] == "minimize"
    assert setup_deltas[1]["bounds_modified_count"] == 1
    assert setup_deltas[1]["target_unit_changed"] is True

    stage_deltas = [json.loads(e["detail"]) for e in entries if e["action"] == "campaign.stages.delta"]
    assert len(stage_deltas) == 2
    assert stage_deltas[0]["operation"] == "create"
    assert stage_deltas[0]["old_sha256"] is None
    assert stage_deltas[1]["operation"] == "update"
    assert stage_deltas[1]["old_sha256"] == stage_deltas[0]["new_sha256"]
    assert stage_deltas[1]["old_current_stage"] == "S1"
    assert stage_deltas[1]["new_current_stage"] == "S2"
    assert stage_deltas[1]["added_stage_keys"] == ["S3"]
    assert stage_deltas[1]["modified_stage_keys"] == ["S2"]

    # Chain integrity holds over every delta entry
    ver = tc.get("/api/audit/verify", headers=_hdr("a-read"))
    assert ver.status_code == 200 and ver.json()["valid"] is True


def test_audit_verify_streams_single_pass_without_fetchall(tmp_path, monkeypatch) -> None:
    """verify_tenant_audit_chain_details streams rows in one SQL query without fetchall()."""
    from kalos.storage import campaign_repo
    from kalos.storage.campaign_repo import verify_tenant_audit_chain_details

    store = CampaignStore(tmp_path)
    cid = store.create_campaign(tenant="acme", name="stream-test")["id"]
    for i in range(5):
        store.record_audit(tenant="acme", action=f"op.{i}", outcome="ok", campaign_id=cid)

    class _StreamingProxy:
        def __init__(self, inner) -> None:
            self._inner = inner
            self.queries = 0

        def execute(self, sql: str, params: tuple = ()):
            self.queries += 1
            cur = self._inner.execute(sql, params)

            class _CursorProxy:
                def __iter__(self_cur):
                    return iter(cur)

                def close(self_cur) -> None:
                    cur.close()

                def fetchall(self_cur):  # pragma: no cover - must never be called
                    raise AssertionError("verify_tenant_audit_chain_details must stream, not fetchall()")

            return _CursorProxy()

    orig_is_sqlite = campaign_repo._is_sqlite_conn
    monkeypatch.setattr(
        campaign_repo,
        "_is_sqlite_conn",
        lambda conn: isinstance(conn, _StreamingProxy) or orig_is_sqlite(conn),
    )

    with store._txn(write=False) as conn:
        proxy = _StreamingProxy(conn)
        res = verify_tenant_audit_chain_details(proxy, "acme", campaign_id=cid)
    assert proxy.queries == 1
    assert res["valid"] is True
    assert res["total_rows"] >= 5
    assert res["checked"] == res["total_rows"]
    assert res["campaign_audit_count"] >= 5
    assert res["campaign_broken"] is False
    store.close()
