"""Tests for GET /api/audit/verify tamper detection, setup/stages append-only
audit deltas, and PostgreSQL job queue & campaign store parity.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import uuid
from typing import Any

import pandas as pd
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kalos.api import app as portal_module
from kalos.api.app import app
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign import CampaignStore, get_campaign_store
from kalos.jobs.pg_queue import PostgresJobQueue, create_job_queue
from kalos.storage.audit_chain import GENESIS_HASH
from kalos.storage.postgres_store import (
    PostgresCampaignConflict,
    PostgresCampaignStore,
    PostgresGateBlockedError,
    PostgresGateNotFound,
    PostgresGateValidationError,
    PostgresReasonRequired,
    create_campaign_store_from_env,
)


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


# --- 3. PostgreSQL parity (job queue + campaign store) ------------------------ #


class _InMemoryPGDB:
    """In-memory DBAPI-2 simulator implementing the PostgreSQL SQL surface used
    by `PostgresJobQueue` and `PostgresCampaignStore` (`%s` params, `RETURNING id`,
    `IS NOT DISTINCT FROM %s`, `ON CONFLICT ... DO UPDATE`, `FOR UPDATE SKIP LOCKED`,
    and append-only triggers).
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.ddl_statements: list[str] = []
        self.advisory_locks_taken: list[int] = []
        self.tables: dict[str, list[dict[str, Any]]] = {
            "schema_migrations": [],
            "campaigns": [],
            "analyses": [],
            "tenant_defaults": [],
            "audit_log": [],
            "run_results": [],
            "campaign_settings": [],
            "gate_decisions": [],
            "clone_titer_history": [],
            "analysis_snapshots": [],
            "kalos_jobs": [],
        }
        self._seq: dict[str, int] = {
            "audit_log": 0,
            "run_results": 0,
            "gate_decisions": 0,
            "clone_titer_history": 0,
            "analysis_snapshots": 0,
        }
        self.locked_jobs: dict[str, int] = {}
        self._conn_seq = 0

    def connect(self) -> _InMemoryPGConn:
        with self.lock:
            self._conn_seq += 1
            return _InMemoryPGConn(self, self._conn_seq)


class _InMemoryPGConn:
    def __init__(self, db: _InMemoryPGDB, cid: int) -> None:
        self.db = db
        self.cid = cid
        self._held: set[str] = set()

    def cursor(self) -> _InMemoryPGCursor:
        return _InMemoryPGCursor(self)

    def commit(self) -> None:
        self._release()

    def rollback(self) -> None:
        self._release()

    def close(self) -> None:
        self._release()

    def _release(self) -> None:
        with self.db.lock:
            for jid in list(self._held):
                if self.db.locked_jobs.get(jid) == self.cid:
                    del self.db.locked_jobs[jid]
            self._held.clear()


_JOB_COLS = (
    "id", "tenant", "campaign_id", "kind", "payload_json", "status", "idempotency_key",
    "worker_id", "lease_until", "attempts", "max_attempts", "result_json", "error_json",
    "created_at", "updated_at",
)
_CMP_COLS = ("id", "name", "state", "generation", "created_by", "created_at", "updated_at", "archived_at")
_AUDIT_COLS = ("id", "ts", "tenant", "subject", "auth_method", "action", "campaign_id", "job_id", "outcome", "request_id", "detail")


class _InMemoryPGCursor:
    def __init__(self, conn: _InMemoryPGConn) -> None:
        self.conn = conn
        self.db = conn.db
        self.rowcount = 0
        self._rows: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        with self.db.lock:
            self._rows = []
            self.rowcount = 0

            if (
                norm.startswith("CREATE ")
                or norm.startswith("DROP TRIGGER ")
            ):
                self.db.ddl_statements.append(norm)
                return

            if norm == "SELECT pg_advisory_xact_lock(%s)":
                self.db.advisory_locks_taken.append(int(params[0]))
                self._rows = [(None,)]
                return

            # Append-only trigger simulation
            for tbl in ("audit_log", "run_results", "gate_decisions", "analysis_snapshots"):
                if norm.startswith(f"UPDATE {tbl} ") or norm.startswith(f"DELETE FROM {tbl} "):
                    raise RuntimeError(f"{tbl} is append-only")

            # schema_migrations
            if norm.startswith("INSERT INTO schema_migrations "):
                v, name, ts = params
                if not any(r["version"] == v for r in self.db.tables["schema_migrations"]):
                    self.db.tables["schema_migrations"].append({"version": v, "name": name, "applied_at": ts})
                    self.rowcount = 1
                return
            if norm == "SELECT MAX(version) FROM schema_migrations":
                vals = [r["version"] for r in self.db.tables["schema_migrations"]]
                self._rows = [(max(vals) if vals else None,)]
                self.rowcount = 1
                return

            # campaigns & tenant_defaults
            if norm.startswith("SELECT campaign_id FROM tenant_defaults WHERE tenant = %s"):
                (tenant,) = params
                hit = [r["campaign_id"] for r in self.db.tables["tenant_defaults"] if r["tenant"] == tenant]
                self._rows = [(hit[0],)] if hit else []
                return
            if norm.startswith("INSERT INTO tenant_defaults "):
                tenant, cid = params
                for r in self.db.tables["tenant_defaults"]:
                    if r["tenant"] == tenant:
                        r["campaign_id"] = cid
                        self.rowcount = 1
                        return
                self.db.tables["tenant_defaults"].append({"tenant": tenant, "campaign_id": cid})
                self.rowcount = 1
                return
            if norm.startswith("DELETE FROM tenant_defaults WHERE tenant = %s AND campaign_id = %s"):
                tenant, cid = params
                before = len(self.db.tables["tenant_defaults"])
                self.db.tables["tenant_defaults"] = [
                    r for r in self.db.tables["tenant_defaults"]
                    if not (r["tenant"] == tenant and r["campaign_id"] == cid)
                ]
                self.rowcount = before - len(self.db.tables["tenant_defaults"])
                return
            if norm.startswith("INSERT INTO campaigns "):
                cid, tenant, name, created_by, ca, ua = params
                self.db.tables["campaigns"].append({
                    "id": cid, "tenant": tenant, "name": name, "state": None,
                    "generation": None, "created_by": created_by,
                    "created_at": ca, "updated_at": ua, "archived_at": None,
                })
                self.rowcount = 1
                return
            if "FROM campaigns WHERE id = %s AND tenant = %s" in norm:
                cid, tenant = params
                self._rows = [
                    tuple(r[c] for c in _CMP_COLS)
                    for r in self.db.tables["campaigns"]
                    if r["id"] == cid and r["tenant"] == tenant
                ]
                return
            if "FROM campaigns WHERE tenant = %s" in norm:
                (tenant,) = params
                include_arch = "archived_at IS NULL" not in norm
                rows = [
                    r for r in self.db.tables["campaigns"]
                    if r["tenant"] == tenant and (include_arch or r["archived_at"] is None)
                ]
                rows.sort(key=lambda r: (-r["updated_at"], r["id"]))
                self._rows = [tuple(r[c] for c in _CMP_COLS) for r in rows]
                return
            if norm.startswith("UPDATE campaigns SET state = %s, generation = %s, updated_at = %s"):
                st, new_g, ua, cid, tenant, exp_g = params
                for r in self.db.tables["campaigns"]:
                    if (
                        r["id"] == cid and r["tenant"] == tenant
                        and r["archived_at"] is None and r["generation"] == exp_g
                    ):
                        r["state"], r["generation"], r["updated_at"] = st, new_g, ua
                        self.rowcount = 1
                        break
                return
            if norm.startswith("UPDATE campaigns SET archived_at = %s"):
                now, cid, tenant = params
                for r in self.db.tables["campaigns"]:
                    if r["id"] == cid and r["tenant"] == tenant and r["archived_at"] is None:
                        r["archived_at"] = now
                        self.rowcount = 1
                return

            # analyses & analysis_snapshots
            if norm.startswith("INSERT INTO analyses "):
                cid, tenant, state, dataset, gen, ua = params
                for r in self.db.tables["analyses"]:
                    if r["campaign_id"] == cid and r["tenant"] == tenant:
                        r.update(state=state, dataset=dataset, campaign_generation=gen, updated_at=ua)
                        self.rowcount = 1
                        return
                self.db.tables["analyses"].append({
                    "campaign_id": cid, "tenant": tenant, "state": state,
                    "dataset": dataset, "campaign_generation": gen, "updated_at": ua,
                })
                self.rowcount = 1
                return
            if norm.startswith("SELECT state FROM analyses WHERE campaign_id = %s AND tenant = %s"):
                cid, tenant = params
                self._rows = [
                    (r["state"],) for r in self.db.tables["analyses"]
                    if r["campaign_id"] == cid and r["tenant"] == tenant
                ]
                return
            if norm.startswith("INSERT INTO analysis_snapshots "):
                self.db._seq["analysis_snapshots"] += 1
                sid = self.db._seq["analysis_snapshots"]
                self.db.tables["analysis_snapshots"].append({"id": sid, "params": params})
                self._rows = [(sid,)]
                self.rowcount = 1
                return

            # run_results
            if norm.startswith("SELECT COUNT(*) FROM run_results "):
                tenant, cid, rid = params
                cnt = sum(
                    1 for r in self.db.tables["run_results"]
                    if r["tenant"] == tenant and r["campaign_id"] == cid and r["run_id"] == rid
                )
                self._rows = [(cnt,)]
                return
            if norm.startswith("INSERT INTO run_results "):
                self.db._seq["run_results"] += 1
                rrid = self.db._seq["run_results"]
                t, cid, rid, ver, val, prev, reason, actor, am, ts = params
                self.db.tables["run_results"].append({
                    "id": rrid, "tenant": t, "campaign_id": cid, "run_id": rid,
                    "version": ver, "value": val, "previous_value": prev, "reason": reason,
                    "actor": actor, "auth_method": am, "recorded_at": ts,
                })
                self._rows = [(rrid,)]
                self.rowcount = 1
                return
            if "FROM run_results WHERE tenant = %s AND campaign_id = %s AND run_id = %s" in norm:
                t, cid, rid = params
                rows = [
                    r for r in self.db.tables["run_results"]
                    if r["tenant"] == t and r["campaign_id"] == cid and r["run_id"] == rid
                ]
                rows.sort(key=lambda r: r["version"])
                cols = ("version", "value", "previous_value", "reason", "actor", "auth_method", "recorded_at")
                self._rows = [tuple(r[c] for c in cols) for r in rows]
                return

            # campaign_settings
            if norm.startswith("SELECT value, updated_at, updated_by FROM campaign_settings "):
                cid, tenant, kind = params
                self._rows = [
                    (r["value"], r["updated_at"], r["updated_by"])
                    for r in self.db.tables["campaign_settings"]
                    if r["campaign_id"] == cid and r["tenant"] == tenant and r["kind"] == kind
                ]
                return
            if norm.startswith("SELECT value FROM campaign_settings "):
                cid, tenant, kind = params
                self._rows = [
                    (r["value"],) for r in self.db.tables["campaign_settings"]
                    if r["campaign_id"] == cid and r["tenant"] == tenant and r["kind"] == kind
                ]
                return
            if norm.startswith("INSERT INTO campaign_settings "):
                cid, tenant, kind, val, ua, ub = params
                for r in self.db.tables["campaign_settings"]:
                    if r["campaign_id"] == cid and r["tenant"] == tenant and r["kind"] == kind:
                        r.update(value=val, updated_at=ua, updated_by=ub)
                        self.rowcount = 1
                        return
                self.db.tables["campaign_settings"].append({
                    "campaign_id": cid, "tenant": tenant, "kind": kind,
                    "value": val, "updated_at": ua, "updated_by": ub,
                })
                self.rowcount = 1
                return

            # gate_decisions
            if norm.startswith("SELECT COUNT(*) FROM gate_decisions WHERE tenant = %s AND campaign_id = %s"):
                t, cid = params
                cnt = sum(
                    1 for r in self.db.tables["gate_decisions"]
                    if r["tenant"] == t and r["campaign_id"] == cid
                )
                self._rows = [(cnt,)]
                return
            if norm.startswith("INSERT INTO gate_decisions "):
                self.db._seq["gate_decisions"] += 1
                gid = self.db._seq["gate_decisions"]
                t, cid, gate, dec, note, ev, db_by, am, ts = params
                self.db.tables["gate_decisions"].append({
                    "id": gid, "tenant": t, "campaign_id": cid, "gate": gate,
                    "decision": dec, "note": note, "evidence": ev, "decided_by": db_by,
                    "auth_method": am, "decided_at": ts,
                })
                self._rows = [(gid,)]
                self.rowcount = 1
                return

            # clone_titer_history
            if "FROM clone_titer_history WHERE tenant = %s AND campaign_id = %s" in norm:
                t, cid = params
                rows = [
                    r for r in self.db.tables["clone_titer_history"]
                    if r["tenant"] == t and r["campaign_id"] == cid
                ]
                rows.sort(key=lambda r: r["id"])
                cols = ("id", "label", "basis", "value", "unit", "age_kind", "age_value", "previous_id", "scale_label")
                self._rows = [tuple(r.get(c) for c in cols) for r in rows]
                return

            # audit_log
            if norm.startswith("SELECT detail FROM audit_log WHERE tenant = %s ORDER BY id DESC LIMIT 1"):
                (tenant,) = params
                rows = [r for r in self.db.tables["audit_log"] if r["tenant"] == tenant]
                rows.sort(key=lambda r: -r["id"])
                self._rows = [(rows[0]["detail"],)] if rows else []
                return
            if norm.startswith("INSERT INTO audit_log "):
                self.db._seq["audit_log"] += 1
                aid = self.db._seq["audit_log"]
                ts, tenant, subj, am, act, cid, jid, out, req, det = params
                self.db.tables["audit_log"].append({
                    "id": aid, "ts": ts, "tenant": tenant, "subject": subj, "auth_method": am,
                    "action": act, "campaign_id": cid, "job_id": jid, "outcome": out,
                    "request_id": req, "detail": det,
                })
                self._rows = [(aid,)]
                self.rowcount = 1
                return
            if "FROM audit_log WHERE tenant = %s ORDER BY id ASC" in norm:
                (tenant,) = params
                rows = [r for r in self.db.tables["audit_log"] if r["tenant"] == tenant]
                rows.sort(key=lambda r: r["id"])
                if norm.startswith("SELECT id, campaign_id, detail "):
                    self._rows = [(r["id"], r["campaign_id"], r["detail"]) for r in rows]
                else:
                    self._rows = [tuple(r[c] for c in _AUDIT_COLS) for r in rows]
                return
            if "FROM audit_log WHERE tenant = %s ORDER BY id DESC LIMIT %s" in norm:
                tenant, lim = params
                rows = [r for r in self.db.tables["audit_log"] if r["tenant"] == tenant]
                rows.sort(key=lambda r: -r["id"])
                self._rows = [tuple(r[c] for c in _AUDIT_COLS) for r in rows[:lim]]
                return

            # kalos_jobs
            if norm.startswith("INSERT INTO kalos_jobs "):
                jid, t, cid, k, p, ik, ma, ca, ua = params
                row = {
                    "id": jid, "tenant": t, "campaign_id": cid, "kind": k, "payload_json": p,
                    "status": "queued", "idempotency_key": ik, "worker_id": None,
                    "lease_until": None, "attempts": 0, "max_attempts": ma,
                    "result_json": None, "error_json": None, "created_at": ca, "updated_at": ua,
                }
                self.db.tables["kalos_jobs"].append(row)
                self._rows = [tuple(row[c] for c in _JOB_COLS)]
                self.rowcount = 1
                return
            if "FOR UPDATE SKIP LOCKED LIMIT 1" in norm:
                q = [r for r in self.db.tables["kalos_jobs"] if r["status"] == "queued" and r["id"] not in self.db.locked_jobs]
                q.sort(key=lambda r: (r["created_at"], r["id"]))
                if q:
                    self.db.locked_jobs[q[0]["id"]] = self.conn.cid
                    self.conn._held.add(q[0]["id"])
                    self._rows = [(q[0]["id"],)]
                    self.rowcount = 1
                return
            if "SET status = 'running'" in norm:
                wid, lu, ua, jid = params
                for r in self.db.tables["kalos_jobs"]:
                    if r["id"] == jid and r["status"] == "queued":
                        r.update(status="running", worker_id=wid, lease_until=lu, attempts=r["attempts"] + 1, updated_at=ua)
                        self._rows = [tuple(r[c] for c in _JOB_COLS)]
                        self.rowcount = 1
                return
            if "SET status = 'cancelled', lease_until = NULL" in norm and "AND status = 'queued'" in norm:
                ua, jid, tenant = params
                for r in self.db.tables["kalos_jobs"]:
                    if r["id"] == jid and r["tenant"] == tenant and r["status"] == "queued":
                        r.update(status="cancelled", lease_until=None, updated_at=ua)
                        self._rows = [tuple(r[c] for c in _JOB_COLS)]
                        self.rowcount = 1
                return
            if "SET status = 'cancelled', lease_until = NULL, error_json = %s" in norm:
                err, ua, jid, tenant = params
                for r in self.db.tables["kalos_jobs"]:
                    if r["id"] == jid and r["tenant"] == tenant and r["status"] == "running":
                        r.update(status="cancelled", lease_until=None, error_json=err, updated_at=ua)
                        self._rows = [tuple(r[c] for c in _JOB_COLS)]
                        self.rowcount = 1
                return
            if "SET error_json = %s, updated_at = %s WHERE id = %s AND tenant = %s AND status = 'running'" in norm:
                err, ua, jid, tenant = params
                for r in self.db.tables["kalos_jobs"]:
                    if r["id"] == jid and r["tenant"] == tenant and r["status"] == "running":
                        r.update(error_json=err, updated_at=ua)
                        self._rows = [tuple(r[c] for c in _JOB_COLS)]
                        self.rowcount = 1
                return
            if "SET status = 'timed_out'" in norm:
                err, ua, jid = params[:3]
                wid = params[3] if len(params) == 4 else None
                for r in self.db.tables["kalos_jobs"]:
                    if r["id"] == jid and (
                        (wid is not None and r["worker_id"] == wid and r["status"] == "running")
                        or (wid is None and r["status"] in ("queued", "running"))
                    ):
                        r.update(status="timed_out", error_json=err, lease_until=None, updated_at=ua)
                        self.rowcount = 1
                return
            if norm.startswith("SELECT COUNT(*) FROM kalos_jobs WHERE tenant = %s AND campaign_id = %s"):
                t, cid = params
                cnt = sum(
                    1 for r in self.db.tables["kalos_jobs"]
                    if r["tenant"] == t and r["campaign_id"] == cid and r["status"] in ("queued", "running")
                )
                self._rows = [(cnt,)]
                return
            if "FROM kalos_jobs WHERE tenant = %s AND campaign_id = %s ORDER BY created_at DESC" in norm:
                t, cid, lim = params
                rows = [r for r in self.db.tables["kalos_jobs"] if r["tenant"] == t and r["campaign_id"] == cid]
                rows.sort(key=lambda r: (-r["created_at"], r["id"]))
                self._rows = [tuple(r[c] for c in _JOB_COLS) for r in rows[:lim]]
                return
            if "FROM kalos_jobs WHERE tenant = %s ORDER BY created_at DESC" in norm:
                t, lim = params
                rows = [r for r in self.db.tables["kalos_jobs"] if r["tenant"] == t]
                rows.sort(key=lambda r: (-r["created_at"], r["id"]))
                self._rows = [tuple(r[c] for c in _JOB_COLS) for r in rows[:lim]]
                return
            if norm.startswith("SELECT tenant FROM kalos_jobs WHERE status = 'queued'"):
                by_t: dict[str, float] = {}
                for r in self.db.tables["kalos_jobs"]:
                    if r["status"] == "queued":
                        by_t[r["tenant"]] = min(by_t.get(r["tenant"], float("inf")), r["created_at"])
                ordered = sorted(by_t, key=lambda t: by_t[t])
                self._rows = [(t,) for t in ordered]
                return
            if "FROM kalos_jobs WHERE id = %s AND tenant = %s" in norm:
                jid, t = params
                self._rows = [
                    tuple(r[c] for c in _JOB_COLS)
                    for r in self.db.tables["kalos_jobs"]
                    if r["id"] == jid and r["tenant"] == t
                ]
                return

            raise AssertionError(f"Unhandled PG SQL in test mock: {norm}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows.pop(0) if self._rows else None

    def fetchall(self) -> list[tuple[Any, ...]]:
        out = list(self._rows)
        self._rows.clear()
        return out

    def close(self) -> None:
        pass


def test_pg_job_queue_parity_and_factory(monkeypatch) -> None:
    db = _InMemoryPGDB()
    now = [1000.0]

    def clock() -> float:
        now[0] += 1.0
        return now[0]

    # Default backend is sqlite -> create_job_queue returns None
    monkeypatch.delenv("KALOS_JOB_BACKEND", raising=False)
    assert create_job_queue(db.connect) is None

    monkeypatch.setenv("KALOS_JOB_BACKEND", "postgres")
    queue = create_job_queue(db.connect, clock=clock)
    assert isinstance(queue, PostgresJobQueue)
    queue.ensure_schema()

    j1 = queue.enqueue(tenant="acme", campaign_id="cmp_1", kind="analysis", payload={"a": 1})
    j2 = queue.enqueue(tenant="beta", campaign_id="cmp_2", kind="analysis", payload={"a": 2})
    j3 = queue.enqueue(tenant="acme", campaign_id="cmp_1", kind="analysis", payload={"a": 3})

    assert queue.has_active_campaign_job(tenant="acme", campaign_id="cmp_1") is True
    assert queue.count_active_by_campaign(tenant="acme", campaign_id="cmp_1") == 2
    assert queue.queued_tenants() == ["acme", "beta"]
    assert [j.id for j in queue.list_jobs(tenant="acme", campaign_id="cmp_1")] == [j3.id, j1.id]

    # Cancel queued job j3
    c3 = queue.cancel(tenant="acme", job_id=j3.id)
    assert c3 is not None and c3.status == "cancelled"
    assert queue.is_cancel_requested(tenant="acme", job_id=j3.id) is True

    # Claim j1 (acme) -> cooperative cancel -> force cancel
    claimed1 = queue.claim_next(worker_id="w1")
    assert claimed1 is not None and claimed1.id == j1.id
    marked = queue.cancel(tenant="acme", job_id=j1.id, force=False)
    assert marked is not None and marked.status == "running"
    assert queue.is_cancel_requested(tenant="acme", job_id=j1.id) is True
    forced = queue.cancel(tenant="acme", job_id=j1.id, force=True)
    assert forced is not None and forced.status == "cancelled"

    # Claim j2 (beta) -> timeout
    claimed2 = queue.claim_next(worker_id="w2")
    assert claimed2 is not None and claimed2.id == j2.id
    assert queue.timeout_job(job_id=j2.id, worker_id="w2") is True
    j2_after = queue.get_job(tenant="beta", job_id=j2.id)
    assert j2_after is not None and j2_after.status == "timed_out"


def test_postgres_campaign_store_crud_cas_audit_and_triggers(monkeypatch) -> None:
    db = _InMemoryPGDB()
    monkeypatch.delenv("KALOS_DB_BACKEND", raising=False)
    assert create_campaign_store_from_env(db.connect) is None

    monkeypatch.setenv("KALOS_DB_BACKEND", "postgres")
    pg_store = create_campaign_store_from_env(db.connect)
    assert isinstance(pg_store, PostgresCampaignStore)
    pg_store.ensure_schema()
    pg_store.ping()

    c1 = pg_store.create_campaign(tenant="acme", name="PG Campaign", created_by="alice@acme", make_default=True)
    cid = c1["id"]
    assert c1["is_default"] is True
    assert len(pg_store.list_campaigns(tenant="acme")) == 1

    # Seed + CAS conflict guard
    gen1 = pg_store.seed(
        tenant="acme",
        campaign_id=cid,
        target="titer",
        features=["glucose"],
        base_rows=[{"glucose": 5.0, "titer": 2.5}],
        analysis={"target": "titer", "proposals": []},
        dataset="pg.csv",
    )
    assert pg_store.load_analysis(tenant="acme", campaign_id=cid)["target"] == "titer"
    with pytest.raises(PostgresCampaignConflict):
        pg_store.seed(
            tenant="acme",
            campaign_id=cid,
            target="titer",
            features=["glucose"],
            base_rows=[{"glucose": 6.0, "titer": 3.0}],
            expected_generation="wrong_gen",
        )
    assert pg_store.get(tenant="acme", campaign_id=cid)["generation"] == gen1

    # Settings with append-only canonical JSON delta + run_results with correction reason guard
    pg_store.put_setting(
        tenant="acme", campaign_id=cid, kind="setup", value={"goal": "maximize"}, updated_by="alice@acme"
    )
    pg_store.put_setting(
        tenant="acme", campaign_id=cid, kind="setup", value={"goal": "minimize"}, updated_by="alice@acme"
    )
    expected_old_sha = hashlib.sha256(
        json.dumps({"goal": "maximize"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    expected_new_sha = hashlib.sha256(
        json.dumps({"goal": "minimize"}, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    delta_entries = [e for e in pg_store.audit_entries(tenant="acme") if e["action"] == "campaign.setup.delta"]
    assert len(delta_entries) == 2
    latest_delta = json.loads(delta_entries[0]["detail"])
    assert latest_delta["old_sha256"] == expected_old_sha
    assert latest_delta["new_sha256"] == expected_new_sha

    pg_store.record_result(tenant="acme", campaign_id=cid, run_id="r" * 32, value=2.5, actor="alice@acme")
    with pytest.raises(PostgresReasonRequired):
        pg_store.record_result(
            tenant="acme", campaign_id=cid, run_id="r" * 32, value=2.7, previous_value=2.5, actor="alice@acme"
        )
    pg_store.record_result(
        tenant="acme",
        campaign_id=cid,
        run_id="r" * 32,
        value=2.7,
        previous_value=2.5,
        reason="re-assay",
        actor="alice@acme",
    )
    assert len(pg_store.result_history(tenant="acme", campaign_id=cid, run_id="r" * 32)) == 2

    # Gate decision validation, unknown stage key, critical blocker enforcement, and override
    with pytest.raises(PostgresGateNotFound):
        pg_store.record_gate_decision(
            tenant="acme", campaign_id=cid, gate="S99", decision="go", note="invalid stage", decided_by="alice@acme"
        )
    with pytest.raises(PostgresGateValidationError):
        pg_store.record_gate_decision(
            tenant="acme", campaign_id=cid, gate="S1", decision="go", note="   ", decided_by="alice@acme"
        )

    pg_store.record_gate_decision(
        tenant="acme", campaign_id=cid, gate="S1", decision="go", note="screen passed", decided_by="alice@acme"
    )

    # Seed analysis with critical strain confounding blocker -> `go` blocked without override
    pg_store.seed(
        tenant="acme",
        campaign_id=cid,
        target="titer",
        features=["glucose"],
        base_rows=[{"glucose": 5.0, "titer": 2.5, "volume_L": 0.002, "clone": "C1"}],
        analysis={
            "target": "titer",
            "proposals": [],
            "strain_block": {
                "available": True,
                "column": "clone",
                "levels": [{"label": "C1", "flags": ["clone_confounded_with:media"]}],
                "refusals": [],
            },
        },
        dataset="pg.csv",
    )
    with pytest.raises(PostgresGateBlockedError) as blocked_exc:
        pg_store.record_gate_decision(
            tenant="acme", campaign_id=cid, gate="S2", decision="go", note="advance anyway", decided_by="alice@acme"
        )
    assert blocked_exc.value.blockers[0]["code"] == "strain_confounded"

    with pytest.raises(PostgresGateValidationError):
        pg_store.record_gate_decision(
            tenant="acme", campaign_id=cid, gate="S2", decision="go", note="advance", override=True,
            override_reason="", decided_by="alice@acme"
        )

    overridden = pg_store.record_gate_decision(
        tenant="acme",
        campaign_id=cid,
        gate="S2",
        decision="go",
        note="advance with bridging plan",
        override=True,
        override_reason="QA approved bridging runs",
        decided_by="alice@acme",
    )
    assert overridden["override"] is True
    assert overridden["acknowledged_blockers"] == ["strain_confounded"]

    # Verify per-tenant advisory lock was acquired for each audit_log append
    assert len(db.advisory_locks_taken) == 6
    assert len(set(db.advisory_locks_taken)) == 1

    # Verify audit hash chain in PG store (2 settings deltas + 2 results + 2 gate decisions = 6)
    ver = pg_store.verify_audit_chain(tenant="acme", campaign_id=cid)
    assert ver["valid"] is True
    assert ver["checked"] == 6
    assert ver["broken_sequence_id"] is None

    # Append-only trigger blocks mutation on audit_log
    with pytest.raises(RuntimeError, match="append-only"), pg_store._txn(write=True) as cur:
        cur.execute("UPDATE audit_log SET outcome = 'forged' WHERE tenant = %s", ("acme",))

    # Simulate direct storage corruption -> verify_audit_chain detects broken_sequence_id
    db.tables["audit_log"][2]["outcome"] = "tampered"
    broken = pg_store.verify_audit_chain(tenant="acme", campaign_id=cid)
    assert broken["valid"] is False
    assert broken["failed_index"] == 2
    assert broken["broken_sequence_id"] == db.tables["audit_log"][2]["id"]


def test_postgres_real_instance_append_only_triggers_and_chain(monkeypatch) -> None:
    dsn = os.environ.get("KALOS_TEST_PG_DSN", "").strip()
    if not dsn:
        pytest.skip("KALOS_TEST_PG_DSN not set; real PostgreSQL trigger verification skipped")

    monkeypatch.setenv("KALOS_DB_BACKEND", "postgres")
    pg_store = create_campaign_store_from_env(dsn=dsn)
    assert isinstance(pg_store, PostgresCampaignStore)
    pg_store.ensure_schema()
    pg_store.ensure_schema()  # idempotent DDL check

    tenant = f"pgtest_{uuid.uuid4().hex[:12]}"
    cid = pg_store.create_campaign(tenant=tenant, name="Real PG Trigger Test")["id"]
    pg_store.put_setting(tenant=tenant, campaign_id=cid, kind="setup", value={"goal": "maximize"}, updated_by="tester")
    pg_store.record_result(tenant=tenant, campaign_id=cid, run_id="r" * 32, value=3.2, actor="tester")
    ver = pg_store.verify_audit_chain(tenant=tenant, campaign_id=cid)
    assert ver["valid"] is True
    assert ver["checked"] == 2

    with pytest.raises(Exception, match="append-only"), pg_store._txn(write=True) as cur:
        cur.execute("UPDATE audit_log SET outcome = 'tampered' WHERE tenant = %s", (tenant,))
    with pytest.raises(Exception, match="append-only"), pg_store._txn(write=True) as cur:
        cur.execute("DELETE FROM audit_log WHERE tenant = %s", (tenant,))
