"""SQL repository and archive helpers for campaigns, analyses, run results, and audit logs.

Every query on a tenant-scoped table includes `tenant = ?` so cross-tenant
access is refused at the query boundary.
"""
from __future__ import annotations

import hmac
import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from kalos.storage.audit_chain import (
    GENESIS_HASH,
    AuditVerificationResult,
    compute_entry_hash,
)

MAX_AUDIT_FIELD_CHARS = 512
_ROW_COLUMNS = "id, name, state, generation, created_by, created_at, updated_at, archived_at"
_AUDIT_COLUMNS = (
    "id, ts, tenant, subject, auth_method, action, campaign_id, job_id, outcome, "
    "request_id, detail"
)
AUDIT_ARCHIVE_DIRNAME = "audit-archive"


def _clip(value: str | None, limit: int = MAX_AUDIT_FIELD_CHARS) -> str | None:
    return None if value is None else str(value)[:limit]


class CampaignRow:
    """One `campaigns` row as read inside a transaction."""

    __slots__ = (
        "archived_at",
        "created_at",
        "created_by",
        "generation",
        "id",
        "name",
        "state_text",
        "updated_at",
    )

    def __init__(self, row: tuple[Any, ...]) -> None:
        (
            self.id,
            self.name,
            self.state_text,
            self.generation,
            self.created_by,
            self.created_at,
            self.updated_at,
            self.archived_at,
        ) = row

    def state(self) -> dict[str, Any] | None:
        """Parsed campaign state with `generation` authoritative from the column."""
        if self.state_text is None:
            return None
        try:
            data = json.loads(self.state_text)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        if self.generation is not None:
            data["generation"] = self.generation
        else:
            data.pop("generation", None)
        return data

    def info(self, *, is_default: bool) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "created_by": self.created_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "archived_at": self.archived_at,
            "archived": self.archived_at is not None,
            "seeded": self.state_text is not None,
            "is_default": is_default,
        }


def archive_path(archive_dir: Path, tenant: str) -> Path:
    return archive_dir / f"t-{tenant.encode('utf-8').hex()}.jsonl"


def archive_watermark(path: Path) -> int:
    """Largest audit id already written to JSONL `path` (0 for missing/empty)."""
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            window = 65_536
            while True:
                fh.seek(max(0, size - window))
                lines = [ln for ln in fh.read().split(b"\n") if ln.strip()]
                for raw in reversed(lines):
                    try:
                        obj = json.loads(raw)
                        return int(obj["id"])
                    except (ValueError, KeyError, TypeError):
                        continue
                if window >= size:
                    return 0
                window *= 4
    except FileNotFoundError:
        return 0


def ends_mid_line(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            if fh.tell() == 0:
                return False
            fh.seek(-1, os.SEEK_END)
            return fh.read(1) != b"\n"
    except FileNotFoundError:
        return False


def append_archive(path: Path, rows: list[tuple[Any, ...]]) -> None:
    """Append `rows` (one JSON object per line) and fsync with private permissions."""
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    names = _AUDIT_COLUMNS.split(", ")
    payload = "".join(
        json.dumps(dict(zip(names, row)), sort_keys=True, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")
    if ends_mid_line(path):
        payload = b"\n" + payload
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
    try:
        os.write(fd, payload)
        os.fsync(fd)
    finally:
        os.close(fd)


def default_campaign_id(conn: sqlite3.Connection, tenant: str) -> str | None:
    row = conn.execute(
        "SELECT campaign_id FROM tenant_defaults WHERE tenant = ?", (tenant,)
    ).fetchone()
    return str(row[0]) if row is not None else None


def fetch_campaign_row(
    conn: sqlite3.Connection, tenant: str, campaign_id: str
) -> CampaignRow | None:
    row = conn.execute(
        f"SELECT {_ROW_COLUMNS} FROM campaigns WHERE id = ? AND tenant = ?",  # noqa: S608
        (campaign_id, tenant),
    ).fetchone()
    return CampaignRow(row) if row is not None else None


def insert_campaign_row(
    conn: sqlite3.Connection,
    tenant: str,
    name: str,
    created_by: str | None,
    *,
    make_default: bool,
    now: float,
) -> str:
    cid = "cmp_" + uuid.uuid4().hex
    conn.execute(
        "INSERT INTO campaigns (id, tenant, name, state, generation, created_by, "
        "created_at, updated_at, archived_at) VALUES (?, ?, ?, NULL, NULL, ?, ?, ?, NULL)",
        (cid, tenant, name, created_by, now, now),
    )
    if make_default:
        conn.execute(
            "INSERT INTO tenant_defaults (tenant, campaign_id) VALUES (?, ?) "
            "ON CONFLICT(tenant) DO UPDATE SET campaign_id = excluded.campaign_id "
            "WHERE tenant_defaults.tenant = excluded.tenant",
            (tenant, cid),
        )
    return cid


def list_campaign_rows(
    conn: sqlite3.Connection, tenant: str, *, include_archived: bool
) -> list[tuple[Any, ...]]:
    sql = f"SELECT {_ROW_COLUMNS} FROM campaigns WHERE tenant = ?"  # noqa: S608
    if not include_archived:
        sql += " AND archived_at IS NULL"
    sql += " ORDER BY updated_at DESC, id"
    return list(conn.execute(sql, (tenant,)).fetchall())


def cas_write_campaign_state(
    conn: sqlite3.Connection,
    tenant: str,
    campaign_id: str,
    state_json: str,
    expected_generation: str | None,
    new_generation: str,
    now: float,
) -> int:
    cur = conn.execute(
        "UPDATE campaigns SET state = ?, generation = ?, updated_at = ? "
        "WHERE id = ? AND tenant = ? AND archived_at IS NULL AND generation IS ?",
        (state_json, new_generation, now, campaign_id, tenant, expected_generation),
    )
    return int(cur.rowcount)


def archive_campaign_row(
    conn: sqlite3.Connection, tenant: str, campaign_id: str, now: float
) -> None:
    conn.execute(
        "UPDATE campaigns SET archived_at = ? "
        "WHERE id = ? AND tenant = ? AND archived_at IS NULL",
        (now, campaign_id, tenant),
    )


def clear_tenant_default(conn: sqlite3.Connection, tenant: str, campaign_id: str) -> None:
    conn.execute(
        "DELETE FROM tenant_defaults WHERE tenant = ? AND campaign_id = ?",
        (tenant, campaign_id),
    )


def clear_campaign_archived(
    conn: sqlite3.Connection, tenant: str, campaign_id: str, now: float
) -> None:
    conn.execute(
        "UPDATE campaigns SET archived_at = NULL, updated_at = ? "
        "WHERE id = ? AND tenant = ?",
        (now, campaign_id, tenant),
    )


def update_campaign_name(
    conn: sqlite3.Connection, tenant: str, campaign_id: str, name: str, now: float
) -> None:
    conn.execute(
        "UPDATE campaigns SET name = ?, updated_at = ? "
        "WHERE id = ? AND tenant = ? AND archived_at IS NULL",
        (name, now, campaign_id, tenant),
    )


def upsert_analysis_row(
    conn: sqlite3.Connection,
    tenant: str,
    campaign_id: str,
    blob: str,
    dataset: str | None,
    campaign_generation: str | None,
    now: float,
) -> None:
    conn.execute(
        "INSERT INTO analyses (campaign_id, tenant, state, dataset, campaign_generation, "
        "updated_at) VALUES (?, ?, ?, ?, ?, ?) "
        "ON CONFLICT(campaign_id) DO UPDATE SET state = excluded.state, "
        "dataset = excluded.dataset, campaign_generation = excluded.campaign_generation, "
        "updated_at = excluded.updated_at WHERE analyses.tenant = excluded.tenant",
        (campaign_id, tenant, blob, dataset, campaign_generation, now),
    )


def fetch_analysis_blob(
    conn: sqlite3.Connection, tenant: str, campaign_id: str
) -> str | None:
    arow = conn.execute(
        "SELECT state FROM analyses WHERE campaign_id = ? AND tenant = ?",
        (campaign_id, tenant),
    ).fetchone()
    return str(arow[0]) if arow is not None else None


def count_run_results(
    conn: sqlite3.Connection, tenant: str, campaign_id: str, run_id: str
) -> int:
    return int(
        conn.execute(
            "SELECT COUNT(*) FROM run_results WHERE tenant = ? AND campaign_id = ? "
            "AND run_id = ?",
            (tenant, campaign_id, run_id),
        ).fetchone()[0]
    )


def insert_run_result_row(
    conn: sqlite3.Connection,
    *,
    tenant: str,
    campaign_id: str,
    run_id: str,
    version: int,
    value: float,
    previous_value: float | None,
    reason: str | None,
    actor: str | None,
    auth_method: str | None,
    recorded_at: float,
) -> None:
    conn.execute(
        "INSERT INTO run_results (tenant, campaign_id, run_id, version, value, "
        "previous_value, reason, actor, auth_method, recorded_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            tenant,
            campaign_id,
            run_id,
            version,
            value,
            previous_value,
            reason,
            actor,
            auth_method,
            recorded_at,
        ),
    )


def fetch_run_result_history(
    conn: sqlite3.Connection, tenant: str, campaign_id: str, run_id: str
) -> list[dict[str, Any]]:
    cur = conn.execute(
        "SELECT version, value, previous_value, reason, actor, auth_method, recorded_at "
        "FROM run_results WHERE tenant = ? AND campaign_id = ? AND run_id = ? "
        "ORDER BY version",
        (tenant, campaign_id, run_id),
    )
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _canonical_detail_for_hash(detail: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """Return `(canonical_raw_detail, parsed_dict_or_none)` for audit hash computation."""
    if detail is None:
        return None, None
    try:
        parsed = json.loads(detail)
    except ValueError:
        return detail, None
    if isinstance(parsed, dict):
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        return canonical, parsed
    return detail, None


def _extract_chain_hash(stored_detail: str | None) -> str:
    """Read `_chain.entry_hash` from a stored `audit_log.detail` JSON string, or `GENESIS_HASH`."""
    if not stored_detail:
        return GENESIS_HASH
    try:
        parsed = json.loads(stored_detail)
    except ValueError:
        return GENESIS_HASH
    if not isinstance(parsed, dict):
        return GENESIS_HASH
    chain = parsed.get("_chain")
    if isinstance(chain, dict):
        entry_hash = chain.get("entry_hash")
        if isinstance(entry_hash, str) and entry_hash:
            return entry_hash
    return GENESIS_HASH


def _encode_chained_detail(
    parsed_dict: dict[str, Any] | None,
    raw_detail: str | None,
    prev_hash: str,
    entry_hash: str,
) -> str:
    chain_meta = {"prev_hash": prev_hash, "entry_hash": entry_hash}
    if parsed_dict is not None:
        merged = {**parsed_dict, "_chain": chain_meta}
        return json.dumps(merged, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if raw_detail is not None:
        return json.dumps(
            {"_detail": raw_detail, "_chain": chain_meta},
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
    return json.dumps({"_chain": chain_meta}, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _decode_chained_detail(stored_detail: str | None) -> tuple[str | None, dict[str, Any] | None]:
    """Unwrap `_chain` from a stored `audit_log.detail`, returning `(original_detail, chain_dict)`."""
    if stored_detail is None:
        return None, None
    try:
        parsed = json.loads(stored_detail)
    except ValueError:
        return stored_detail, None
    if not isinstance(parsed, dict) or "_chain" not in parsed:
        return stored_detail, None
    chain = parsed.get("_chain")
    chain_dict = chain if isinstance(chain, dict) else None
    rest = {k: v for k, v in parsed.items() if k != "_chain"}
    if not rest:
        return None, chain_dict
    if set(rest.keys()) == {"_detail"} and isinstance(rest["_detail"], str):
        return rest["_detail"], chain_dict
    return json.dumps(rest, sort_keys=True, separators=(",", ":"), ensure_ascii=False), chain_dict


def _audit_hash_payload(
    *,
    ts: float,
    tenant: str,
    subject: str | None,
    auth_method: str | None,
    action: str | None,
    campaign_id: str | None,
    job_id: str | None,
    outcome: str | None,
    request_id: str | None,
    detail: str | None,
) -> dict[str, Any]:
    return {
        "ts": ts,
        "tenant": tenant,
        "subject": subject,
        "auth_method": auth_method,
        "action": action,
        "campaign_id": campaign_id,
        "job_id": job_id,
        "outcome": outcome,
        "request_id": request_id,
        "detail": detail,
    }


def insert_audit_row(
    conn: sqlite3.Connection,
    *,
    tenant: str,
    action: str,
    outcome: str,
    subject: str | None,
    auth_method: str | None,
    campaign_id: str | None,
    job_id: str | None,
    request_id: str | None,
    detail: str | None,
    now: float,
) -> None:
    c_subject = _clip(subject)
    c_auth_method = _clip(auth_method)
    c_action = _clip(action, 64)
    c_campaign_id = _clip(campaign_id, 64)
    c_job_id = _clip(job_id, 64)
    c_outcome = _clip(outcome, 64)
    c_request_id = _clip(request_id, 128)

    prev_row = conn.execute(
        "SELECT detail FROM audit_log WHERE tenant = ? ORDER BY id DESC LIMIT 1",
        (tenant,),
    ).fetchone()
    prev_hash = _extract_chain_hash(prev_row[0]) if prev_row is not None else GENESIS_HASH

    raw_detail, parsed_dict = _canonical_detail_for_hash(detail)
    payload = _audit_hash_payload(
        ts=now,
        tenant=tenant,
        subject=c_subject,
        auth_method=c_auth_method,
        action=c_action,
        campaign_id=c_campaign_id,
        job_id=c_job_id,
        outcome=c_outcome,
        request_id=c_request_id,
        detail=raw_detail,
    )
    entry_hash = compute_entry_hash(payload, prev_hash)
    stored_detail = _encode_chained_detail(parsed_dict, raw_detail, prev_hash, entry_hash)

    conn.execute(
        "INSERT INTO audit_log (ts, tenant, subject, auth_method, action, campaign_id, "
        "job_id, outcome, request_id, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now,
            tenant,
            c_subject,
            c_auth_method,
            c_action,
            c_campaign_id,
            c_job_id,
            c_outcome,
            c_request_id,
            stored_detail,
        ),
    )


def _is_sqlite_conn(conn: Any) -> bool:
    return isinstance(conn, sqlite3.Connection)


def _query_fetchall(conn: Any, sqlite_sql: str, params: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Execute `sqlite_sql` on either sqlite3 or a %s-paramstyle DBAPI-2 connection."""
    if _is_sqlite_conn(conn):
        return list(conn.execute(sqlite_sql, params).fetchall())
    pg_sql = sqlite_sql.replace("?", "%s")
    cur = conn.cursor()
    try:
        cur.execute(pg_sql, params)
        return list(cur.fetchall())
    finally:
        close_cur = getattr(cur, "close", None)
        if callable(close_cur):
            close_cur()


def _iter_query(conn: Any, sqlite_sql: str, params: tuple[Any, ...] = ()):
    """Stream query rows lazily from sqlite3 or a DBAPI-2 connection without buffering all rows."""
    if _is_sqlite_conn(conn):
        cur = conn.execute(sqlite_sql, params)
        try:
            yield from cur
        finally:
            cur.close()
        return
    pg_sql = sqlite_sql.replace("?", "%s")
    cur = conn.cursor()
    try:
        cur.execute(pg_sql, params)
        yield from cur
    finally:
        close_cur = getattr(cur, "close", None)
        if callable(close_cur):
            close_cur()


def _verify_audit_row(
    i: int,
    row: tuple[Any, ...],
    expected_prev: str,
) -> tuple[bool, str, str]:
    """Verify one `(id, ts, tenant, subject, auth_method, action, campaign_id, job_id, outcome, request_id, detail)` row."""
    (
        _row_id,
        ts,
        row_tenant,
        subject,
        auth_method,
        action,
        campaign_id,
        job_id,
        outcome,
        request_id,
        stored_detail,
    ) = row
    raw_detail, chain = _decode_chained_detail(stored_detail)
    if (
        chain is None
        or not isinstance(chain.get("prev_hash"), str)
        or not chain["prev_hash"]
        or not isinstance(chain.get("entry_hash"), str)
        or not chain["entry_hash"]
    ):
        return False, expected_prev, f"missing or malformed _chain metadata at index {i}"
    prev_hash = chain["prev_hash"]
    entry_hash = chain["entry_hash"]
    if not hmac.compare_digest(prev_hash, expected_prev):
        return False, expected_prev, f"prev_hash mismatch at index {i}"
    payload = _audit_hash_payload(
        ts=ts,
        tenant=row_tenant,
        subject=subject,
        auth_method=auth_method,
        action=action,
        campaign_id=campaign_id,
        job_id=job_id,
        outcome=outcome,
        request_id=request_id,
        detail=raw_detail,
    )
    expected_hash = compute_entry_hash(payload, prev_hash)
    if not hmac.compare_digest(entry_hash, expected_hash):
        return False, expected_prev, f"entry_hash mismatch at index {i}"
    return True, entry_hash, ""


def verify_tenant_audit_chain(
    conn: Any,
    tenant: str,
    *,
    genesis_hash: str = GENESIS_HASH,
) -> AuditVerificationResult:
    """Verify the live SHA-256 hash chain over all `audit_log` rows for `tenant`."""
    expected_prev = genesis_hash
    count = 0
    for i, row in enumerate(
        _iter_query(
            conn,
            f"SELECT {_AUDIT_COLUMNS} FROM audit_log WHERE tenant = ? ORDER BY id ASC",  # noqa: S608
            (tenant,),
        )
    ):
        ok, next_hash, reason = _verify_audit_row(i, row, expected_prev)
        if not ok:
            return AuditVerificationResult(
                valid=False,
                checked=i,
                failed_index=i,
                reason=reason,
            )
        expected_prev = next_hash
        count += 1
    return AuditVerificationResult(valid=True, checked=count)


def verify_tenant_audit_chain_details(
    conn: Any,
    tenant: str,
    *,
    campaign_id: str | None = None,
    genesis_hash: str = GENESIS_HASH,
) -> dict[str, Any]:
    """Verify `tenant`'s `audit_log` hash chain in a single streaming pass."""
    expected_prev = genesis_hash
    head_hash = genesis_hash
    valid = True
    checked = 0
    total_rows = 0
    failed_index: int | None = None
    broken_sequence_id: int | None = None
    broken_campaign_id: str | None = None
    reason: str | None = None
    campaign_audit_count = 0

    for i, row in enumerate(
        _iter_query(
            conn,
            f"SELECT {_AUDIT_COLUMNS} FROM audit_log WHERE tenant = ? ORDER BY id ASC",  # noqa: S608
            (tenant,),
        )
    ):
        total_rows += 1
        row_id = row[0]
        row_cid = row[6]
        if campaign_id is not None and row_cid == campaign_id:
            campaign_audit_count += 1
        if valid:
            ok, next_hash, err = _verify_audit_row(i, row, expected_prev)
            if ok:
                expected_prev = next_hash
                head_hash = next_hash
                checked += 1
            else:
                valid = False
                failed_index = i
                broken_sequence_id = int(row_id)
                broken_campaign_id = str(row_cid) if row_cid is not None else None
                reason = err

    out: dict[str, Any] = {
        "tenant": tenant,
        "valid": valid,
        "checked": checked,
        "total_rows": total_rows,
        "head_hash": head_hash,
        "genesis_hash": genesis_hash,
        "failed_index": failed_index,
        "broken_sequence_id": broken_sequence_id,
        "broken_campaign_id": broken_campaign_id,
        "reason": reason,
    }
    if campaign_id is not None:
        out["campaign_id"] = campaign_id
        out["campaign_audit_count"] = campaign_audit_count
        out["campaign_broken"] = bool(not valid and broken_campaign_id == campaign_id)
    return out


def fetch_distinct_audit_tenants(conn: sqlite3.Connection) -> list[str]:
    return [str(row[0]) for row in conn.execute("SELECT DISTINCT tenant FROM audit_log")]


def fetch_audit_rows_since(
    conn: sqlite3.Connection, tenant: str, cutoff: float, watermark: int
) -> list[tuple[Any, ...]]:
    return list(
        conn.execute(
            f"SELECT {_AUDIT_COLUMNS} FROM audit_log "  # noqa: S608
            "WHERE tenant = ? AND ts < ? AND id > ? ORDER BY id",
            (tenant, cutoff, watermark),
        ).fetchall()
    )


def fetch_audit_entries(
    conn: sqlite3.Connection, tenant: str, limit: int
) -> list[dict[str, Any]]:
    cur = conn.execute(
        f"SELECT {_AUDIT_COLUMNS} FROM audit_log WHERE tenant = ? "  # noqa: S608
        "ORDER BY id DESC LIMIT ?",
        (tenant, max(1, min(int(limit), 1000))),
    )
    names = [d[0] for d in cur.description]
    out: list[dict[str, Any]] = []
    for r in cur.fetchall():
        entry = dict(zip(names, r))
        entry["detail"] = _decode_chained_detail(entry.get("detail"))[0]
        out.append(entry)
    return out


def ping_schema_migrations(conn: sqlite3.Connection) -> None:
    conn.execute("SELECT MAX(version) FROM schema_migrations").fetchall()
