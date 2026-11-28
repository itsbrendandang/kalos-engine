"""SQL repository and archive helpers for campaigns, analyses, run results, and audit logs.

Every query on a tenant-scoped table includes `tenant = ?` so cross-tenant
access is refused at the query boundary.
"""
from __future__ import annotations

import json
import os
import sqlite3
import uuid
from pathlib import Path
from typing import Any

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
    conn.execute(
        "INSERT INTO audit_log (ts, tenant, subject, auth_method, action, campaign_id, "
        "job_id, outcome, request_id, detail) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            now,
            tenant,
            _clip(subject),
            _clip(auth_method),
            _clip(action, 64),
            _clip(campaign_id, 64),
            _clip(job_id, 64),
            _clip(outcome, 64),
            _clip(request_id, 128),
            detail,
        ),
    )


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
    return [dict(zip(names, r)) for r in cur.fetchall()]


def ping_schema_migrations(conn: sqlite3.Connection) -> None:
    conn.execute("SELECT MAX(version) FROM schema_migrations").fetchall()
