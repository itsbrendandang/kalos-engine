"""Schema v8 <-> v9 migration: add covering `(tenant, id)` index on `audit_log`."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from kalos.storage.schema import (
    _V9_DDL,
    _V9_INDEXES,
    V8,
    V9,
    V9_NAME,
    _record_version,
)


def _apply_v9_in_txn(conn: sqlite3.Connection) -> None:
    """v8 -> v9 inside BEGIN IMMEDIATE: create `audit_log_tenant_id_idx`."""
    for ddl in _V9_DDL:
        conn.execute(ddl)
    _record_version(conn, V9, V9_NAME)


def _down_v9_in_txn(conn: sqlite3.Connection) -> None:
    for idx in _V9_INDEXES:
        conn.execute(f'DROP INDEX IF EXISTS "{idx}"')
    conn.execute("DELETE FROM schema_migrations WHERE version = ?", (V9,))


def _render_down_v9(db_path: Path, _conn: sqlite3.Connection) -> str:
    return "\n".join([
        f"{db_path}: schema v{V9} -> v{V8}",
        "  drop: audit_log_tenant_id_idx index",
        "  all tables and rows: unchanged",
    ])
