"""Schema v3 <-> v4 migration: append-only `audit_log` triggers."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from kalos.storage.schema import _V4_DDL, _V4_TRIGGERS, V3, V4, V4_NAME, _record_version


def _apply_v4_in_txn(conn: sqlite3.Connection) -> None:
    """v3 -> v4 inside BEGIN IMMEDIATE: add append-only triggers on `audit_log`."""
    for ddl in _V4_DDL:
        conn.execute(ddl)
    _record_version(conn, V4, V4_NAME)


def _render_down_v4(db_path: Path) -> str:
    return "\n".join([
        f"{db_path}: schema v{V4} -> v{V3}",
        "  drop: audit_log UPDATE/DELETE triggers (the v3 code does not expect them)",
        "  audit rows: unchanged",
    ])


def _down_v4_in_txn(conn: sqlite3.Connection) -> None:
    for name in _V4_TRIGGERS:
        conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
    conn.execute("DELETE FROM schema_migrations WHERE version = ?", (V4,))
