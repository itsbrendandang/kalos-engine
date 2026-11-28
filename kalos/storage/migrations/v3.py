"""Schema v2 <-> v3 migration: background jobs table."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from kalos.storage.schema import (
    _V3_DDL,
    _V3_INDEXES,
    _V3_TABLES,
    V2,
    V3,
    V3_NAME,
    _free_name,
    _record_version,
    _tables,
)


def _apply_v3_in_txn(conn: sqlite3.Connection) -> None:
    """v2 -> v3 inside BEGIN IMMEDIATE: create the `jobs` table."""
    for ddl in _V3_DDL:
        conn.execute(ddl)
    _record_version(conn, V3, V3_NAME)


def _render_down_v3(db_path: Path, conn: sqlite3.Connection) -> str:
    n_active = 0
    if "jobs" in _tables(conn):
        n_active = int(conn.execute(
            "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')"
        ).fetchone()[0])
    return "\n".join([
        f"{db_path}: schema v{V3} -> v{V2}",
        "  rename: jobs -> jobs_v3_rolledback (kept, not dropped)",
        f"  unfinished jobs: {n_active} (queued/running; they will not run on v2 code)",
        "  job input files under <state dir>/jobs/ are left on disk",
    ])


def _down_v3_in_txn(conn: sqlite3.Connection) -> None:
    tables = _tables(conn)
    for idx in _V3_INDEXES:
        conn.execute(f'DROP INDEX IF EXISTS "{idx}"')
    for table in _V3_TABLES:
        if table in tables:
            new = _free_name(tables, f"{table}_v3_rolledback")
            conn.execute(f'ALTER TABLE "{table}" RENAME TO "{new}"')
            tables.add(new)
    conn.execute("DELETE FROM schema_migrations WHERE version = ?", (V3,))
