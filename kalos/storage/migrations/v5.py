"""Schema v4 <-> v5 migration: append-only `run_results` history."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from kalos.storage.schema import (
    _V5_DDL,
    _V5_TABLES,
    _V5_TRIGGERS,
    V4,
    V5,
    V5_NAME,
    _free_name,
    _record_version,
    _tables,
)


def _apply_v5_in_txn(conn: sqlite3.Connection) -> None:
    """v4 -> v5 inside BEGIN IMMEDIATE: create `run_results` and its triggers."""
    for ddl in _V5_DDL:
        conn.execute(ddl)
    _record_version(conn, V5, V5_NAME)


def _down_v5_in_txn(conn: sqlite3.Connection) -> None:
    tables = _tables(conn)
    for name in _V5_TRIGGERS:
        conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
    for table in _V5_TABLES:
        if table in tables:
            new = _free_name(tables, f"{table}_v5_rolledback")
            conn.execute(f'ALTER TABLE "{table}" RENAME TO "{new}"')
            tables.add(new)
    conn.execute("DELETE FROM schema_migrations WHERE version = ?", (V5,))


def _render_down_v5(db_path: Path, conn: sqlite3.Connection) -> str:
    n = 0
    tables = _tables(conn)
    if "run_results" in tables:
        n = int(conn.execute("SELECT COUNT(*) FROM run_results").fetchone()[0])
    new = _free_name(tables, "run_results_v5_rolledback")
    return "\n".join([
        f"{db_path}: schema v{V5} -> v{V4}",
        "  drop: run_results UPDATE/DELETE triggers",
        f"  rename: run_results -> {new} (kept, not dropped; {n} row(s))",
        "  the campaign state blob keeps each run's current value, so the v4 code still reads it",
    ])
