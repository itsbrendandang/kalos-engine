"""Schema v5 <-> v6 migration: `campaign_settings` and `gate_decisions`."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from kalos.storage.schema import (
    _V6_DDL,
    _V6_INDEXES,
    _V6_TABLES,
    _V6_TRIGGERS,
    V5,
    V6,
    V6_NAME,
    _free_name,
    _record_version,
    _tables,
)


def _apply_v6_in_txn(conn: sqlite3.Connection) -> None:
    """v5 -> v6 inside BEGIN IMMEDIATE: create `campaign_settings` and `gate_decisions`."""
    for ddl in _V6_DDL:
        conn.execute(ddl)
    _record_version(conn, V6, V6_NAME)


def _down_v6_in_txn(conn: sqlite3.Connection) -> None:
    tables = _tables(conn)
    for name in _V6_TRIGGERS:
        conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
    for idx in _V6_INDEXES:
        conn.execute(f'DROP INDEX IF EXISTS "{idx}"')
    for table in _V6_TABLES:
        if table in tables:
            new = _free_name(tables, f"{table}_v6_rolledback")
            conn.execute(f'ALTER TABLE "{table}" RENAME TO "{new}"')
            tables.add(new)
    conn.execute("DELETE FROM schema_migrations WHERE version = ?", (V6,))


def _render_down_v6(db_path: Path, conn: sqlite3.Connection) -> str:
    tables = _tables(conn)
    lines = [
        f"{db_path}: schema v{V6} -> v{V5}",
        "  drop: gate_decisions UPDATE/DELETE triggers and its index",
    ]
    for table in _V6_TABLES:
        if table not in tables:
            lines.append(f"  {table}: absent; nothing to rename")
            continue
        n = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])  # noqa: S608
        new = _free_name(tables, f"{table}_v6_rolledback")
        tables.add(new)
        lines.append(f"  rename: {table} -> {new} (kept, not dropped; {n} row(s))")
    lines.append("  campaigns, analyses, jobs, audit_log and run_results: unchanged")
    return "\n".join(lines)
