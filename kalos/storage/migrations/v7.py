"""Schema v6 <-> v7 migration: label-only clone registry and clone titer history."""
from __future__ import annotations

import sqlite3
from pathlib import Path

from kalos.storage.schema import (
    _V7_DDL,
    _V7_INDEXES,
    _V7_TABLES,
    _V7_TRIGGERS,
    V6,
    V7,
    V7_NAME,
    _free_name,
    _record_version,
    _tables,
)


def _apply_v7_in_txn(conn: sqlite3.Connection) -> None:
    """v6 -> v7 inside BEGIN IMMEDIATE: create `campaign_clones` and `clone_titer_history`."""
    for ddl in _V7_DDL:
        conn.execute(ddl)
    _record_version(conn, V7, V7_NAME)


def _down_v7_in_txn(conn: sqlite3.Connection) -> None:
    tables = _tables(conn)
    for name in _V7_TRIGGERS:
        conn.execute(f'DROP TRIGGER IF EXISTS "{name}"')
    for idx in _V7_INDEXES:
        conn.execute(f'DROP INDEX IF EXISTS "{idx}"')
    for table in _V7_TABLES:
        if table in tables:
            new = _free_name(tables, f"{table}_v7_rolledback")
            conn.execute(f'ALTER TABLE "{table}" RENAME TO "{new}"')
            tables.add(new)
    conn.execute("DELETE FROM schema_migrations WHERE version = ?", (V7,))


def _render_down_v7(db_path: Path, conn: sqlite3.Connection) -> str:
    tables = _tables(conn)
    lines = [
        f"{db_path}: schema v{V7} -> v{V6}",
        "  drop: clone_titer_history UPDATE/DELETE triggers and its index",
    ]
    for table in _V7_TABLES:
        if table not in tables:
            lines.append(f"  {table}: absent; nothing to rename")
            continue
        n = int(conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0])  # noqa: S608
        new = _free_name(tables, f"{table}_v7_rolledback")
        tables.add(new)
        lines.append(f"  rename: {table} -> {new} (kept, not dropped; {n} row(s))")
    lines.append(
        "  campaigns, analyses, jobs, audit_log, run_results, campaign_settings and "
        "gate_decisions: unchanged"
    )
    return "\n".join(lines)
