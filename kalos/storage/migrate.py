"""Kalos schema migration runner (`migrate_up`, `migrate_down`, `status_report`, CLI).

Schema definitions and connection helpers live in `kalos.storage.schema`; per-version
migration steps live in `kalos.storage.migrations.v2` .. `v8`. Every public and test-imported
symbol remains exported here (and aliased at `kalos.storage.migrate`).
"""
from __future__ import annotations

import argparse
import logging
import os
import sqlite3
import stat
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from kalos.storage.migrations.v2 import (
    DownPlan,
    LatestImport,
    LatestSkip,
    UpPlan,
    _apply_up_in_txn,
    _apply_v2_down_in_txn,
    _create_v2,
    _describe_repair,
    _export_latest,
    _free_backup_table,
    _generation_of,
    _new_campaign_id,
    _plan_down,
    _plan_down_from_v2,
    _plan_up,
    _repair_in_txn,
    _salvageable_rows,
    classify_latest_files,
    legacy_latest_filename,
)
from kalos.storage.migrations.v3 import (
    _apply_v3_in_txn,
    _down_v3_in_txn,
    _render_down_v3,
)
from kalos.storage.migrations.v4 import (
    _apply_v4_in_txn,
    _down_v4_in_txn,
    _render_down_v4,
)
from kalos.storage.migrations.v5 import (
    _apply_v5_in_txn,
    _down_v5_in_txn,
    _render_down_v5,
)
from kalos.storage.migrations.v6 import (
    _apply_v6_in_txn,
    _down_v6_in_txn,
    _render_down_v6,
)
from kalos.storage.migrations.v7 import (
    _apply_v7_in_txn,
    _down_v7_in_txn,
    _render_down_v7,
)
from kalos.storage.migrations.v8 import (
    _V8_INSERT_PREDICTION,
    _V8_INSERT_SNAPSHOT,
    _V8_LEVELS,
    _V8_PRE_R5_REASON,
    _V8_PRED_COLUMNS,
    _V8_UNKNOWN_REASON,
    _apply_v8_in_txn,
    _down_v8_in_txn,
    _render_down_v8,
    _v8_caveat,
    _v8_int,
    _v8_map,
    _v8_num,
    _v8_prediction_columns,
    _v8_recipe_json,
    _v8_str,
)
from kalos.storage.migrations.v9 import (
    _apply_v9_in_txn,
    _down_v9_in_txn,
    _render_down_v9,
)
from kalos.storage.schema import (
    _V1_CONFLICT_COLUMN,
    _V1_REQUIRED_COLUMNS,
    _V2_CAMPAIGN_COLUMNS,
    _V2_DDL,
    _V2_INDEXES,
    _V2_TABLES,
    _V3_DDL,
    _V3_INDEXES,
    _V3_TABLES,
    _V4_DDL,
    _V4_TRIGGERS,
    _V5_DDL,
    _V5_TABLES,
    _V5_TRIGGERS,
    _V6_DDL,
    _V6_INDEXES,
    _V6_TABLES,
    _V6_TRIGGERS,
    _V7_DDL,
    _V7_INDEXES,
    _V7_TABLES,
    _V7_TRIGGERS,
    _V8_DDL,
    _V8_INDEXES,
    _V8_TABLES,
    _V8_TRIGGERS,
    _V9_DDL,
    _V9_INDEXES,
    _V9_TABLES,
    _V9_TRIGGERS,
    BUSY_TIMEOUT_MS,
    CAMPAIGN_ID_PATTERN,
    DB_FILENAME,
    IMPORTED_CAMPAIGN_NAME,
    JOB_ID_PATTERN,
    JOB_KINDS,
    JOB_STATES,
    MIGRATION_ACTOR,
    RECOVERY_TEXT,
    SCHEMA_VERSION,
    TENANT_TABLES,
    V1_CAMPAIGNS_DDL,
    V2,
    V2_NAME,
    V3,
    V3_NAME,
    V4,
    V4_NAME,
    V5,
    V5_NAME,
    V6,
    V6_NAME,
    V7,
    V7_NAME,
    V8,
    V8_NAME,
    V9,
    V9_NAME,
    MigrationError,
    SchemaError,
    StuckShapeError,
    _append_only_triggers,
    _assert_v2_shape,
    _columns,
    _connect_readonly,
    _free_name,
    _parse_state,
    _record_version,
    _refuse_newer,
    _refuse_unversioned,
    _tables,
    campaigns_table_is_v1_compatible,
    connect,
    current_version,
    detect_stuck_shape,
    enable_wal,
)

log = logging.getLogger("kalos.portal")


def _online_backup(src: sqlite3.Connection, dest_path: Path) -> None:
    """SQLite's online backup API into `dest_path` (separate so tests can fault-inject it)."""
    dst = sqlite3.connect(str(dest_path))
    try:
        src.backup(dst)
    finally:
        dst.close()


def take_backup(conn: sqlite3.Connection, db_path: Path, label: str) -> Path:
    """Online-backup `db_path` to `<db>.<label>-<UTC timestamp>` and verify it."""
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    base = db_path.with_name(f"{db_path.name}.{label}-{ts}")
    dest = base
    n = 2
    while dest.exists() or dest.with_name(dest.name + ".tmp").exists():
        dest = base.with_name(f"{base.name}-{n}")
        n += 1
    tmp = dest.with_name(dest.name + ".tmp")
    try:
        _online_backup(conn, tmp)
        check = sqlite3.connect(str(tmp))
        try:
            ok = check.execute("PRAGMA quick_check").fetchone()[0]
            copied = _tables(check)
        finally:
            check.close()
        if ok != "ok" or copied != _tables(conn):
            raise MigrationError(f"backup verification failed ({ok})")
        os.chmod(tmp, stat.S_IMODE(os.stat(db_path).st_mode))
        os.replace(tmp, dest)
    except MigrationError:
        tmp.unlink(missing_ok=True)
        raise
    except Exception as exc:  # noqa: BLE001 - any backup failure aborts the migration
        tmp.unlink(missing_ok=True)
        raise MigrationError(f"backup to {dest} failed: {exc}") from exc
    return dest


@dataclass
class MigrationResult:
    action: str  # "noop" | "created" | "migrated" | "rolled_back" | "dry_run"
    plan_text: str
    backup_path: Path | None = None
    warnings: list[str] = field(default_factory=list)


def migrate_up(
    db_path: Path | str,
    *,
    latest_dir: Path | str | None = None,
    dry_run: bool = False,
) -> MigrationResult:
    """Bring `db_path` to the current schema (v9). Idempotent."""
    db = Path(db_path)
    ldir = Path(latest_dir) if latest_dir is not None else db.parent / "latest"
    if dry_run:
        if not db.exists():
            plan = UpPlan(db, 0, needs_migration=True)
            plan.latest_imports, plan.latest_skipped = classify_latest_files(ldir, set())
            plan.empty_defaults = [i.tenant for i in plan.latest_imports]
            return MigrationResult("dry_run", plan.render() + "\n  (database file does not exist yet)")
        ro = _connect_readonly(db)
        try:
            _refuse_unversioned(ro)
            plan = _plan_up(ro, db, ldir)
            _refuse_newer(plan.from_version)
            if plan.from_version >= V2:
                _assert_v2_shape(ro, plan.from_version)
        finally:
            ro.close()
        return MigrationResult("dry_run", plan.render())

    conn = connect(db)
    try:
        _refuse_unversioned(conn)
        version = current_version(conn)
        _refuse_newer(version)
        if version == SCHEMA_VERSION:
            _assert_v2_shape(conn, version)
            enable_wal(conn)
            return MigrationResult("noop", f"{db}: already at schema v{SCHEMA_VERSION}")
        if version >= V2:
            _assert_v2_shape(conn, version)
        plan_text = _plan_up(conn, db, ldir).render()
        backup: Path | None = None
        if _tables(conn):
            label = f"pre-v{max(version, 1) + 1}"
            backup = take_backup(conn, db, label)
            log.warning("kalos portal.db: pre-migration backup written to %s", backup)
        conn.execute("BEGIN IMMEDIATE")
        try:
            now_version = current_version(conn)
            if now_version >= SCHEMA_VERSION:
                conn.execute("ROLLBACK")
                _assert_v2_shape(conn)
                enable_wal(conn)
                return MigrationResult("noop", f"{db}: migrated concurrently by another process", backup)
            warnings = _apply_up_in_txn(conn, ldir) if now_version < V2 else []
            if now_version < V3:
                _apply_v3_in_txn(conn)
            if now_version < V4:
                _apply_v4_in_txn(conn)
            if now_version < V5:
                _apply_v5_in_txn(conn)
            if now_version < V6:
                _apply_v6_in_txn(conn)
            if now_version < V7:
                _apply_v7_in_txn(conn)
            if now_version < V8:
                warnings += _apply_v8_in_txn(conn)
            if now_version < V9:
                _apply_v9_in_txn(conn)
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        enable_wal(conn)
    finally:
        conn.close()
    for w in warnings:
        log.warning("kalos portal.db migration: %s", w)
    action = "migrated" if version > 0 or backup is not None else "created"
    return MigrationResult(action, plan_text, backup, warnings)


def ensure_schema(db_path: Path | str, *, latest_dir: Path | str | None = None) -> MigrationResult:
    """Startup hook used by `CampaignStore`: migrate to SCHEMA_VERSION when needed, else verify."""
    return migrate_up(db_path, latest_dir=latest_dir)


def _down_header(db_path: Path) -> str:
    return (
        f"{db_path}: rollback plan\n"
        f"  backup (taken first): online copy to {db_path.name}.pre-down-<UTC timestamp>"
    )


def _down_goal(version: int, target: int | None) -> int | None:
    if version < V2:
        return None
    goal = version - 1 if target is None else target
    if not 1 <= goal < version:
        raise MigrationError(
            f"cannot roll back from schema v{version} to v{goal}; "
            f"valid targets are 1..{version - 1}"
        )
    return goal


def _render_down_step(db_path: Path, conn: sqlite3.Connection, step_from: int) -> str:
    if step_from == V9:
        return _render_down_v9(db_path, conn)
    if step_from == V8:
        return _render_down_v8(db_path, conn)
    if step_from == V7:
        return _render_down_v7(db_path, conn)
    if step_from == V6:
        return _render_down_v6(db_path, conn)
    if step_from == V5:
        return _render_down_v5(db_path, conn)
    if step_from == V4:
        return _render_down_v4(db_path)
    if step_from == V3:
        return _render_down_v3(db_path, conn)
    return _plan_down(conn, db_path).render()


def migrate_down(
    db_path: Path | str,
    *,
    latest_dir: Path | str | None = None,
    dry_run: bool = False,
    target: int | None = None,
) -> MigrationResult:
    """Roll the database back ONE version by default, or down to `target`."""
    db = Path(db_path)
    ldir = Path(latest_dir) if latest_dir is not None else db.parent / "latest"
    if not db.exists():
        return MigrationResult("noop", f"{db}: does not exist; nothing to roll back")

    if dry_run:
        ro = _connect_readonly(db)
        try:
            version = current_version(ro)
            goal = _down_goal(version, target)
            if goal is None:
                return MigrationResult("dry_run", DownPlan(db, version).render())
            dry_parts = [_render_down_step(db, ro, step) for step in range(version, goal, -1)]
        finally:
            ro.close()
        return MigrationResult("dry_run", "\n".join([_down_header(db), *dry_parts]))

    conn = connect(db)
    try:
        version = current_version(conn)
        goal = _down_goal(version, target)
        if goal is None:
            return MigrationResult(
                "noop", f"{db}: at schema v{version}, not v{V2} or later; nothing to roll back"
            )
        _assert_v2_shape(conn, version)
        backup = take_backup(conn, db, "pre-down")
        parts: list[str] = []
        renamed: dict[str, str] = {}
        plan: DownPlan | None = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            for step in range(version, goal, -1):
                if step == V9:
                    parts.append(_render_down_v9(db, conn))
                    _down_v9_in_txn(conn)
                elif step == V8:
                    parts.append(_render_down_v8(db, conn))
                    _down_v8_in_txn(conn)
                elif step == V7:
                    parts.append(_render_down_v7(db, conn))
                    _down_v7_in_txn(conn)
                elif step == V6:
                    parts.append(_render_down_v6(db, conn))
                    _down_v6_in_txn(conn)
                elif step == V5:
                    parts.append(_render_down_v5(db, conn))
                    _down_v5_in_txn(conn)
                elif step == V4:
                    parts.append(_render_down_v4(db))
                    _down_v4_in_txn(conn)
                elif step == V3:
                    parts.append(_render_down_v3(db, conn))
                    _down_v3_in_txn(conn)
                else:
                    plan, step_renamed = _apply_v2_down_in_txn(conn, db)
                    renamed.update(step_renamed)
                    parts.append(plan.render())
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        warnings = (
            _export_latest(conn, renamed["analyses"], plan.exports, ldir) if plan is not None else []
        )
    finally:
        conn.close()
    for w in warnings:
        log.warning("kalos portal.db rollback: %s", w)
    return MigrationResult("rolled_back", "\n".join([_down_header(db), *parts]), backup, warnings)


def status_report(db_path: Path | str, *, latest_dir: Path | str | None = None) -> tuple[str, bool]:
    """Read-only status report and health flag for `portal.db`."""
    db = Path(db_path)
    ldir = Path(latest_dir) if latest_dir is not None else db.parent / "latest"
    lines = [f"database: {db}"]
    if not db.exists():
        lines.append("  does not exist (a fresh database is created on first start)")
        return "\n".join(lines), True
    healthy = True
    ro = _connect_readonly(db)
    try:
        version = current_version(ro)
        mode = ro.execute("PRAGMA journal_mode").fetchone()[0]
        lines.append(f"  schema version: v{version} (this code: v{SCHEMA_VERSION}); journal_mode={mode}")
        for table in sorted(_tables(ro)):
            n = ro.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]  # noqa: S608
            lines.append(f"  table {table}: {n} row(s)")
        problem: str | None = None
        try:
            _refuse_unversioned(ro)
            _refuse_newer(version)
            if version >= V2:
                _assert_v2_shape(ro, version)
        except SchemaError as exc:
            problem = str(exc)
        if problem is not None:
            healthy = False
            lines.append("SHAPE CHECK FAILED: the engine would refuse to start on this database.")
            lines.extend(f"  {ln}" for ln in problem.splitlines())
        elif version < SCHEMA_VERSION:
            lines.append("pending migration (dry run):")
            lines.append(_plan_up(ro, db, ldir).render())
        else:
            lines.append("  shape check: ok")
    finally:
        ro.close()
    for b in sorted(db.parent.glob(f"{db.name}.pre-*")):
        lines.append(f"  backup file: {b.name}")
    return "\n".join(lines), healthy


def status(db_path: Path | str, *, latest_dir: Path | str | None = None) -> str:
    return status_report(db_path, latest_dir=latest_dir)[0]


def _default_state_dir() -> Path:
    return Path(os.environ.get("KALOS_STATE_DIR", Path.home() / ".kalos"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m kalos.storage.migrate",
        description="Inspect, apply or roll back the kalos portal.db schema migrations (v1 .. v8).",
    )
    parser.add_argument("command", choices=["up", "down", "status"])
    parser.add_argument("--dry-run", action="store_true", help="print the plan; change nothing")
    parser.add_argument("--state-dir", type=Path, default=None,
                        help="state directory (default: $KALOS_STATE_DIR or ~/.kalos)")
    parser.add_argument("--db", type=Path, default=None, help="database path (default: <state-dir>/portal.db)")
    parser.add_argument("--latest-dir", type=Path, default=None,
                        help="legacy analysis cache directory (default: <db dir>/latest)")
    parser.add_argument("--to", type=int, default=None, dest="target",
                        help="`down` only: the schema version to roll back to "
                             "(default: one version below the current one)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    state_dir = args.state_dir or _default_state_dir()
    db = args.db or state_dir / DB_FILENAME
    try:
        if args.command == "status":
            report, healthy = status_report(db, latest_dir=args.latest_dir)
            print(report)
            return 0 if healthy else 2
        if args.command == "up":
            if not args.dry_run and not db.exists():
                db.parent.mkdir(parents=True, exist_ok=True)
            result = migrate_up(db, latest_dir=args.latest_dir, dry_run=args.dry_run)
        else:
            result = migrate_down(
                db, latest_dir=args.latest_dir, dry_run=args.dry_run, target=args.target
            )
    except (MigrationError, SchemaError, sqlite3.Error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(result.plan_text)
    if result.backup_path is not None:
        print(f"backup: {result.backup_path}")
    for w in result.warnings:
        print(f"warning: {w}")
    print(f"result: {result.action}")
    return 0


__all__ = [
    "BUSY_TIMEOUT_MS",
    "CAMPAIGN_ID_PATTERN",
    "DB_FILENAME",
    "IMPORTED_CAMPAIGN_NAME",
    "JOB_ID_PATTERN",
    "JOB_KINDS",
    "JOB_STATES",
    "MIGRATION_ACTOR",
    "RECOVERY_TEXT",
    "SCHEMA_VERSION",
    "TENANT_TABLES",
    "V1_CAMPAIGNS_DDL",
    "V2",
    "V2_NAME",
    "V3",
    "V3_NAME",
    "V4",
    "V4_NAME",
    "V5",
    "V5_NAME",
    "V6",
    "V6_NAME",
    "V7",
    "V7_NAME",
    "V8",
    "V8_NAME",
    "V9",
    "V9_NAME",
    "_V1_CONFLICT_COLUMN",
    "_V1_REQUIRED_COLUMNS",
    "_V2_CAMPAIGN_COLUMNS",
    "_V2_DDL",
    "_V2_INDEXES",
    "_V2_TABLES",
    "_V3_DDL",
    "_V3_INDEXES",
    "_V3_TABLES",
    "_V4_DDL",
    "_V4_TRIGGERS",
    "_V5_DDL",
    "_V5_TABLES",
    "_V5_TRIGGERS",
    "_V6_DDL",
    "_V6_INDEXES",
    "_V6_TABLES",
    "_V6_TRIGGERS",
    "_V7_DDL",
    "_V7_INDEXES",
    "_V7_TABLES",
    "_V7_TRIGGERS",
    "_V8_DDL",
    "_V8_INDEXES",
    "_V8_INSERT_PREDICTION",
    "_V8_INSERT_SNAPSHOT",
    "_V8_LEVELS",
    "_V8_PRED_COLUMNS",
    "_V8_PRE_R5_REASON",
    "_V8_TABLES",
    "_V8_TRIGGERS",
    "_V8_UNKNOWN_REASON",
    "_V9_DDL",
    "_V9_INDEXES",
    "_V9_TABLES",
    "_V9_TRIGGERS",
    "DownPlan",
    "LatestImport",
    "LatestSkip",
    "MigrationError",
    "MigrationResult",
    "SchemaError",
    "StuckShapeError",
    "UpPlan",
    "_append_only_triggers",
    "_apply_up_in_txn",
    "_apply_v2_down_in_txn",
    "_apply_v3_in_txn",
    "_apply_v4_in_txn",
    "_apply_v5_in_txn",
    "_apply_v6_in_txn",
    "_apply_v7_in_txn",
    "_apply_v8_in_txn",
    "_assert_v2_shape",
    "_columns",
    "_connect_readonly",
    "_create_v2",
    "_describe_repair",
    "_down_goal",
    "_down_header",
    "_down_v3_in_txn",
    "_down_v4_in_txn",
    "_down_v5_in_txn",
    "_down_v6_in_txn",
    "_down_v7_in_txn",
    "_down_v8_in_txn",
    "_export_latest",
    "_free_backup_table",
    "_free_name",
    "_generation_of",
    "_new_campaign_id",
    "_online_backup",
    "_parse_state",
    "_plan_down",
    "_plan_down_from_v2",
    "_plan_up",
    "_record_version",
    "_refuse_newer",
    "_refuse_unversioned",
    "_render_down_step",
    "_render_down_v3",
    "_render_down_v4",
    "_render_down_v5",
    "_render_down_v6",
    "_render_down_v7",
    "_render_down_v8",
    "_repair_in_txn",
    "_salvageable_rows",
    "_tables",
    "_v8_caveat",
    "_v8_int",
    "_v8_map",
    "_v8_num",
    "_v8_prediction_columns",
    "_v8_recipe_json",
    "_v8_str",
    "campaigns_table_is_v1_compatible",
    "classify_latest_files",
    "connect",
    "current_version",
    "detect_stuck_shape",
    "enable_wal",
    "ensure_schema",
    "legacy_latest_filename",
    "main",
    "migrate_down",
    "migrate_up",
    "status",
    "status_report",
    "take_backup",
]

if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
