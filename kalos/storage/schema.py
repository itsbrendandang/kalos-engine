"""SQLite connection setup, schema DDL constants, exceptions, and shape checks."""
from __future__ import annotations

import json
import logging
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("kalos.portal")

SCHEMA_VERSION = 9
V2 = 2  # the multi-campaign schema; v1 <-> v2 code below is keyed on it
V3 = 3  # the background-job queue
V4 = 4  # the append-only audit log
V5 = 5  # the append-only result history
V6 = 6  # campaign settings + scale-up stage gate decisions
V7 = 7  # label-only clone registry + append-only clone titer history
V8 = 8  # prediction history: analysis snapshots, run predictions, run folds (BRE-32)
V9 = 9  # audit_log (tenant, id) covering index
V2_NAME = "multi-campaign storage"
V3_NAME = "background jobs"
V4_NAME = "append-only audit log"
V5_NAME = "append-only result history"
V6_NAME = "campaign settings and stage gate decisions"
V7_NAME = "clone registry and clone titer history"
V8_NAME = "prediction history: analysis snapshots, run predictions and run folds"
V9_NAME = "audit log (tenant, id) index"
BUSY_TIMEOUT_MS = 5000
DB_FILENAME = "portal.db"

CAMPAIGN_ID_PATTERN = re.compile(r"cmp_[0-9a-f]{32}")
TENANT_TABLES = (
    "campaigns", "analyses", "tenant_defaults", "audit_log", "jobs", "run_results",
    "campaign_settings", "gate_decisions", "campaign_clones", "clone_titer_history",
    "analysis_snapshots", "run_predictions", "run_folds",
)
JOB_ID_PATTERN = re.compile(r"job_[0-9a-f]{32}")

IMPORTED_CAMPAIGN_NAME = "Imported campaign"
MIGRATION_ACTOR = "migration:v2"

_V1_REQUIRED_COLUMNS = frozenset({"tenant", "state", "updated_at"})
_V1_CONFLICT_COLUMN = "tenant"
_V2_CAMPAIGN_COLUMNS = frozenset(
    {"id", "tenant", "name", "state", "generation", "created_by", "created_at",
     "updated_at", "archived_at"}
)

V1_CAMPAIGNS_DDL = """
CREATE TABLE IF NOT EXISTS campaigns (
    tenant TEXT PRIMARY KEY,
    state TEXT NOT NULL,
    updated_at REAL NOT NULL
)
"""

_V2_DDL: tuple[str, ...] = (
    """
    CREATE TABLE schema_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE campaigns (
        id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        name TEXT NOT NULL,
        state TEXT,
        generation TEXT,
        created_by TEXT,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        archived_at REAL,
        UNIQUE (id, tenant)
    )
    """,
    "CREATE INDEX campaigns_tenant_idx ON campaigns (tenant, updated_at)",
    """
    CREATE TABLE analyses (
        campaign_id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        state TEXT NOT NULL,
        dataset TEXT,
        campaign_generation TEXT,
        updated_at REAL NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    """
    CREATE TABLE tenant_defaults (
        tenant TEXT PRIMARY KEY,
        campaign_id TEXT NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    """
    CREATE TABLE audit_log (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        ts REAL NOT NULL,
        tenant TEXT NOT NULL,
        subject TEXT,
        auth_method TEXT,
        action TEXT NOT NULL,
        campaign_id TEXT,
        job_id TEXT,
        outcome TEXT NOT NULL,
        request_id TEXT,
        detail TEXT
    )
    """,
    "CREATE INDEX audit_log_tenant_ts_idx ON audit_log (tenant, ts)",
)
_V2_TABLES = ("campaigns", "analyses", "tenant_defaults", "audit_log", "schema_migrations")
_V2_INDEXES = ("campaigns_tenant_idx", "audit_log_tenant_ts_idx")

JOB_STATES = ("queued", "running", "succeeded", "failed", "cancelled", "timed_out")
JOB_KINDS = ("analysis",)
_V3_DDL: tuple[str, ...] = (
    f"""
    CREATE TABLE jobs (
        id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ({", ".join(repr(k) for k in JOB_KINDS)})),
        state TEXT NOT NULL CHECK (state IN ({", ".join(repr(s) for s in JOB_STATES)})),
        created_at REAL NOT NULL,
        started_at REAL,
        finished_at REAL,
        updated_at REAL NOT NULL,
        progress REAL NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
        stage TEXT,
        error_code TEXT,
        error_message TEXT,
        attempts INTEGER NOT NULL DEFAULT 0,
        input_path TEXT,
        input_sha256 TEXT,
        input_bytes INTEGER,
        params TEXT,
        base_generation TEXT,
        result_ref TEXT,
        requested_by TEXT,
        cancel_requested INTEGER NOT NULL DEFAULT 0,
        runner_id TEXT,
        worker_pid INTEGER,
        input_purged_at REAL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    "CREATE INDEX jobs_tenant_campaign_idx ON jobs (tenant, campaign_id, created_at)",
    "CREATE INDEX jobs_state_idx ON jobs (state, created_at)",
)
_V3_TABLES = ("jobs",)
_V3_INDEXES = ("jobs_tenant_campaign_idx", "jobs_state_idx")

_V4_TRIGGERS = ("audit_log_no_update", "audit_log_no_delete")
_V4_DDL: tuple[str, ...] = (
    """
    CREATE TRIGGER audit_log_no_update BEFORE UPDATE ON audit_log
    BEGIN
        SELECT RAISE(ABORT, 'audit_log is append-only: UPDATE is rejected');
    END
    """,
    """
    CREATE TRIGGER audit_log_no_delete BEFORE DELETE ON audit_log
    BEGIN
        SELECT RAISE(ABORT, 'audit_log is append-only: DELETE is rejected');
    END
    """,
)

_V5_TRIGGERS = ("run_results_no_update", "run_results_no_delete")
_V5_TABLES = ("run_results",)
_V5_DDL: tuple[str, ...] = (
    """
    CREATE TABLE run_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        version INTEGER NOT NULL CHECK (version >= 1),
        value REAL NOT NULL,
        previous_value REAL,
        reason TEXT,
        actor TEXT,
        auth_method TEXT,
        recorded_at REAL NOT NULL,
        UNIQUE (campaign_id, tenant, run_id, version),
        CHECK (version = 1 OR (reason IS NOT NULL AND length(trim(reason)) > 0)),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    """
    CREATE TRIGGER run_results_no_update BEFORE UPDATE ON run_results
    BEGIN
        SELECT RAISE(ABORT, 'run_results is append-only: UPDATE is rejected');
    END
    """,
    """
    CREATE TRIGGER run_results_no_delete BEFORE DELETE ON run_results
    BEGIN
        SELECT RAISE(ABORT, 'run_results is append-only: DELETE is rejected');
    END
    """,
)

_V6_TABLES = ("campaign_settings", "gate_decisions")
_V6_TRIGGERS = ("gate_decisions_no_update", "gate_decisions_no_delete")
_V6_INDEXES = ("gate_decisions_campaign_idx",)
_V6_DDL: tuple[str, ...] = (
    """
    CREATE TABLE campaign_settings (
        campaign_id TEXT NOT NULL,
        tenant TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('setup', 'stages')),
        value TEXT NOT NULL,
        updated_at REAL NOT NULL,
        updated_by TEXT,
        PRIMARY KEY (campaign_id, tenant, kind),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    """
    CREATE TABLE gate_decisions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        gate TEXT NOT NULL,
        decision TEXT NOT NULL CHECK (decision IN ('go', 'no_go', 'pending')),
        note TEXT NOT NULL CHECK (length(trim(note)) > 0),
        evidence TEXT,
        decided_by TEXT,
        auth_method TEXT,
        decided_at REAL NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    "CREATE INDEX gate_decisions_campaign_idx ON gate_decisions (tenant, campaign_id, gate, id)",
    """
    CREATE TRIGGER gate_decisions_no_update BEFORE UPDATE ON gate_decisions
    BEGIN
        SELECT RAISE(ABORT, 'gate_decisions is append-only: UPDATE is rejected');
    END
    """,
    """
    CREATE TRIGGER gate_decisions_no_delete BEFORE DELETE ON gate_decisions
    BEGIN
        SELECT RAISE(ABORT, 'gate_decisions is append-only: DELETE is rejected');
    END
    """,
)

_V7_TABLES = ("campaign_clones", "clone_titer_history")
_V7_TRIGGERS = ("clone_titer_history_no_update", "clone_titer_history_no_delete")
_V7_INDEXES = ("clone_titer_history_label_idx",)
_V7_DDL: tuple[str, ...] = (
    """
    CREATE TABLE campaign_clones (
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        label TEXT NOT NULL CHECK (length(label) BETWEEN 1 AND 64),
        fields TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('lead', 'backup', 'retired', 'candidate')),
        updated_at REAL NOT NULL,
        updated_by TEXT,
        PRIMARY KEY (tenant, campaign_id, label),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    """
    CREATE TABLE clone_titer_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        label TEXT NOT NULL,
        recorded_at REAL NOT NULL,
        measured_on TEXT,
        basis TEXT NOT NULL CHECK (basis IN ('harvest_titer', 'qP', 'space_time_yield')),
        value REAL NOT NULL,
        unit TEXT NOT NULL,
        scale_label TEXT,
        age_kind TEXT CHECK (age_kind IN ('passage', 'generation', 'pdl')),
        age_value REAL,
        source_note TEXT,
        actor TEXT,
        previous_id INTEGER,
        reason TEXT,
        CHECK (previous_id IS NULL OR (reason IS NOT NULL AND length(trim(reason)) > 0)),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    "CREATE INDEX clone_titer_history_label_idx ON clone_titer_history (tenant, campaign_id, label, id)",
    """
    CREATE TRIGGER clone_titer_history_no_update BEFORE UPDATE ON clone_titer_history
    BEGIN
        SELECT RAISE(ABORT, 'clone_titer_history is append-only: UPDATE is rejected');
    END
    """,
    """
    CREATE TRIGGER clone_titer_history_no_delete BEFORE DELETE ON clone_titer_history
    BEGIN
        SELECT RAISE(ABORT, 'clone_titer_history is append-only: DELETE is rejected');
    END
    """,
)

_V8_TABLES = ("analysis_snapshots", "run_predictions", "run_folds")
_V8_TRIGGERS = (
    "analysis_snapshots_no_update", "analysis_snapshots_no_delete",
    "run_predictions_no_update", "run_predictions_no_delete",
    "run_folds_no_update", "run_folds_no_delete",
)
_V8_INDEXES = ("analysis_snapshots_campaign_idx", "run_predictions_campaign_idx")


def _append_only_triggers(table: str) -> tuple[str, str]:
    return (
        f"""
    CREATE TRIGGER {table}_no_update BEFORE UPDATE ON {table}
    BEGIN
        SELECT RAISE(ABORT, '{table} is append-only: UPDATE is rejected');
    END
    """,
        f"""
    CREATE TRIGGER {table}_no_delete BEFORE DELETE ON {table}
    BEGIN
        SELECT RAISE(ABORT, '{table} is append-only: DELETE is rejected');
    END
    """,
    )


_V8_DDL: tuple[str, ...] = (
    """
    CREATE TABLE analysis_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        round INTEGER,
        kind TEXT NOT NULL CHECK (kind IN ('upload', 'reanalyze', 'publish', 'migrated_v7')),
        campaign_generation TEXT,
        analysis_sha256 TEXT NOT NULL CHECK (length(analysis_sha256) = 64),
        provenance_sha256 TEXT,
        input_sha256 TEXT,
        engine_version TEXT,
        dataset TEXT,
        n_rows INTEGER,
        n_proposals INTEGER,
        analysis_bytes INTEGER NOT NULL,
        analysis TEXT NOT NULL,
        created_at REAL NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    "CREATE INDEX analysis_snapshots_campaign_idx ON analysis_snapshots (tenant, campaign_id, id)",
    *_append_only_triggers("analysis_snapshots"),
    """
    CREATE TABLE run_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        round INTEGER,
        seed_id TEXT,
        source TEXT NOT NULL CHECK (source IN ('start', 'migrated_v7_state')),
        pred_source TEXT NOT NULL CHECK (pred_source IN ('engine', 'caller')),
        recipe TEXT NOT NULL,
        available INTEGER NOT NULL CHECK (available IN (0, 1)),
        unavailable_reason TEXT,
        pred REAL,
        std REAL,
        lo_90 REAL,
        hi_90 REAL,
        method_90 TEXT,
        basis_90 TEXT,
        caveat_code_90 TEXT,
        caveat_90 TEXT,
        lo_95 REAL,
        hi_95 REAL,
        method_95 TEXT,
        basis_95 TEXT,
        caveat_code_95 TEXT,
        caveat_95 TEXT,
        band_lo REAL,
        band_hi REAL,
        band_coverage REAL,
        band_method TEXT,
        band_basis TEXT,
        band_caveat_code TEXT,
        band_caveat TEXT,
        model_version TEXT,
        provenance_sha256 TEXT,
        analysis_generation TEXT,
        proposal_index INTEGER,
        analysis_sha256 TEXT,
        analysis_snapshot_id INTEGER,
        recorded_at REAL NOT NULL,
        UNIQUE (tenant, campaign_id, run_id),
        CHECK (available = 0 OR pred IS NOT NULL),
        CHECK (available = 1 OR length(trim(coalesce(unavailable_reason, ''))) > 0),
        CHECK ((lo_90 IS NULL) = (hi_90 IS NULL) AND (lo_95 IS NULL) = (hi_95 IS NULL)),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    "CREATE INDEX run_predictions_campaign_idx ON run_predictions (tenant, campaign_id, round, id)",
    *_append_only_triggers("run_predictions"),
    """
    CREATE TABLE run_folds (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        round_started INTEGER,
        folded_in_round INTEGER NOT NULL,
        result_version INTEGER,
        value REAL NOT NULL,
        measured_at REAL,
        analysis_snapshot_id INTEGER,
        folded_at REAL NOT NULL,
        UNIQUE (tenant, campaign_id, run_id),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """,
    *_append_only_triggers("run_folds"),
)

_V9_TABLES: tuple[str, ...] = ()
_V9_TRIGGERS: tuple[str, ...] = ()
_V9_INDEXES = ("audit_log_tenant_id_idx",)
_V9_DDL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS audit_log_tenant_id_idx ON audit_log (tenant, id)",
)


class MigrationError(RuntimeError):
    """The migration could not run safely and changed nothing (or rolled back)."""


class SchemaError(RuntimeError):
    """`portal.db` is in a shape this code refuses to run against."""


class StuckShapeError(SchemaError):
    """The recorded version is v2 or later but the live `campaigns` table is not
    v2-shaped while a `campaigns_backup_N` table holds the v2 shape (a v2 table
    that an earlier repair renamed away). Never repaired automatically."""


def connect(db_path: Path | str, *, check_same_thread: bool = True) -> sqlite3.Connection:
    """Open SQLite connection with foreign_keys=ON, busy_timeout, explicit isolation."""
    conn = sqlite3.connect(
        str(db_path), isolation_level=None, check_same_thread=check_same_thread
    )
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def enable_wal(conn: sqlite3.Connection) -> str:
    """Switch database journal_mode to WAL, warning on unsupported mounts."""
    mode = str(conn.execute("PRAGMA journal_mode = WAL").fetchone()[0]).lower()
    if mode != "wal":
        log.warning("kalos campaign store: could not enable WAL (journal_mode=%s)", mode)
    return mode


def _connect_readonly(db_path: Path) -> sqlite3.Connection:
    """Open read-only SQLite connection for dry-run and status checks."""
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, isolation_level=None)
    conn.execute(f"PRAGMA busy_timeout = {BUSY_TIMEOUT_MS}")
    return conn


def _tables(conn: sqlite3.Connection) -> set[str]:
    return {
        str(r[0])
        for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%'"
        )
    }


def _columns(conn: sqlite3.Connection, table: str) -> list[tuple[Any, ...]]:
    return list(conn.execute(f'PRAGMA table_info("{table}")').fetchall())


def _free_name(existing: set[str], base: str) -> str:
    """First non-colliding table name among `base`, `base_2`, `base_3`, ..."""
    if base not in existing:
        return base
    n = 2
    while f"{base}_{n}" in existing:
        n += 1
    return f"{base}_{n}"


def current_version(conn: sqlite3.Connection) -> int:
    """0 = empty DB; 1 = legacy campaigns without schema_migrations; N = highest version."""
    tables = _tables(conn)
    if "schema_migrations" not in tables:
        return 1 if "campaigns" in tables else 0
    row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
    return int(row[0]) if row and row[0] is not None else (1 if "campaigns" in tables else 0)


def _refuse_unversioned(conn: sqlite3.Connection) -> None:
    tables = _tables(conn)
    if not ({"analyses", "tenant_defaults", "jobs"} & tables):
        return
    recorded = 0
    if "schema_migrations" in tables:
        recorded = int(conn.execute("SELECT COUNT(*) FROM schema_migrations").fetchone()[0])
    if recorded == 0:
        raise SchemaError(
            "portal.db has v2 tables but no schema version row (schema_migrations is "
            "missing or empty); refusing to guess the version or to repair it. Restore "
            "a pre-upgrade backup or repair by hand. See docs/MIGRATIONS.md."
        )


def _refuse_newer(version: int) -> None:
    if version > SCHEMA_VERSION:
        raise SchemaError(
            f"portal.db is at schema v{version}, newer than this code (v{SCHEMA_VERSION}); "
            "refusing to run against it"
        )


def campaigns_table_is_v1_compatible(conn: sqlite3.Connection) -> bool:
    """Whether `campaigns` matches v1 shape with `tenant` as the sole PK."""
    info = _columns(conn, "campaigns")
    if not info:
        return False
    names = {str(row[1]) for row in info}
    pk_columns = [str(row[1]) for row in info if row[5]]
    return names >= _V1_REQUIRED_COLUMNS and pk_columns == [_V1_CONFLICT_COLUMN]


_BACKUP_TABLE = re.compile(r"campaigns_backup_\d+")

RECOVERY_TEXT = (
    "recommended recovery (this tool does not repair it; stop the engine first and "
    "leave this file as it is):\n"
    "  1. repair a COPY: copy the file with `sqlite3 <db> \".backup <scratch>/portal.db\"` "
    "(or copy portal.db with its -wal/-shm files), repair the copy by hand, check it with "
    "`python -m kalos.storage.migrate status --db <scratch>/portal.db`, and only then put "
    "it in place with the engine stopped; or\n"
    "  2. start from a FRESH state directory (set KALOS_STATE_DIR to a new empty "
    "directory) and import the campaign data into it. There is no import command yet: "
    "read the rows from the backup table with sqlite3 and re-enter them.\n"
    "  See docs/MIGRATIONS.md (\"Stuck shape\")."
)


def detect_stuck_shape(conn: sqlite3.Connection, version: int | None = None) -> str | None:
    """Describe stuck shape (v>=2 recorded while backup holds v2 table), else None."""
    v = current_version(conn) if version is None else version
    if v < V2:
        return None
    tables = _tables(conn)
    if "campaigns" not in tables:
        return None
    cols = {str(r[1]) for r in _columns(conn, "campaigns")}
    if cols >= _V2_CAMPAIGN_COLUMNS:
        return None
    backups = sorted(
        t for t in tables
        if _BACKUP_TABLE.fullmatch(t) and {str(r[1]) for r in _columns(conn, t)} >= _V2_CAMPAIGN_COLUMNS
    )
    if not backups:
        return None
    fk_children = sorted(
        t for t in tables
        if any(str(r[2]) in backups for r in conn.execute(f'PRAGMA foreign_key_list("{t}")'))
    )
    shape = "v1-shaped" if campaigns_table_is_v1_compatible(conn) else "not v2-shaped"
    lines = [
        f"STUCK SHAPE: schema_migrations records v{v}, but the tables do not have the v{v} "
        f"shape: the live `campaigns` table is "
        f"{shape} (missing columns: {', '.join(sorted(_V2_CAMPAIGN_COLUMNS - cols))}) and "
        f"the v2-shaped table is {', '.join(backups)}."
    ]
    if fk_children:
        lines.append(
            f"Foreign keys in {', '.join(fk_children)} name {', '.join(backups)}, "
            "not `campaigns`."
        )
    lines.append("The engine refuses to start on this database.")
    lines.append(RECOVERY_TEXT)
    return "\n".join(lines)


def _assert_v2_shape(conn: sqlite3.Connection, version: int | None = None) -> None:
    """Verify all tables, triggers, and campaigns columns required by `version`."""
    tables = _tables(conn)
    v = current_version(conn) if version is None else version
    stuck = detect_stuck_shape(conn, v)
    if stuck is not None:
        raise StuckShapeError(stuck)
    expected = _V2_TABLES + (_V3_TABLES if v >= V3 else ())
    missing: list[str] = [t for t in expected if t not in tables]
    if v >= V4:
        triggers = {
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'")
        }
        missing += [f"trigger {t}" for t in _V4_TRIGGERS if t not in triggers]
    if v >= V5:
        missing += [t for t in _V5_TABLES if t not in tables]
        missing += [f"trigger {t}" for t in _V5_TRIGGERS if t not in triggers]
    if v >= V6:
        missing += [t for t in _V6_TABLES if t not in tables]
        missing += [f"trigger {t}" for t in _V6_TRIGGERS if t not in triggers]
    if v >= V7:
        missing += [t for t in _V7_TABLES if t not in tables]
        missing += [f"trigger {t}" for t in _V7_TRIGGERS if t not in triggers]
    if v >= V8:
        missing += [t for t in _V8_TABLES if t not in tables]
        missing += [f"trigger {t}" for t in _V8_TRIGGERS if t not in triggers]
    if v >= V9:
        indexes = {
            str(r[0]) for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")
        }
        missing += [f"index {idx}" for idx in _V9_INDEXES if idx not in indexes]
    cols = {str(r[1]) for r in _columns(conn, "campaigns")}
    missing_cols = sorted(_V2_CAMPAIGN_COLUMNS - cols)
    if missing or missing_cols:
        raise SchemaError(
            f"portal.db records schema v{v} but its tables do not have the v{v} shape "
            f"(missing tables/triggers: {missing or 'none'}; missing campaigns columns: "
            f"{missing_cols or 'none'}); refusing to start. "
            "See docs/MIGRATIONS.md (restore the pre-upgrade backup or run `down`)."
        )


def _parse_state(state: Any) -> dict[str, Any] | None:
    if not isinstance(state, str):
        return None
    try:
        data = json.loads(state)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _record_version(conn: sqlite3.Connection, version: int, name: str) -> None:
    conn.execute(
        "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
        (version, name, time.time()),
    )
