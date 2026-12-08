"""Schema v1 <-> v2 migration: multi-campaign tables, pre-v2 repair, and legacy `latest/` import."""
from __future__ import annotations

import json
import os
import re
import sqlite3
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kalos.storage.schema import (
    _V1_REQUIRED_COLUMNS,
    _V2_DDL,
    _V2_INDEXES,
    _V2_TABLES,
    IMPORTED_CAMPAIGN_NAME,
    MIGRATION_ACTOR,
    SCHEMA_VERSION,
    V1_CAMPAIGNS_DDL,
    V2,
    V2_NAME,
    MigrationError,
    _columns,
    _free_name,
    _parse_state,
    _record_version,
    _tables,
    campaigns_table_is_v1_compatible,
    current_version,
)
from kalos.util.tenancy import is_valid_tenant_id


def legacy_latest_filename(tenant: str) -> str:
    """The `latest/` filename PR #86 introduced: `t-` + lowercase hex of UTF-8 bytes."""
    return f"t-{tenant.encode('utf-8').hex()}.json"


@dataclass
class LatestImport:
    filename: str
    tenant: str
    state: dict[str, Any]


@dataclass
class LatestSkip:
    filename: str
    reason: str


def classify_latest_files(
    latest_dir: Path | None, known_tenants: set[str]
) -> tuple[list[LatestImport], list[LatestSkip]]:
    """Map each `latest/*.json` file to the tenant it belongs to, or skip it."""
    imports: dict[str, LatestImport] = {}
    skipped: list[LatestSkip] = []
    if latest_dir is None or not latest_dir.is_dir():
        return [], []
    candidates: list[tuple[Path, str, bool]] = []
    for path in sorted(latest_dir.iterdir()):
        if not path.is_file() or path.suffix != ".json":
            continue
        stem = path.name[: -len(".json")]
        hex_part = stem[2:] if stem.startswith("t-") else None
        decoded: str | None = None
        if hex_part and len(hex_part) % 2 == 0 and re.fullmatch(r"[0-9a-f]+", hex_part):
            try:
                decoded = bytes.fromhex(hex_part).decode("utf-8")
            except UnicodeDecodeError:
                decoded = None
        if decoded is not None:
            if stem in known_tenants and decoded != stem:
                skipped.append(LatestSkip(path.name, "ambiguous: both a hex-encoded name and an existing tenant id"))
                continue
            candidates.append((path, decoded, True))
            continue
        if not stem:
            skipped.append(LatestSkip(path.name, "empty tenant name"))
        elif "_" in stem:
            skipped.append(LatestSkip(
                path.name,
                "ambiguous: pre-#86 sanitised name ('_' may stand for any replaced character)",
            ))
        else:
            candidates.append((path, stem, False))

    for path, tenant, _is_hex in sorted(candidates, key=lambda c: not c[2]):
        if tenant in imports:
            skipped.append(LatestSkip(path.name, f"superseded by {imports[tenant].filename}"))
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped.append(LatestSkip(path.name, "unreadable or corrupt JSON"))
            continue
        if not isinstance(data, dict):
            skipped.append(LatestSkip(path.name, "not a JSON object"))
            continue
        imports[tenant] = LatestImport(path.name, tenant, data)
    return list(imports.values()), skipped


@dataclass
class UpPlan:
    db_path: Path
    from_version: int
    needs_migration: bool
    repair_note: str | None = None
    v1_rows: list[tuple[str, str, float]] = field(default_factory=list)
    corrupt_tenants: list[str] = field(default_factory=list)
    invalid_tenants: list[str] = field(default_factory=list)
    latest_imports: list[LatestImport] = field(default_factory=list)
    latest_skipped: list[LatestSkip] = field(default_factory=list)
    empty_defaults: list[str] = field(default_factory=list)

    def render(self) -> str:
        if not self.needs_migration:
            return f"{self.db_path}: already at schema v{self.from_version}; nothing to do"
        if self.from_version >= V2:
            lines = [
                f"{self.db_path}: schema v{self.from_version} -> v{SCHEMA_VERSION}",
                f"  backup: online copy to {self.db_path.name}.pre-v{self.from_version + 1}-<UTC timestamp>",
            ]
            if self.from_version < 3:
                lines.append("  create: jobs table (background jobs, docs/JOBS.md); no v2 table is changed")
            if self.from_version < 4:
                lines.append("  triggers: audit_log rejects UPDATE and DELETE (append-only); no row changes")
            if self.from_version < 5:
                lines.append("  create: run_results (append-only result history) with its UPDATE/DELETE triggers")
            if self.from_version < 6:
                lines.append(
                    "  create: campaign_settings, and gate_decisions (append-only: UPDATE/DELETE "
                    "triggers) (schema v6); no existing row changes"
                )
            if self.from_version < 7:
                lines.append(
                    "  create: campaign_clones (label-only clone registry), and clone_titer_history "
                    "(append-only: UPDATE/DELETE triggers) (schema v7); no existing row changes"
                )
            if self.from_version < 8:
                lines.append(
                    "  create: analysis_snapshots, run_predictions and run_folds (append-only: "
                    "UPDATE/DELETE triggers) (schema v8, prediction history)"
                )
                lines.append(
                    "  copy: each campaign's published analysis -> analysis_snapshots, and each "
                    "in-flight run's recorded prediction -> run_predictions (read only; no existing "
                    "row changes; runs folded before v8 have no recorded prediction to copy)"
                )
            if self.from_version < 9:
                lines.append("  create: audit_log_tenant_id_idx index on audit_log (tenant, id) (schema v9)")
            return "\n".join(lines)
        lines = [f"{self.db_path}: schema v{self.from_version} -> v{V2}"]
        if self.from_version > 0:
            lines.append(f"  backup: online copy to {self.db_path.name}.pre-v2-<UTC timestamp>")
        if self.repair_note:
            lines.append(f"  repair: {self.repair_note}")
        if self.from_version > 0:
            lines.append("  rename: campaigns -> campaigns_v1 (kept, not dropped)")
        lines.append(f"  campaigns: {len(self.v1_rows)} v1 row(s) -> '{IMPORTED_CAMPAIGN_NAME}' + tenant default")
        for t in self.corrupt_tenants:
            lines.append(f"  warn: tenant {t!r} state is not valid JSON; copied verbatim")
        for t in self.invalid_tenants:
            lines.append(f"  warn: tenant {t!r} fails the tenant-id pattern; imported unchanged")
        for imp in self.latest_imports:
            lines.append(f"  analysis: latest/{imp.filename} -> tenant {imp.tenant!r}")
        for t in self.empty_defaults:
            lines.append(f"  campaign: tenant {t!r} has an analysis but no campaign; an empty default campaign is created")
        for sk in self.latest_skipped:
            lines.append(f"  skip: latest/{sk.filename} ({sk.reason})")
        lines.append("  latest/ files are left in place")
        lines.append(
            f"  then: schema v{V2} -> v{SCHEMA_VERSION} (create the jobs table; add the audit_log triggers; "
            "create run_results; create campaign_settings and gate_decisions; create campaign_clones and "
            "clone_titer_history; create analysis_snapshots, run_predictions and run_folds; add audit_log (tenant, id) index)"
        )
        return "\n".join(lines)


def _plan_up(conn: sqlite3.Connection, db_path: Path, latest_dir: Path | None) -> UpPlan:
    version = current_version(conn)
    if version >= SCHEMA_VERSION:
        return UpPlan(db_path, version, needs_migration=False)
    plan = UpPlan(db_path, version, needs_migration=True)
    if version >= V2:
        return plan
    tables = _tables(conn)
    if "campaigns" in tables:
        if campaigns_table_is_v1_compatible(conn):
            raw = conn.execute("SELECT tenant, state, updated_at FROM campaigns").fetchall()
            plan.v1_rows = [(str(t), s, float(u)) for t, s, u in raw]
        else:
            plan.repair_note = _describe_repair(conn)
            plan.v1_rows = _salvageable_rows(conn)
    for tenant, state, _ in plan.v1_rows:
        if _parse_state(state) is None:
            plan.corrupt_tenants.append(tenant)
        if not is_valid_tenant_id(tenant):
            plan.invalid_tenants.append(tenant)
    known = {t for t, _, _ in plan.v1_rows}
    plan.latest_imports, plan.latest_skipped = classify_latest_files(latest_dir, known)
    for imp in plan.latest_imports:
        if imp.tenant not in known:
            plan.empty_defaults.append(imp.tenant)
        if not is_valid_tenant_id(imp.tenant) and imp.tenant not in plan.invalid_tenants:
            plan.invalid_tenants.append(imp.tenant)
    return plan


def _describe_repair(conn: sqlite3.Connection) -> str:
    old_columns = sorted(str(r[1]) for r in _columns(conn, "campaigns"))
    backup = _free_backup_table(conn)
    salvageable = set(old_columns) >= _V1_REQUIRED_COLUMNS
    return (
        f"campaigns table was incompatible (columns {old_columns}); "
        f"renamed to {backup} and recreated, "
        + (
            "carrying over the newest campaign for each tenant"
            if salvageable
            else "with no state carried over (the old table lacked the required columns)"
        )
    )


def _free_backup_table(conn: sqlite3.Connection) -> str:
    existing = _tables(conn)
    n = 1
    while f"campaigns_backup_{n}" in existing:
        n += 1
    return f"campaigns_backup_{n}"


def _salvageable_rows(conn: sqlite3.Connection) -> list[tuple[str, str, float]]:
    cols = {str(r[1]) for r in _columns(conn, "campaigns")}
    if not cols >= _V1_REQUIRED_COLUMNS:
        return []
    rows = conn.execute(
        "SELECT tenant, state, MAX(updated_at) FROM campaigns GROUP BY tenant"
    ).fetchall()
    return [(str(t), s, float(u)) for t, s, u in rows]


def _repair_in_txn(conn: sqlite3.Connection) -> str:
    note = _describe_repair(conn)
    rows = _salvageable_rows(conn)
    backup = _free_backup_table(conn)
    conn.execute(f'ALTER TABLE campaigns RENAME TO "{backup}"')
    conn.execute(V1_CAMPAIGNS_DDL)
    conn.executemany(
        "INSERT INTO campaigns (tenant, state, updated_at) VALUES (?, ?, ?)", rows
    )
    return note


def _new_campaign_id() -> str:
    return "cmp_" + uuid.uuid4().hex


def _create_v2(conn: sqlite3.Connection) -> None:
    for ddl in _V2_DDL:
        conn.execute(ddl)


def _generation_of(state: str | None) -> str | None:
    parsed = _parse_state(state)
    gen = parsed.get("generation") if parsed else None
    return gen if isinstance(gen, str) else None


def _apply_up_in_txn(conn: sqlite3.Connection, latest_dir: Path | None) -> list[str]:
    """The v1 -> v2 change inside BEGIN IMMEDIATE. Returns warnings."""
    warnings: list[str] = []
    tables = _tables(conn)
    if "campaigns" in tables and not campaigns_table_is_v1_compatible(conn):
        warnings.append(_repair_in_txn(conn))
        tables = _tables(conn)
    v1_rows: list[tuple[str, str, float]] = []
    if "campaigns" in tables:
        raw = conn.execute("SELECT tenant, state, updated_at FROM campaigns").fetchall()
        v1_rows = [(str(t), s, float(u)) for t, s, u in raw]
        v1_name = _free_name(tables, "campaigns_v1")
        conn.execute(f'ALTER TABLE campaigns RENAME TO "{v1_name}"')
    _create_v2(conn)

    default_of: dict[str, str] = {}
    for tenant, state, updated_at in v1_rows:
        if not is_valid_tenant_id(tenant):
            warnings.append(
                f"tenant {tenant!r} fails the tenant-id pattern; imported unchanged "
                "(it cannot be reached through the API until renamed by an operator)"
            )
        if _parse_state(state) is None:
            warnings.append(f"tenant {tenant!r}: campaign state is not valid JSON; copied verbatim")
        cid = _new_campaign_id()
        conn.execute(
            "INSERT INTO campaigns (id, tenant, name, state, generation, created_by, "
            "created_at, updated_at, archived_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
            (cid, tenant, IMPORTED_CAMPAIGN_NAME, state, _generation_of(state),
             MIGRATION_ACTOR, updated_at, updated_at),
        )
        conn.execute(
            "INSERT INTO tenant_defaults (tenant, campaign_id) VALUES (?, ?)", (tenant, cid)
        )
        default_of[tenant] = cid

    imports, skipped = classify_latest_files(latest_dir, set(default_of))
    for sk in skipped:
        warnings.append(f"latest/{sk.filename} not imported: {sk.reason}")
    for imp in imports:
        cid_or_none = default_of.get(imp.tenant)
        updated = imp.state.get("updated")
        ts = float(updated) if isinstance(updated, (int, float)) and not isinstance(updated, bool) else time.time()
        if cid_or_none is None:
            cid = _new_campaign_id()
            conn.execute(
                "INSERT INTO campaigns (id, tenant, name, state, generation, created_by, "
                "created_at, updated_at, archived_at) VALUES (?, ?, ?, NULL, NULL, ?, ?, ?, NULL)",
                (cid, imp.tenant, IMPORTED_CAMPAIGN_NAME, MIGRATION_ACTOR, ts, ts),
            )
            conn.execute(
                "INSERT INTO tenant_defaults (tenant, campaign_id) VALUES (?, ?)", (imp.tenant, cid)
            )
            default_of[imp.tenant] = cid
            warnings.append(
                f"latest/{imp.filename}: tenant {imp.tenant!r} had an analysis but no campaign; "
                "created an empty default campaign for it"
            )
            if not is_valid_tenant_id(imp.tenant):
                warnings.append(f"tenant {imp.tenant!r} fails the tenant-id pattern; imported unchanged")
        else:
            cid = cid_or_none
        dataset = imp.state.get("dataset")
        gen = imp.state.get("campaign_generation")
        conn.execute(
            "INSERT INTO analyses (campaign_id, tenant, state, dataset, campaign_generation, "
            "updated_at) VALUES (?, ?, ?, ?, ?, ?)",
            (cid, imp.tenant, json.dumps(imp.state),
             dataset if isinstance(dataset, str) else None,
             gen if isinstance(gen, str) else None, ts),
        )
    _record_version(conn, V2, V2_NAME)
    return warnings


@dataclass
class DownPlan:
    """The v2 -> v1 step of a rollback."""

    db_path: Path
    from_version: int
    rows: list[tuple[str, str, str, float]] = field(default_factory=list)
    exports: list[tuple[str, str]] = field(default_factory=list)
    skipped_tenants: list[str] = field(default_factory=list)

    def render(self) -> str:
        if self.from_version < V2:
            return f"{self.db_path}: at schema v{self.from_version}; nothing to roll back"
        lines = [
            f"{self.db_path}: schema v{V2} -> v1",
            "  rename: " + ", ".join(f"{t} -> {t}_v2_rolledback" for t in _V2_TABLES),
            f"  campaigns (v1): {len(self.rows)} tenant row(s)",
        ]
        for tenant, cid, _, _ in self.rows:
            lines.append(f"    tenant {tenant!r} <- {cid}")
        for t in self.skipped_tenants:
            lines.append(f"  skip: tenant {t!r} has no seeded campaign; no v1 row")
        for tenant, cid in self.exports:
            lines.append(
                f"  analysis: {cid} -> latest/{legacy_latest_filename(tenant)} "
                "(an existing file is moved aside, not overwritten)"
            )
        return "\n".join(lines)


def _plan_down(conn: sqlite3.Connection, db_path: Path) -> DownPlan:
    version = current_version(conn)
    plan = DownPlan(db_path, version)
    if version < V2:
        return plan
    tenants = [str(r[0]) for r in conn.execute("SELECT DISTINCT tenant FROM campaigns ORDER BY tenant")]
    for tenant in tenants:
        row = conn.execute(
            "SELECT c.id, c.state, c.updated_at FROM tenant_defaults d "
            "JOIN campaigns c ON c.id = d.campaign_id AND c.tenant = d.tenant "
            "WHERE d.tenant = ? AND c.state IS NOT NULL",
            (tenant,),
        ).fetchone()
        if row is None:
            row = conn.execute(
                "SELECT id, state, updated_at FROM campaigns WHERE tenant = ? "
                "AND state IS NOT NULL AND archived_at IS NULL "
                "ORDER BY updated_at DESC LIMIT 1",
                (tenant,),
            ).fetchone()
        chosen: str | None = None
        if row is None:
            plan.skipped_tenants.append(tenant)
        else:
            chosen = str(row[0])
            plan.rows.append((tenant, chosen, str(row[1]), float(row[2])))
        arow = conn.execute(
            "SELECT a.campaign_id FROM tenant_defaults d JOIN analyses a "
            "ON a.campaign_id = d.campaign_id AND a.tenant = d.tenant WHERE d.tenant = ?",
            (tenant,),
        ).fetchone()
        if arow is None and chosen is not None:
            arow = conn.execute(
                "SELECT campaign_id FROM analyses WHERE campaign_id = ? AND tenant = ?",
                (chosen, tenant),
            ).fetchone()
        if arow is not None and is_valid_tenant_id(tenant):
            plan.exports.append((tenant, str(arow[0])))
    return plan


def _plan_down_from_v2(conn: sqlite3.Connection, db_path: Path) -> DownPlan:
    plan = _plan_down(conn, db_path)
    if plan.from_version < V2:  # pragma: no cover - guarded above
        raise MigrationError("rollback planning saw an unexpected schema version")
    return plan


def _apply_v2_down_in_txn(
    conn: sqlite3.Connection, db_path: Path
) -> tuple[DownPlan, dict[str, str]]:
    plan = _plan_down_from_v2(conn, db_path)
    tables = _tables(conn)
    renamed: dict[str, str] = {}
    for idx in _V2_INDEXES:
        conn.execute(f'DROP INDEX IF EXISTS "{idx}"')
    for table in _V2_TABLES:
        new = _free_name(tables, f"{table}_v2_rolledback")
        conn.execute(f'ALTER TABLE "{table}" RENAME TO "{new}"')
        tables.add(new)
        renamed[table] = new
    conn.execute(V1_CAMPAIGNS_DDL)
    conn.executemany(
        "INSERT INTO campaigns (tenant, state, updated_at) VALUES (?, ?, ?)",
        [(t, s, u) for t, _, s, u in plan.rows],
    )
    return plan, renamed


def _export_latest(
    conn: sqlite3.Connection, analyses_table: str, exports: list[tuple[str, str]], ldir: Path
) -> list[str]:
    warnings: list[str] = []
    ts = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    for tenant, cid in exports:
        row = conn.execute(
            f'SELECT state FROM "{analyses_table}" WHERE campaign_id = ? AND tenant = ?',  # noqa: S608
            (cid, tenant),
        ).fetchone()
        if row is None:
            continue
        try:
            ldir.mkdir(parents=True, exist_ok=True)
            path = ldir / legacy_latest_filename(tenant)
            if path.exists():
                aside = path.with_name(f"{path.name}.pre-down-{ts}")
                n = 2
                while aside.exists():
                    aside = path.with_name(f"{path.name}.pre-down-{ts}-{n}")
                    n += 1
                os.replace(path, aside)
            tmp = path.with_name(path.name + ".tmp")
            tmp.write_text(str(row[0]), encoding="utf-8")
            os.replace(tmp, path)
        except OSError as exc:
            warnings.append(f"could not export the analysis for tenant {tenant!r}: {exc}")
    return warnings
