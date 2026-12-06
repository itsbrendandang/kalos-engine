"""PostgreSQL backend parity for Kalos campaign, audit-chain, and settings storage.

Provides full schema v8 DDL (`PG_SCHEMA_DDL`), `%s`-paramstyle query helpers
(`PostgresCampaignRepo`), and a DBAPI-2 connection-factory store
(`PostgresCampaignStore`) that mirrors SQLite `CampaignStore` and
`campaign_repo` semantics without importing upward layers or requiring `psycopg`
when SQLite (the default) is used.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from typing import Any

from kalos.storage.audit_chain import GENESIS_HASH
from kalos.storage.campaign_repo import (
    _AUDIT_COLUMNS,
    _ROW_COLUMNS,
    CampaignRow,
    _audit_hash_payload,
    _canonical_detail_for_hash,
    _clip,
    _decode_chained_detail,
    _encode_chained_detail,
    _extract_chain_hash,
    compute_entry_hash,
    verify_tenant_audit_chain_details,
)
from kalos.storage.schema import (
    CAMPAIGN_ID_PATTERN,
    JOB_KINDS,
    JOB_STATES,
    SCHEMA_VERSION,
)
from kalos.util.tenancy import validate_tenant_id

MAX_CAMPAIGN_NAME_CHARS = 200
MAX_RESULT_REASON_CHARS = 256
MAX_AUDIT_DETAIL_JSON_CHARS = 4096
MAX_SETTING_JSON_CHARS = 64 * 1024


class PostgresStoreError(ValueError):
    """Base error for PostgreSQL campaign store operations."""


class PostgresCampaignNotFound(PostgresStoreError):
    """No such campaign for this tenant."""

    def __init__(self) -> None:
        super().__init__("campaign not found")


class PostgresCampaignArchived(PostgresStoreError):
    """The campaign is archived and refuses mutations."""

    def __init__(self) -> None:
        super().__init__("the campaign is archived; it can be read but not changed")


class PostgresCampaignConflict(PostgresStoreError):
    """Compare-and-swap failed because the campaign changed concurrently."""


class PostgresReasonRequired(PostgresStoreError):
    """A result correction requires a non-empty reason."""


class PostgresGateNotFound(LookupError):
    """The gate key is not a stage in the campaign's current definitions."""


class PostgresDecisionLimitReached(RuntimeError):
    """The campaign already holds MAX_DECISIONS_PER_CAMPAIGN gate decisions."""


class PostgresGateValidationError(ValueError):
    """A gate decision input failed validation."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


class PostgresGateBlockedError(RuntimeError):
    """A `go` decision was rejected because critical blockers exist without override=True."""

    def __init__(
        self,
        *,
        gate: str,
        blockers: list[dict[str, Any]],
        divergence_flags: list[dict[str, Any]],
    ) -> None:
        super().__init__(
            f"gate {gate} has unresolved blockers or critical Clone x Scale divergence"
        )
        self.gate = gate
        self.blockers = blockers
        self.divergence_flags = divergence_flags


_PG_DEFAULT_STAGES: tuple[dict[str, Any], ...] = (
    {"key": "S1", "label": "HT media screen", "min_L": None, "max_L": None, "nominal_L": None},
    {"key": "S2", "label": "HT microbioreactor", "min_L": 0.0001, "max_L": 0.003, "nominal_L": None},
    {"key": "S3", "label": "Flask", "min_L": 0.05, "max_L": 0.25, "nominal_L": None},
    {"key": "S4", "label": "Bench bioreactor", "min_L": 0.5, "max_L": 1.0, "nominal_L": None},
    {"key": "S5", "label": "Bioreactor", "min_L": 2.0, "max_L": 50.0, "nominal_L": [2.0, 10.0, 50.0]},
    {"key": "S6", "label": "Data package and handoff", "min_L": None, "max_L": None, "nominal_L": None},
)
_GATE_DECISIONS = ("go", "no_go", "pending")
_MAX_DECISIONS_PER_CAMPAIGN = 1000
_MAX_GATE_NOTE_CHARS = 2000
_NOTE_FORBIDDEN_CATS = {"Cc", "Cf", "Cs", "Zl", "Zp"}
_NOTE_ALLOWED_CTRL = {"\n", "\r", "\t"}
_MAX_DRIFT_DROP = 0.20
_MAX_DRIFT_SLOPE_BY_AGE_KIND: dict[str, float] = {"passage": -0.015, "pdl": -0.005}
_VOL_RE = re.compile(r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(uL|µL|ul|mL|ml|L|l|liter|liters)\s*$")
_VOL_MULT = {"uL": 1e-6, "µL": 1e-6, "ul": 1e-6, "mL": 1e-3, "ml": 1e-3, "L": 1.0, "l": 1.0, "liter": 1.0, "liters": 1.0}


def _tenant_audit_lock_key(tenant: str) -> int:
    """Return a deterministic signed 64-bit integer advisory lock key scoped to `tenant`."""
    digest = hashlib.sha256(f"kalos:audit:{tenant}".encode()).digest()
    return int.from_bytes(digest[:8], byteorder="big", signed=True)


def _canonical_setting_json(doc: Mapping[str, Any]) -> str:
    return json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _check_gate_text(value: object, *, field_name: str, empty_code: str, invalid_code: str) -> str:
    if not isinstance(value, str):
        raise PostgresGateValidationError(empty_code, f"{field_name} is required")
    cleaned = value.strip()
    if not cleaned:
        raise PostgresGateValidationError(empty_code, f"{field_name} must be non-empty")
    if len(cleaned) > _MAX_GATE_NOTE_CHARS:
        raise PostgresGateValidationError(invalid_code, f"{field_name} must be at most {_MAX_GATE_NOTE_CHARS} characters")
    for ch in cleaned:
        if ch in _NOTE_ALLOWED_CTRL:
            continue
        if unicodedata.category(ch) in _NOTE_FORBIDDEN_CATS:
            raise PostgresGateValidationError(invalid_code, f"{field_name} contains forbidden control characters")
    return cleaned


def _pg_num(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def _pg_extract_volume_L(rec: Mapping[str, Any]) -> float | None:
    for k in ("scale_L", "volume_L", "reactor_volume_L"):
        v = _pg_num(rec.get(k))
        if v is not None and v > 0:
            return v
    raw = rec.get("scale") or rec.get("scale_label") or rec.get("vessel")
    if isinstance(raw, str):
        m = _VOL_RE.match(raw)
        if m:
            val = float(m.group(1)) * _VOL_MULT[m.group(2)]
            if math.isfinite(val) and val > 0:
                return val
    return None


def _pg_stage_window(stage: Mapping[str, Any] | None) -> tuple[float, float] | None:
    if not isinstance(stage, Mapping):
        return None
    lo, hi = _pg_num(stage.get("min_L")), _pg_num(stage.get("max_L"))
    return None if lo is None or hi is None else (lo, hi)


def _pg_stage_clones(
    window: tuple[float, float] | None, state: Mapping[str, Any] | None, clone_col: str | None,
) -> set[str] | None:
    """Clones that block a window-scoped stage: those run inside it plus those of runs with
    no readable volume. `None` (campaign-wide) when the stage has no window or no clone
    could be placed in it from a run's volume."""
    if window is None:
        return None
    rows = state.get("base_rows") if isinstance(state, Mapping) else None
    keys = ([clone_col] if clone_col else []) + ["clone", "strain", "cell_line", "clone_label"]
    clones: set[str] = set()
    clones_missing_volume: set[str] = set()
    for rec in rows if isinstance(rows, list) else []:
        if not isinstance(rec, Mapping):
            continue
        vol = _pg_extract_volume_L(rec)
        if vol is not None and not (window[0] - 1e-12 <= vol <= window[1] + 1e-12):
            continue
        for k in keys:
            lbl = rec.get(k)
            if isinstance(lbl, str) and lbl.strip():
                (clones if vol is not None else clones_missing_volume).add(lbl.strip())
                break
    return clones | clones_missing_volume if clones else None


def _evaluate_pg_gate_blockers(
    analysis: Mapping[str, Any] | None,
    *,
    stage: Mapping[str, Any] | None,
    state: Mapping[str, Any] | None,
    titer_history: list[tuple[Any, ...]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Compute critical/warning gate blockers for `record_gate_decision` without upward imports."""
    blockers: list[dict[str, Any]] = []
    divergence_flags: list[dict[str, Any]] = []
    window = _pg_stage_window(stage)
    strain_raw = analysis.get("strain_block") if isinstance(analysis, Mapping) else None
    strain_col = strain_raw.get("column") if isinstance(strain_raw, Mapping) else None
    stage_clones = _pg_stage_clones(window, state, strain_col if isinstance(strain_col, str) else None)

    if isinstance(analysis, Mapping):
        strain = strain_raw
        if isinstance(strain, Mapping) and strain.get("available"):
            not_sep: set[str] = set()
            confounded: list[str] = []
            disagreed: set[str] = set()
            for ref in strain.get("refusals") or []:
                if isinstance(ref, Mapping) and ref.get("code") == "clone_effect_not_separable":
                    lv = ref.get("level")
                    if isinstance(lv, str) and lv.strip():
                        not_sep.add(lv.strip())
            for lvl in strain.get("levels") or []:
                if not isinstance(lvl, Mapping):
                    continue
                lbl = str(lvl.get("label") or "").strip()
                for flag in lvl.get("flags") or []:
                    if not isinstance(flag, str):
                        continue
                    if flag.startswith("clone_confounded_with:") and lbl:
                        not_sep.add(lbl)
                        col_name = flag.split(":", 1)[1].strip()
                        if col_name and col_name not in confounded:
                            confounded.append(col_name)
                    elif flag == "clone_effect_methods_disagree" and lbl:
                        disagreed.add(lbl)
            scoped_not_sep = not_sep if stage_clones is None else not_sep & stage_clones
            if scoped_not_sep or (confounded and not not_sep):
                blockers.append({
                    "code": "strain_confounded",
                    "severity": "critical",
                    "source": "strain_block",
                    "message": "Clone effect is confounded / not separable across design blocks",
                    "detail": {"confounded_with": confounded, "clones": sorted(scoped_not_sep)},
                })
            if disagreed:
                blockers.append({
                    "code": "strain_effect_methods_disagree",
                    "severity": "critical",
                    "source": "strain_block",
                    "message": "Clone effect estimation methods disagree in sign",
                    "detail": {"clones": sorted(disagreed)},
                })

        clone_scale: Mapping[str, Any] | None = None
        for cand_div in (
            analysis.get("divergence"),
            (analysis.get("scale_readout") or {}).get("divergence")
            if isinstance(analysis.get("scale_readout"), Mapping)
            else None,
        ):
            if isinstance(cand_div, Mapping) and isinstance(cand_div.get("clone_scale"), Mapping):
                clone_scale = cand_div["clone_scale"]
                break
        if clone_scale is not None:
            divergence_flags = list(clone_scale.get("flags") or [])
            if clone_scale.get("diverges"):
                sev = "critical" if clone_scale.get("critical") else "warning"
                codes = clone_scale.get("codes") or ["clone_scale_rank_reversal"]
                blockers.append({
                    "code": "top_clone_inverted" if clone_scale.get("top_clone_inverted") else codes[0],
                    "severity": sev,
                    "source": "scale_readout",
                    "message": str(clone_scale.get("summary") or "Clone x Scale divergence detected"),
                })

    # Passage / PDL drift on clone_titer_history (grouped per scale_label so cross-scale titer shifts do not mix)
    superseded = {
        int(r[7]) for r in titer_history if len(r) > 7 and r[7] is not None and not isinstance(r[7], bool)
    }
    grouped: dict[tuple[str, str, str, str | None], dict[float, list[float]]] = {}
    for row in titer_history:
        rid, label, basis, val_raw, unit, age_kind, age_raw, _prev = row[:8]
        raw_sl = row[8] if len(row) > 8 else None
        scale_label = raw_sl.strip() if isinstance(raw_sl, str) and raw_sl.strip() else None
        if rid in superseded:
            continue
        age_v = _pg_num(age_raw)
        val_v = _pg_num(val_raw)
        if (
            not isinstance(label, str)
            or not label.strip()
            or not isinstance(basis, str)
            or age_kind not in _MAX_DRIFT_SLOPE_BY_AGE_KIND
            or age_v is None
            or val_v is None
        ):
            continue
        v_norm = float(val_v) / 1000.0 if (basis == "harvest_titer" and unit == "mg/L") else float(val_v)
        grouped.setdefault((label.strip(), basis, str(age_kind), scale_label), {}).setdefault(
            round(float(age_v), 6), []
        ).append(v_norm)

    flagged_clones: set[str] = set()
    for (label, _basis, age_kind, scale_lbl), by_age in sorted(
        grouped.items(), key=lambda it: (it[0][0], it[0][1], it[0][2], it[0][3] or "")
    ):
        if len(by_age) < 2:
            continue
        if window is not None and stage_clones is not None:
            vol = _pg_extract_volume_L({"scale_label": scale_lbl}) if scale_lbl else None
            if label not in stage_clones or (
                vol is not None and not (window[0] - 1e-12 <= vol <= window[1] + 1e-12)
            ):
                continue
        ages = sorted(by_age)
        vals = [sum(by_age[a]) / len(by_age[a]) for a in ages]
        mean_a = sum(ages) / len(ages)
        mean_v = sum(vals) / len(vals)
        denom = sum((a - mean_a) ** 2 for a in ages)
        if denom <= 0:
            continue
        slope = sum((a - mean_a) * (v - mean_v) for a, v in zip(ages, vals)) / denom
        start_v = vals[0]
        baseline = abs(start_v) if abs(start_v) > 1e-12 else 1.0
        rel_drop = (start_v - vals[-1]) / baseline
        rel_slope = slope / baseline
        if slope < 0.0 and (rel_drop >= _MAX_DRIFT_DROP or rel_slope <= _MAX_DRIFT_SLOPE_BY_AGE_KIND[age_kind]):
            flagged_clones.add(label)
    if flagged_clones:
        blockers.append({
            "code": "clone_passage_drift",
            "severity": "critical",
            "source": "clone_titer_history",
            "message": f"Unacceptable passage/PDL productivity drift detected for clone(s): {', '.join(sorted(flagged_clones))}",
            "detail": {"clones": sorted(flagged_clones)},
        })

    return blockers, divergence_flags


def _validate_campaign_id(campaign_id: object) -> str:
    if not isinstance(campaign_id, str) or CAMPAIGN_ID_PATTERN.fullmatch(campaign_id) is None:
        raise PostgresCampaignNotFound()
    return campaign_id


def _append_only_pg_trigger(table: str) -> str:
    return (
        f"DROP TRIGGER IF EXISTS {table}_no_mutate ON {table};\n"
        f"CREATE TRIGGER {table}_no_mutate BEFORE UPDATE OR DELETE ON {table} "
        f"FOR EACH ROW EXECUTE FUNCTION kalos_reject_append_only()"
    )


PG_APPEND_ONLY_FN_DDL = """
CREATE OR REPLACE FUNCTION kalos_reject_append_only()
RETURNS TRIGGER AS $$
BEGIN
    RAISE EXCEPTION '% is append-only: % is rejected', TG_TABLE_NAME, TG_OP;
END;
$$ LANGUAGE plpgsql
""".strip()

PG_SCHEMA_STATEMENTS: tuple[str, ...] = (
    PG_APPEND_ONLY_FN_DDL,
    """
    CREATE TABLE IF NOT EXISTS schema_migrations (
        version INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        applied_at DOUBLE PRECISION NOT NULL
    )
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS campaigns (
        id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        name TEXT NOT NULL,
        state TEXT,
        generation TEXT,
        created_by TEXT,
        created_at DOUBLE PRECISION NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        archived_at DOUBLE PRECISION,
        UNIQUE (id, tenant)
    )
    """.strip(),
    "CREATE INDEX IF NOT EXISTS campaigns_tenant_idx ON campaigns (tenant, updated_at)",
    """
    CREATE TABLE IF NOT EXISTS analyses (
        campaign_id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        state TEXT NOT NULL,
        dataset TEXT,
        campaign_generation TEXT,
        updated_at DOUBLE PRECISION NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS tenant_defaults (
        tenant TEXT PRIMARY KEY,
        campaign_id TEXT NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        ts DOUBLE PRECISION NOT NULL,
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
    """.strip(),
    "CREATE INDEX IF NOT EXISTS audit_log_tenant_ts_idx ON audit_log (tenant, ts)",
    _append_only_pg_trigger("audit_log"),
    f"""
    CREATE TABLE IF NOT EXISTS jobs (
        id TEXT PRIMARY KEY,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ({", ".join(repr(k) for k in JOB_KINDS)})),
        state TEXT NOT NULL CHECK (state IN ({", ".join(repr(s) for s in JOB_STATES)})),
        created_at DOUBLE PRECISION NOT NULL,
        started_at DOUBLE PRECISION,
        finished_at DOUBLE PRECISION,
        updated_at DOUBLE PRECISION NOT NULL,
        progress DOUBLE PRECISION NOT NULL DEFAULT 0 CHECK (progress >= 0 AND progress <= 1),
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
        input_purged_at DOUBLE PRECISION,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    "CREATE INDEX IF NOT EXISTS jobs_tenant_campaign_idx ON jobs (tenant, campaign_id, created_at)",
    "CREATE INDEX IF NOT EXISTS jobs_state_idx ON jobs (state, created_at)",
    """
    CREATE TABLE IF NOT EXISTS run_results (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        version INTEGER NOT NULL CHECK (version >= 1),
        value DOUBLE PRECISION NOT NULL,
        previous_value DOUBLE PRECISION,
        reason TEXT,
        actor TEXT,
        auth_method TEXT,
        recorded_at DOUBLE PRECISION NOT NULL,
        UNIQUE (campaign_id, tenant, run_id, version),
        CHECK (version = 1 OR (reason IS NOT NULL AND length(trim(reason)) > 0)),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    _append_only_pg_trigger("run_results"),
    """
    CREATE TABLE IF NOT EXISTS campaign_settings (
        campaign_id TEXT NOT NULL,
        tenant TEXT NOT NULL,
        kind TEXT NOT NULL CHECK (kind IN ('setup', 'stages')),
        value TEXT NOT NULL,
        updated_at DOUBLE PRECISION NOT NULL,
        updated_by TEXT,
        PRIMARY KEY (campaign_id, tenant, kind),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS gate_decisions (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        gate TEXT NOT NULL,
        decision TEXT NOT NULL CHECK (decision IN ('go', 'no_go', 'pending')),
        note TEXT NOT NULL CHECK (length(trim(note)) > 0),
        evidence TEXT,
        decided_by TEXT,
        auth_method TEXT,
        decided_at DOUBLE PRECISION NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    "CREATE INDEX IF NOT EXISTS gate_decisions_campaign_idx ON gate_decisions (tenant, campaign_id, gate, id)",
    _append_only_pg_trigger("gate_decisions"),
    """
    CREATE TABLE IF NOT EXISTS campaign_clones (
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        label TEXT NOT NULL CHECK (length(label) BETWEEN 1 AND 64),
        fields TEXT NOT NULL,
        status TEXT NOT NULL CHECK (status IN ('lead', 'backup', 'retired', 'candidate')),
        updated_at DOUBLE PRECISION NOT NULL,
        updated_by TEXT,
        PRIMARY KEY (tenant, campaign_id, label),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    """
    CREATE TABLE IF NOT EXISTS clone_titer_history (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        label TEXT NOT NULL,
        recorded_at DOUBLE PRECISION NOT NULL,
        measured_on TEXT,
        basis TEXT NOT NULL CHECK (basis IN ('harvest_titer', 'qP', 'space_time_yield')),
        value DOUBLE PRECISION NOT NULL,
        unit TEXT NOT NULL,
        scale_label TEXT,
        age_kind TEXT CHECK (age_kind IN ('passage', 'generation', 'pdl')),
        age_value DOUBLE PRECISION,
        source_note TEXT,
        actor TEXT,
        previous_id BIGINT,
        reason TEXT,
        CHECK (previous_id IS NULL OR (reason IS NOT NULL AND length(trim(reason)) > 0)),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    "CREATE INDEX IF NOT EXISTS clone_titer_history_label_idx ON clone_titer_history (tenant, campaign_id, label, id)",
    _append_only_pg_trigger("clone_titer_history"),
    """
    CREATE TABLE IF NOT EXISTS analysis_snapshots (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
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
        created_at DOUBLE PRECISION NOT NULL,
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    "CREATE INDEX IF NOT EXISTS analysis_snapshots_campaign_idx ON analysis_snapshots (tenant, campaign_id, id)",
    _append_only_pg_trigger("analysis_snapshots"),
    """
    CREATE TABLE IF NOT EXISTS run_predictions (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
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
        pred DOUBLE PRECISION,
        std DOUBLE PRECISION,
        lo_90 DOUBLE PRECISION,
        hi_90 DOUBLE PRECISION,
        method_90 TEXT,
        basis_90 TEXT,
        caveat_code_90 TEXT,
        caveat_90 TEXT,
        lo_95 DOUBLE PRECISION,
        hi_95 DOUBLE PRECISION,
        method_95 TEXT,
        basis_95 TEXT,
        caveat_code_95 TEXT,
        caveat_95 TEXT,
        band_lo DOUBLE PRECISION,
        band_hi DOUBLE PRECISION,
        band_coverage DOUBLE PRECISION,
        band_method TEXT,
        band_basis TEXT,
        band_caveat_code TEXT,
        band_caveat TEXT,
        model_version TEXT,
        provenance_sha256 TEXT,
        analysis_generation TEXT,
        proposal_index INTEGER,
        analysis_sha256 TEXT,
        analysis_snapshot_id BIGINT,
        recorded_at DOUBLE PRECISION NOT NULL,
        UNIQUE (tenant, campaign_id, run_id),
        CHECK (available = 0 OR pred IS NOT NULL),
        CHECK (available = 1 OR length(trim(coalesce(unavailable_reason, ''))) > 0),
        CHECK ((lo_90 IS NULL) = (hi_90 IS NULL) AND (lo_95 IS NULL) = (hi_95 IS NULL)),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    "CREATE INDEX IF NOT EXISTS run_predictions_campaign_idx ON run_predictions (tenant, campaign_id, round, id)",
    _append_only_pg_trigger("run_predictions"),
    """
    CREATE TABLE IF NOT EXISTS run_folds (
        id BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY,
        tenant TEXT NOT NULL,
        campaign_id TEXT NOT NULL,
        run_id TEXT NOT NULL,
        round_started INTEGER,
        folded_in_round INTEGER NOT NULL,
        result_version INTEGER,
        value DOUBLE PRECISION NOT NULL,
        measured_at DOUBLE PRECISION,
        analysis_snapshot_id BIGINT,
        folded_at DOUBLE PRECISION NOT NULL,
        UNIQUE (tenant, campaign_id, run_id),
        FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns (id, tenant)
    )
    """.strip(),
    _append_only_pg_trigger("run_folds"),
)

PG_SCHEMA_DDL = ";\n\n".join(PG_SCHEMA_STATEMENTS)


class PostgresCampaignRepo:
    """Stateless PostgreSQL (`%s` paramstyle) query functions matching `campaign_repo`."""

    @staticmethod
    def default_campaign_id(cur: Any, tenant: str) -> str | None:
        cur.execute("SELECT campaign_id FROM tenant_defaults WHERE tenant = %s", (tenant,))
        row = cur.fetchone()
        return str(row[0]) if row is not None else None

    @staticmethod
    def fetch_campaign_row(cur: Any, tenant: str, campaign_id: str) -> CampaignRow | None:
        cur.execute(
            f"SELECT {_ROW_COLUMNS} FROM campaigns WHERE id = %s AND tenant = %s",  # noqa: S608
            (campaign_id, tenant),
        )
        row = cur.fetchone()
        return CampaignRow(row) if row is not None else None

    @staticmethod
    def insert_campaign_row(
        cur: Any,
        tenant: str,
        name: str,
        created_by: str | None,
        *,
        make_default: bool,
        now: float,
    ) -> str:
        cid = "cmp_" + uuid.uuid4().hex
        cur.execute(
            "INSERT INTO campaigns (id, tenant, name, state, generation, created_by, "
            "created_at, updated_at, archived_at) VALUES (%s, %s, %s, NULL, NULL, %s, %s, %s, NULL)",
            (cid, tenant, name, created_by, now, now),
        )
        if make_default:
            cur.execute(
                "INSERT INTO tenant_defaults (tenant, campaign_id) VALUES (%s, %s) "
                "ON CONFLICT (tenant) DO UPDATE SET campaign_id = EXCLUDED.campaign_id "
                "WHERE tenant_defaults.tenant = EXCLUDED.tenant",
                (tenant, cid),
            )
        return cid

    @staticmethod
    def list_campaign_rows(cur: Any, tenant: str, *, include_archived: bool) -> list[tuple[Any, ...]]:
        sql = f"SELECT {_ROW_COLUMNS} FROM campaigns WHERE tenant = %s"  # noqa: S608
        if not include_archived:
            sql += " AND archived_at IS NULL"
        sql += " ORDER BY updated_at DESC, id"
        cur.execute(sql, (tenant,))
        return list(cur.fetchall())

    @staticmethod
    def cas_write_campaign_state(
        cur: Any,
        tenant: str,
        campaign_id: str,
        state_json: str,
        expected_generation: str | None,
        new_generation: str,
        now: float,
    ) -> int:
        cur.execute(
            "UPDATE campaigns SET state = %s, generation = %s, updated_at = %s "
            "WHERE id = %s AND tenant = %s AND archived_at IS NULL "
            "AND generation IS NOT DISTINCT FROM %s",
            (state_json, new_generation, now, campaign_id, tenant, expected_generation),
        )
        return int(cur.rowcount)

    @staticmethod
    def archive_campaign_row(cur: Any, tenant: str, campaign_id: str, now: float) -> None:
        cur.execute(
            "UPDATE campaigns SET archived_at = %s "
            "WHERE id = %s AND tenant = %s AND archived_at IS NULL",
            (now, campaign_id, tenant),
        )

    @staticmethod
    def clear_tenant_default(cur: Any, tenant: str, campaign_id: str) -> None:
        cur.execute(
            "DELETE FROM tenant_defaults WHERE tenant = %s AND campaign_id = %s",
            (tenant, campaign_id),
        )

    @staticmethod
    def clear_campaign_archived(cur: Any, tenant: str, campaign_id: str, now: float) -> None:
        cur.execute(
            "UPDATE campaigns SET archived_at = NULL, updated_at = %s "
            "WHERE id = %s AND tenant = %s",
            (now, campaign_id, tenant),
        )

    @staticmethod
    def update_campaign_name(
        cur: Any, tenant: str, campaign_id: str, name: str, now: float
    ) -> None:
        cur.execute(
            "UPDATE campaigns SET name = %s, updated_at = %s "
            "WHERE id = %s AND tenant = %s AND archived_at IS NULL",
            (name, now, campaign_id, tenant),
        )

    @staticmethod
    def upsert_analysis_row(
        cur: Any,
        tenant: str,
        campaign_id: str,
        blob: str,
        dataset: str | None,
        campaign_generation: str | None,
        now: float,
    ) -> None:
        cur.execute(
            "INSERT INTO analyses (campaign_id, tenant, state, dataset, campaign_generation, updated_at) "
            "VALUES (%s, %s, %s, %s, %s, %s) "
            "ON CONFLICT (campaign_id) DO UPDATE SET state = EXCLUDED.state, "
            "dataset = EXCLUDED.dataset, campaign_generation = EXCLUDED.campaign_generation, "
            "updated_at = EXCLUDED.updated_at WHERE analyses.tenant = EXCLUDED.tenant",
            (campaign_id, tenant, blob, dataset, campaign_generation, now),
        )

    @staticmethod
    def insert_analysis_snapshot(
        cur: Any,
        *,
        tenant: str,
        campaign_id: str,
        blob: str,
        kind: str,
        round_: int | None,
        campaign_generation: str | None,
        dataset: str | None,
        analysis_sha256: str,
        provenance_sha256: str | None,
        input_sha256: str | None,
        engine_version: str | None,
        n_rows: int | None,
        n_proposals: int | None,
        created_at: float,
    ) -> int:
        cur.execute(
            "INSERT INTO analysis_snapshots (tenant, campaign_id, round, kind, campaign_generation, "
            "analysis_sha256, provenance_sha256, input_sha256, engine_version, dataset, n_rows, "
            "n_proposals, analysis_bytes, analysis, created_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
            (
                tenant,
                campaign_id,
                round_,
                kind,
                campaign_generation,
                analysis_sha256,
                provenance_sha256,
                input_sha256,
                engine_version,
                dataset[:256] if isinstance(dataset, str) else None,
                n_rows,
                n_proposals,
                len(blob.encode("utf-8")),
                blob,
                created_at,
            ),
        )
        row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def fetch_analysis_blob(cur: Any, tenant: str, campaign_id: str) -> str | None:
        cur.execute(
            "SELECT state FROM analyses WHERE campaign_id = %s AND tenant = %s",
            (campaign_id, tenant),
        )
        row = cur.fetchone()
        return str(row[0]) if row is not None else None

    @staticmethod
    def count_run_results(cur: Any, tenant: str, campaign_id: str, run_id: str) -> int:
        cur.execute(
            "SELECT COUNT(*) FROM run_results WHERE tenant = %s AND campaign_id = %s AND run_id = %s",
            (tenant, campaign_id, run_id),
        )
        row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def insert_run_result_row(
        cur: Any,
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
    ) -> int:
        cur.execute(
            "INSERT INTO run_results (tenant, campaign_id, run_id, version, value, "
            "previous_value, reason, actor, auth_method, recorded_at) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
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
        row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def fetch_run_result_history(
        cur: Any, tenant: str, campaign_id: str, run_id: str
    ) -> list[dict[str, Any]]:
        cols = ("version", "value", "previous_value", "reason", "actor", "auth_method", "recorded_at")
        cur.execute(
            f"SELECT {', '.join(cols)} FROM run_results "  # noqa: S608
            "WHERE tenant = %s AND campaign_id = %s AND run_id = %s ORDER BY version",
            (tenant, campaign_id, run_id),
        )
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    @staticmethod
    def insert_audit_row(
        cur: Any,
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
    ) -> int:
        c_subject = _clip(subject)
        c_auth_method = _clip(auth_method)
        c_action = _clip(action, 64)
        c_campaign_id = _clip(campaign_id, 64)
        c_job_id = _clip(job_id, 64)
        c_outcome = _clip(outcome, 64)
        c_request_id = _clip(request_id, 128)

        lock_key = _tenant_audit_lock_key(tenant)
        cur.execute("SELECT pg_advisory_xact_lock(%s)", (lock_key,))
        cur.execute(
            "SELECT detail FROM audit_log WHERE tenant = %s ORDER BY id DESC LIMIT 1 FOR UPDATE",
            (tenant,),
        )
        prev_row = cur.fetchone()
        prev_hash = _extract_chain_hash(prev_row[0]) if prev_row is not None else GENESIS_HASH

        raw_detail, parsed_dict = _canonical_detail_for_hash(detail)
        payload = _audit_hash_payload(
            ts=now,
            tenant=tenant,
            subject=c_subject,
            auth_method=c_auth_method,
            action=c_action,
            campaign_id=c_campaign_id,
            job_id=c_job_id,
            outcome=c_outcome,
            request_id=c_request_id,
            detail=raw_detail,
        )
        entry_hash = compute_entry_hash(payload, prev_hash)
        stored_detail = _encode_chained_detail(parsed_dict, raw_detail, prev_hash, entry_hash)

        cur.execute(
            "INSERT INTO audit_log (ts, tenant, subject, auth_method, action, campaign_id, "
            "job_id, outcome, request_id, detail) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s) "
            "RETURNING id",
            (
                now,
                tenant,
                c_subject,
                c_auth_method,
                c_action,
                c_campaign_id,
                c_job_id,
                c_outcome,
                c_request_id,
                stored_detail,
            ),
        )
        row = cur.fetchone()
        return int(row[0]) if row is not None else 0

    @staticmethod
    def fetch_audit_entries(cur: Any, tenant: str, limit: int) -> list[dict[str, Any]]:
        cols = tuple(_AUDIT_COLUMNS.split(", "))
        cur.execute(
            f"SELECT {_AUDIT_COLUMNS} FROM audit_log WHERE tenant = %s "  # noqa: S608
            "ORDER BY id DESC LIMIT %s",
            (tenant, max(1, min(int(limit), 1000))),
        )
        out: list[dict[str, Any]] = []
        for r in cur.fetchall():
            entry = dict(zip(cols, r))
            entry["detail"] = _decode_chained_detail(entry.get("detail"))[0]
            out.append(entry)
        return out

    @staticmethod
    def ping_schema_migrations(cur: Any) -> None:
        cur.execute("SELECT MAX(version) FROM schema_migrations")
        cur.fetchall()


class PostgresCampaignStore:
    """PostgreSQL campaign store backed by a DBAPI-2 connection factory."""

    def __init__(
        self,
        connect_fn: Callable[[], Any],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._connect_fn = connect_fn
        self._clock = clock

    @contextmanager
    def _txn(self, *, write: bool = True) -> Iterator[Any]:
        conn = self._connect_fn()
        try:
            cur = conn.cursor()
            try:
                yield cur
            finally:
                close_cur = getattr(cur, "close", None)
                if callable(close_cur):
                    close_cur()
            if write:
                conn.commit()
            else:
                rollback = getattr(conn, "rollback", None)
                if callable(rollback):
                    rollback()
        except BaseException:
            rollback = getattr(conn, "rollback", None)
            if callable(rollback):
                rollback()
            raise
        finally:
            close_conn = getattr(conn, "close", None)
            if callable(close_conn):
                close_conn()

    @contextmanager
    def _conn_ctx(self) -> Iterator[Any]:
        conn = self._connect_fn()
        try:
            yield conn
        finally:
            close_conn = getattr(conn, "close", None)
            if callable(close_conn):
                close_conn()

    def ensure_schema(self) -> None:
        """Apply PostgreSQL v8 DDL and record `SCHEMA_VERSION` idempotently."""
        now = float(self._clock())
        with self._txn(write=True) as cur:
            for stmt in PG_SCHEMA_STATEMENTS:
                cur.execute(stmt)
            cur.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) "
                "VALUES (%s, %s, %s) ON CONFLICT (version) DO NOTHING",
                (SCHEMA_VERSION, "postgres_parity_v8", now),
            )

    def ping(self) -> None:
        with self._txn(write=False) as cur:
            PostgresCampaignRepo.ping_schema_migrations(cur)

    @staticmethod
    def _check(tenant: str, campaign_id: str | None) -> None:
        validate_tenant_id(tenant)
        if campaign_id is not None:
            _validate_campaign_id(campaign_id)

    def create_campaign(
        self,
        *,
        tenant: str,
        name: str,
        created_by: str | None = None,
        make_default: bool = False,
    ) -> dict[str, Any]:
        validate_tenant_id(tenant)
        if not isinstance(name, str) or not name.strip():
            raise PostgresStoreError("campaign name must be a non-empty string")
        clean_name = name.strip()[:MAX_CAMPAIGN_NAME_CHARS]
        now = float(self._clock())
        with self._txn(write=True) as cur:
            cid = PostgresCampaignRepo.insert_campaign_row(
                cur, tenant, clean_name, _clip(created_by), make_default=make_default, now=now
            )
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, cid)
            assert row is not None
            is_def = PostgresCampaignRepo.default_campaign_id(cur, tenant) == cid
            return row.info(is_default=is_def)

    def campaign_info(self, *, tenant: str, campaign_id: str) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            is_def = PostgresCampaignRepo.default_campaign_id(cur, tenant) == row.id
            return row.info(is_default=is_def)

    def list_campaigns(
        self, *, tenant: str, include_archived: bool = False
    ) -> list[dict[str, Any]]:
        validate_tenant_id(tenant)
        with self._txn(write=False) as cur:
            default_id = PostgresCampaignRepo.default_campaign_id(cur, tenant)
            rows = PostgresCampaignRepo.list_campaign_rows(
                cur, tenant, include_archived=include_archived
            )
            return [CampaignRow(r).info(is_default=r[0] == default_id) for r in rows]

    def get(self, *, tenant: str, campaign_id: str) -> dict[str, Any] | None:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            return row.state()

    def seed(
        self,
        *,
        tenant: str,
        campaign_id: str,
        target: str,
        features: list[str],
        base_rows: list[dict[str, Any]],
        analysis: dict[str, Any] | None = None,
        dataset: str | None = None,
        expected_generation: str | None = None,
    ) -> str:
        self._check(tenant, campaign_id)
        now = float(self._clock())
        new_generation = uuid.uuid4().hex
        state = {
            "target": target,
            "features": list(features),
            "base_rows": base_rows,
            "pending": [],
            "round": 0,
            "seed_id": uuid.uuid4().hex,
            "history": [{"round": 0, "n_base": len(base_rows)}],
            "updated_at": now,
            "generation": new_generation,
        }
        with self._txn(write=True) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            if row.archived_at is not None:
                raise PostgresCampaignArchived()
            exp = row.generation if expected_generation is None else expected_generation
            updated = PostgresCampaignRepo.cas_write_campaign_state(
                cur, tenant, campaign_id, json.dumps(state), exp, new_generation, now
            )
            if updated != 1:
                raise PostgresCampaignConflict(
                    "the campaign changed during this operation; nothing was written"
                )
            if analysis is not None:
                blob = json.dumps({
                    **analysis,
                    "dataset": dataset or "uploaded dataset",
                    "updated": now,
                    "campaign_generation": new_generation,
                })
                PostgresCampaignRepo.upsert_analysis_row(
                    cur, tenant, campaign_id, blob, dataset, new_generation, now
                )
                PostgresCampaignRepo.insert_analysis_snapshot(
                    cur,
                    tenant=tenant,
                    campaign_id=campaign_id,
                    blob=blob,
                    kind="upload",
                    round_=0,
                    campaign_generation=new_generation,
                    dataset=dataset,
                    analysis_sha256=hashlib.sha256(blob.encode("utf-8")).hexdigest(),
                    provenance_sha256=None,
                    input_sha256=None,
                    engine_version=analysis.get("engine_version"),
                    n_rows=len(base_rows),
                    n_proposals=len(analysis.get("proposals") or []),
                    created_at=now,
                )
        return new_generation

    def archive_campaign(self, *, tenant: str, campaign_id: str) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        now = float(self._clock())
        with self._txn(write=True) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            if row.archived_at is None:
                PostgresCampaignRepo.archive_campaign_row(cur, tenant, campaign_id, now)
                PostgresCampaignRepo.clear_tenant_default(cur, tenant, campaign_id)
            updated = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            assert updated is not None
            return updated.info(is_default=False)

    def load_analysis(self, *, tenant: str, campaign_id: str) -> dict[str, Any] | None:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            blob = PostgresCampaignRepo.fetch_analysis_blob(cur, tenant, campaign_id)
        if blob is None:
            return None
        try:
            data = json.loads(blob)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def record_result(
        self,
        *,
        tenant: str,
        campaign_id: str,
        run_id: str,
        value: float,
        previous_value: float | None = None,
        reason: str | None = None,
        actor: str | None = None,
        auth_method: str | None = None,
    ) -> int:
        self._check(tenant, campaign_id)
        clean_reason = reason.strip()[:MAX_RESULT_REASON_CHARS] if isinstance(reason, str) else None
        now = float(self._clock())
        with self._txn(write=True) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            if row.archived_at is not None:
                raise PostgresCampaignArchived()
            version = PostgresCampaignRepo.count_run_results(cur, tenant, campaign_id, run_id) + 1
            if version > 1 and not clean_reason:
                raise PostgresReasonRequired("a correction to a recorded result needs a reason")
            row_id = PostgresCampaignRepo.insert_run_result_row(
                cur,
                tenant=tenant,
                campaign_id=campaign_id,
                run_id=run_id,
                version=version,
                value=float(value),
                previous_value=previous_value,
                reason=clean_reason,
                actor=_clip(actor),
                auth_method=_clip(auth_method),
                recorded_at=now,
            )
            detail = json.dumps(
                {
                    "run_id": run_id,
                    "version": version,
                    "old_value": previous_value,
                    "new_value": float(value),
                    "reason": clean_reason,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            PostgresCampaignRepo.insert_audit_row(
                cur,
                tenant=tenant,
                action="campaign.result",
                outcome="ok",
                subject=actor,
                auth_method=auth_method,
                campaign_id=campaign_id,
                job_id=None,
                request_id=None,
                detail=detail,
                now=now,
            )
            return row_id

    def result_history(self, *, tenant: str, campaign_id: str, run_id: str) -> list[dict[str, Any]]:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            return PostgresCampaignRepo.fetch_run_result_history(cur, tenant, campaign_id, run_id)

    def get_setting(self, *, tenant: str, campaign_id: str, kind: str) -> dict[str, Any] | None:
        if kind not in ("setup", "stages"):
            raise ValueError("unknown settings kind")
        self._check(tenant, campaign_id)
        with self._txn(write=False) as cur:
            if PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id) is None:
                raise PostgresCampaignNotFound()
            cur.execute(
                "SELECT value, updated_at, updated_by FROM campaign_settings "
                "WHERE campaign_id = %s AND tenant = %s AND kind = %s",
                (campaign_id, tenant, kind),
            )
            row = cur.fetchone()
        if row is None:
            return None
        try:
            parsed = json.loads(row[0])
        except ValueError:
            return None
        return {"value": parsed, "updated_at": row[1], "updated_by": row[2]}

    def put_setting(
        self,
        *,
        tenant: str,
        campaign_id: str,
        kind: str,
        value: dict[str, Any],
        updated_by: str | None,
        auth_method: str | None = None,
    ) -> dict[str, Any]:
        if kind not in ("setup", "stages"):
            raise ValueError("unknown settings kind")
        self._check(tenant, campaign_id)
        blob = _canonical_setting_json(value)
        if len(blob) > MAX_SETTING_JSON_CHARS:
            raise PostgresStoreError(f"settings document exceeds {MAX_SETTING_JSON_CHARS} characters")
        now = float(self._clock())
        who = updated_by[:256] if isinstance(updated_by, str) else None
        with self._txn(write=True) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            if row.archived_at is not None:
                raise PostgresCampaignArchived()
            cur.execute(
                "SELECT value FROM campaign_settings WHERE campaign_id = %s AND tenant = %s AND kind = %s",
                (campaign_id, tenant, kind),
            )
            prev_row = cur.fetchone()
            prev_sha: str | None = None
            if prev_row is not None and isinstance(prev_row[0], str):
                try:
                    prev_obj = json.loads(prev_row[0])
                    prev_canon = _canonical_setting_json(prev_obj) if isinstance(prev_obj, Mapping) else prev_row[0]
                except ValueError:
                    prev_canon = prev_row[0]
                prev_sha = hashlib.sha256(prev_canon.encode("utf-8")).hexdigest()
            new_sha = hashlib.sha256(blob.encode("utf-8")).hexdigest()
            cur.execute(
                "INSERT INTO campaign_settings (campaign_id, tenant, kind, value, updated_at, updated_by) "
                "VALUES (%s, %s, %s, %s, %s, %s) "
                "ON CONFLICT (campaign_id, tenant, kind) DO UPDATE SET "
                "value = EXCLUDED.value, updated_at = EXCLUDED.updated_at, "
                "updated_by = EXCLUDED.updated_by WHERE campaign_settings.tenant = EXCLUDED.tenant",
                (campaign_id, tenant, kind, blob, now, who),
            )
            delta_detail = json.dumps(
                {
                    "kind": kind,
                    "operation": "create" if prev_sha is None else "update",
                    "old_sha256": prev_sha,
                    "new_sha256": new_sha,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            PostgresCampaignRepo.insert_audit_row(
                cur,
                tenant=tenant,
                action=f"campaign.{kind}.delta",
                outcome="ok",
                subject=updated_by,
                auth_method=auth_method,
                campaign_id=campaign_id,
                job_id=None,
                request_id=None,
                detail=delta_detail,
                now=now,
            )
        return {"value": value, "updated_at": now, "updated_by": who}

    def record_audit(
        self,
        *,
        tenant: str,
        action: str,
        outcome: str,
        subject: str | None = None,
        auth_method: str | None = None,
        campaign_id: str | None = None,
        job_id: str | None = None,
        request_id: str | None = None,
        detail: str | None = None,
    ) -> int:
        validate_tenant_id(tenant)
        now = float(self._clock())
        with self._txn(write=True) as cur:
            return PostgresCampaignRepo.insert_audit_row(
                cur,
                tenant=tenant,
                action=action,
                outcome=outcome,
                subject=subject,
                auth_method=auth_method,
                campaign_id=campaign_id,
                job_id=job_id,
                request_id=request_id,
                detail=detail,
                now=now,
            )

    def audit_entries(self, *, tenant: str, limit: int = 100) -> list[dict[str, Any]]:
        validate_tenant_id(tenant)
        with self._txn(write=False) as cur:
            return PostgresCampaignRepo.fetch_audit_entries(cur, tenant, limit)

    def verify_audit_chain(
        self, *, tenant: str, campaign_id: str | None = None
    ) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        with self._conn_ctx() as conn:
            return verify_tenant_audit_chain_details(conn, tenant, campaign_id=campaign_id)

    def record_gate_decision(
        self,
        *,
        tenant: str,
        campaign_id: str,
        gate: str,
        decision: str,
        note: str,
        evidence: list[Mapping[str, Any]] | None = None,
        decided_by: str | None = None,
        auth_method: str | None = None,
        override: bool = False,
        override_reason: str | None = None,
    ) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        if decision not in _GATE_DECISIONS:
            raise PostgresGateValidationError(
                "invalid_decision", f"decision must be one of {_GATE_DECISIONS}"
            )
        clean_note = _check_gate_text(
            note, field_name="note", empty_code="note_required", invalid_code="invalid_note"
        )
        clean_override_reason = (
            _check_gate_text(
                override_reason,
                field_name="override_reason",
                empty_code="override_reason_required",
                invalid_code="invalid_override_reason",
            )
            if override
            else None
        )
        ev_items = list(evidence or [])
        now = float(self._clock())
        who = _clip(decided_by, 256)
        method = _clip(auth_method, 64)
        ack_blockers: list[str] = []
        with self._txn(write=True) as cur:
            row = PostgresCampaignRepo.fetch_campaign_row(cur, tenant, campaign_id)
            if row is None:
                raise PostgresCampaignNotFound()
            if row.archived_at is not None:
                raise PostgresCampaignArchived()

            cur.execute(
                "SELECT value FROM campaign_settings WHERE campaign_id = %s AND tenant = %s AND kind = %s",
                (campaign_id, tenant, "stages"),
            )
            st_row = cur.fetchone()
            stages_list: list[dict[str, Any]] = list(_PG_DEFAULT_STAGES)
            if st_row is not None and isinstance(st_row[0], str):
                try:
                    parsed_st = json.loads(st_row[0])
                    if isinstance(parsed_st, Mapping) and isinstance(parsed_st.get("stages"), list):
                        stages_list = [s for s in parsed_st["stages"] if isinstance(s, dict) and s.get("key")]
                except ValueError:
                    pass
            stage_by_key = {str(s["key"]): s for s in stages_list}
            if gate not in stage_by_key:
                raise PostgresGateNotFound(f"unknown gate: {gate}")

            cur.execute(
                "SELECT COUNT(*) FROM gate_decisions WHERE tenant = %s AND campaign_id = %s",
                (tenant, campaign_id),
            )
            cnt_row = cur.fetchone()
            existing_count = int(cnt_row[0]) if cnt_row is not None else 0
            if existing_count >= _MAX_DECISIONS_PER_CAMPAIGN:
                raise PostgresDecisionLimitReached(
                    f"campaign has reached the limit of {_MAX_DECISIONS_PER_CAMPAIGN} gate decisions"
                )

            if decision == "go":
                cur.execute(
                    "SELECT state FROM analyses WHERE campaign_id = %s AND tenant = %s",
                    (campaign_id, tenant),
                )
                an_row = cur.fetchone()
                analysis_doc: dict[str, Any] | None = None
                if an_row is not None and isinstance(an_row[0], str):
                    try:
                        parsed_an = json.loads(an_row[0])
                        if isinstance(parsed_an, dict):
                            analysis_doc = parsed_an
                    except ValueError:
                        analysis_doc = None
                cur.execute(
                    "SELECT id, label, basis, value, unit, age_kind, age_value, previous_id, scale_label "
                    "FROM clone_titer_history WHERE tenant = %s AND campaign_id = %s ORDER BY id ASC",
                    (tenant, campaign_id),
                )
                titer_rows = list(cur.fetchall() or [])
                blockers, div_flags = _evaluate_pg_gate_blockers(
                    analysis_doc,
                    stage=stage_by_key[gate],
                    state=row.state(),
                    titer_history=titer_rows,
                )
                critical_blockers = [b for b in blockers if b.get("severity") == "critical"]
                if critical_blockers and not override:
                    raise PostgresGateBlockedError(
                        gate=gate,
                        blockers=critical_blockers,
                        divergence_flags=div_flags,
                    )
                if override:
                    ack_blockers = [str(b["code"]) for b in critical_blockers if b.get("code")]

            if override:
                ev_json = json.dumps(
                    {
                        "items": ev_items,
                        "override": True,
                        "override_reason": clean_override_reason,
                        "acknowledged_blockers": ack_blockers,
                    },
                    sort_keys=True,
                    separators=(",", ":"),
                    allow_nan=False,
                )
            else:
                ev_json = json.dumps(ev_items, sort_keys=True, separators=(",", ":"), allow_nan=False)

            cur.execute(
                "INSERT INTO gate_decisions (tenant, campaign_id, gate, decision, note, evidence, "
                "decided_by, auth_method, decided_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id",
                (tenant, campaign_id, gate, decision, clean_note, ev_json, who, method, now),
            )
            row_id = int(cur.fetchone()[0])
            detail = (
                f"gate={gate};decision={decision};evidence={len(ev_items)};"
                f"override={1 if override else 0};id={row_id}"
            )
            if ack_blockers:
                detail += f";ack={','.join(ack_blockers)}"
            PostgresCampaignRepo.insert_audit_row(
                cur,
                tenant=tenant,
                action="campaign.gate.decide",
                outcome="ok",
                subject=decided_by,
                auth_method=auth_method,
                campaign_id=campaign_id,
                job_id=None,
                request_id=None,
                detail=detail,
                now=now,
            )
        return {
            "id": row_id,
            "gate": gate,
            "decision": decision,
            "note": clean_note,
            "evidence_linked": ev_items,
            "override": bool(override),
            "override_reason": clean_override_reason,
            "acknowledged_blockers": ack_blockers,
            "decided_by": who,
            "auth_method": method,
            "decided_at": now,
            "basis": "recorded",
        }


def create_campaign_store_from_env(
    conn_factory: Callable[[], Any] | None = None,
    *,
    dsn: str | None = None,
    clock: Callable[[], float] = time.time,
) -> PostgresCampaignStore | None:
    """Return `PostgresCampaignStore` when `KALOS_DB_BACKEND=postgres`, else `None` (SQLite default)."""
    backend = os.environ.get("KALOS_DB_BACKEND", "sqlite").strip().lower() or "sqlite"
    if backend == "sqlite":
        return None
    if backend != "postgres":
        raise ValueError(f"unsupported KALOS_DB_BACKEND={backend!r}; expected 'sqlite' or 'postgres'")
    factory = conn_factory
    if factory is None:
        pg_dsn = (dsn or os.environ.get("KALOS_PG_DSN", "") or os.environ.get("DATABASE_URL", "")).strip()
        if not pg_dsn:
            raise ValueError(
                "conn_factory or KALOS_PG_DSN/DATABASE_URL must be provided when KALOS_DB_BACKEND=postgres"
            )

        def _connect() -> Any:
            try:
                import psycopg  # type: ignore[import-not-found]

                return psycopg.connect(pg_dsn)
            except ImportError:
                import psycopg2  # type: ignore[import-not-found]

                return psycopg2.connect(pg_dsn)

        factory = _connect
    return PostgresCampaignStore(factory, clock=clock)


__all__ = [
    "PG_APPEND_ONLY_FN_DDL",
    "PG_SCHEMA_DDL",
    "PG_SCHEMA_STATEMENTS",
    "PostgresCampaignArchived",
    "PostgresCampaignConflict",
    "PostgresCampaignNotFound",
    "PostgresCampaignRepo",
    "PostgresCampaignStore",
    "PostgresDecisionLimitReached",
    "PostgresGateBlockedError",
    "PostgresGateNotFound",
    "PostgresGateValidationError",
    "PostgresReasonRequired",
    "PostgresStoreError",
    "create_campaign_store_from_env",
]
