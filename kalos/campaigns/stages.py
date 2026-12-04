"""Per-campaign scale-up stage track and its go/no-go gate registry.

Two kinds of data, kept apart on purpose:

- STAGE DEFINITIONS (editable, `campaign_settings` kind ``stages``): an ordered
  list of stages, each with a volume range in liters, plus the RECORDED
  ``current_stage`` (what the team says it is working on; never computed). A
  campaign that never edited its stages reads `DEFAULT_STAGES`
  (``source: "default"``).
- GATE DECISIONS (append-only, `gate_decisions`): human go / no_go / pending
  decisions, each with a note and optional linked evidence ids. Every stage
  ends in a gate whose key is the stage key ("S1" = the gate at the end of
  S1). A gate's CURRENT decision is its newest row; older rows are history.
  The table rejects UPDATE and DELETE at the database level (schema v6).

Editing the stage definitions never touches recorded decisions: a gate whose
stage was removed or renamed keeps its history and is reported as an
"orphaned" gate (read-only; no new decision can be recorded against it until
a stage with that key exists again).

Every SQL statement here carries ``tenant = ?``, and the campaign is resolved
with ``WHERE id = ? AND tenant = ?`` first, so another tenant's campaign id
raises `CampaignNotFound` exactly like a missing one.
"""
from __future__ import annotations

import json
import math
import re
import time
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from kalos.campaigns.campaign import CampaignArchived, CampaignNotFound, CampaignStore
from kalos.campaigns.campaign_settings import get_setting
from kalos.storage import campaign_repo

STAGES_KIND = "stages"
STAGES_DOC_VERSION = 1

MIN_STAGES = 1
MAX_STAGES = 12
MAX_LABEL_CHARS = 80
MAX_NOMINAL_SCALES = 12
# 1,000,000 L (1,000 m3) is above any production bioreactor; larger is a typo.
MAX_VOLUME_L = 1_000_000.0
STAGE_KEY_PATTERN = re.compile(r"S?[A-Za-z0-9_-]{1,16}")

GATE_DECISIONS = ("go", "no_go", "pending")
MAX_NOTE_CHARS = 2000
MAX_EVIDENCE_ITEMS = 20
EVIDENCE_KINDS = ("analysis", "scale_readout", "job", "run")
EVIDENCE_ID_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}")
MAX_EVIDENCE_LABEL_CHARS = 120
# Bound on the append-only table per campaign, so one campaign cannot grow it
# without limit. Far above any real decision cadence.
MAX_DECISIONS_PER_CAMPAIGN = 1000
# `/gates` and `PUT /gates/{gate}` embed only the newest GATE_HISTORY_PREVIEW
# decisions of a gate; the rest is paged by `GET /gates/{gate}/history`.
GATE_HISTORY_PREVIEW = 20
HISTORY_DEFAULT_LIMIT = 50
HISTORY_MAX_LIMIT = 200
# Orphaned gates (decisions whose stage key was removed) listed in `/stages`
# and `/gates`: the ones with the most recent decisions, at most this many.
# Their full history stays readable via the history route.
MAX_ORPHANED_GATES_LISTED = 12

# REDESIGN_DIRECTION.md: Stage 1 HT media screen -> Stage 2 HT microbioreactor
# (100 uL to 3 mL) -> Stage 3 flask (50 to 250 mL) -> Stage 4 bench bioreactor
# (500 mL to 1 L) -> Stage 5 bioreactor (2 L, 10 L, 50 L) -> Stage 6 data
# package and handoff. Volumes in liters; null where the stage has no volume.
DEFAULT_STAGES: tuple[dict[str, Any], ...] = (
    {"key": "S1", "label": "HT media screen", "min_L": None, "max_L": None, "nominal_L": None},
    {"key": "S2", "label": "HT microbioreactor", "min_L": 0.0001, "max_L": 0.003, "nominal_L": None},
    {"key": "S3", "label": "Flask", "min_L": 0.05, "max_L": 0.25, "nominal_L": None},
    {"key": "S4", "label": "Bench bioreactor", "min_L": 0.5, "max_L": 1.0, "nominal_L": None},
    {"key": "S5", "label": "Bioreactor", "min_L": 2.0, "max_L": 50.0, "nominal_L": [2.0, 10.0, 50.0]},
    {"key": "S6", "label": "Data package and handoff", "min_L": None, "max_L": None, "nominal_L": None},
)

# Cc control, Cf format (bidi overrides U+202A-U+202E / U+2066-U+2069, zero
# width characters: text that displays differently from what it contains),
# Cs surrogates, Zl/Zp line/paragraph separators.
_LABEL_FORBIDDEN = {"Cc", "Cf", "Cs", "Zl", "Zp"}
# A note may span lines; every other control character is refused.
_NOTE_ALLOWED_CONTROL = {"\n", "\r", "\t"}


class StageValidationError(ValueError):
    """A stage document or gate decision failed validation. The message is
    authored here and never echoes caller input."""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


class GateNotFound(LookupError):
    """The gate key is not a stage in the campaign's current definitions."""


class DecisionLimitReached(RuntimeError):
    """The campaign already holds MAX_DECISIONS_PER_CAMPAIGN decisions."""


class GateBlockedError(RuntimeError):
    """A `go` decision was rejected because computed evidence carries
    unresolved critical Clone x Scale divergence or stage blockers without an
    explicit override."""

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


MAX_PASSAGE_DRIFT_DROP = 0.20
MAX_RELATIVE_DRIFT_SLOPE_BY_AGE_KIND: dict[str, float] = {
    "passage": -0.015,
    "pdl": -0.005,
    "generation": -0.005,
}


# --- validation --------------------------------------------------------------- #


def valid_stage_key(key: object) -> bool:
    return isinstance(key, str) and STAGE_KEY_PATTERN.fullmatch(key) is not None


def check_label(value: str, *, max_chars: int = MAX_LABEL_CHARS, what: str = "label") -> str:
    label = value.strip()
    if not 1 <= len(label) <= max_chars:
        raise StageValidationError("invalid_label", f"{what} must be 1-{max_chars} characters")
    if any(unicodedata.category(ch) in _LABEL_FORBIDDEN for ch in label):
        raise StageValidationError(
            "invalid_label", f"{what} must not contain control or format characters"
        )
    return label


def check_note(value: str) -> str:
    note = value.strip()
    if not note:
        raise StageValidationError("note_required", "a decision needs a non-empty note saying why")
    if len(note) > MAX_NOTE_CHARS:
        raise StageValidationError("invalid_note", f"note must be at most {MAX_NOTE_CHARS} characters")
    for ch in note:
        if ch in _NOTE_ALLOWED_CONTROL:
            continue
        if unicodedata.category(ch) in _LABEL_FORBIDDEN:
            raise StageValidationError(
                "invalid_note",
                "note must not contain control or format characters other than newline and tab",
            )
    return note


def check_override_reason(value: object) -> str:
    if not isinstance(value, str):
        raise StageValidationError(
            "override_reason_required",
            "an override requires a non-empty override_reason",
        )
    reason = value.strip()
    if not reason:
        raise StageValidationError(
            "override_reason_required",
            "an override requires a non-empty override_reason",
        )
    if len(reason) > MAX_NOTE_CHARS:
        raise StageValidationError(
            "invalid_override_reason",
            f"override_reason must be at most {MAX_NOTE_CHARS} characters",
        )
    for ch in reason:
        if ch in _NOTE_ALLOWED_CONTROL:
            continue
        if unicodedata.category(ch) in _LABEL_FORBIDDEN:
            raise StageValidationError(
                "invalid_override_reason",
                "override_reason must not contain control or format characters other than newline and tab",
            )
    return reason


def _volume(value: Any, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StageValidationError("invalid_volume", f"{where} must be a number or null")
    v = float(value)
    if not math.isfinite(v) or v <= 0 or v > MAX_VOLUME_L:
        raise StageValidationError(
            "invalid_volume", f"{where} must be a positive finite volume in liters, at most {MAX_VOLUME_L:g}"
        )
    return v


def validate_stages(stages: list[dict[str, Any]], current_stage: str | None) -> dict[str, Any]:
    """Validate and normalize a stage document. Returns the document to store:
    `{"version", "stages": [...], "current_stage"}`.

    Rules: 1..12 stages; unique keys matching `STAGE_KEY_PATTERN`; labels 1..80
    characters, no control characters; `min_L` and `max_L` both null or both
    positive finite with `min_L <= max_L`; `nominal_L` null or 1..12 ascending
    unique values inside `[min_L, max_L]` (requires a range); stages with a
    volume are ORDERED: each one's `min_L` and `max_L` are >= the previous
    volumed stage's (ranges may touch or overlap, they may not go backwards);
    `current_stage` null or one of the keys."""
    if not isinstance(stages, list) or not MIN_STAGES <= len(stages) <= MAX_STAGES:
        raise StageValidationError("invalid_stages", f"provide {MIN_STAGES}-{MAX_STAGES} stages")
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    prev: tuple[float, float] | None = None
    for i, raw in enumerate(stages):
        where = f"stages[{i}]"
        key = raw.get("key")
        if not valid_stage_key(key):
            raise StageValidationError(
                "invalid_stage_key", f"{where}.key must match {STAGE_KEY_PATTERN.pattern}"
            )
        assert isinstance(key, str)
        if key in seen:
            raise StageValidationError("duplicate_stage_key", f"{where}.key repeats an earlier stage key")
        seen.add(key)
        label_raw = raw.get("label")
        if not isinstance(label_raw, str):
            raise StageValidationError("invalid_label", f"{where}.label must be a string")
        label = check_label(label_raw, what=f"{where}.label")
        lo = _volume(raw.get("min_L"), f"{where}.min_L")
        hi = _volume(raw.get("max_L"), f"{where}.max_L")
        if (lo is None) != (hi is None):
            raise StageValidationError(
                "invalid_volume", f"{where}: give both min_L and max_L, or neither"
            )
        nominal_raw = raw.get("nominal_L")
        nominal: list[float] | None = None
        if lo is not None and hi is not None:
            if lo > hi:
                raise StageValidationError("invalid_volume", f"{where}: min_L must be <= max_L")
            if prev is not None and (lo < prev[0] or hi < prev[1]):
                raise StageValidationError(
                    "stages_out_of_order",
                    f"{where}: volumes must not decrease from one stage to the next",
                )
            prev = (lo, hi)
        if nominal_raw is not None:
            if lo is None or hi is None:
                raise StageValidationError(
                    "invalid_volume", f"{where}: nominal_L needs a min_L/max_L range"
                )
            if not isinstance(nominal_raw, list) or not 1 <= len(nominal_raw) <= MAX_NOMINAL_SCALES:
                raise StageValidationError(
                    "invalid_volume", f"{where}.nominal_L must be null or 1-{MAX_NOMINAL_SCALES} volumes"
                )
            nominal = []
            for j, item in enumerate(nominal_raw):
                v = _volume(item, f"{where}.nominal_L[{j}]")
                assert v is not None  # null items are refused by the type check below
                if not lo <= v <= hi:
                    raise StageValidationError(
                        "invalid_volume", f"{where}.nominal_L[{j}] must lie within [min_L, max_L]"
                    )
                if nominal and v <= nominal[-1]:
                    raise StageValidationError(
                        "invalid_volume", f"{where}.nominal_L must be strictly ascending"
                    )
                nominal.append(v)
        out.append({"key": key, "label": label, "min_L": lo, "max_L": hi, "nominal_L": nominal})
    if current_stage is not None and current_stage not in seen:
        raise StageValidationError(
            "invalid_current_stage", "current_stage must be null or one of the stage keys"
        )
    return {"version": STAGES_DOC_VERSION, "stages": out, "current_stage": current_stage}


def default_document() -> dict[str, Any]:
    return {
        "version": STAGES_DOC_VERSION,
        "stages": [dict(s, nominal_L=list(s["nominal_L"]) if s["nominal_L"] else None)
                   for s in DEFAULT_STAGES],
        "current_stage": None,
    }


def _doc_from_value(value: Any) -> dict[str, Any] | None:
    """A stored document, re-validated on read. A document that no longer
    validates (hand-edited row, older rules) reads as None -> defaults."""
    if not isinstance(value, dict) or not isinstance(value.get("stages"), list):
        return None
    try:
        current = value.get("current_stage")
        return validate_stages(
            [s if isinstance(s, dict) else {} for s in value["stages"]],
            current if isinstance(current, str) else None,
        )
    except StageValidationError:
        return None


def load_stages(store: CampaignStore, *, tenant: str, campaign_id: str) -> dict[str, Any]:
    """The campaign's stage document plus `source` ('default' | 'campaign'),
    `updated_at`, `updated_by`. Raises `CampaignNotFound`."""
    stored = get_setting(store, tenant=tenant, campaign_id=campaign_id, kind=STAGES_KIND)
    doc = _doc_from_value(stored["value"]) if stored is not None else None
    if stored is None or doc is None:
        return {**default_document(), "source": "default", "updated_at": None, "updated_by": None}
    return {**doc, "source": "campaign", "updated_at": stored["updated_at"],
            "updated_by": stored["updated_by"]}


def _stage_doc_in_txn(conn: Any, tenant: str, campaign_id: str) -> dict[str, Any]:
    row = conn.execute(
        "SELECT value FROM campaign_settings WHERE campaign_id = ? AND tenant = ? AND kind = ?",
        (campaign_id, tenant, STAGES_KIND),
    ).fetchone()
    doc = None
    if row is not None:
        try:
            doc = _doc_from_value(json.loads(row[0]))
        except ValueError:
            doc = None
    if doc is None:
        doc = default_document()
    return doc


def _stage_keys_in_txn(conn: Any, tenant: str, campaign_id: str) -> set[str]:
    return {s["key"] for s in _stage_doc_in_txn(conn, tenant, campaign_id)["stages"]}


_TITER_HISTORY_SQL_COLS = (
    "id, label, recorded_at, measured_on, basis, value, unit, scale_label, "
    "age_kind, age_value, source_note, actor, previous_id, reason"
)


def _titer_rows_in_txn(conn: Any, tenant: str, campaign_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        f"SELECT {_TITER_HISTORY_SQL_COLS} FROM clone_titer_history "  # noqa: S608 - constant column list, bound parameters
        "WHERE tenant = ? AND campaign_id = ? ORDER BY id ASC",
        (tenant, campaign_id),
    ).fetchall()
    cols = _TITER_HISTORY_SQL_COLS.split(", ")
    return [dict(zip(cols, r, strict=True)) for r in rows]


def load_campaign_titer_history(
    store: CampaignStore, *, tenant: str, campaign_id: str
) -> list[dict[str, Any]]:
    """Load all recorded `clone_titer_history` rows for a campaign (tenant-scoped)."""
    store._check(tenant, campaign_id)
    with store._txn(write=False) as conn:
        _check_campaign(store, conn, tenant, campaign_id)
        return _titer_rows_in_txn(conn, tenant, campaign_id)


# --- gate decisions (append-only) --------------------------------------------- #

_DECISION_COLUMNS = "id, gate, decision, note, evidence, decided_by, auth_method, decided_at"


def _unpack_evidence_blob(raw_blob: Any) -> tuple[list[dict[str, Any]], bool, str | None, list[str]]:
    if not raw_blob:
        return [], False, None, []
    try:
        parsed = json.loads(raw_blob)
    except ValueError:
        return [], False, None, []
    if isinstance(parsed, list):
        return parsed, False, None, []
    if isinstance(parsed, dict):
        items = parsed.get("items")
        ack = parsed.get("acknowledged_blockers")
        reason = parsed.get("override_reason")
        return (
            items if isinstance(items, list) else [],
            bool(parsed.get("override")),
            reason if isinstance(reason, str) else None,
            [str(x) for x in ack] if isinstance(ack, list) else [],
        )
    return [], False, None, []


def _decision_row(row: tuple[Any, ...]) -> dict[str, Any]:
    evidence_linked, override, override_reason, ack_blockers = _unpack_evidence_blob(row[4])
    return {
        "id": int(row[0]),
        "gate": row[1],
        "decision": row[2],
        "note": row[3],
        "evidence_linked": evidence_linked,
        "override": override,
        "override_reason": override_reason,
        "acknowledged_blockers": ack_blockers,
        "decided_by": row[5],
        "auth_method": row[6],
        "decided_at": row[7],
        "basis": "recorded",
    }


def _check_campaign(store: CampaignStore, conn: Any, tenant: str, campaign_id: str) -> None:
    if store._row(conn, tenant, campaign_id) is None:
        raise CampaignNotFound()


def _counts_in_txn(conn: Any, tenant: str, campaign_id: str) -> dict[str, tuple[int, int]]:
    """`{gate: (count, newest_id)}` counted in SQL; no decision row is loaded."""
    rows = conn.execute(
        "SELECT gate, COUNT(*), MAX(id) FROM gate_decisions "
        "WHERE tenant = ? AND campaign_id = ? GROUP BY gate",
        (tenant, campaign_id),
    ).fetchall()
    return {str(r[0]): (int(r[1]), int(r[2])) for r in rows}


def decision_counts(
    store: CampaignStore, *, tenant: str, campaign_id: str
) -> dict[str, tuple[int, int]]:
    """`{gate: (count, newest_id)}` (`SELECT gate, COUNT(*) ... GROUP BY
    gate`). Raises `CampaignNotFound` for a missing or foreign campaign."""
    store._check(tenant, campaign_id)
    with store._txn(write=False) as conn:
        _check_campaign(store, conn, tenant, campaign_id)
        return _counts_in_txn(conn, tenant, campaign_id)


def select_orphans(
    counts: dict[str, tuple[int, int]], stage_keys: list[str]
) -> tuple[list[str], int]:
    """Orphaned gate keys to list (at most MAX_ORPHANED_GATES_LISTED: those
    with the most recent decisions, returned sorted by key) and the total."""
    orphans = sorted((k for k in counts if k not in stage_keys),
                     key=lambda k: counts[k][1], reverse=True)
    return sorted(orphans[:MAX_ORPHANED_GATES_LISTED]), len(orphans)


def gate_summaries(
    store: CampaignStore, *, tenant: str, campaign_id: str, stage_keys: list[str],
    only_gate: str | None = None, per_gate: int = GATE_HISTORY_PREVIEW,
) -> tuple[dict[str, dict[str, Any]], int]:
    """Per gate: `{"count", "latest"}` where `latest` is the newest `per_gate`
    decisions, newest first. Gates listed: every key in `stage_keys` plus the
    orphaned gates chosen by `select_orphans` (or only `only_gate`). Returns
    the summaries and the TOTAL number of orphaned gates. Never loads more
    than `per_gate` rows per listed gate. Raises `CampaignNotFound`."""
    store._check(tenant, campaign_id)
    with store._txn(write=False) as conn:
        _check_campaign(store, conn, tenant, campaign_id)
        counts = _counts_in_txn(conn, tenant, campaign_id)
        orphans, n_orphans = select_orphans(counts, stage_keys)
        wanted = [only_gate] if only_gate is not None else [*stage_keys, *orphans]
        wanted = [g for g in dict.fromkeys(wanted) if g in counts]
        rows: list[tuple[Any, ...]] = []
        if wanted:
            marks = ", ".join("?" for _ in wanted)
            rows = conn.execute(
                f"SELECT {_DECISION_COLUMNS} FROM gate_decisions "  # noqa: S608 - column list is a module constant; placeholders only; values are bound parameters
                "WHERE tenant = ? AND id IN ("
                " SELECT id FROM ("
                "  SELECT id, ROW_NUMBER() OVER (PARTITION BY gate ORDER BY id DESC) AS rn"
                "  FROM gate_decisions WHERE tenant = ? AND campaign_id = ?"
                f"  AND gate IN ({marks})"
                " ) WHERE rn <= ?"
                ") ORDER BY id DESC",
                (tenant, tenant, campaign_id, *wanted, per_gate),
            ).fetchall()
    out: dict[str, dict[str, Any]] = {
        g: {"count": counts.get(g, (0, 0))[0], "latest": []}
        for g in ([only_gate] if only_gate is not None else [*stage_keys, *orphans])
    }
    for row in rows:
        entry = out.get(str(row[1]))
        if entry is not None:
            entry["latest"].append(_decision_row(row))
    return out, n_orphans


def gate_history(
    store: CampaignStore, *, tenant: str, campaign_id: str, gate: str,
    limit: int = HISTORY_DEFAULT_LIMIT, before_id: int | None = None,
) -> dict[str, Any]:
    """One newest-first page of a gate's decisions (keyset pagination on `id`).

    The gate must be a stage key of the current definitions or have recorded
    decisions (an orphaned gate keeps a readable history); otherwise
    `GateNotFound`. Raises `CampaignNotFound` for a missing or foreign
    campaign (checked first)."""
    limit = max(1, min(int(limit), HISTORY_MAX_LIMIT))
    store._check(tenant, campaign_id)
    with store._txn(write=False) as conn:
        _check_campaign(store, conn, tenant, campaign_id)
        if not valid_stage_key(gate):
            raise GateNotFound()
        if gate not in _stage_keys_in_txn(conn, tenant, campaign_id):
            known = conn.execute(
                "SELECT 1 FROM gate_decisions WHERE tenant = ? AND campaign_id = ? AND gate = ? LIMIT 1",
                (tenant, campaign_id, gate),
            ).fetchone()
            if known is None:
                raise GateNotFound()
        sql = (
            f"SELECT {_DECISION_COLUMNS} FROM gate_decisions "  # noqa: S608 - column list is a module constant; values are bound parameters
            "WHERE tenant = ? AND campaign_id = ? AND gate = ?"
            + (" AND id < ?" if before_id is not None else "")
            + " ORDER BY id DESC LIMIT ?"
        )
        params: tuple[Any, ...] = (
            tenant, campaign_id, gate, *((before_id,) if before_id is not None else ()), limit + 1,
        )
        fetched = conn.execute(sql, params).fetchall()
    items = [_decision_row(r) for r in fetched[:limit]]
    has_more = len(fetched) > limit
    return {
        "items": items,
        "has_more": has_more,
        "next_before_id": items[-1]["id"] if has_more and items else None,
    }


def record_decision(
    store: CampaignStore, *, tenant: str, campaign_id: str, gate: str, decision: str,
    note: str, evidence: list[dict[str, Any]], decided_by: str | None, auth_method: str | None,
    override: bool = False, override_reason: str | None = None,
) -> dict[str, Any]:
    """Append one decision for `gate`, with its audit row, in ONE transaction.

    When `decision == "go"`, validates computed evidence for unresolved critical
    Clone x Scale divergence or stage blockers; raises `GateBlockedError` unless
    `override=True` with a valid `override_reason` is provided (which is recorded
    in append-only `gate_decisions`).

    Raises `CampaignNotFound` (missing/foreign), `CampaignArchived`,
    `GateNotFound` (the key is not a stage in the current definitions, read in
    the same transaction), `GateBlockedError`, or `DecisionLimitReached`."""
    if decision not in GATE_DECISIONS:
        raise StageValidationError("invalid_decision", "decision must be go, no_go or pending")
    store._check(tenant, campaign_id)
    note = check_note(note)
    clean_override_reason: str | None = None
    if override:
        clean_override_reason = check_override_reason(override_reason)
    who = decided_by[:256] if isinstance(decided_by, str) else None
    method = auth_method[:64] if isinstance(auth_method, str) else None
    now = time.time()
    with store._txn(write=True) as conn:
        row = store._row(conn, tenant, campaign_id)
        if row is None:
            raise CampaignNotFound()
        if row.archived_at is not None:
            raise CampaignArchived()
        doc = _stage_doc_in_txn(conn, tenant, campaign_id)
        stage_by_key = {s["key"]: s for s in doc["stages"]}
        if gate not in stage_by_key:
            raise GateNotFound()
        (count,) = conn.execute(
            "SELECT COUNT(*) FROM gate_decisions WHERE tenant = ? AND campaign_id = ?",
            (tenant, campaign_id),
        ).fetchone()
        if int(count) >= MAX_DECISIONS_PER_CAMPAIGN:
            raise DecisionLimitReached()

        ack_blockers: list[str] = []
        if decision == "go":
            analysis_blob = campaign_repo.fetch_analysis_blob(conn, tenant, campaign_id)
            analysis: dict[str, Any] | None = None
            if analysis_blob:
                try:
                    parsed_a = json.loads(analysis_blob)
                    if isinstance(parsed_a, dict):
                        analysis = parsed_a
                except ValueError:
                    analysis = None
            state = row.state()
            titer_history = _titer_rows_in_txn(conn, tenant, campaign_id)
            setup_row = conn.execute(
                "SELECT value FROM campaign_settings "
                "WHERE campaign_id = ? AND tenant = ? AND kind = ?",
                (campaign_id, tenant, "setup"),
            ).fetchone()
            setup_doc: dict[str, Any] | None = None
            if setup_row is not None:
                try:
                    parsed_s = json.loads(setup_row[0])
                    if isinstance(parsed_s, dict):
                        setup_doc = {"value": parsed_s}
                except ValueError:
                    setup_doc = None
            ev = computed_evidence(
                analysis,
                stage=stage_by_key[gate],
                state=state,
                titer_history=titer_history,
                setup=setup_doc,
            )
            critical_blockers = [
                b for b in (ev.get("blockers") or []) if isinstance(b, dict) and b.get("severity") == "critical"
            ]
            if critical_blockers and not override:
                raise GateBlockedError(
                    gate=gate,
                    blockers=critical_blockers,
                    divergence_flags=list(ev.get("divergence_flags") or []),
                )
            if override:
                ack_blockers = [str(b["code"]) for b in critical_blockers if b.get("code")]

        if override:
            blob = json.dumps(
                {
                    "items": evidence,
                    "override": True,
                    "override_reason": clean_override_reason,
                    "acknowledged_blockers": ack_blockers,
                },
                sort_keys=True,
                allow_nan=False,
            )
        else:
            blob = json.dumps(evidence, sort_keys=True, allow_nan=False)

        cur = conn.execute(
            "INSERT INTO gate_decisions (tenant, campaign_id, gate, decision, note, evidence, "
            "decided_by, auth_method, decided_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (tenant, campaign_id, gate, decision, note, blob, who, method, now),
        )
        new_id = int(cur.lastrowid or 0)
        detail = (
            f"gate={gate};decision={decision};evidence={len(evidence)};"
            f"override={1 if override else 0};id={new_id}"
        )
        if ack_blockers:
            detail += f";ack={','.join(ack_blockers)}"
        store._insert_audit(
            conn, tenant=tenant, action="campaign.gate.decide", outcome="ok", subject=decided_by,
            auth_method=auth_method, campaign_id=campaign_id,
            detail=detail, now=now,
        )
    return {
        "id": new_id, "gate": gate, "decision": decision, "note": note,
        "evidence_linked": evidence,
        "override": bool(override),
        "override_reason": clean_override_reason,
        "acknowledged_blockers": ack_blockers,
        "decided_by": who, "auth_method": method,
        "decided_at": now, "basis": "recorded",
    }


# --- computed evidence (read-only, never a verdict) --------------------------- #

_COMPUTED_DISCLAIMER = (
    "Computed from the campaign's latest stored analysis and stage-scoped run/clone "
    "records. No go/no-go decision is auto-issued from it: the gate decision is "
    "the recorded human decision (with blocking checks when critical blockers exist)."
)

_VOLUME_STR_RE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s*(uL|µL|ul|mL|ml|L|l|liter|liters)\s*$"
)
_VOLUME_UNIT_MULT = {
    "l": 1.0,
    "liter": 1.0,
    "liters": 1.0,
    "ml": 1e-3,
    "ul": 1e-6,
    "µl": 1e-6,
}
_LITERAL_L_KEYS = (
    "volume_L",
    "scale_L",
    "working_volume_L",
    "vessel_volume_L",
    "volume_l",
    "scale_l",
)
_ML_KEYS = ("volume_mL", "scale_mL", "volume_ml", "scale_ml")
_UL_KEYS = ("volume_uL", "scale_uL", "volume_ul", "scale_ul")
_LABEL_VOL_KEYS = ("scale_label", "scale", "volume")
_CLONE_KEYS = ("clone", "strain", "cell_line", "clone_label")


def _num(value: Any) -> float | int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return value if math.isfinite(float(value)) else None


def _bool(value: Any) -> bool | None:
    return value if isinstance(value, bool) else None


def _positive_num(value: Any) -> float | None:
    n = _num(value)
    if n is None:
        return None
    f = float(n)
    return f if f > 0 else None


def _extract_volume_L(row: Mapping[str, Any]) -> float | None:
    """Extract vessel volume in liters from a run dict (including nested `recipe`/`metadata`)."""
    containers: list[Mapping[str, Any]] = [row]
    for nested_key in ("recipe", "metadata"):
        nested = row.get(nested_key)
        if isinstance(nested, Mapping):
            containers.append(nested)

    for mapping in containers:
        for k in _LITERAL_L_KEYS:
            if (v := _positive_num(mapping.get(k))) is not None:
                return v
        for k in _ML_KEYS:
            if (v := _positive_num(mapping.get(k))) is not None:
                return v * 1e-3
        for k in _UL_KEYS:
            if (v := _positive_num(mapping.get(k))) is not None:
                return v * 1e-6
        for k in _LABEL_VOL_KEYS:
            raw = mapping.get(k)
            if isinstance(raw, (int, float)) and not isinstance(raw, bool):
                v = float(raw)
                if math.isfinite(v) and v > 0:
                    return v
            elif isinstance(raw, str):
                m = _VOLUME_STR_RE.match(raw)
                if m is not None:
                    mag = float(m.group(1))
                    unit = m.group(2).lower()
                    mult = _VOLUME_UNIT_MULT.get(unit)
                    if mult is not None and math.isfinite(mag) and mag > 0:
                        return mag * mult
    return None


def _extract_clone_label(row: Mapping[str, Any], preferred_col: str | None = None) -> str | None:
    keys: list[str] = []
    if preferred_col:
        keys.append(preferred_col)
    keys.extend(_CLONE_KEYS)
    recipe = row.get("recipe")
    mappings: list[Mapping[str, Any]] = [row, recipe] if isinstance(recipe, Mapping) else [row]
    for mapping in mappings:
        for k in keys:
            raw = mapping.get(k)
            if isinstance(raw, str) and raw.strip():
                return raw.strip()
    return None


def _collect_run_records(
    state: Mapping[str, Any] | None,
    analysis: Mapping[str, Any] | None,
) -> tuple[list[dict[str, Any]], str | None]:
    target_col: str | None = None
    if isinstance(state, Mapping) and isinstance(state.get("target"), str):
        target_col = state["target"]
    elif isinstance(analysis, Mapping) and isinstance(analysis.get("target"), str):
        target_col = analysis["target"]

    runs: list[dict[str, Any]] = []
    if isinstance(state, Mapping):
        base_rows = state.get("base_rows")
        if isinstance(base_rows, list):
            for r in base_rows:
                if isinstance(r, Mapping):
                    runs.append(dict(r))
        pending = state.get("pending")
        if isinstance(pending, list):
            for p in pending:
                if isinstance(p, Mapping) and p.get("result") is not None:
                    rec = p.get("recipe")
                    merged = dict(rec) if isinstance(rec, Mapping) else {}
                    if target_col:
                        merged[target_col] = p["result"]
                    else:
                        merged["result"] = p["result"]
                    runs.append(merged)
    if not runs and isinstance(analysis, Mapping):
        a_rows = analysis.get("base_rows")
        if isinstance(a_rows, list):
            for r in a_rows:
                if isinstance(r, Mapping):
                    runs.append(dict(r))
        elif isinstance(analysis.get("scale_points"), list):
            for pt in analysis["scale_points"]:
                if isinstance(pt, Mapping) and pt.get("scale_L") is not None:
                    row = {"scale_L": pt["scale_L"]}
                    if target_col and pt.get("actual") is not None:
                        row[target_col] = pt["actual"]
                    runs.append(row)
    return runs, target_col


def _scope_runs_to_stage(
    runs: Sequence[Mapping[str, Any]],
    stage: Mapping[str, Any] | None,
    target_col: str | None,
    clone_col_hint: str | None,
    *,
    minimize: bool = False,
) -> dict[str, Any] | None:
    if not stage:
        return None
    min_L = _num(stage.get("min_L"))
    max_L = _num(stage.get("max_L"))
    stage_key = stage.get("key")
    if min_L is None or max_L is None:
        return {
            "stage_key": stage_key,
            "min_L": None,
            "max_L": None,
            "window_scoped": False,
            "n_total_runs": len(runs),
            "n_in_window": len(runs),
            "n_excluded_outside_window": 0,
            "n_missing_volume": 0,
            "volumes_L": [],
            "clones": [],
            "best_measured": None,
        }

    lo = float(min_L)
    hi = float(max_L)
    in_window: list[Mapping[str, Any]] = []
    n_outside = 0
    n_missing = 0
    vols: set[float] = set()
    clones: set[str] = set()
    clones_missing_volume: set[str] = set()
    targets: list[float] = []

    for r in runs:
        vol = _extract_volume_L(r)
        if vol is None:
            n_missing += 1
            if (cl := _extract_clone_label(r, clone_col_hint)) is not None:
                clones_missing_volume.add(cl)
            continue
        if lo - 1e-12 <= vol <= hi + 1e-12:
            in_window.append(r)
            vols.add(round(vol, 6))
            if (cl := _extract_clone_label(r, clone_col_hint)) is not None:
                clones.add(cl)
            if target_col and (tv := _num(r.get(target_col))) is not None:
                targets.append(float(tv))
        else:
            n_outside += 1

    return {
        "stage_key": stage_key,
        "min_L": lo,
        "max_L": hi,
        "window_scoped": True,
        "n_total_runs": len(runs),
        "n_in_window": len(in_window),
        "n_excluded_outside_window": n_outside,
        "n_missing_volume": n_missing,
        "volumes_L": sorted(vols),
        "clones": sorted(clones),
        "clones_missing_volume": sorted(clones_missing_volume),
        "best_measured": (min(targets) if minimize else max(targets)) if targets else None,
    }


def _extract_strain_flags(analysis: Mapping[str, Any] | None) -> dict[str, Any]:
    strain = analysis.get("strain_summary") if isinstance(analysis, Mapping) else None
    if not isinstance(strain, Mapping) or strain.get("available") is not True:
        return {
            "available": False,
            "column": None,
            "confounded_with": [],
            "not_separable_clones": [],
            "disagreement_clones": [],
            "imbalance_flags": [],
            "has_critical_flags": False,
        }

    confounded_with = [
        str(c) for c in (strain.get("confounded_with") or []) if isinstance(c, str) and c.strip()
    ]
    not_separable: set[str] = set()
    disagreement: set[str] = set()
    imbalances: list[dict[str, str]] = []

    for ref in strain.get("refusals") or []:
        if isinstance(ref, Mapping) and ref.get("code") == "clone_effect_not_separable":
            lv = ref.get("level")
            if isinstance(lv, str) and lv.strip():
                not_separable.add(lv.strip())

    for lvl in strain.get("levels") or []:
        if not isinstance(lvl, Mapping):
            continue
        label = str(lvl.get("label") or "").strip()
        for flag in lvl.get("flags") or []:
            if not isinstance(flag, str):
                continue
            if flag.startswith("clone_confounded_with:") and label:
                not_separable.add(label)
                col_name = flag.split(":", 1)[1].strip()
                if col_name and col_name not in confounded_with:
                    confounded_with.append(col_name)
            elif flag == "clone_effect_methods_disagree" and label:
                disagreement.add(label)
            elif flag.startswith("clone_process_imbalance:") and label:
                imbalances.append({"clone": label, "flag": flag})

    has_critical = bool(confounded_with or not_separable or disagreement)
    return {
        "available": True,
        "column": strain.get("column") if isinstance(strain.get("column"), str) else None,
        "confounded_with": confounded_with,
        "not_separable_clones": sorted(not_separable),
        "disagreement_clones": sorted(disagreement),
        "imbalance_flags": imbalances,
        "has_critical_flags": has_critical,
    }


def _resolve_minimize_goal(
    analysis: Mapping[str, Any] | None,
    setup: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
) -> bool:
    """Return True when the campaign objective is to minimize the target."""
    setup_doc: dict[str, Any] | None = None
    if isinstance(setup, Mapping):
        if isinstance(setup.get("value"), Mapping):
            setup_doc = dict(setup)
        elif "goal" in setup:
            setup_doc = {"value": dict(setup)}

    try:
        from kalos.analysis.operating_ranges import NotComputed, resolve_goal
    except ImportError:
        resolve_goal = None  # type: ignore[assignment]
        NotComputed = Exception  # type: ignore[assignment,misc]

    if resolve_goal is not None and analysis is not None:
        try:
            return resolve_goal(setup_doc, dict(analysis))[0] == "minimize"
        except NotComputed:
            pass

    if isinstance(setup_doc, Mapping):
        val = setup_doc.get("value")
        if isinstance(val, Mapping):
            g = val.get("goal")
            if isinstance(g, str) and g.strip().lower() in ("minimize", "maximize"):
                return g.strip().lower() == "minimize"

    if isinstance(analysis, Mapping):
        nested_setup = analysis.get("setup")
        strain_summary = analysis.get("strain_summary")
        for candidate in (
            analysis.get("goal"),
            nested_setup.get("goal") if isinstance(nested_setup, Mapping) else None,
            strain_summary.get("outcome_direction") if isinstance(strain_summary, Mapping) else None,
        ):
            if isinstance(candidate, str) and candidate.strip().lower() in ("minimize", "maximize"):
                return candidate.strip().lower() == "minimize"

    if isinstance(state, Mapping):
        g = state.get("goal")
        if isinstance(g, str) and g.strip().lower() in ("minimize", "maximize"):
            return g.strip().lower() == "minimize"

    return False


def _compute_clone_scale_evidence(
    runs: Sequence[Mapping[str, Any]],
    target_col: str | None,
    stage: Mapping[str, Any] | None,
    analysis: Mapping[str, Any] | None,
    clone_col_hint: str | None,
    *,
    minimize: bool = False,
) -> dict[str, Any]:
    max_L = _num(stage.get("max_L")) if isinstance(stage, Mapping) else None
    records: list[dict[str, Any]] = []
    t_key = target_col or "titer"
    for r in runs:
        vol = _extract_volume_L(r)
        cl = _extract_clone_label(r, clone_col_hint)
        val = _num(r.get(t_key)) if target_col else None
        if vol is None or cl is None or val is None:
            continue
        if max_L is not None and vol > float(max_L) + 1e-12:
            continue
        records.append({"scale_L": vol, "clone": cl, t_key: float(val)})

    if len(records) >= 4:
        from kalos.scale.readout import compute_clone_scale_divergence

        df = pd.DataFrame(records)
        cs = compute_clone_scale_divergence(
            df,
            target_column=t_key,
            scale_column="scale_L",
            clone_column="clone",
            maximize=not minimize,
        )
        if cs.get("available"):
            return cs

    # Fallback: surface pre-computed divergence attached to stored analysis if present.
    if isinstance(analysis, Mapping):
        for candidate_div in (
            analysis.get("divergence"),
            (analysis.get("scale_readout") or {}).get("divergence")
            if isinstance(analysis.get("scale_readout"), Mapping)
            else None,
        ):
            if isinstance(candidate_div, Mapping) and isinstance(
                candidate_div.get("clone_scale"), Mapping
            ):
                return dict(candidate_div["clone_scale"])

    return {
        "available": False,
        "reason": "fewer than 2 clones spanning 2+ scales within stage horizon",
        "diverges": False,
        "critical": False,
        "min_spearman": None,
        "top_clone_inverted": False,
        "clones": [],
        "scales_L": [],
        "scale_pairs": [],
        "codes": [],
        "flags": [],
        "summary": None,
    }


def _compute_passage_drift(
    titer_history: Sequence[Mapping[str, Any]] | None,
) -> dict[str, Any]:
    if not titer_history:
        return {"available": False, "flagged": False, "flagged_clones": [], "series": []}

    rows = [dict(r) for r in titer_history if isinstance(r, Mapping)]
    superseded_ids = {
        int(r["previous_id"])
        for r in rows
        if r.get("previous_id") is not None and not isinstance(r.get("previous_id"), bool)
    }
    active = [r for r in rows if r.get("id") not in superseded_ids]

    grouped: dict[tuple[str, str, str, str | None], list[tuple[float, float]]] = {}
    for r in active:
        label = r.get("label")
        basis = r.get("basis")
        age_kind = r.get("age_kind")
        age_val = _num(r.get("age_value"))
        val = _num(r.get("value"))
        unit = r.get("unit")
        raw_sl = r.get("scale_label")
        scale_label = raw_sl.strip() if isinstance(raw_sl, str) and raw_sl.strip() else None
        if (
            not isinstance(label, str)
            or not label.strip()
            or not isinstance(basis, str)
            or age_kind not in MAX_RELATIVE_DRIFT_SLOPE_BY_AGE_KIND
            or age_val is None
            or val is None
        ):
            continue
        v_norm = float(val) / 1000.0 if (basis == "harvest_titer" and unit == "mg/L") else float(val)
        grouped.setdefault((label.strip(), basis, str(age_kind), scale_label), []).append(
            (float(age_val), v_norm)
        )

    series_out: list[dict[str, Any]] = []
    flagged_clones: set[str] = set()
    for (label, basis, age_kind, scale_label), pts in sorted(
        grouped.items(),
        key=lambda item: (item[0][0], item[0][1], item[0][2], item[0][3] or ""),
    ):
        # Aggregate replicate observations at the same age_value.
        by_age: dict[float, list[float]] = {}
        for age, v in pts:
            by_age.setdefault(round(age, 6), []).append(v)
        if len(by_age) < 2:
            continue

        ages = np.array(sorted(by_age), dtype=float)
        vals = np.array([float(np.mean(by_age[a])) for a in ages], dtype=float)
        x_c = ages - float(np.mean(ages))
        denom = float(np.dot(x_c, x_c))
        if denom <= 0:
            continue
        slope = float(np.dot(x_c, vals - float(np.mean(vals))) / denom)
        start_val = float(vals[0])
        end_val = float(vals[-1])
        baseline = abs(start_val) if abs(start_val) > 1e-12 else 1.0
        relative_drop = (start_val - end_val) / baseline
        relative_slope = slope / baseline

        slope_limit = MAX_RELATIVE_DRIFT_SLOPE_BY_AGE_KIND[age_kind]
        unacceptable = bool(
            slope < 0.0
            and (relative_drop >= MAX_PASSAGE_DRIFT_DROP or relative_slope <= slope_limit)
        )
        if unacceptable:
            flagged_clones.add(label)

        series_out.append(
            {
                "label": label,
                "basis": basis,
                "age_kind": age_kind,
                "scale_label": scale_label,
                "n_points": len(pts),
                "n_distinct_ages": len(ages),
                "age_min": float(ages[0]),
                "age_max": float(ages[-1]),
                "start_value": round(start_val, 6),
                "end_value": round(end_val, 6),
                "slope": round(slope, 6),
                "relative_slope": round(relative_slope, 6),
                "relative_drop": round(relative_drop, 6),
                "unacceptable_drift": unacceptable,
            }
        )

    return {
        "available": bool(series_out),
        "flagged": bool(flagged_clones),
        "flagged_clones": sorted(flagged_clones),
        "series": series_out,
    }


def _series_in_stage(
    series: Mapping[str, Any],
    stage_scope: Mapping[str, Any] | None,
    stage_clones: set[str] | None,
) -> bool:
    if stage_scope is None or stage_clones is None:
        return True
    if series["label"] not in stage_clones:
        return False
    vol = _extract_volume_L({"scale_label": series["scale_label"]}) if series["scale_label"] else None
    return vol is None or float(stage_scope["min_L"]) - 1e-12 <= vol <= float(stage_scope["max_L"]) + 1e-12


def computed_evidence(
    analysis: dict[str, Any] | None,
    *,
    stage: Mapping[str, Any] | None = None,
    state: Mapping[str, Any] | None = None,
    titer_history: Sequence[Mapping[str, Any]] | None = None,
    setup: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Read-only summary of stored analysis plus stage-scoped runs, `strain_block`
    confounding/disagreement flags, Clone x Scale rank-reversal divergence, and
    `clone_titer_history` passage/PDL drift."""
    strain_flags = _extract_strain_flags(analysis)
    clone_col_hint = strain_flags.get("column")
    runs, target_col = _collect_run_records(state, analysis)
    minimize = _resolve_minimize_goal(analysis, setup=setup, state=state)
    stage_scope = _scope_runs_to_stage(
        runs, stage, target_col, clone_col_hint, minimize=minimize
    )
    clone_scale = _compute_clone_scale_evidence(
        runs, target_col, stage, analysis, clone_col_hint, minimize=minimize
    )
    passage_drift = _compute_passage_drift(titer_history)
    # A window-scoped stage is blocked only by clones it runs, and by drift series not
    # recorded at a scale outside its window. When no clone can be placed in the window
    # (no readable volumes), blocking stays campaign-wide; clones of runs with no volume
    # could belong to this stage, so they keep blocking.
    stage_clones = (
        set(stage_scope["clones"]) | set(stage_scope["clones_missing_volume"])
        if stage_scope is not None and stage_scope.get("window_scoped") and stage_scope["clones"]
        else None
    )
    for series in passage_drift["series"]:
        series["in_stage_scope"] = _series_in_stage(series, stage_scope, stage_clones)
    strain_clones = [
        c for c in strain_flags["not_separable_clones"] if stage_clones is None or c in stage_clones
    ]

    divergence_flags: list[dict[str, Any]] = list(clone_scale.get("flags") or [])
    blockers: list[dict[str, Any]] = []

    if strain_clones or (strain_flags["confounded_with"] and not strain_flags["not_separable_clones"]):
        blockers.append(
            {
                "code": "strain_confounded",
                "severity": "critical",
                "source": "strain_block",
                "message": (
                    "Clone effect is confounded / not separable across "
                    + (", ".join(strain_flags["confounded_with"]) or "design blocks")
                ),
                "detail": {
                    "confounded_with": strain_flags["confounded_with"],
                    "clones": strain_clones,
                },
            }
        )
    if strain_flags["disagreement_clones"]:
        blockers.append(
            {
                "code": "strain_effect_methods_disagree",
                "severity": "critical",
                "source": "strain_block",
                "message": (
                    "Empirical-Bayes and GP clone effect estimates disagree in sign for: "
                    + ", ".join(strain_flags["disagreement_clones"])
                ),
                "detail": {"clones": strain_flags["disagreement_clones"]},
            }
        )
    if clone_scale.get("diverges"):
        sev = "critical" if clone_scale.get("critical") else "warning"
        codes = clone_scale.get("codes") or ["clone_scale_rank_reversal"]
        blockers.append(
            {
                "code": "top_clone_inverted" if clone_scale.get("top_clone_inverted") else codes[0],
                "severity": sev,
                "source": "scale_readout",
                "message": str(
                    clone_scale.get("summary")
                    or "Clone x Scale rank-reversal divergence detected across scales"
                ),
                "detail": {
                    "min_spearman": clone_scale.get("min_spearman"),
                    "top_clone_inverted": clone_scale.get("top_clone_inverted"),
                    "scales_L": clone_scale.get("scales_L"),
                    "clones": clone_scale.get("clones"),
                },
            }
        )
    bad_series = [s for s in passage_drift["series"] if s["unacceptable_drift"] and s["in_stage_scope"]]
    if bad_series:
        blockers.append(
            {
                "code": "clone_passage_drift",
                "severity": "critical",
                "source": "clone_titer_history",
                "message": (
                    "Unacceptable passage/PDL productivity drift detected for clone(s): "
                    + ", ".join(sorted({s["label"] for s in bad_series}))
                ),
                "detail": {"series": bad_series},
            }
        )

    critical_blockers = [b for b in blockers if b.get("severity") == "critical"]
    scope_name = (
        "stage"
        if (stage_scope is not None and stage_scope.get("window_scoped"))
        else "campaign"
    )

    if not analysis:
        return {
            "available": False,
            "basis": "computed",
            "code": "no_analysis",
            "reason": "this campaign has no stored analysis",
            "what_would_fix_it": "upload a run sheet to the campaign (or reanalyze) to compute one",
            "scope": scope_name,
            "stage_scope": stage_scope,
            "strain_flags": strain_flags,
            "clone_scale_divergence": clone_scale,
            "passage_drift": passage_drift,
            "divergence_flags": divergence_flags,
            "blockers": blockers,
            "has_blockers": bool(blockers),
            "can_go_without_override": not bool(critical_blockers),
        }

    rel = analysis.get("reliability") if isinstance(analysis.get("reliability"), dict) else None
    promo = analysis.get("promotion") if isinstance(analysis.get("promotion"), dict) else None
    ci = rel.get("ci95") if rel else None
    ci95 = [float(x) for x in ci] if (
        isinstance(ci, list) and len(ci) == 2 and all(_num(x) is not None for x in ci)
    ) else None
    failures = promo.get("failures") if promo else None
    target = analysis.get("target")
    return {
        "available": True,
        "basis": "computed",
        "source": "campaign_analysis",
        "scope": scope_name,
        "note": _COMPUTED_DISCLAIMER,
        "analysis_updated_at": _num(analysis.get("updated")),
        "campaign_generation": analysis.get("campaign_generation")
        if isinstance(analysis.get("campaign_generation"), str) else None,
        "target": target if isinstance(target, str) else None,
        # Rows the analysis was fit on (`n` of the stored analysis).
        "n_measured": _num(analysis.get("n")),
        # The analysis's `best`: the largest measured target value it saw.
        "best_measured": {"value": _num(analysis.get("best")), "basis": "measured"},
        "reliability": None if rel is None else {
            "basis": "derived",
            "method": "grouped_cv_spearman",
            "spearman": _num(rel.get("spearman")),
            "ci95": ci95,
            "spearman_floor": _num(rel.get("spearman_floor")),
            "clears_floor": _bool(rel.get("clears_floor")),
            "ci_excludes_zero": _bool(rel.get("ci_excludes_zero")),
        },
        "promotion": None if promo is None else {
            "basis": "derived",
            "passed": _bool(promo.get("passed")),
            "failures": [str(f)[:300] for f in failures][:20] if isinstance(failures, list) else None,
            "summary": str(promo["summary"])[:500] if isinstance(promo.get("summary"), str) else None,
        },
        "stage_scope": stage_scope,
        "strain_flags": strain_flags,
        "clone_scale_divergence": clone_scale,
        "passage_drift": passage_drift,
        "divergence_flags": divergence_flags,
        "blockers": blockers,
        "has_blockers": bool(blockers),
        "can_go_without_override": not bool(critical_blockers),
    }
