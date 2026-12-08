"""Per-campaign settings documents (schema v6 `campaign_settings`).

One JSON document per (campaign, kind). Kinds:

- ``setup``: the campaign's goal and operating boundaries (goal direction,
  user-entered bounds, linear constraints, target unit). Owned by
  `kalos.api.routers.setup`.
- ``stages``: the campaign's editable scale-up stage definitions. Owned by
  `kalos.api.routers.gates`.

Settings live OUTSIDE the campaign state blob, so editing them never mints a
new campaign generation and never races a fold. Every statement carries
``tenant = ?`` and resolves the campaign with ``WHERE id = ? AND tenant = ?``
first, so another tenant's id raises `CampaignNotFound` exactly like a missing id.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from kalos.campaigns.campaign import CampaignNotFound, CampaignStore

SETTING_KINDS = ("setup", "stages")
# A settings document is small structured data (bounds, constraints, stage
# definitions). Anything larger is refused before it is written.
MAX_SETTING_JSON_CHARS = 64 * 1024


class SettingTooLarge(ValueError):
    """The serialized settings document exceeds MAX_SETTING_JSON_CHARS."""


def _check_kind(kind: str) -> None:
    if kind not in SETTING_KINDS:
        raise ValueError(f"unknown settings kind; expected one of {SETTING_KINDS}")


def _canonical_sha256(doc: dict[str, Any] | None) -> str | None:
    if doc is None:
        return None
    raw = json.dumps(doc, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_setting_delta(
    kind: str,
    prev_value: dict[str, Any] | None,
    new_value: dict[str, Any],
    *,
    old_updated_at: float | None = None,
    old_updated_by: str | None = None,
) -> dict[str, Any]:
    """Compute bounded, non-sensitive old/new diff metadata for a settings mutation."""
    _check_kind(kind)
    if prev_value is None:
        changed_keys = sorted(str(k) for k in new_value)
    else:
        all_keys = {str(k) for k in prev_value} | {str(k) for k in new_value}
        changed_keys = sorted(k for k in all_keys if prev_value.get(k) != new_value.get(k))
    delta: dict[str, Any] = {
        "kind": kind,
        "operation": "create" if prev_value is None else "update",
        "old_sha256": _canonical_sha256(prev_value),
        "new_sha256": _canonical_sha256(new_value),
        "changed_keys": changed_keys,
        "old_updated_at": old_updated_at,
        "old_updated_by": old_updated_by[:128] if isinstance(old_updated_by, str) else None,
    }
    if kind == "setup":
        raw_old_bounds = prev_value.get("bounds") if isinstance(prev_value, dict) else None
        raw_new_bounds = new_value.get("bounds")
        old_bounds: dict[str, Any] = raw_old_bounds if isinstance(raw_old_bounds, dict) else {}
        new_bounds: dict[str, Any] = raw_new_bounds if isinstance(raw_new_bounds, dict) else {}
        raw_old_cons = prev_value.get("linear_constraints") if isinstance(prev_value, dict) else None
        raw_new_cons = new_value.get("linear_constraints")
        old_cons: list[Any] = raw_old_cons if isinstance(raw_old_cons, list) else []
        new_cons: list[Any] = raw_new_cons if isinstance(raw_new_cons, list) else []
        old_unit = bool(prev_value.get("target_unit")) if isinstance(prev_value, dict) else False
        new_unit = bool(new_value.get("target_unit"))
        old_b_keys = set(old_bounds)
        new_b_keys = set(new_bounds)
        delta.update({
            "old_goal": prev_value.get("goal") if isinstance(prev_value, dict) else None,
            "new_goal": new_value.get("goal"),
            "old_bounds_count": len(old_bounds),
            "new_bounds_count": len(new_bounds),
            "bounds_added_count": len(new_b_keys - old_b_keys),
            "bounds_removed_count": len(old_b_keys - new_b_keys),
            "bounds_modified_count": sum(1 for k in (old_b_keys & new_b_keys) if old_bounds[k] != new_bounds[k]),
            "old_constraints_count": len(old_cons),
            "new_constraints_count": len(new_cons),
            "old_has_target_unit": old_unit,
            "new_has_target_unit": new_unit,
            "target_unit_changed": (
                (prev_value.get("target_unit") if isinstance(prev_value, dict) else None)
                != new_value.get("target_unit")
            ),
        })
    elif kind == "stages":
        raw_old_stages = prev_value.get("stages") if isinstance(prev_value, dict) else None
        raw_new_stages = new_value.get("stages")
        old_stages_list: list[Any] = raw_old_stages if isinstance(raw_old_stages, list) else []
        new_stages_list: list[Any] = raw_new_stages if isinstance(raw_new_stages, list) else []
        old_stages = {
            str(s.get("key")): s
            for s in old_stages_list
            if isinstance(s, dict) and s.get("key") is not None
        }
        new_stages = {
            str(s.get("key")): s
            for s in new_stages_list
            if isinstance(s, dict) and s.get("key") is not None
        }
        old_keys = set(old_stages)
        new_keys = set(new_stages)
        delta.update({
            "old_current_stage": prev_value.get("current_stage") if isinstance(prev_value, dict) else None,
            "new_current_stage": new_value.get("current_stage"),
            "old_n_stages": len(old_stages),
            "new_n_stages": len(new_stages),
            "added_stage_keys": sorted(new_keys - old_keys),
            "removed_stage_keys": sorted(old_keys - new_keys),
            "modified_stage_keys": sorted(k for k in (old_keys & new_keys) if old_stages[k] != new_stages[k]),
        })
    return delta


def get_setting(
    store: CampaignStore, *, tenant: str, campaign_id: str, kind: str
) -> dict[str, Any] | None:
    """The stored document `{"value", "updated_at", "updated_by"}` or None when
    never set. Raises `CampaignNotFound` for a missing or foreign campaign."""
    _check_kind(kind)
    store._check(tenant, campaign_id)
    with store._txn(write=False) as conn:
        return get_setting_in_txn(store, conn, tenant=tenant, campaign_id=campaign_id, kind=kind)


def get_setting_in_txn(
    store: CampaignStore, conn: Any, *, tenant: str, campaign_id: str, kind: str
) -> dict[str, Any] | None:
    """`get_setting` inside the caller's transaction `conn`."""
    if store._row(conn, tenant, campaign_id) is None:
        raise CampaignNotFound()
    row = conn.execute(
        "SELECT value, updated_at, updated_by FROM campaign_settings "
        "WHERE campaign_id = ? AND tenant = ? AND kind = ?",
        (campaign_id, tenant, kind),
    ).fetchone()
    if row is None:
        return None
    try:
        value = json.loads(row[0])
    except ValueError:
        return None
    return {"value": value, "updated_at": row[1], "updated_by": row[2]}


def put_setting(
    store: CampaignStore, *, tenant: str, campaign_id: str, kind: str,
    value: dict[str, Any], updated_by: str | None, audit_action: str | None = None,
    auth_method: str | None = None, audit_detail: str | None = None,
    record_delta: bool | None = None,
) -> dict[str, Any]:
    """Replace the document for (campaign, kind). Refuses archived campaigns
    (`CampaignArchived`) and missing/foreign ones (`CampaignNotFound`). When
    `audit_action` is given (or `record_delta=True`), an append-only audit row
    carrying the old/new diff metadata is written in the SAME transaction, so an
    unauditable change is not made."""
    with store._txn(write=True) as conn:
        return put_setting_in_txn(
            store, conn, tenant=tenant, campaign_id=campaign_id, kind=kind, value=value,
            updated_by=updated_by, audit_action=audit_action, auth_method=auth_method,
            audit_detail=audit_detail, record_delta=record_delta,
        )


def check_setting(
    store: CampaignStore, *, tenant: str, campaign_id: str, kind: str, value: dict[str, Any],
) -> str:
    """Validate a settings document without writing it; returns its stored blob."""
    _check_kind(kind)
    store._check(tenant, campaign_id)
    if not isinstance(value, dict):
        raise ValueError("a settings document must be a JSON object")
    blob = json.dumps(value, sort_keys=True, allow_nan=False)
    if len(blob) > MAX_SETTING_JSON_CHARS:
        raise SettingTooLarge(f"settings document exceeds {MAX_SETTING_JSON_CHARS} characters")
    return blob


def put_setting_in_txn(
    store: CampaignStore, conn: Any, *, tenant: str, campaign_id: str, kind: str,
    value: dict[str, Any], updated_by: str | None, audit_action: str | None = None,
    auth_method: str | None = None, audit_detail: str | None = None,
    record_delta: bool | None = None,
) -> dict[str, Any]:
    """`put_setting` inside the caller's write transaction `conn`, so the document
    lands together with the caller's other writes or not at all."""
    from kalos.campaigns.campaign import CampaignArchived

    blob = check_setting(store, tenant=tenant, campaign_id=campaign_id, kind=kind, value=value)
    now = time.time()
    who = updated_by[:256] if isinstance(updated_by, str) else None
    emit_delta = bool(audit_action is not None) if record_delta is None else bool(record_delta)
    row = store._row(conn, tenant, campaign_id)
    if row is None:
        raise CampaignNotFound()
    if row.archived_at is not None:
        raise CampaignArchived()
    prev_row = conn.execute(
        "SELECT value, updated_at, updated_by FROM campaign_settings "
        "WHERE campaign_id = ? AND tenant = ? AND kind = ?",
        (campaign_id, tenant, kind),
    ).fetchone()
    prev_value: dict[str, Any] | None = None
    prev_updated_at: float | None = None
    prev_updated_by: str | None = None
    if prev_row is not None:
        prev_updated_at = prev_row[1]
        prev_updated_by = prev_row[2]
        try:
            parsed = json.loads(prev_row[0])
            if isinstance(parsed, dict):
                prev_value = parsed
        except ValueError:
            prev_value = None
    delta = compute_setting_delta(
        kind,
        prev_value,
        value,
        old_updated_at=prev_updated_at,
        old_updated_by=prev_updated_by,
    )
    delta_json = json.dumps(delta, sort_keys=True, ensure_ascii=False, allow_nan=False)
    conn.execute(
        "INSERT INTO campaign_settings (campaign_id, tenant, kind, value, updated_at, updated_by) "
        "VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT(campaign_id, tenant, kind) DO UPDATE SET "
        "value = excluded.value, updated_at = excluded.updated_at, "
        "updated_by = excluded.updated_by WHERE campaign_settings.tenant = excluded.tenant",
        (campaign_id, tenant, kind, blob, now, who),
    )
    if audit_action is not None:
        if audit_detail is None and emit_delta:
            store._insert_audit(
                conn, tenant=tenant, action=audit_action, outcome="ok", subject=updated_by,
                auth_method=auth_method, campaign_id=campaign_id, detail=delta_json, now=now,
                structured_detail=True,
            )
        else:
            store._insert_audit(
                conn, tenant=tenant, action=audit_action, outcome="ok", subject=updated_by,
                auth_method=auth_method, campaign_id=campaign_id, detail=audit_detail, now=now,
            )
            if emit_delta:
                store._insert_audit(
                    conn, tenant=tenant, action=f"campaign.{kind}.delta", outcome="ok",
                    subject=updated_by, auth_method=auth_method, campaign_id=campaign_id,
                    detail=delta_json, now=now, structured_detail=True,
                )
    elif emit_delta:
        store._insert_audit(
            conn, tenant=tenant, action=f"campaign.{kind}.delta", outcome="ok",
            subject=updated_by, auth_method=auth_method, campaign_id=campaign_id,
            detail=delta_json, now=now, structured_detail=True,
        )
    return {"value": value, "updated_at": now, "updated_by": who}
