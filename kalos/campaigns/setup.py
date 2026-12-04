"""Campaign-store loading for campaign setup documents (campaigns layer)."""
from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from typing import Any

from kalos.analysis.setup_settings import (
    DEFAULT_SETUP,
    SetupInvalid,
    analysis_setup,
    check_feasible,
    normalize_setup,
)
from kalos.campaigns.campaign import CampaignError, CampaignNotFound
from kalos.campaigns.campaign_settings import (
    get_setting,
    get_setting_in_txn,
    put_setting_in_txn,
)
from kalos.campaigns.clone_registry import lead_clone_label

log = logging.getLogger("kalos.portal")


def load_setup(store: Any, *, tenant: str, campaign_id: str) -> dict[str, Any] | None:
    """The stored setting row `{value (normalized), updated_at, updated_by}` or
    None when never set. Raises `CampaignNotFound`; raises `SetupInvalid` when the
    stored document no longer normalizes (fail closed, never silently ignored)."""
    row = get_setting(store, tenant=tenant, campaign_id=campaign_id, kind="setup")
    if row is None:
        return None
    value = row.get("value")
    if not isinstance(value, Mapping):
        raise SetupInvalid("setup_unreadable", "the stored setup could not be read")
    return {**row, "value": normalize_setup(value)}


def setup_for_analysis(
    store: Any, *, tenant: str, campaign_id: str | None
) -> dict[str, Any] | None:
    """The `_analyze(setup=...)` mapping for a campaign (`campaign_id=None` = the
    tenant's default campaign), or None when nothing is stored."""
    cid = campaign_id or store.default_campaign_id(tenant=tenant)
    if cid is None:
        return None
    try:
        row = load_setup(store, tenant=tenant, campaign_id=cid)
    except CampaignNotFound:
        return None
    except SetupInvalid:
        log.warning("stored campaign setup is unreadable; proposals will be withheld")
        return {"unreadable": True, "hash": None}
    if row is None:
        return None
    return campaign_analysis_setup(store, tenant=tenant, campaign_id=cid, doc=row["value"])


def campaign_analysis_setup(
    store: Any, *, tenant: str, campaign_id: str, doc: Mapping[str, Any]
) -> dict[str, Any]:
    """The `_analyze(setup=...)` mapping for the normalized setup `doc` of a campaign,
    with the registry's lead clone as `strain_lead` when no `strain_level` is set."""
    out = analysis_setup(doc)
    if out.get("strain_column") and not out.get("strain_level"):
        try:
            lead = lead_clone_label(store, tenant=tenant, campaign_id=campaign_id)
        except CampaignNotFound:
            lead = None
        if lead:
            out["strain_lead"] = lead
    return out


def merge_forwarded_setup(
    existing: Mapping[str, Any] | None, forward: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge harmonize-derived `forward` (`bounds`, `cqa_constraints`, `replace`) into
    the stored setup `existing`: stored bounds and CQA columns win unless `replace`.
    Returns the normalized, feasibility-checked document; raises `SetupInvalid`."""
    bounds = dict(forward.get("bounds") or {})
    cqa_constraints = [dict(c) for c in forward.get("cqa_constraints") or []]
    if existing is not None and not forward.get("replace"):
        base_doc = dict(existing)
        base_doc["bounds"] = {**bounds, **dict(base_doc.get("bounds") or {})}
        if cqa_constraints:
            merged_cqa = list(base_doc.get("cqa_constraints") or [])
            seen = {str(c.get("column")) for c in merged_cqa if isinstance(c, Mapping)}
            merged_cqa.extend(c for c in cqa_constraints if c["column"] not in seen)
            base_doc["cqa_constraints"] = merged_cqa
    else:
        base_doc = {**DEFAULT_SETUP, "bounds": bounds}
        if cqa_constraints:
            base_doc["cqa_constraints"] = cqa_constraints
    doc = normalize_setup(base_doc)
    check_feasible({k: (v["lo"], v["hi"]) for k, v in doc["bounds"].items()}, doc["linear_constraints"])
    return doc


def _readable_setup(row: Mapping[str, Any] | None) -> dict[str, Any] | None:
    value = row.get("value") if row is not None else None
    if not isinstance(value, Mapping):
        return None
    try:
        return normalize_setup(value)
    except SetupInvalid:
        return None


def forwarded_setup_doc(
    store: Any, *, tenant: str, campaign_id: str, forward: Mapping[str, Any]
) -> dict[str, Any]:
    """`merge_forwarded_setup` against the campaign's setup as stored now."""
    try:
        row = get_setting(store, tenant=tenant, campaign_id=campaign_id, kind="setup")
    except CampaignError:
        row = None
    return merge_forwarded_setup(_readable_setup(row), forward)


def with_campaign_setup(
    analyze: Any, store: Any, *, tenant: str, campaign_id: str | None
) -> Any:
    """`analyze` (None = `kalos.portal.analysis._analyze`) bound to the campaign's
    setup, or `analyze` unchanged when the campaign has no stored setup."""
    setup = setup_for_analysis(store, tenant=tenant, campaign_id=campaign_id)
    if setup is None:
        return analyze
    if analyze is None:
        from kalos.analysis.run import _analyze as analyze
    return functools.partial(analyze, setup=setup)


def setup_commit_hook(
    store: Any,
    *,
    tenant: str,
    campaign_id: str,
    forward: Mapping[str, Any],
    updated_by: str | None,
    auth_method: str | None,
    then: Callable[[Any, str], None] | None = None,
) -> Callable[[Any, str], None]:
    """A publish `on_commit` hook that merges `forward` into the setup stored at
    commit time and writes it inside the publish transaction, so the setup changes
    only if the analysis is published and a concurrent setup edit is not lost."""

    def _hook(conn: Any, generation: str) -> None:
        current = get_setting_in_txn(store, conn, tenant=tenant, campaign_id=campaign_id, kind="setup")
        doc = merge_forwarded_setup(_readable_setup(current), forward)
        put_setting_in_txn(
            store,
            conn,
            tenant=tenant,
            campaign_id=campaign_id,
            kind="setup",
            value=doc,
            updated_by=updated_by,
            audit_action="campaign.setup",
            auth_method=auth_method,
            audit_detail=(
                f"source=harmonize bounds={len(doc['bounds'])} "
                f"cqas={len(forward.get('cqa_constraints') or [])}"
            ),
        )
        if then is not None:
            then(conn, generation)

    return _hook

__all__ = [
    "campaign_analysis_setup",
    "forwarded_setup_doc",
    "load_setup",
    "merge_forwarded_setup",
    "setup_commit_hook",
    "setup_for_analysis",
    "with_campaign_setup",
]
