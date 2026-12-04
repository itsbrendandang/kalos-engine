"""Campaign-store loading for campaign setup documents (campaigns layer)."""
from __future__ import annotations

import functools
import logging
from collections.abc import Callable, Mapping
from typing import Any

from kalos.analysis.setup_settings import SetupInvalid, analysis_setup, normalize_setup
from kalos.campaigns.campaign import CampaignNotFound
from kalos.campaigns.campaign_settings import get_setting, put_setting_in_txn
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
    out = analysis_setup(row["value"])
    if out.get("strain_column") and not out.get("strain_level"):
        try:
            lead = lead_clone_label(store, tenant=tenant, campaign_id=cid)
        except CampaignNotFound:
            lead = None
        if lead:
            out["strain_lead"] = lead
    return out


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
    doc: dict[str, Any],
    updated_by: str | None,
    auth_method: str | None,
    then: Callable[[Any, str], None] | None = None,
) -> Callable[[Any, str], None]:
    """A publish `on_commit` hook that writes the forwarded setup inside the publish
    transaction, so the setup changes only if the analysis is published."""
    n_cqas = len(doc.get("cqa_constraints") or [])

    def _hook(conn: Any, generation: str) -> None:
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
            audit_detail=f"source=harmonize bounds={len(doc['bounds'])} cqas={n_cqas}",
        )
        if then is not None:
            then(conn, generation)

    return _hook


__all__ = ["load_setup", "setup_commit_hook", "setup_for_analysis", "with_campaign_setup"]
