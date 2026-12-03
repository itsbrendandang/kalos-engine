"""Multi-file biomanufacturing packet harmonization endpoints.

Exposes the human-in-the-loop workflow:
  1. `POST /api/harmonize/draft`   — inspect uploaded CSV/Excel packet and draft a `HarmonizeSpec`.
  2. `POST /api/harmonize/apply`   — dry-run an approved/edited `HarmonizeSpec` and preview results.
  3. `POST /api/campaigns/{id}/harmonize` — execute an approved `HarmonizeSpec` and seed/analyze the campaign.
"""
from __future__ import annotations

import functools
import json
import logging
import math
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, Query, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from kalos.analysis.pipeline import compute_upload_analysis, preflight_upload
from kalos.analysis.setup_settings import (
    DEFAULT_SETUP,
    SetupInvalid,
    analysis_setup,
    check_feasible,
    normalize_setup,
)
from kalos.api.auth import WRITE, Principal, require_scope
from kalos.api.governance import QuotaExceededError, TenantGovernance
from kalos.api.routers.campaign_routes import (
    campaign_error_response,
    campaign_not_found_response,
)
from kalos.api.routers.campaigns import _audit, _auth_method, _valid_campaign_id
from kalos.assist.hooks import after_write as _assist_after_write
from kalos.campaigns.campaign import CampaignError, CampaignStore, get_campaign_store
from kalos.campaigns.campaign_settings import SettingTooLarge, put_setting
from kalos.campaigns.publish import publish_upload_analysis
from kalos.campaigns.setup import load_setup, setup_for_analysis
from kalos.ingest.packet import LoadedPacket, load_packet_bytes
from kalos.ingest.uploads import (
    MAX_UPLOAD_BYTES,
    UploadRejected,
    rejection_counts,
    scrubbed_failure,
)
from kalos.normalize import (
    HarmonizedPacketResult,
    HarmonizeSpec,
    NormalizeConfig,
    draft_harmonize_spec,
    execute_harmonize_spec,
    load_config,
)
from kalos.providers.ollama_provider import is_loopback_url as _ollama_is_loopback_url
from kalos.providers.openai_compatible_provider import (
    is_loopback_url as _openai_is_loopback_url,
)
from kalos.runtime.busy import RETRY_AFTER_SECONDS, AnalysisBusy, run_in_slot

log = logging.getLogger("kalos.portal")

router = APIRouter()

MAX_PACKET_FILES = 16
MAX_PREVIEW_ROWS = 20
MAX_CENSORED_RETURNED = 100


class _InvalidSpecError(ValueError):
    """Caller-supplied `spec_json` failed parsing or `HarmonizeSpec.validate()`."""


# Optional Wave-2 integration hook; `integrator` or tests may override or
# provide `kalos.jobs.queue.enqueue_harmonize`.
_enqueue_harmonize_fn: Callable[..., dict[str, Any]] | None = None


def _is_external_llm_config(cfg: NormalizeConfig) -> bool:
    """Return True iff `cfg` would attempt a non-local / remote LLM call."""
    if not cfg.enabled_live or cfg.provider == "none":
        return False
    if cfg.provider == "ollama":
        return not _ollama_is_loopback_url(cfg.ollama_url)
    if cfg.provider == "openai":
        return not _openai_is_loopback_url(cfg.openai_url)
    return True  # anthropic (or any remote hosted provider)


def _external_llm_denied_response(tenant: str, cfg: NormalizeConfig) -> JSONResponse | None:
    """Return HTTP 403 if `cfg` uses an external/remote LLM and `tenant` disallows it."""
    if not _is_external_llm_config(cfg):
        return None
    try:
        TenantGovernance.from_env().check_external_llm_allowed(tenant)
    except QuotaExceededError as exc:
        return JSONResponse(exc.to_dict(), status_code=403)
    return None


def _owned_campaign_id(
    store: CampaignStore, tenant: str, campaign_id: str | None
) -> str | None:
    """Resolve `campaign_id` for auditing only when valid and owned by `tenant`."""
    if not campaign_id or not _valid_campaign_id(campaign_id):
        return None
    try:
        store.campaign_info(tenant=tenant, campaign_id=campaign_id)
    except CampaignError:
        return None
    return campaign_id


def _continuous_features_from_roles(roles_dict: dict[str, Any] | None) -> set[str] | None:
    if not roles_dict:
        return None
    feats = {str(f) for f in roles_dict.get("features") or []}
    cats = {str(c) for c in roles_dict.get("categoricals") or []}
    return feats - cats


def _prepare_forwarded_setup(
    store: CampaignStore,
    *,
    tenant: str,
    campaign_id: str,
    spec: HarmonizeSpec,
    roles_dict: dict[str, Any],
    frame: pd.DataFrame,
    replace_existing: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Validate and build the setup document in memory without mutating `store`."""
    cqa_cols = spec.cqa_targets()
    cqa_bounds = spec.cqa_bounds()
    all_bounds = spec.bounded_features()
    cont = _continuous_features_from_roles(roles_dict) or set()
    candidate_bounds = spec.setup_bounds(continuous_features=cont)

    # Filter out any bounds that do not overlap observed finite values in the harmonized frame
    # so we never persist a setup document that fails dataset validation.
    valid_bounds: dict[str, dict[str, float]] = {}
    skipped_bounds: list[str] = []
    for name in sorted(spec.operating_bounds):
        if name not in candidate_bounds:
            skipped_bounds.append(name)
            continue
        b = candidate_bounds[name]
        if name in frame.columns:
            col_vals = pd.to_numeric(frame[name], errors="coerce").dropna()
            if not col_vals.empty:
                obs_lo, obs_hi = float(col_vals.min()), float(col_vals.max())
                if min(b["hi"], obs_hi) <= max(b["lo"], obs_lo):
                    skipped_bounds.append(name)
                    continue
        valid_bounds[name] = b

    cqa_constraints: list[dict[str, Any]] = []
    target_name = str(roles_dict.get("target") or "")
    for col_name in sorted(cqa_bounds):
        if col_name == target_name or col_name in cont or col_name not in frame.columns:
            continue
        cb = cqa_bounds[col_name]
        lo_v = cb.get("lo")
        hi_v = cb.get("hi")
        if lo_v is None and hi_v is None:
            continue
        cqa_constraints.append({
            "column": col_name,
            "lower": lo_v,
            "upper": hi_v,
            "hard": True,
        })

    summary: dict[str, Any] = {
        "applied": False,
        "bounds": valid_bounds,
        "all_operating_bounds": all_bounds,
        "cqa_columns": cqa_cols,
        "cqa_bounds": cqa_bounds,
        "cqa_constraints": cqa_constraints,
        "skipped_bounds": skipped_bounds,
    }
    if not valid_bounds and not cqa_constraints:
        return None, summary

    try:
        existing_row = load_setup(store, tenant=tenant, campaign_id=campaign_id)
    except (CampaignError, SetupInvalid):
        existing_row = None

    if existing_row is not None and not replace_existing:
        base_doc = dict(existing_row["value"])
        merged_bounds = {**valid_bounds, **dict(base_doc.get("bounds") or {})}
        base_doc["bounds"] = merged_bounds
        if cqa_constraints:
            existing_cqa = list(base_doc.get("cqa_constraints") or [])
            seen_cqa = {str(c.get("column")) for c in existing_cqa if isinstance(c, dict)}
            for entry in cqa_constraints:
                if entry["column"] not in seen_cqa:
                    existing_cqa.append(entry)
                    seen_cqa.add(entry["column"])
            base_doc["cqa_constraints"] = existing_cqa
    else:
        base_doc = {
            **DEFAULT_SETUP,
            "bounds": valid_bounds,
        }
        if cqa_constraints:
            base_doc["cqa_constraints"] = cqa_constraints

    try:
        doc = normalize_setup(base_doc)
        check_feasible(
            {k: (v["lo"], v["hi"]) for k, v in doc["bounds"].items()},
            doc["linear_constraints"],
        )
    except SetupInvalid as exc:
        log.warning("could not forward harmonize operating_bounds to setup: %s", scrubbed_failure(exc))
        return None, summary
    summary["bounds"] = doc["bounds"]
    return doc, summary


def _persist_forwarded_setup(
    store: CampaignStore,
    *,
    tenant: str,
    campaign_id: str,
    doc: dict[str, Any] | None,
    summary: dict[str, Any],
    principal: Principal,
) -> dict[str, Any]:
    """Persist validated forwarded setup AFTER analysis/enqueue has succeeded."""
    if doc is None:
        return summary
    cqa_cols = summary.get("cqa_columns") or []
    try:
        put_setting(
            store,
            tenant=tenant,
            campaign_id=campaign_id,
            kind="setup",
            value=doc,
            updated_by=principal.subject,
            audit_action="campaign.setup",
            auth_method=_auth_method(principal),
            audit_detail=(
                f"source=harmonize bounds={len(doc['bounds'])} cqas={len(cqa_cols)}"
            ),
        )
        summary["applied"] = True
    except (SetupInvalid, SettingTooLarge, CampaignError) as exc:
        log.warning("could not persist harmonize setup: %s", scrubbed_failure(exc))
    return summary


def enqueue_harmonize_job(
    store: CampaignStore,
    *,
    tenant: str,
    campaign_id: str,
    csv_bytes: bytes,
    roles_dict: dict[str, Any],
    anonymize: bool,
    replace: bool,
    requested_by: str | None,
    spec_json: str,
    harmonize_meta: dict[str, Any],
    enqueue_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Validate queue limits + preflight and enqueue a harmonized dataset job."""
    from kalos.jobs import queue as jobs

    settings = jobs.job_settings()
    if not settings.enabled:
        raise jobs.JobsDisabled()

    roles_json = json.dumps(roles_dict)
    jobs.check_queue_capacity(store, tenant=tenant)
    jobs.check_roles(roles_json)
    jobs.check_no_pending_upload(store, tenant=tenant, campaign_id=campaign_id)

    preflight_upload(
        csv_bytes,
        roles_dict["target"],
        anonymize,
        "harmonized_packet.csv",
        roles_json,
    )

    hook = enqueue_fn or _enqueue_harmonize_fn or getattr(jobs, "enqueue_harmonize", None)
    if hook is not None:
        return hook(
            store,
            tenant=tenant,
            campaign_id=campaign_id,
            raw=csv_bytes,
            filename="harmonized_packet.csv",
            target=roles_dict["target"],
            anonymize=anonymize,
            roles=roles_json,
            sheet=None,
            requested_by=requested_by,
            replace=replace,
            spec_json=spec_json,
            harmonize_meta=harmonize_meta,
        )

    return jobs.enqueue(
        store,
        tenant=tenant,
        campaign_id=campaign_id,
        raw=csv_bytes,
        filename="harmonized_packet.csv",
        target=roles_dict["target"],
        anonymize=anonymize,
        roles=roles_json,
        sheet=None,
        requested_by=requested_by,
        replace=replace,
    )


def _job_error_response(exc: CampaignError) -> JSONResponse:
    from kalos.jobs import queue as jobs

    if isinstance(exc, jobs.JobsDisabled):
        return JSONResponse({"error": str(exc), "code": "service_unavailable"}, status_code=503)
    if isinstance(exc, (jobs.UploadPending, jobs.JobPending, jobs.CampaignHasRuns)):
        return JSONResponse({"error": str(exc), "code": exc.code}, status_code=409)
    if isinstance(exc, (jobs.QueueFull, jobs.EngineQueueFull)):
        return JSONResponse(
            {"error": str(exc), "code": "rate_limited"},
            status_code=429,
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    if isinstance(exc, jobs.JobTooLarge):
        return JSONResponse({"error": str(exc), "code": "payload_too_large"}, status_code=413)
    return campaign_error_response(exc)


def _upload_rejected_response(rej: UploadRejected) -> JSONResponse:
    status = 413 if rej.code == "payload_too_large" else 400
    return JSONResponse(rej.to_body(), status_code=status)


async def _read_packet_files(files: list[UploadFile]) -> dict[str, bytes]:
    if not files:
        raise UploadRejected("No files provided in packet.", code="empty_packet")
    if len(files) > MAX_PACKET_FILES:
        raise UploadRejected(
            f"Too many files in packet (maximum {MAX_PACKET_FILES}).",
            code="too_many_files",
        )
    out: dict[str, bytes] = {}
    total_bytes = 0
    for idx, upload in enumerate(files):
        raw = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(raw) > MAX_UPLOAD_BYTES:
            raise UploadRejected("The uploaded file is too large.", code="payload_too_large")
        total_bytes += len(raw)
        if total_bytes > MAX_UPLOAD_BYTES * 4:
            raise UploadRejected("Combined packet size exceeds limit.", code="payload_too_large")
        base_name = Path(upload.filename or f"file_{idx + 1}.csv").name or f"file_{idx + 1}.csv"
        name = base_name
        suffix_idx = 2
        while name in out:
            p = Path(base_name)
            name = f"{p.stem}_{suffix_idx}{p.suffix}"
            suffix_idx += 1
        out[name] = raw
    return out


def _parse_spec(spec_json: str) -> HarmonizeSpec:
    try:
        spec = HarmonizeSpec.from_json(spec_json)
        spec.validate()
    except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
        raise _InvalidSpecError("invalid harmonize spec") from exc
    return spec


def _json_safe_cell(val: Any) -> Any:
    if val is None or val is pd.NA or val is pd.NaT:
        return None
    if hasattr(val, "item"):
        val = val.item()
    if isinstance(val, float):
        return val if math.isfinite(val) else None
    if isinstance(val, (str, int, bool)):
        return val
    return str(val)


def _preview_rows(df: pd.DataFrame, limit: int = MAX_PREVIEW_ROWS) -> list[dict[str, Any]]:
    cols = [str(c) for c in df.columns]
    rows: list[dict[str, Any]] = []
    for raw_row in df.head(limit).itertuples(index=False, name=None):
        rows.append({col: _json_safe_cell(val) for col, val in zip(cols, raw_row, strict=True)})
    return rows


def _draft_sync(
    raw_files: dict[str, bytes], mode: str, *, cfg: NormalizeConfig | None = None
) -> dict[str, Any]:
    packet: LoadedPacket = load_packet_bytes(raw_files)
    resolved_cfg = cfg if cfg is not None else load_config()
    if mode == "offline":
        resolved_cfg = replace(resolved_cfg, enabled_live=False, provider="none")
    spec = draft_harmonize_spec(packet.tables, config=resolved_cfg)
    return {
        "spec": json.loads(spec.to_json()),
        "spec_sha256": spec.spec_sha256(),
        "source_hashes": packet.source_hashes,
        "detected_instruments": packet.detected_instruments,
        "tables": [
            {
                "table_id": tid,
                "n_rows": int(len(df)),
                "columns": [str(c) for c in df.columns],
            }
            for tid, df in packet.tables.items()
        ],
        "warnings": packet.warnings,
        "created_by": spec.created_by,
        "model": spec.model,
        "provider_path": spec.provider_path,
        "provider_attempts": spec.provider_attempts,
    }


def _apply_sync(
    raw_files: dict[str, bytes],
    spec: HarmonizeSpec,
    *,
    include_csv: bool,
) -> dict[str, Any]:
    packet = load_packet_bytes(raw_files)
    harmonized: HarmonizedPacketResult = execute_harmonize_spec(
        packet.tables, spec, source_hashes=packet.source_hashes
    )
    suggested_roles: dict[str, Any] | None = None
    if spec.primary_target and spec.primary_target in harmonized.frame.columns:
        suggested_roles = harmonized.column_roles_dict()

    cont_features = _continuous_features_from_roles(suggested_roles)
    out: dict[str, Any] = {
        "provenance": harmonized.provenance,
        "column_roles": harmonized.column_roles,
        "suggested_roles": suggested_roles,
        "join_audit": harmonized.join_audit,
        "censored_cells": harmonized.censored_cells[:MAX_CENSORED_RETURNED],
        "censored_total": len(harmonized.censored_cells),
        "dropped_columns": harmonized.dropped_columns,
        "operating_bounds": spec.bounded_features(),
        "cqa_columns": spec.cqa_targets(),
        "cqa_bounds": spec.cqa_bounds(),
        "setup_preview": spec.to_setup_document(continuous_features=cont_features),
        "preview_rows": _preview_rows(harmonized.frame),
    }
    if include_csv:
        out["csv"] = harmonized.frame.to_csv(index=False)
    return out


def _harmonize_for_campaign_sync(
    raw_files: dict[str, bytes],
    spec: HarmonizeSpec,
    target_override: str | None,
) -> tuple[bytes, dict[str, Any], dict[str, Any], pd.DataFrame]:
    packet = load_packet_bytes(raw_files)
    harmonized = execute_harmonize_spec(
        packet.tables, spec, source_hashes=packet.source_hashes
    )
    roles_dict = harmonized.column_roles_dict(target=target_override)
    csv_bytes = harmonized.frame.to_csv(index=False).encode("utf-8")
    if len(csv_bytes) > MAX_UPLOAD_BYTES:
        raise UploadRejected("Harmonized dataset exceeds upload size limit.", code="payload_too_large")
    meta: dict[str, Any] = {
        "provenance": harmonized.provenance,
        "source_hashes": dict(harmonized.provenance.get("source_hashes") or {}),
        "harmonize_spec": json.loads(spec.to_json()),
        "join_audit": harmonized.join_audit,
        "censored_cells": harmonized.censored_cells[:MAX_CENSORED_RETURNED],
        "censored_total": len(harmonized.censored_cells),
        "dropped_columns": harmonized.dropped_columns,
        "operating_bounds": spec.bounded_features(),
        "cqa_columns": spec.cqa_targets(),
        "cqa_bounds": spec.cqa_bounds(),
    }
    return csv_bytes, roles_dict, meta, harmonized.frame


def _spec_value_error_response(exc: Exception) -> JSONResponse:
    if isinstance(exc, ValueError) and "ambiguous feed trajectory" in str(exc):
        return JSONResponse(
            {
                "error": (
                    "A feed column has an ambiguous trajectory without an unambiguous "
                    "cumulative or bolus header hint; set explicit feed_mode "
                    "('cumulative' or 'bolus') in the harmonize spec."
                ),
                "code": "ambiguous_feed_mode",
            },
            status_code=400,
        )
    return JSONResponse(
        {"error": "the harmonize spec is invalid or does not match the uploaded tables", "code": "invalid_spec"},
        status_code=400,
    )


def _run_harmonized_upload_sync(
    csv_bytes: bytes,
    target: str,
    anonymize: bool,
    roles_json: str,
    *,
    tenant: str,
    store: CampaignStore,
    campaign_id: str,
    expected_generation: Any,
    pending_setup_doc: dict[str, Any] | None,
    setup_summary: dict[str, Any],
    harmonize_meta: dict[str, Any],
    principal: Principal,
) -> dict[str, Any]:
    """Run analysis + publish harmonized provenance atomically, then persist setup."""
    import time

    from kalos.api import app as api_app

    setup_for_fit = (
        analysis_setup(pending_setup_doc)
        if pending_setup_doc is not None
        else setup_for_analysis(store, tenant=tenant, campaign_id=campaign_id)
    )
    gov = TenantGovernance.from_env()
    base_analyze = api_app._analyze

    def _guarded_analyze(df_in: pd.DataFrame, *args: Any, **kwargs: Any) -> dict[str, Any]:
        gov.check_row_quota(tenant, len(df_in))
        t0 = time.monotonic()
        try:
            return base_analyze(df_in, *args, **kwargs)
        finally:
            api_app.record_fit_duration(time.monotonic() - t0)

    cqa_cons = setup_summary.get("cqa_constraints") or None
    df, result = compute_upload_analysis(
        csv_bytes,
        target,
        anonymize,
        "harmonized_packet.csv",
        roles_json,
        analyze=_guarded_analyze,
        setup=setup_for_fit,
        cqa_constraints=cqa_cons,
    )

    persisted_summary = dict(setup_summary)
    if pending_setup_doc is not None:
        persisted_summary["applied"] = True
    full_meta = {**harmonize_meta, "setup_forwarded": persisted_summary}
    published_result: dict[str, Any] = {
        **result,
        "harmonize": full_meta,
        "harmonize_spec": harmonize_meta.get("harmonize_spec"),
    }

    publish_kwargs: dict[str, Any] = (
        {} if expected_generation is api_app._NO_GUARD else {"expected_generation": expected_generation}
    )
    generation = publish_upload_analysis(
        store,
        published_result,
        "harmonized_packet.csv",
        tenant=tenant,
        campaign_id=campaign_id,
        df=df,
        **publish_kwargs,
    )
    # Persist setup ONLY after analysis and campaign publish have succeeded.
    persisted_summary = _persist_forwarded_setup(
        store,
        tenant=tenant,
        campaign_id=campaign_id,
        doc=pending_setup_doc,
        summary=persisted_summary,
        principal=principal,
    )
    full_meta["setup_forwarded"] = persisted_summary
    return {**published_result, "rows_stored": generation is not None, "harmonize": full_meta}


@router.post("/api/harmonize/draft")
async def draft_packet_harmonize(
    files: list[UploadFile] = File(...),
    mode: Literal["auto", "offline"] = Form(default="auto"),
    campaign_id: str | None = Form(default=None),
    principal: Principal = Depends(require_scope(WRITE)),
    store: CampaignStore = Depends(get_campaign_store),
) -> JSONResponse:
    """Inspect a multi-file CSV/Excel packet and draft a replayable `HarmonizeSpec`."""
    audited_cid = _owned_campaign_id(store, principal.tenant, campaign_id)
    cfg = load_config()
    if mode == "offline":
        cfg = replace(cfg, enabled_live=False, provider="none")
    if (denied := _external_llm_denied_response(principal.tenant, cfg)) is not None:
        _audit(
            store,
            principal,
            "harmonize.draft",
            403,
            audited_cid,
            detail="code=external_llm_denied",
        )
        return denied

    try:
        raw_files = await _read_packet_files(files)
        body = await run_in_threadpool(_draft_sync, raw_files, mode, cfg=cfg)
        response = JSONResponse(body)
        detail = (
            f"mode={mode} created_by={body.get('created_by')} "
            f"tables={len(body.get('tables') or [])}"
        )
        _audit(store, principal, "harmonize.draft", 200, audited_cid, detail=detail)
        return response
    except UploadRejected as rej:
        log.warning("harmonize draft rejected (%s)%s", rej.code, rejection_counts(rej))
        response = _upload_rejected_response(rej)
        _audit(
            store,
            principal,
            "harmonize.draft",
            response.status_code,
            audited_cid,
            detail=f"code={rej.code}" if rej.code else None,
        )
        return response


@router.post("/api/harmonize/apply")
async def apply_packet_harmonize(
    files: list[UploadFile] = File(...),
    spec_json: str = Form(...),
    include_csv: bool = Form(default=False),
    campaign_id: str | None = Form(default=None),
    principal: Principal = Depends(require_scope(WRITE)),
    store: CampaignStore = Depends(get_campaign_store),
) -> JSONResponse:
    """Execute a `HarmonizeSpec` on an uploaded packet and preview the unified dataset."""
    audited_cid = _owned_campaign_id(store, principal.tenant, campaign_id)
    try:
        spec = _parse_spec(spec_json)
        raw_files = await _read_packet_files(files)
        body = await run_in_threadpool(_apply_sync, raw_files, spec, include_csv=include_csv)
        detail = (
            f"spec_sha256={spec.spec_sha256()[:16]} "
            f"n_runs={body['provenance']['n_runs']}"
        )
        _audit(store, principal, "harmonize.apply", 200, audited_cid, detail=detail)
        return JSONResponse(body)
    except UploadRejected as rej:
        log.warning("harmonize apply rejected (%s)%s", rej.code, rejection_counts(rej))
        response = _upload_rejected_response(rej)
        _audit(
            store,
            principal,
            "harmonize.apply",
            response.status_code,
            audited_cid,
            detail=f"code={rej.code}" if rej.code else None,
        )
        return response
    except (_InvalidSpecError, KeyError, ValueError) as exc:
        log.warning("harmonize apply invalid spec: %s", scrubbed_failure(exc))
        response = _spec_value_error_response(exc)
        err_code = "ambiguous_feed_mode" if "ambiguous feed trajectory" in str(exc) else "invalid_spec"
        _audit(store, principal, "harmonize.apply", 400, audited_cid, detail=f"code={err_code}")
        return response


@router.post("/api/campaigns/{campaign_id}/harmonize")
async def harmonize_into_campaign(
    campaign_id: str,
    files: list[UploadFile] = File(...),
    spec_json: str = Form(...),
    target: str = Form(default=""),
    anonymize: bool = Form(default=False),
    replace: bool = Form(default=False),
    async_job: bool = Form(default=False),
    async_job_query: bool = Query(default=False, alias="async_job"),
    principal: Principal = Depends(require_scope(WRITE)),
    store: CampaignStore = Depends(get_campaign_store),
) -> JSONResponse:
    """Harmonize a multi-file packet with an approved spec and analyze/seed the campaign."""
    from kalos.api.app import (
        _NO_GUARD,
        _upload_target,
        upload_error_response,
    )
    from kalos.jobs import queue as jobs

    use_async = async_job or async_job_query

    if not _valid_campaign_id(campaign_id):
        return campaign_not_found_response()

    try:
        info = store.campaign_info(tenant=principal.tenant, campaign_id=campaign_id)
    except CampaignError as exc:
        response = campaign_error_response(exc)
        _audit(store, principal, "campaign.harmonize", response.status_code, campaign_id)
        return response

    if info["archived"]:
        response = JSONResponse(
            {"error": "the campaign is archived; it can be read but not changed", "code": "campaign_archived"},
            status_code=409,
        )
        _audit(store, principal, "campaign.harmonize", 409, campaign_id)
        return response

    try:
        _cid, generation, awaiting, measured = _upload_target(
            store, tenant=principal.tenant, campaign_id=campaign_id
        )
    except CampaignError as exc:
        response = campaign_error_response(exc)
        _audit(store, principal, "campaign.harmonize", response.status_code, campaign_id)
        return response

    if (awaiting or measured) and not replace:
        refusal = jobs.CampaignHasRuns(awaiting, measured)
        response = JSONResponse({"error": str(refusal), "code": refusal.code}, status_code=409)
        _audit(store, principal, "campaign.harmonize", 409, campaign_id)
        return response

    expected_generation = _NO_GUARD if replace else generation

    try:
        spec = _parse_spec(spec_json)
        raw_files = await _read_packet_files(files)
        csv_bytes, roles_dict, harmonize_meta, harmonized_frame = await run_in_threadpool(
            _harmonize_for_campaign_sync, raw_files, spec, target.strip() or None
        )
    except UploadRejected as rej:
        response = _upload_rejected_response(rej)
        _audit(store, principal, "campaign.harmonize", response.status_code, campaign_id)
        return response
    except (_InvalidSpecError, KeyError, ValueError) as exc:
        log.warning("campaign harmonize invalid spec: %s", scrubbed_failure(exc))
        response = _spec_value_error_response(exc)
        err_code = "ambiguous_feed_mode" if "ambiguous feed trajectory" in str(exc) else "invalid_spec"
        _audit(store, principal, "campaign.harmonize", 400, campaign_id, detail=f"code={err_code}")
        return response

    pending_setup_doc, setup_summary = await run_in_threadpool(
        functools.partial(
            _prepare_forwarded_setup,
            store,
            tenant=principal.tenant,
            campaign_id=campaign_id,
            spec=spec,
            roles_dict=roles_dict,
            frame=harmonized_frame,
            replace_existing=replace,
        )
    )

    if use_async:
        try:
            settings = jobs.job_settings()
        except ValueError:
            response = JSONResponse(
                {"error": "background jobs are misconfigured", "code": "jobs_misconfigured"},
                status_code=503,
            )
            _audit(store, principal, "campaign.harmonize.submit", 503, campaign_id)
            return response
        if not settings.enabled:
            response = _job_error_response(jobs.JobsDisabled())
            _audit(store, principal, "campaign.harmonize.submit", response.status_code, campaign_id)
            return response
        try:
            jobs.check_queue_capacity(store, tenant=principal.tenant)
            jobs.check_no_pending_upload(store, tenant=principal.tenant, campaign_id=campaign_id)
        except CampaignError as exc:
            response = _job_error_response(exc)
            _audit(store, principal, "campaign.harmonize.submit", response.status_code, campaign_id)
            return response

        expected_summary = dict(setup_summary)
        if pending_setup_doc is not None:
            expected_summary["applied"] = True
        harmonize_meta["setup_forwarded"] = expected_summary

        try:
            job = await run_in_threadpool(
                functools.partial(
                    enqueue_harmonize_job,
                    store,
                    tenant=principal.tenant,
                    campaign_id=campaign_id,
                    csv_bytes=csv_bytes,
                    roles_dict=roles_dict,
                    anonymize=anonymize,
                    replace=replace,
                    requested_by=principal.subject,
                    spec_json=spec_json,
                    harmonize_meta=harmonize_meta,
                )
            )
        except CampaignError as exc:
            response = _job_error_response(exc)
            _audit(store, principal, "campaign.harmonize.submit", response.status_code, campaign_id)
            return response
        except Exception as exc:  # noqa: BLE001
            response = upload_error_response(exc)
            _audit(store, principal, "campaign.harmonize.submit", response.status_code, campaign_id)
            return response

        if pending_setup_doc is not None:
            harmonize_meta["setup_forwarded"] = await run_in_threadpool(
                functools.partial(
                    _persist_forwarded_setup,
                    store,
                    tenant=principal.tenant,
                    campaign_id=campaign_id,
                    doc=pending_setup_doc,
                    summary=dict(setup_summary),
                    principal=principal,
                )
            )

        response = JSONResponse(
            {"job": job, "harmonize": harmonize_meta},
            status_code=202,
            headers={"Location": f"/api/jobs/{job['id']}"},
        )
        _audit(
            store,
            principal,
            "campaign.harmonize.submit",
            202,
            campaign_id,
            detail=f"job_id={job['id']} spec_sha256={spec.spec_sha256()[:16]}",
        )
        return response

    try:
        out_body = await run_in_slot(
            functools.partial(
                _run_harmonized_upload_sync,
                csv_bytes,
                roles_dict["target"],
                anonymize,
                json.dumps(roles_dict),
                tenant=principal.tenant,
                store=store,
                campaign_id=campaign_id,
                expected_generation=expected_generation,
                pending_setup_doc=pending_setup_doc,
                setup_summary=setup_summary,
                harmonize_meta=harmonize_meta,
                principal=principal,
            ),
            tenant=principal.tenant,
        )
        response = JSONResponse(out_body)
    except AnalysisBusy as busy:
        response = JSONResponse(
            {"error": str(busy), "code": "engine_busy"},
            status_code=503,
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    except Exception as exc:  # noqa: BLE001 - mapped to the documented upload envelopes
        response = upload_error_response(exc)

    _audit(
        store,
        principal,
        "campaign.harmonize",
        response.status_code,
        campaign_id,
        detail=f"spec_sha256={spec.spec_sha256()[:16]}",
    )
    await run_in_threadpool(
        _assist_after_write, store, principal.tenant, campaign_id, response, kind="upload"
    )
    return response


__all__ = ["enqueue_harmonize_job", "router"]
