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
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import APIRouter, Depends, File, Form, UploadFile
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

from kalos.api.auth import WRITE, Principal, require_scope
from kalos.api.routers.campaign_routes import (
    campaign_error_response,
    campaign_not_found_response,
)
from kalos.api.routers.campaigns import _audit, _valid_campaign_id
from kalos.assist.hooks import after_write as _assist_after_write
from kalos.campaigns.campaign import CampaignError, CampaignStore, get_campaign_store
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
    draft_harmonize_spec,
    execute_harmonize_spec,
    load_config,
)
from kalos.runtime.busy import RETRY_AFTER_SECONDS, AnalysisBusy, run_in_slot

log = logging.getLogger("kalos.portal")

router = APIRouter()

MAX_PACKET_FILES = 16
MAX_PREVIEW_ROWS = 20
MAX_CENSORED_RETURNED = 100


class _InvalidSpecError(ValueError):
    """Caller-supplied `spec_json` failed parsing or `HarmonizeSpec.validate()`."""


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


def _draft_sync(raw_files: dict[str, bytes], mode: str) -> dict[str, Any]:
    packet: LoadedPacket = load_packet_bytes(raw_files)
    cfg = load_config()
    if mode == "offline":
        cfg = replace(cfg, enabled_live=False, provider="none")
    spec = draft_harmonize_spec(packet.tables, config=cfg)
    return {
        "spec": json.loads(spec.to_json()),
        "spec_sha256": spec.spec_sha256(),
        "source_hashes": packet.source_hashes,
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

    out: dict[str, Any] = {
        "provenance": harmonized.provenance,
        "column_roles": harmonized.column_roles,
        "suggested_roles": suggested_roles,
        "join_audit": harmonized.join_audit,
        "censored_cells": harmonized.censored_cells[:MAX_CENSORED_RETURNED],
        "censored_total": len(harmonized.censored_cells),
        "dropped_columns": harmonized.dropped_columns,
        "preview_rows": _preview_rows(harmonized.frame),
    }
    if include_csv:
        out["csv"] = harmonized.frame.to_csv(index=False)
    return out


def _harmonize_for_campaign_sync(
    raw_files: dict[str, bytes],
    spec: HarmonizeSpec,
    target_override: str | None,
) -> tuple[bytes, dict[str, Any], dict[str, Any]]:
    packet = load_packet_bytes(raw_files)
    harmonized = execute_harmonize_spec(
        packet.tables, spec, source_hashes=packet.source_hashes
    )
    roles_dict = harmonized.column_roles_dict(target=target_override)
    csv_bytes = harmonized.frame.to_csv(index=False).encode("utf-8")
    if len(csv_bytes) > MAX_UPLOAD_BYTES:
        raise UploadRejected("Harmonized dataset exceeds upload size limit.", code="payload_too_large")
    meta = {
        "provenance": harmonized.provenance,
        "join_audit": harmonized.join_audit,
        "censored_cells": harmonized.censored_cells[:MAX_CENSORED_RETURNED],
        "censored_total": len(harmonized.censored_cells),
        "dropped_columns": harmonized.dropped_columns,
    }
    return csv_bytes, roles_dict, meta


@router.post("/api/harmonize/draft")
async def draft_packet_harmonize(
    files: list[UploadFile] = File(...),
    mode: Literal["auto", "offline"] = Form(default="auto"),
    _principal: Principal = Depends(require_scope(WRITE)),
) -> JSONResponse:
    """Inspect a multi-file CSV/Excel packet and draft a replayable `HarmonizeSpec`."""
    try:
        raw_files = await _read_packet_files(files)
        body = await run_in_threadpool(_draft_sync, raw_files, mode)
        return JSONResponse(body)
    except UploadRejected as rej:
        log.warning("harmonize draft rejected (%s)%s", rej.code, rejection_counts(rej))
        return _upload_rejected_response(rej)


@router.post("/api/harmonize/apply")
async def apply_packet_harmonize(
    files: list[UploadFile] = File(...),
    spec_json: str = Form(...),
    include_csv: bool = Form(default=False),
    _principal: Principal = Depends(require_scope(WRITE)),
) -> JSONResponse:
    """Execute a `HarmonizeSpec` on an uploaded packet and preview the unified dataset."""
    try:
        spec = _parse_spec(spec_json)
        raw_files = await _read_packet_files(files)
        body = await run_in_threadpool(_apply_sync, raw_files, spec, include_csv=include_csv)
        return JSONResponse(body)
    except UploadRejected as rej:
        log.warning("harmonize apply rejected (%s)%s", rej.code, rejection_counts(rej))
        return _upload_rejected_response(rej)
    except (_InvalidSpecError, KeyError, ValueError) as exc:
        log.warning("harmonize apply invalid spec: %s", scrubbed_failure(exc))
        return JSONResponse(
            {"error": "the harmonize spec is invalid or does not match the uploaded tables", "code": "invalid_spec"},
            status_code=400,
        )


@router.post("/api/campaigns/{campaign_id}/harmonize")
async def harmonize_into_campaign(
    campaign_id: str,
    files: list[UploadFile] = File(...),
    spec_json: str = Form(...),
    target: str = Form(default=""),
    anonymize: bool = Form(default=False),
    replace: bool = Form(default=False),
    principal: Principal = Depends(require_scope(WRITE)),
    store: CampaignStore = Depends(get_campaign_store),
) -> JSONResponse:
    """Harmonize a multi-file packet with an approved spec and analyze/seed the campaign."""
    from kalos.api.app import (
        _NO_GUARD,
        _run_uploaded_sync,
        _upload_target,
        upload_error_response,
    )
    from kalos.jobs import queue as jobs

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
        csv_bytes, roles_dict, harmonize_meta = await run_in_threadpool(
            _harmonize_for_campaign_sync, raw_files, spec, target.strip() or None
        )
    except UploadRejected as rej:
        response = _upload_rejected_response(rej)
        _audit(store, principal, "campaign.harmonize", response.status_code, campaign_id)
        return response
    except (_InvalidSpecError, KeyError, ValueError) as exc:
        log.warning("campaign harmonize invalid spec: %s", scrubbed_failure(exc))
        response = JSONResponse(
            {"error": "the harmonize spec is invalid or does not match the uploaded tables", "code": "invalid_spec"},
            status_code=400,
        )
        _audit(store, principal, "campaign.harmonize", 400, campaign_id)
        return response

    try:
        result = await run_in_slot(
            functools.partial(
                _run_uploaded_sync,
                csv_bytes,
                roles_dict["target"],
                anonymize,
                "harmonized_packet.csv",
                json.dumps(roles_dict),
                tenant=principal.tenant,
                store=store,
                campaign_id=campaign_id,
                expected_generation=expected_generation,
            ),
            tenant=principal.tenant,
        )
        response = JSONResponse({**result, "harmonize": harmonize_meta})
    except AnalysisBusy as busy:
        response = JSONResponse(
            {"error": str(busy), "code": "engine_busy"},
            status_code=503,
            headers={"Retry-After": str(RETRY_AFTER_SECONDS)},
        )
    except Exception as exc:  # noqa: BLE001 - mapped to the documented upload envelopes
        response = upload_error_response(exc)

    _audit(store, principal, "campaign.harmonize", response.status_code, campaign_id)
    await run_in_threadpool(
        _assist_after_write, store, principal.tenant, campaign_id, response, kind="upload"
    )
    return response


__all__ = ["router"]
