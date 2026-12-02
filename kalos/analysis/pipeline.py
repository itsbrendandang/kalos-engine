"""The upload-analysis pipeline, shared by the sync upload routes
(`/api/run`, `/api/campaigns/{id}/upload`) and the background-job worker
(kalos/portal/job_worker.py), so both paths compute and publish an analysis
with the SAME code.

Three steps:

- `preflight_upload`: parse + every pre-fit refusal `_analyze` would raise
  (shape, target, constant target, no process inputs, row caps). Cheap (pandas
  only, no torch), so a background job is refused with the sync route's 400
  BEFORE it is queued.
- `compute_upload_analysis`: parse + `_analyze` (the CPU-heavy part). Pure: it
  writes nothing.
- `publish_upload_analysis`: seed the campaign and publish the analysis in one
  store transaction (`CampaignStore.seed`). A job passes `expected_generation`
  (compare-and-swap) and `on_commit` (marks the job succeeded in the same
  transaction), so a stale or cancelled job can never overwrite newer state.

Torch-free at import time on purpose: the job worker imports this module in a
freshly spawned interpreter, and torch is imported only when `_analyze` runs.
"""
from __future__ import annotations

import functools
import json
import logging
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import pandas as pd

from kalos.ingest.uploads import (
    ParsedUpload,
    UploadRejected,
    parse_upload,
)

log = logging.getLogger("kalos.portal")

ProgressFn = Callable[[str, float], None]

# --- CPU thread budget (moved from app.py; re-exported there) ---------------- #
# See the KALOS_TORCH_THREADS comment in kalos/portal/app.py's history: 0 means
# DO NOT PIN (the container default), the bare-metal default is min(4, cpus).
TORCH_THREADS = int(
    os.environ.get("KALOS_TORCH_THREADS", "").strip() or str(min(4, os.cpu_count() or 1))
)
_torch_threads_configured = False


def ensure_torch_threads() -> None:
    """Apply `TORCH_THREADS` on first use (idempotent; deferred so importing the
    portal stays torch-free until a fit actually runs)."""
    global _torch_threads_configured
    if _torch_threads_configured:
        return
    if TORCH_THREADS <= 0:
        _torch_threads_configured = True
        return
    import torch

    torch.set_num_threads(TORCH_THREADS)
    _torch_threads_configured = True


def _parse(raw: bytes, filename: str, sheet: str | None, anonymize: bool) -> ParsedUpload:
    """`parse_upload`, with sheet names aliased under `anonymize`: the refusal
    (`sheet_not_found`, `no_usable_sheet`) and the parsed workbook both carry
    `sheet_<hash>` names, never the uploader's sheet names (kalos/portal/analysis.py)."""
    from kalos.analysis.run import anonymize_parsed, anonymize_sheet_rejection

    try:
        parsed = parse_upload(raw, filename=filename, sheet=sheet)
    except UploadRejected as rej:
        if anonymize:
            raise anonymize_sheet_rejection(rej) from rej
        raise
    return anonymize_parsed(parsed) if anonymize else parsed


def torch_threads_actual() -> int | None:
    """What torch reports as its thread count now, or None when torch has not
    been loaded (a stub analysis, or a path that never fit). Read at record time,
    after the fit, so it is the count the fit actually ran with."""
    import sys

    torch = sys.modules.get("torch")
    return int(torch.get_num_threads()) if torch is not None else None


def _roles_and_profile(roles_json: str) -> tuple[Any, Any]:
    from kalos.domains import BIOPROCESS_PROFILE, GENERIC_PROFILE, ColumnRoles

    if roles_json.strip():
        return ColumnRoles.from_dict(json.loads(roles_json)), GENERIC_PROFILE
    return None, BIOPROCESS_PROFILE


def _annotated(parsed: ParsedUpload, exc: BaseException, anonymize: bool) -> BaseException:
    """The error the sync route has always raised for a failed analysis: an
    `UploadRejected` gets the sheet context (and pseudonyms with `anonymize`),
    anything else carries `upload_context` for the generic error body."""
    from kalos.analysis.run import anonymize_rejection

    if isinstance(exc, UploadRejected):
        refused = anonymize_rejection(exc) if anonymize else exc
        return parsed.annotate(refused)
    try:
        exc.upload_context = parsed.context()  # type: ignore[attr-defined]
    except AttributeError:  # an exception type that forbids new attributes
        pass
    return exc


def _forward_analysis_kwargs(
    analyze: Callable[..., dict] | None,
    *,
    setup: Mapping[str, Any] | None = None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None = None,
    operating_bounds: Mapping[str, Any] | None = None,
    calibration_mode: str | None = None,
) -> dict[str, Any]:
    """Build optional Wave-2 kwargs for `_analyze` without breaking legacy test stubs."""
    out: dict[str, Any] = {}
    partial_setup: Any = (
        analyze.keywords.get("setup")
        if isinstance(analyze, functools.partial) and isinstance(analyze.keywords, Mapping)
        else None
    )
    base_setup = setup if setup is not None else partial_setup
    if setup is not None or operating_bounds is not None:
        merged_setup: dict[str, Any] = dict(base_setup) if isinstance(base_setup, Mapping) else {}
        if operating_bounds is not None:
            merged_obs = dict(merged_setup.get("operating_bounds") or {})
            merged_obs.update({str(k): v for k, v in operating_bounds.items()})
            merged_setup["operating_bounds"] = merged_obs
        out["setup"] = merged_setup
    if cqa_constraints is not None:
        out["cqa_constraints"] = [dict(c) for c in cqa_constraints]
    if calibration_mode is not None:
        out["calibration_mode"] = calibration_mode
    elif isinstance(base_setup, Mapping) and base_setup.get("calibration_mode") is not None:
        out["calibration_mode"] = str(base_setup["calibration_mode"])
    return out


def preflight_upload(
    raw: bytes, target: str | None, anonymize: bool, filename: str, roles_json: str = "",
    *, sheet: str | None = None,
    setup: Mapping[str, Any] | None = None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None = None,
    operating_bounds: Mapping[str, Any] | None = None,
    calibration_mode: str | None = None,
) -> ParsedUpload:
    """Parse the upload and run every refusal `_analyze` raises before its first
    model fit (`_analyze(..., preflight_only=True)`: the same code, stopped
    early). Raises exactly what the sync path would (`UploadRejected` with
    sheet context, `ValueError`, parser errors). Returns the parsed upload."""
    from kalos.analysis.run import _analyze

    parsed = _parse(raw, filename, sheet, anonymize)
    try:
        roles, profile = _roles_and_profile(roles_json)
        extra = _forward_analysis_kwargs(
            None,
            setup=setup,
            cqa_constraints=cqa_constraints,
            operating_bounds=operating_bounds,
            calibration_mode=calibration_mode,
        )
        _analyze(parsed.df, target, anonymize=anonymize, roles=roles, profile=profile,
                 preflight_only=True, **extra)
    except Exception as exc:
        annotated = _annotated(parsed, exc, anonymize)
        if annotated is exc:
            raise
        raise annotated from exc
    return parsed


def compute_upload_analysis(
    raw: bytes, target: str | None, anonymize: bool, filename: str, roles_json: str = "",
    *, sheet: str | None = None, progress: ProgressFn | None = None,
    analyze: Callable[..., dict] | None = None,
    setup: Mapping[str, Any] | None = None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None = None,
    operating_bounds: Mapping[str, Any] | None = None,
    calibration_mode: str | None = None,
) -> tuple[pd.DataFrame, dict]:
    """parse -> `_analyze` -> the response dict. Returns `(df, result)`; writes
    nothing. `analyze` defaults to `kalos.portal.analysis._analyze` (the sync
    route passes `kalos.portal.app._analyze` so its tests can stub it)."""
    if analyze is None:
        from kalos.analysis.run import _analyze

        analyze = _analyze
    ensure_torch_threads()
    if progress is not None:
        progress("parsing", 0.05)
    parsed = _parse(raw, filename, sheet, anonymize)
    kwargs: dict[str, Any] = {"anonymize": anonymize}
    if progress is not None:
        kwargs["progress"] = progress
    kwargs.update(_forward_analysis_kwargs(
        analyze,
        setup=setup,
        cqa_constraints=cqa_constraints,
        operating_bounds=operating_bounds,
        calibration_mode=calibration_mode,
    ))
    try:
        roles, profile = _roles_and_profile(roles_json)
        if roles is not None:
            kwargs["roles"] = roles
        profile_name = profile.name
        result = analyze(parsed.df, target, profile=profile, **kwargs)
    except Exception as exc:
        annotated = _annotated(parsed, exc, anonymize)
        if annotated is exc:
            raise
        raise annotated from exc
    # Excel uploads only: `sheets` (every sheet, workbook order) and
    # `sheet_used` (the one analyzed), so a client can offer a sheet selector.
    # `run` (kalos/portal/run_record.py) is attached here, after the parse and
    # the analysis, so the sync routes and the job worker record the same thing.
    # `n_features` is the fitted feature count (`result["d"]`), NOT
    # `proposal_features`, which is only the top drivers the proposals vary.
    from kalos.analysis import run_record
    from kalos.analysis.run import ANALYZE_SEED

    record = run_record.build(
        raw, filename, parsed.sheet_used, result.get("target", target), roles_json,
        anonymize, profile_name, TORCH_THREADS, int(result.get("seed", ANALYZE_SEED)),
        len(parsed.df), int(result["d"]), sheet_index=parsed.sheet_index,
        sheet_hash=parsed.sheet_hash, torch_threads_actual=torch_threads_actual(),
        data_drops=run_record.drops_summary(result), header_row=result.get("header_row"),
    )
    run = record.to_dict()
    return parsed.df, {**result, **parsed.context(), "run": run,
                       "proposal_provenance": _provenance(run, result)}


def attach_reanalyze_run(
    df: pd.DataFrame, result: dict, *, anonymize: bool, pending_runs: int,
) -> dict:
    """The `run` block for a campaign re-analysis (`kind="reanalyze"`): the same
    fields an upload gets, with the input hashed over the folded dataset `df`
    and the number of in-flight runs the batch was told about. Returns a new
    dict; `result` is not mutated."""
    from kalos.analysis import run_record
    from kalos.analysis.run import ANALYZE_SEED

    record = run_record.build(
        run_record.fold_bytes(df), None, None, result.get("target"), "", anonymize,
        "bioprocess", TORCH_THREADS, int(result.get("seed", ANALYZE_SEED)),
        len(df), int(result["d"]), kind="reanalyze", pending_runs=pending_runs,
        torch_threads_actual=torch_threads_actual(),
        data_drops=run_record.drops_summary(result),
    )
    run = record.to_dict()
    return {**result, "run": run, "proposal_provenance": _provenance(run, result)}


def _provenance(run: dict, result: dict) -> dict:
    """`proposal_provenance` (kalos/portal/run_record.py): engine and library
    versions, seed, input hash, config hash and timestamp, stored with the
    analysis and returned with it. No model artefact is stored."""
    from kalos import __version__ as engine_version
    from kalos.analysis import run_record

    return run_record.proposal_provenance(
        run, engine_version=str(result.get("engine_version") or engine_version),
        timestamp=result.get("timestamp"),
        proposal_fit_restarts=(result.get("model_diagnostics") or {}).get("restarts"),
    )


def stored_dataset_label(result: dict, filename: str) -> str:
    """The `dataset` label an analysis is stored under. The raw filename, except
    when the result's run record says `anonymize`: then a label built from the
    input hash, so a stored analysis never carries the uploader's filename."""
    run = result.get("run")
    if isinstance(run, dict) and run.get("anonymize"):
        digest = str(run.get("input_sha256") or "")[:12]
        return f"anonymized upload {digest}" if digest else "anonymized upload"
    return filename
