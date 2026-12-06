"""Kalos portal - background jobs: the persistent queue behind
`POST /api/campaigns/{id}/jobs` (docs/JOBS.md).

A job is one upload analysis, or one campaign re-analysis (`params.mode =
"reanalyze"`, `POST /api/campaigns/{id}/reanalyze/jobs`, kalos.portal.reanalyze_job),
queued instead of run inside the request. This
module owns the `jobs` table (schema v3, kalos/portal/migrate.py) and every
state transition on it; the scheduler is `kalos.portal.job_runner`, the work
itself is `kalos.portal.job_worker`, and the HTTP surface is
`kalos.portal.jobs_api`.

Torch-free and FastAPI-free on purpose: the engine imports it on every
request, and the worker process imports it before it does any fitting.

Lifecycle::

    queued --claim--> running --worker publishes--> succeeded
       |                 |  \\--analysis/parse/guard error--> failed
       |                 |  \\--runner: past its time limit--> timed_out
       |                 |  \\--cancel requested + worker stopped--> cancelled
       \\--cancel--------> cancelled

Every transition is a guarded UPDATE (`... AND state = <from>`), so a late
writer (a worker that finished just after its job timed out, a cancel that
raced a commit) can never move a job out of a state it already reached.

Isolation: every API-facing query carries `tenant = ?`; a job id of another
tenant reads exactly like a missing one (`JobNotFound`). The one
cross-tenant read is the scheduler's queue scan (`queued_tenants`), which
never returns job contents to a caller.

Limits (per tenant, env, docs/JOBS.md "Limits"): queue depth (queued +
running jobs), upload size, and the wall-clock time limit. Concurrency (how
many run at once, globally and per tenant) lives in `kalos.portal.busy`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import sqlite3
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kalos.campaigns.campaign import (
    CampaignArchived,
    CampaignError,
    CampaignNotFound,
    validate_campaign_id,
)
from kalos.ingest.uploads import MAX_UPLOAD_BYTES
from kalos.storage.job_queries import (
    HARMONIZE_MODE,
    REANALYZE_MODE,
    job_kind_from_params,
)
from kalos.storage.migrate import JOB_ID_PATTERN, JOB_STATES
from kalos.util.tenancy import validate_tenant_id

if TYPE_CHECKING:
    from kalos.campaigns.campaign import CampaignStore

log = logging.getLogger("kalos.portal")

ACTIVE_STATES = ("queued", "running")
TERMINAL_STATES = frozenset({"succeeded", "failed", "cancelled", "timed_out"})
assert set(JOB_STATES) == set(ACTIVE_STATES) | TERMINAL_STATES

DEFAULT_QUEUE_DEPTH = 8
DEFAULT_GLOBAL_QUEUE_DEPTH = 64
# The column-roles JSON is a few hundred characters for a real sheet. It is refused above
# this (not truncated: a clipped JSON document is not a roles document).
MAX_ROLES_CHARS = 16 * 1024
DEFAULT_TIMEOUT_S = 1800.0
JOBS_DIRNAME = "jobs"
# The engine's pid, passed to each worker at spawn: a worker whose parent is no longer
# this pid is an orphan, and must not analyse or publish (docs/JOBS.md, "Worker lifetime").
ENGINE_PID_ENV = "KALOS_JOB_ENGINE_PID"
# Set by ProcessWorker on the worker it starts (a session leader). Only a process that
# carries it, and is its own session and group leader, may SIGKILL its own group.
WORKER_SESSION_ENV = "KALOS_JOB_WORKER_SESSION"
# Shown to the caller for a job that did not finish. The code is the stable
# part of the contract (docs/JOBS.md, "Error codes"); messages are fixed text.
ERROR_MESSAGES = {
    "timeout": "the job exceeded its time limit and was stopped",
    "worker_exited": "the analysis process stopped unexpectedly",
    "worker_unavailable": "the analysis process could not be started",
    "interrupted": "the engine restarted while this job was running; resubmit the upload",
    "engine_stopped": "the engine stopped while this job was running; resubmit the upload",
    "input_unavailable": "the job's input file is missing or changed; resubmit the upload",
    "campaign_changed": (
        "the campaign changed while this job ran, so nothing was published; resubmit the upload"
    ),
    "conflict": (
        "the campaign changed while this re-analysis ran (a new upload or result landed), so "
        "nothing was folded or published; submit the re-analysis again"
    ),
    "campaign_has_runs": (
        "the campaign has awaiting or measured runs that this upload would replace, and the "
        "upload was not confirmed with replace=true; nothing was changed"
    ),
}


class JobError(CampaignError):
    """A job-API error the route answers as-is (the message is authored here)."""


class JobNotFound(JobError):
    """No such job FOR THIS TENANT (malformed, missing and foreign ids alike)."""

    def __init__(self) -> None:
        super().__init__("job not found")


class JobsDisabled(JobError):
    def __init__(self) -> None:
        super().__init__("background jobs are disabled on this engine (KALOS_JOBS_ENABLED=0)")


class QueueFull(JobError):
    def __init__(self, depth: int) -> None:
        super().__init__(
            f"this tenant already has {depth} queued or running jobs; wait for one to finish"
        )


class EngineQueueFull(JobError):
    """The engine as a whole holds its maximum of queued + running jobs (all tenants)."""

    def __init__(self, depth: int) -> None:
        super().__init__(
            f"this engine already has {depth} queued or running jobs; wait for some to finish"
        )


class UploadPending(JobError):
    """The campaign already has a queued or running upload: a second one would fail
    `campaign_changed` after its full fit, once the first publishes."""

    code = "upload_pending"

    def __init__(self) -> None:
        super().__init__(
            "an upload for this campaign is already queued or running; wait for it to finish"
        )


class JobPending(JobError):
    """The campaign already has a queued or running job (an upload or a re-analysis).
    One active job per campaign: the second would only fail its compare-and-swap after
    its full fit, once the first publishes. The re-analysis submit answers this code;
    the upload submit keeps its historical `upload_pending` (UploadPending)."""

    code = "job_pending"

    def __init__(self) -> None:
        super().__init__(
            "a job for this campaign is already queued or running; wait for it to finish"
        )


class CampaignHasRuns(JobError):
    """The upload would replace the campaign's awaiting and measured runs, and the caller
    did not confirm it with `replace=true`. Refused at submit (409) and, if runs appear
    after the submit, the job fails with this code and changes nothing."""

    code = "campaign_has_runs"

    def __init__(self, awaiting: int, measured: int) -> None:
        super().__init__(
            f"the campaign has {awaiting} awaiting and {measured} measured run(s); an upload "
            "replaces them, so resubmit with replace=true to confirm"
        )


class JobRolesTooLarge(JobError):
    def __init__(self) -> None:
        super().__init__(f"roles is larger than the {MAX_ROLES_CHARS}-character limit")


def check_roles(roles: str) -> None:
    """Refuse an over-long `roles` value (JobRolesTooLarge). Run before the upload is parsed."""
    if len(roles) > MAX_ROLES_CHARS:
        raise JobRolesTooLarge()


class JobTooLarge(JobError):
    def __init__(self, limit: int) -> None:
        super().__init__(f"the upload is larger than this tenant's job upload limit ({limit} bytes)")


class JobCancelled(Exception):
    """Raised inside a worker when its job must stop (cancel requested, or the
    runner stopped it). Not a `CampaignError`: it must never be mistaken for a
    client-facing campaign error."""


class JobStopped(Exception):
    """The worker was told to stop by its runner (engine shutdown, timeout). Not
    a user cancel: the runner records that outcome, so the worker writes none."""


class JobInputError(Exception):
    """The stored input is missing, or its checksum/size no longer matches."""


@dataclass(frozen=True)
class JobSettings:
    enabled: bool
    queue_depth: int
    global_queue_depth: int
    max_upload_bytes: int
    timeout_s: float


def _env_number(name: str, default: str, cast: type, minimum: float) -> Any:
    raw = os.environ.get(name, "").strip() or default
    try:
        value = cast(raw)
    except ValueError:
        raise ValueError(f"{name} must be a number; got {raw!r}") from None
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number; got {raw!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}; got {raw!r}")
    return value


_ON = frozenset({"1", "true", "yes", "on"})
_OFF = frozenset({"0", "false", "no", "off"})


def _env_switch(name: str, *, default: bool) -> bool:
    """An on/off variable. Only the listed spellings are accepted: a typo such as
    `flase` must fail startup, not quietly mean the other state."""
    raw = os.environ.get(name, "").strip().lower()
    if not raw:
        return default
    if raw in _ON:
        return True
    if raw in _OFF:
        return False
    raise ValueError(f"{name} must be one of 1, 0, true, false, yes, no, on, off; got {raw!r}")


def job_settings() -> JobSettings:
    """The job limits from the environment. Raises ValueError on a malformed or
    out-of-range value; the engine calls this at startup so that fails loudly."""
    enabled = _env_switch("KALOS_JOBS_ENABLED", default=True)
    max_upload = int(_env_number("KALOS_JOB_MAX_UPLOAD_BYTES", str(MAX_UPLOAD_BYTES), int, 1))
    if max_upload > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"KALOS_JOB_MAX_UPLOAD_BYTES must be <= {MAX_UPLOAD_BYTES} (the engine's upload cap)"
        )
    return JobSettings(
        enabled=enabled,
        queue_depth=int(_env_number("KALOS_JOB_QUEUE_DEPTH", str(DEFAULT_QUEUE_DEPTH), int, 1)),
        global_queue_depth=int(_env_number(
            "KALOS_JOB_GLOBAL_QUEUE_DEPTH", str(DEFAULT_GLOBAL_QUEUE_DEPTH), int, 1)),
        max_upload_bytes=max_upload,
        timeout_s=float(_env_number("KALOS_JOB_TIMEOUT_S", str(DEFAULT_TIMEOUT_S), float, 1)),
    )


# --- paths -------------------------------------------------------------------- #


def _tenant_key(tenant: str) -> str:
    """A filesystem-safe, non-reversible name for a tenant's input directory
    (tenant ids are restricted, but the hash keeps the path server-chosen)."""
    return hashlib.sha256(tenant.encode("utf-8")).hexdigest()[:16]


def _relative_input_path(tenant: str, job_id: str) -> str:
    return f"{JOBS_DIRNAME}/{_tenant_key(tenant)}/{job_id}.bin"


def _resolve_input(store: CampaignStore, input_path: str) -> Path:
    """The absolute path of a stored input, refusing anything outside the jobs
    directory (the stored value is server-built, this is defense in depth)."""
    base = (store.state_dir / JOBS_DIRNAME).resolve()
    path = (store.state_dir / input_path).resolve()
    if base not in path.parents:
        raise JobInputError("input path escapes the jobs directory")
    return path


def purge_input(store: CampaignStore, input_path: str | None) -> None:
    """Delete a job's stored upload (best-effort: a missing file is fine)."""
    if not input_path:
        return
    try:
        _resolve_input(store, input_path).unlink(missing_ok=True)
    except (OSError, JobInputError):
        log.exception("could not delete a finished job's input file")


# --- rows --------------------------------------------------------------------- #

_COLUMNS = (
    "id, tenant, campaign_id, kind, state, stage, progress, attempts, created_at, "
    "started_at, finished_at, updated_at, input_path, input_sha256, input_bytes, params, "
    "base_generation, result_ref, requested_by, cancel_requested, runner_id, worker_pid, "
    "error_code, error_message, input_purged_at"
)


def _rows(conn: sqlite3.Connection, sql: str, args: tuple[Any, ...]) -> list[dict[str, Any]]:
    cur = conn.execute(sql, args)
    names = [d[0] for d in cur.description]
    return [dict(zip(names, r)) for r in cur.fetchall()]


def _one(conn: sqlite3.Connection, tenant: str, job_id: str) -> dict[str, Any] | None:
    found = _rows(conn, f"SELECT {_COLUMNS} FROM jobs WHERE id = ? AND tenant = ?", (job_id, tenant))  # noqa: S608 - identifiers are module constants or sqlite_master table names; values are bound parameters
    return found[0] if found else None


JOB_KINDS_PUBLIC = ("analysis", REANALYZE_MODE, HARMONIZE_MODE)


def _mode_of(params_text: Any) -> str:
    return job_kind_from_params(params_text)


def job_kind(row: dict[str, Any]) -> str:
    """`'reanalyze'`, `'harmonize'`, or `'analysis'`, from the row's `params.mode`."""
    return _mode_of(row.get("params"))


def _terminal_params(params_text: Any) -> str:
    """What a finished job keeps of its `params`: nothing, except the (non-sensitive)
    mode marker of a re-analysis or harmonize job, so `kind` still reads right after."""
    mode = _mode_of(params_text)
    if mode in (REANALYZE_MODE, HARMONIZE_MODE):
        return json.dumps({"mode": mode})
    return "{}"


def job_view(row: dict[str, Any]) -> dict[str, Any]:
    """The public shape of a job (GET /api/jobs/{id} and friends). No input
    path, parameters, runner or pid: those are internal."""
    state = row["state"]
    error = None
    if row["error_code"]:
        error = {"code": row["error_code"], "message": row["error_message"]}
    return {
        "id": row["id"],
        "campaign_id": row["campaign_id"],
        "kind": job_kind(row),
        "state": state,
        "stage": row["stage"],
        "progress": row["progress"],
        "attempts": row["attempts"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
        "updated_at": row["updated_at"],
        "cancel_requested": bool(row["cancel_requested"]),
        "input_bytes": row["input_bytes"],
        "error": error,
        # The campaign generation the analysis was published under (succeeded only).
        "campaign_generation": row["result_ref"] if state == "succeeded" else None,
    }


# --- submission ----------------------------------------------------------------- #


def _write_input(path: Path, raw: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(raw)
    os.replace(tmp, path)


def _active_depth(conn: sqlite3.Connection, tenant: str) -> int:
    return int(conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE tenant = ? AND state IN ('queued', 'running')",
        (tenant,),
    ).fetchone()[0])


def _active_total(conn: sqlite3.Connection) -> int:
    return int(conn.execute(
        "SELECT COUNT(*) FROM jobs WHERE state IN ('queued', 'running')",
    ).fetchone()[0])


def run_counts(store: CampaignStore, *, tenant: str, campaign_id: str) -> tuple[int, int]:
    """(awaiting, measured) pending runs of the campaign: what an upload would replace."""
    state = store.get(tenant=tenant, campaign_id=campaign_id)
    if not state:
        return 0, 0
    pending = state.get("pending") or []
    awaiting = sum(1 for run in pending if run.get("result") is None)
    return awaiting, len(pending) - awaiting


def _has_pending_upload(conn: sqlite3.Connection, tenant: str, campaign_id: str) -> bool:
    return conn.execute(
        "SELECT 1 FROM jobs WHERE tenant = ? AND campaign_id = ? AND state IN ('queued', 'running') LIMIT 1",
        (tenant, campaign_id),
    ).fetchone() is not None


def check_no_pending_upload(store: CampaignStore, *, tenant: str, campaign_id: str) -> None:
    """Refuse with `UploadPending` if the campaign has a queued or running upload. A cheap
    read run before the upload is read; `enqueue` repeats it inside its transaction."""
    with store._txn(write=False) as conn:
        if _has_pending_upload(conn, tenant, campaign_id):
            raise UploadPending()


def check_queue_capacity(store: CampaignStore, *, tenant: str) -> None:
    """Refuse with `QueueFull` if `tenant` is already at its queue depth. A cheap
    read, so the submit route can refuse BEFORE it reads the upload or parses it.
    `enqueue` repeats the check inside its transaction, which is the one that
    counts (two submissions can both pass this check)."""
    validate_tenant_id(tenant)
    settings = job_settings()
    with store._txn(write=False) as conn:
        depth = _active_depth(conn, tenant)
        total = _active_total(conn)
    if depth >= settings.queue_depth:
        raise QueueFull(settings.queue_depth)
    if total >= settings.global_queue_depth:
        raise EngineQueueFull(settings.global_queue_depth)


def _enqueue_upload_job(
    store: CampaignStore,
    *,
    tenant: str,
    campaign_id: str,
    raw: bytes,
    params: dict[str, Any],
    requested_by: str | None,
) -> dict[str, Any]:
    """Shared guarded transaction for queueing upload-backed analysis & harmonize jobs."""
    settings = job_settings()
    if not settings.enabled:
        raise JobsDisabled()
    validate_tenant_id(tenant)
    validate_campaign_id(campaign_id)
    if len(raw) > settings.max_upload_bytes:
        raise JobTooLarge(settings.max_upload_bytes)
    check_queue_capacity(store, tenant=tenant)
    job_id = "job_" + uuid.uuid4().hex
    rel = _relative_input_path(tenant, job_id)
    path = store.state_dir / rel
    _write_input(path, raw)
    try:
        with store._txn(write=True) as conn:
            campaign = store._resolve(conn, tenant, campaign_id, create=False)
            if campaign is None:
                raise CampaignNotFound()
            if campaign.archived_at is not None:
                raise CampaignArchived()
            if _has_pending_upload(conn, tenant, campaign_id):
                raise UploadPending()
            depth = _active_depth(conn, tenant)
            if depth >= settings.queue_depth:
                raise QueueFull(settings.queue_depth)
            if _active_total(conn) >= settings.global_queue_depth:
                raise EngineQueueFull(settings.global_queue_depth)
            now = time.time()
            conn.execute(
                "INSERT INTO jobs (id, tenant, campaign_id, kind, state, created_at, updated_at, "
                "progress, stage, attempts, input_path, input_sha256, input_bytes, params, "
                "base_generation, requested_by, cancel_requested) "
                "VALUES (?, ?, ?, 'analysis', 'queued', ?, ?, 0, 'queued', 0, ?, ?, ?, ?, ?, ?, 0)",
                (job_id, tenant, campaign_id, now, now, rel,
                 hashlib.sha256(raw).hexdigest(), len(raw), json.dumps(params),
                 campaign.generation, _clip(requested_by)),
            )
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    job = get_job(store, tenant=tenant, job_id=job_id)
    assert job is not None
    return job


def enqueue(
    store: CampaignStore, *, tenant: str, campaign_id: str, raw: bytes, filename: str,
    target: str, anonymize: bool, roles: str, sheet: str | None, requested_by: str | None,
    replace: bool = False,
) -> dict[str, Any]:
    """Queue one upload analysis for `campaign_id` (which must be `tenant`'s and
    not archived). The upload is written to the state directory first, then the
    row is inserted with the queue-depth check in the same transaction; a
    refused or failed insert removes the file again. Returns the job view.

    `base_generation` records the campaign generation at submission: the
    worker publishes with a compare-and-swap on it, so a campaign that changed
    while the job waited is not silently overwritten (the job fails with
    `campaign_changed` instead).
    """
    check_roles(roles)
    params = _params_for_storage(filename, target, anonymize, roles, sheet, replace)
    return _enqueue_upload_job(
        store,
        tenant=tenant,
        campaign_id=campaign_id,
        raw=raw,
        params=params,
        requested_by=requested_by,
    )


def enqueue_harmonize(
    store: CampaignStore,
    *,
    tenant: str,
    campaign_id: str,
    raw: bytes,
    filename: str,
    target: str,
    anonymize: bool,
    roles: str,
    sheet: str | None,
    requested_by: str | None,
    replace: bool = False,
    spec_json: str = "",
    harmonize_meta: dict[str, Any] | None = None,
    setup_forward: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Queue one harmonized-packet analysis job (`params.mode = "harmonize"`).
    `setup_forward` (`{"bounds", "cqa_constraints", "replace", "auth_method"}`) is the
    harmonize setup delta: the worker merges it into the setup stored when it runs,
    fits with that, and merges again inside its publish transaction to write it."""
    check_roles(roles)
    params = _params_for_storage(filename, target, anonymize, roles, sheet, replace)
    params["mode"] = HARMONIZE_MODE
    if harmonize_meta is not None:
        params["harmonize_meta"] = harmonize_meta
    if setup_forward is not None:
        params["setup_forward"] = setup_forward
    if spec_json:
        params["spec_sha256"] = hashlib.sha256(spec_json.encode("utf-8")).hexdigest()
    return _enqueue_upload_job(
        store,
        tenant=tenant,
        campaign_id=campaign_id,
        raw=raw,
        params=params,
        requested_by=requested_by,
    )


def create_job_queue(
    conn_factory: Callable[[], Any] | None = None,
    *,
    backend: str | None = None,
    dsn: str | None = None,
    clock: Callable[[], float] = time.time,
) -> Any:
    """Create the configured external job queue (`PostgresJobQueue` when
    `KALOS_JOB_BACKEND=postgres`), or `None` for the default SQLite queue."""
    from kalos.jobs.pg_queue import create_job_queue as _pg_create_job_queue

    return _pg_create_job_queue(conn_factory, backend=backend, dsn=dsn, clock=clock)


def check_no_pending_job(store: CampaignStore, *, tenant: str, campaign_id: str) -> None:
    """Refuse with `JobPending` if the campaign has any queued or running job."""
    with store._txn(write=False) as conn:
        if _has_pending_upload(conn, tenant, campaign_id):
            raise JobPending()


def enqueue_reanalyze(
    store: CampaignStore, *, tenant: str, campaign_id: str, requested_by: str | None,
) -> dict[str, Any]:
    """Queue one re-analysis of `campaign_id` (`params.mode = "reanalyze"`, no input
    file). The fold is planned by the worker at run time, from the campaign as it is
    then, and committed with a compare-and-swap on that plan's generation;
    `base_generation` only records the generation at submission. Refusals: JobsDisabled,
    CampaignNotFound, CampaignArchived, JobPending (one active job per campaign),
    QueueFull / EngineQueueFull. Returns the job view."""
    settings = job_settings()
    if not settings.enabled:
        raise JobsDisabled()
    validate_tenant_id(tenant)
    validate_campaign_id(campaign_id)
    job_id = "job_" + uuid.uuid4().hex
    with store._txn(write=True) as conn:
        campaign = store._resolve(conn, tenant, campaign_id, create=False)
        if campaign is None:
            raise CampaignNotFound()
        if campaign.archived_at is not None:
            raise CampaignArchived()
        if _has_pending_upload(conn, tenant, campaign_id):
            raise JobPending()
        if _active_depth(conn, tenant) >= settings.queue_depth:
            raise QueueFull(settings.queue_depth)
        if _active_total(conn) >= settings.global_queue_depth:
            raise EngineQueueFull(settings.global_queue_depth)
        now = time.time()
        conn.execute(
            "INSERT INTO jobs (id, tenant, campaign_id, kind, state, created_at, updated_at, "
            "progress, stage, attempts, input_path, input_sha256, input_bytes, params, "
            "base_generation, requested_by, cancel_requested) "
            "VALUES (?, ?, ?, 'analysis', 'queued', ?, ?, 0, 'queued', 0, NULL, NULL, NULL, ?, ?, ?, 0)",
            (job_id, tenant, campaign_id, now, now, json.dumps({"mode": REANALYZE_MODE}),
             campaign.generation, _clip(requested_by)),
        )
    job = get_job(store, tenant=tenant, job_id=job_id)
    assert job is not None
    return job


# What the stored `params` keep of a job's form fields, and when (docs/JOBS.md,
# "Privacy"). `params` is JSON on the job row. Under `anonymize` the filename is
# never stored: the worker only needs its extension (format detection), so only
# that is kept. Every terminal state (succeeded, failed, cancelled, timed_out)
# clears `params` (to '{}', or to '{"mode": "reanalyze"}' for a re-analysis, which
# holds nothing else), in the same transaction that sets the state.
_EXT_RE = re.compile(r"\.[a-z0-9]{1,8}")


def _safe_extension(filename: str | None) -> str:
    ext = os.path.splitext(filename or "")[1].lower()
    return ext if _EXT_RE.fullmatch(ext) else ""


def job_filename(params: dict[str, Any]) -> str:
    """The filename the worker parses with: the real one, or under anonymize a
    placeholder carrying only the stored extension (the parser reads nothing else
    from it)."""
    if params.get("filename"):
        return str(params["filename"])
    return "upload" + str(params.get("ext") or "")


def _params_for_storage(
    filename: str, target: str, anonymize: bool, roles: str, sheet: str | None,
    replace: bool = False,
) -> dict[str, Any]:
    # `replace` is read by the worker (job_worker: an upload job refuses to replace
    # a campaign's runs unless the caller confirmed it), so it is stored with the job.
    base: dict[str, Any] = {
        "target": target[:256],
        "anonymize": bool(anonymize),
        "roles": roles,
        "sheet": sheet[:256] if sheet else None,
        "replace": bool(replace),
    }
    if anonymize:
        return {**base, "ext": _safe_extension(filename)}
    return {**base, "filename": (filename or "uploaded dataset")[:256]}


def _clip(value: str | None, limit: int = 512) -> str | None:
    return None if value is None else str(value)[:limit]


# --- reads (tenant-scoped) ------------------------------------------------------ #


def get_job(store: CampaignStore, *, tenant: str, job_id: str) -> dict[str, Any] | None:
    """`tenant`'s job as a public view, or None (malformed ids included)."""
    validate_tenant_id(tenant)
    if not isinstance(job_id, str) or JOB_ID_PATTERN.fullmatch(job_id) is None:
        return None
    with store._txn(write=False) as conn:
        row = _one(conn, tenant, job_id)
    return job_view(row) if row is not None else None


def list_jobs(
    store: CampaignStore, *, tenant: str, campaign_id: str, limit: int = 50,
) -> list[dict[str, Any]]:
    """`campaign_id`'s jobs (newest first). CampaignNotFound unless it is `tenant`'s."""
    validate_tenant_id(tenant)
    validate_campaign_id(campaign_id)
    with store._txn(write=False) as conn:
        if store._row(conn, tenant, campaign_id) is None:
            raise CampaignNotFound()
        rows = _rows(
            conn,
            f"SELECT {_COLUMNS} FROM jobs WHERE tenant = ? AND campaign_id = ? "  # noqa: S608 - identifiers are module constants or sqlite_master table names; values are bound parameters
            "ORDER BY created_at DESC, id LIMIT ?",
            (tenant, campaign_id, max(1, min(int(limit), 200))),
        )
    return [job_view(r) for r in rows]


def request_cancel(store: CampaignStore, *, tenant: str, job_id: str) -> dict[str, Any]:
    """Cancel `tenant`'s job. A queued job is cancelled at once; a running one
    gets `cancel_requested` and its worker is stopped by the runner within a
    poll interval (the worker also checks at each progress point). A job that
    already finished is returned unchanged. Idempotent. JobNotFound otherwise."""
    validate_tenant_id(tenant)
    if not isinstance(job_id, str) or JOB_ID_PATTERN.fullmatch(job_id) is None:
        raise JobNotFound()
    purge: str | None = None
    with store._txn(write=True) as conn:
        row = _one(conn, tenant, job_id)
        if row is None:
            raise JobNotFound()
        now = time.time()
        if row["state"] == "queued":
            conn.execute(
                "UPDATE jobs SET state = 'cancelled', stage = 'cancelled', cancel_requested = 1, "
                "finished_at = ?, updated_at = ?, input_purged_at = ?, params = ? "
                "WHERE id = ? AND tenant = ? AND state = 'queued'",
                (now, now, now, _terminal_params(row["params"]), job_id, tenant),
            )
            purge = row["input_path"]
        elif row["state"] == "running":
            conn.execute(
                "UPDATE jobs SET cancel_requested = 1, updated_at = ? "
                "WHERE id = ? AND tenant = ? AND state = 'running'",
                (now, job_id, tenant),
            )
        view_row = _one(conn, tenant, job_id)
        assert view_row is not None
    purge_input(store, purge)
    return job_view(view_row)


# --- scheduler and worker side (tenant-scoped where a tenant is known) ---------- #


def queued_tenants(store: CampaignStore) -> list[str]:
    """Tenants with a queued job, oldest queued job first. The scheduler's one
    cross-tenant read: it returns tenant ids only, never job contents."""
    with store._txn(write=False) as conn:
        rows = conn.execute(
            "SELECT tenant FROM jobs WHERE state = 'queued' GROUP BY tenant ORDER BY MIN(created_at)"
        ).fetchall()
    return [str(r[0]) for r in rows]


def claim(store: CampaignStore, *, tenant: str, runner_id: str) -> dict[str, Any] | None:
    """Move `tenant`'s oldest queued job to running. Returns its full row (the
    worker needs the input and params), or None if there is none. The guarded
    UPDATE loses cleanly to a concurrent cancel."""
    validate_tenant_id(tenant)
    with store._txn(write=True) as conn:
        head = conn.execute(
            "SELECT id FROM jobs WHERE tenant = ? AND state = 'queued' "
            "ORDER BY created_at, id LIMIT 1",
            (tenant,),
        ).fetchone()
        if head is None:
            return None
        now = time.time()
        cur = conn.execute(
            "UPDATE jobs SET state = 'running', stage = 'starting', progress = 0, started_at = ?, "
            "updated_at = ?, attempts = attempts + 1, runner_id = ? "
            "WHERE id = ? AND tenant = ? AND state = 'queued'",
            (now, now, runner_id, head[0], tenant),
        )
        if cur.rowcount != 1:
            return None
        return _one(conn, tenant, str(head[0]))


def running_jobs(store: CampaignStore) -> list[dict[str, Any]]:
    """Every running job, any tenant (startup recovery only)."""
    with store._txn(write=False) as conn:
        return _rows(conn, f"SELECT {_COLUMNS} FROM jobs WHERE state = 'running'", ())  # noqa: S608 - identifiers are module constants or sqlite_master table names; values are bound parameters


def live_input_paths(store: CampaignStore) -> set[str]:
    with store._txn(write=False) as conn:
        return {str(r[0]) for r in conn.execute(
            "SELECT input_path FROM jobs WHERE state IN ('queued', 'running') AND input_path IS NOT NULL"
        ).fetchall()}


def attach_worker(store: CampaignStore, *, tenant: str, job_id: str, pid: int) -> None:
    with store._txn(write=True) as conn:
        conn.execute(
            "UPDATE jobs SET worker_pid = ? WHERE id = ? AND tenant = ? AND state = 'running'",
            (pid, job_id, tenant),
        )


def set_progress(store: CampaignStore, *, tenant: str, job_id: str, stage: str, progress: float) -> None:
    fraction = min(1.0, max(0.0, float(progress)))
    with store._txn(write=True) as conn:
        conn.execute(
            "UPDATE jobs SET stage = ?, progress = ?, updated_at = ? "
            "WHERE id = ? AND tenant = ? AND state = 'running'",
            (stage[:64], fraction, time.time(), job_id, tenant),
        )


def cancel_requested(store: CampaignStore, *, tenant: str, job_id: str) -> bool:
    with store._txn(write=False) as conn:
        row = conn.execute(
            "SELECT cancel_requested FROM jobs WHERE id = ? AND tenant = ?", (job_id, tenant)
        ).fetchone()
    return row is not None and bool(row[0])


def finish(
    store: CampaignStore, *, tenant: str, job_id: str, state: str,
    code: str | None = None, message: str | None = None,
) -> bool:
    """Move a QUEUED or RUNNING job to a terminal `state`, and delete its input.
    Returns False (and changes nothing) if the job had already finished: the
    first terminal writer wins."""
    if state not in TERMINAL_STATES:
        raise ValueError(f"not a terminal job state: {state!r}")
    now = time.time()
    with store._txn(write=True) as conn:
        row = _one(conn, tenant, job_id)
        if row is None or row["state"] not in ACTIVE_STATES:
            return False
        cur = conn.execute(
            "UPDATE jobs SET state = ?, stage = ?, error_code = ?, error_message = ?, "
            "finished_at = ?, updated_at = ?, worker_pid = NULL, input_purged_at = ?, "
            "params = ? "
            "WHERE id = ? AND tenant = ? AND state IN ('queued', 'running')",
            (state, state, code, message, now, now, now, _terminal_params(row["params"]),
             job_id, tenant),
        )
        changed = cur.rowcount == 1
    if changed:
        purge_input(store, row["input_path"])
    return changed


def mark_succeeded(conn: sqlite3.Connection, *, tenant: str, job_id: str, generation: str) -> None:
    """The publish commit hook (`CampaignStore.seed(on_commit=...)`): runs INSIDE
    the transaction that writes the campaign and its analysis, so "succeeded"
    and "published" land together or not at all. Raises `JobCancelled` (which
    rolls the publish back) if a cancel was requested or the job is no longer
    running, e.g. it timed out while the analysis was finishing."""
    now = time.time()
    found = conn.execute(
        "SELECT params FROM jobs WHERE id = ? AND tenant = ?", (job_id, tenant)
    ).fetchone()
    kept = _terminal_params(found[0] if found is not None else None)
    cur = conn.execute(
        "UPDATE jobs SET state = 'succeeded', stage = 'succeeded', progress = 1, "
        "result_ref = ?, finished_at = ?, updated_at = ?, worker_pid = NULL, "
        "error_code = NULL, error_message = NULL, input_purged_at = ?, params = ? "
        "WHERE id = ? AND tenant = ? AND state = 'running' AND cancel_requested = 0",
        (generation, now, now, now, kept, job_id, tenant),
    )
    if cur.rowcount != 1:
        raise JobCancelled()


def load_for_worker(store: CampaignStore, job_id: str) -> dict[str, Any] | None:
    """The full row of a job by id, for the worker process only. The worker is
    started by the runner with an id the runner just claimed; it never serves a
    caller, and it refuses any job that is not running."""
    if JOB_ID_PATTERN.fullmatch(job_id) is None:
        return None
    with store._txn(write=False) as conn:
        found = _rows(conn, f"SELECT {_COLUMNS} FROM jobs WHERE id = ?", (job_id,))  # noqa: S608 - identifiers are module constants or sqlite_master table names; values are bound parameters
    return found[0] if found else None


def read_input(store: CampaignStore, row: dict[str, Any]) -> bytes:
    """The stored upload, verified against its recorded size and SHA-256."""
    if not row["input_path"]:
        raise JobInputError("job has no input")
    try:
        raw = _resolve_input(store, row["input_path"]).read_bytes()
    except OSError:
        raise JobInputError("input file missing") from None
    if len(raw) != row["input_bytes"] or hashlib.sha256(raw).hexdigest() != row["input_sha256"]:
        raise JobInputError("input file does not match its recorded checksum")
    return raw


def job_params(row: dict[str, Any]) -> dict[str, Any]:
    data = json.loads(row["params"] or "{}")
    return data if isinstance(data, dict) else {}
