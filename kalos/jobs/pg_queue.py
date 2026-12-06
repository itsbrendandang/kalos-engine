"""PostgreSQL distributed job queue backend using `FOR UPDATE SKIP LOCKED`.

Designed for multi-worker horizontal scaling without requiring `psycopg` to be
installed in single-node deployments: callers pass any DBAPI-2 connection
factory (e.g., `psycopg.connect` or a connection pool's checkout callable).
"""
from __future__ import annotations

import json
import os
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from kalos.config.settings import job_backend_setting
from kalos.util.tenancy import validate_tenant_id

ACTIVE_JOB_STATUSES = ("queued", "running")
TERMINAL_JOB_STATUSES = frozenset({"succeeded", "failed", "cancelled", "timed_out"})

PG_JOBS_DDL = """
CREATE TABLE IF NOT EXISTS kalos_jobs (
    id TEXT PRIMARY KEY,
    tenant TEXT NOT NULL,
    campaign_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL CHECK (
        status IN ('queued', 'running', 'succeeded', 'failed', 'cancelled', 'timed_out')
    ),
    idempotency_key TEXT,
    worker_id TEXT,
    lease_until DOUBLE PRECISION,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    max_attempts INTEGER NOT NULL DEFAULT 3 CHECK (max_attempts >= 1),
    result_json TEXT,
    error_json TEXT,
    created_at DOUBLE PRECISION NOT NULL,
    updated_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS kalos_jobs_queued_idx
    ON kalos_jobs (created_at ASC, id ASC)
    WHERE status = 'queued';

CREATE UNIQUE INDEX IF NOT EXISTS kalos_jobs_active_idempotency_idx
    ON kalos_jobs (tenant, idempotency_key)
    WHERE status IN ('queued', 'running') AND idempotency_key IS NOT NULL;
""".strip()

_JOB_COLUMNS = (
    "id, tenant, campaign_id, kind, payload_json, status, idempotency_key, "
    "worker_id, lease_until, attempts, max_attempts, result_json, error_json, "
    "created_at, updated_at"
)


@dataclass(frozen=True)
class JobRecord:
    """A single row from `kalos_jobs`."""

    id: str
    tenant: str
    campaign_id: str
    kind: str
    payload: dict[str, Any]
    status: str
    idempotency_key: str | None
    worker_id: str | None
    lease_until: float | None
    attempts: int
    max_attempts: int
    result: dict[str, Any] | None
    error: dict[str, Any] | None
    created_at: float
    updated_at: float


@dataclass(frozen=True)
class ReclaimResult:
    """Summary of expired running leases processed by `reclaim_expired`."""

    requeued: int
    failed: int


@runtime_checkable
class JobQueueBackend(Protocol):
    """Core contract for a multi-worker distributed job queue."""

    def ensure_schema(self) -> None: ...

    def enqueue(
        self,
        *,
        tenant: str,
        campaign_id: str,
        kind: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
        max_attempts: int = 3,
    ) -> JobRecord: ...

    def claim_next(
        self,
        *,
        worker_id: str,
        lease_seconds: float = 300.0,
    ) -> JobRecord | None: ...

    def heartbeat(
        self,
        *,
        job_id: str,
        worker_id: str,
        lease_seconds: float = 300.0,
    ) -> bool: ...

    def complete(
        self,
        *,
        job_id: str,
        worker_id: str,
        result: dict[str, Any] | None = None,
    ) -> bool: ...

    def fail(
        self,
        *,
        job_id: str,
        worker_id: str,
        error_code: str,
        error_message: str,
    ) -> bool: ...

    def reclaim_expired(self) -> ReclaimResult: ...

    def get_job(self, *, tenant: str, job_id: str) -> JobRecord | None: ...

    def count_active(self, *, tenant: str | None = None) -> int: ...


def _decode_json_object(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    parsed = json.loads(str(raw))
    return parsed if isinstance(parsed, dict) else {"value": parsed}


def _row_to_record(row: tuple[Any, ...]) -> JobRecord:
    (
        job_id,
        tenant,
        campaign_id,
        kind,
        payload_json,
        status,
        idempotency_key,
        worker_id,
        lease_until,
        attempts,
        max_attempts,
        result_json,
        error_json,
        created_at,
        updated_at,
    ) = row
    payload = _decode_json_object(payload_json)
    return JobRecord(
        id=str(job_id),
        tenant=str(tenant),
        campaign_id=str(campaign_id),
        kind=str(kind),
        payload=payload if payload is not None else {},
        status=str(status),
        idempotency_key=str(idempotency_key) if idempotency_key is not None else None,
        worker_id=str(worker_id) if worker_id is not None else None,
        lease_until=float(lease_until) if lease_until is not None else None,
        attempts=int(attempts),
        max_attempts=int(max_attempts),
        result=_decode_json_object(result_json),
        error=_decode_json_object(error_json),
        created_at=float(created_at),
        updated_at=float(updated_at),
    )


def _validate_non_empty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


class PostgresJobQueue:
    """PostgreSQL job queue backed by a DBAPI-2 connection factory."""

    def __init__(
        self,
        connect_fn: Callable[[], Any],
        *,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._connect_fn = connect_fn
        self._clock = clock

    @contextmanager
    def _transaction(self) -> Iterator[Any]:
        conn = self._connect_fn()
        try:
            cur = conn.cursor()
            try:
                yield cur
            finally:
                close_cur = getattr(cur, "close", None)
                if callable(close_cur):
                    close_cur()
            conn.commit()
        except BaseException:
            rollback = getattr(conn, "rollback", None)
            if callable(rollback):
                rollback()
            raise
        finally:
            close_conn = getattr(conn, "close", None)
            if callable(close_conn):
                close_conn()

    def ensure_schema(self) -> None:
        """Create `kalos_jobs` and its partial indexes if they do not exist."""
        statements = [stmt.strip() for stmt in PG_JOBS_DDL.split(";") if stmt.strip()]
        with self._transaction() as cur:
            for stmt in statements:
                cur.execute(stmt)

    def enqueue(
        self,
        *,
        tenant: str,
        campaign_id: str,
        kind: str,
        payload: dict[str, Any],
        idempotency_key: str | None = None,
        max_attempts: int = 3,
    ) -> JobRecord:
        validate_tenant_id(tenant)
        _validate_non_empty("campaign_id", campaign_id)
        _validate_non_empty("kind", kind)
        if not isinstance(max_attempts, int) or isinstance(max_attempts, bool) or max_attempts < 1:
            raise ValueError("max_attempts must be an integer >= 1")
        if idempotency_key is not None:
            _validate_non_empty("idempotency_key", idempotency_key)

        payload_json = json.dumps(payload, sort_keys=True)
        now = float(self._clock())
        job_id = f"job_{uuid.uuid4().hex}"

        with self._transaction() as cur:
            if idempotency_key is not None:
                cur.execute(
                    f"SELECT {_JOB_COLUMNS} FROM kalos_jobs "  # noqa: S608
                    "WHERE tenant = %s AND idempotency_key = %s "
                    "AND status IN ('queued', 'running') LIMIT 1",
                    (tenant, idempotency_key),
                )
                existing = cur.fetchone()
                if existing is not None:
                    return _row_to_record(existing)

            cur.execute(
                "INSERT INTO kalos_jobs "  # noqa: S608 - column list is a module constant
                "(id, tenant, campaign_id, kind, payload_json, status, idempotency_key, "
                "worker_id, lease_until, attempts, max_attempts, result_json, error_json, "
                "created_at, updated_at) "
                "VALUES (%s, %s, %s, %s, %s, 'queued', %s, NULL, NULL, 0, %s, NULL, NULL, %s, %s) "
                f"RETURNING {_JOB_COLUMNS}",
                (
                    job_id,
                    tenant,
                    campaign_id,
                    kind,
                    payload_json,
                    idempotency_key,
                    max_attempts,
                    now,
                    now,
                ),
            )
            row = cur.fetchone()
            assert row is not None
            return _row_to_record(row)

    def claim_next(
        self,
        *,
        worker_id: str,
        lease_seconds: float = 300.0,
    ) -> JobRecord | None:
        _validate_non_empty("worker_id", worker_id)
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        now = float(self._clock())
        lease_until = now + float(lease_seconds)

        with self._transaction() as cur:
            cur.execute(
                "SELECT id FROM kalos_jobs "
                "WHERE status = 'queued' "
                "ORDER BY created_at ASC, id ASC "
                "FOR UPDATE SKIP LOCKED LIMIT 1"
            )
            locked = cur.fetchone()
            if locked is None:
                return None
            job_id = str(locked[0])
            cur.execute(
                "UPDATE kalos_jobs "  # noqa: S608 - column list is a module constant
                "SET status = 'running', worker_id = %s, lease_until = %s, "
                "attempts = attempts + 1, updated_at = %s "
                "WHERE id = %s AND status = 'queued' "
                f"RETURNING {_JOB_COLUMNS}",
                (worker_id, lease_until, now, job_id),
            )
            row = cur.fetchone()
            return _row_to_record(row) if row is not None else None

    def heartbeat(
        self,
        *,
        job_id: str,
        worker_id: str,
        lease_seconds: float = 300.0,
    ) -> bool:
        _validate_non_empty("job_id", job_id)
        _validate_non_empty("worker_id", worker_id)
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be > 0")
        now = float(self._clock())
        lease_until = now + float(lease_seconds)

        with self._transaction() as cur:
            cur.execute(
                "UPDATE kalos_jobs "
                "SET lease_until = %s, updated_at = %s "
                "WHERE id = %s AND worker_id = %s AND status = 'running'",
                (lease_until, now, job_id, worker_id),
            )
            return int(cur.rowcount) == 1

    def complete(
        self,
        *,
        job_id: str,
        worker_id: str,
        result: dict[str, Any] | None = None,
    ) -> bool:
        _validate_non_empty("job_id", job_id)
        _validate_non_empty("worker_id", worker_id)
        now = float(self._clock())
        result_json = json.dumps(result, sort_keys=True) if result is not None else None

        with self._transaction() as cur:
            cur.execute(
                "UPDATE kalos_jobs "
                "SET status = 'succeeded', result_json = %s, error_json = NULL, "
                "lease_until = NULL, updated_at = %s "
                "WHERE id = %s AND worker_id = %s AND status = 'running'",
                (result_json, now, job_id, worker_id),
            )
            return int(cur.rowcount) == 1

    def fail(
        self,
        *,
        job_id: str,
        worker_id: str,
        error_code: str,
        error_message: str,
    ) -> bool:
        _validate_non_empty("job_id", job_id)
        _validate_non_empty("worker_id", worker_id)
        _validate_non_empty("error_code", error_code)
        now = float(self._clock())
        error_json = json.dumps(
            {"code": error_code, "message": error_message},
            sort_keys=True,
        )

        with self._transaction() as cur:
            cur.execute(
                "UPDATE kalos_jobs "
                "SET status = 'failed', error_json = %s, lease_until = NULL, updated_at = %s "
                "WHERE id = %s AND worker_id = %s AND status = 'running'",
                (error_json, now, job_id, worker_id),
            )
            return int(cur.rowcount) == 1

    def reclaim_expired(self) -> ReclaimResult:
        """Requeue expired running jobs with attempts left; fail exhausted ones."""
        now = float(self._clock())
        exhausted_error = json.dumps(
            {
                "code": "lease_expired",
                "message": "worker lease expired after maximum attempts",
            },
            sort_keys=True,
        )
        with self._transaction() as cur:
            cur.execute(
                "UPDATE kalos_jobs "
                "SET status = 'queued', worker_id = NULL, lease_until = NULL, updated_at = %s "
                "WHERE status = 'running' AND lease_until IS NOT NULL "
                "AND lease_until <= %s AND attempts < max_attempts",
                (now, now),
            )
            requeued = int(cur.rowcount)

            cur.execute(
                "UPDATE kalos_jobs "
                "SET status = 'failed', error_json = %s, lease_until = NULL, updated_at = %s "
                "WHERE status = 'running' AND lease_until IS NOT NULL "
                "AND lease_until <= %s AND attempts >= max_attempts",
                (exhausted_error, now, now),
            )
            failed = int(cur.rowcount)
        return ReclaimResult(requeued=requeued, failed=failed)

    def get_job(self, *, tenant: str, job_id: str) -> JobRecord | None:
        validate_tenant_id(tenant)
        if not isinstance(job_id, str) or not job_id:
            return None
        with self._transaction() as cur:
            cur.execute(
                f"SELECT {_JOB_COLUMNS} FROM kalos_jobs WHERE id = %s AND tenant = %s",  # noqa: S608
                (job_id, tenant),
            )
            row = cur.fetchone()
            return _row_to_record(row) if row is not None else None

    def count_active(self, *, tenant: str | None = None) -> int:
        with self._transaction() as cur:
            if tenant is not None:
                validate_tenant_id(tenant)
                cur.execute(
                    "SELECT COUNT(*) FROM kalos_jobs "
                    "WHERE tenant = %s AND status IN ('queued', 'running')",
                    (tenant,),
                )
            else:
                cur.execute(
                    "SELECT COUNT(*) FROM kalos_jobs "
                    "WHERE status IN ('queued', 'running')"
                )
            row = cur.fetchone()
            return int(row[0]) if row is not None else 0

    def count_active_by_campaign(self, *, tenant: str, campaign_id: str) -> int:
        validate_tenant_id(tenant)
        _validate_non_empty("campaign_id", campaign_id)
        with self._transaction() as cur:
            cur.execute(
                "SELECT COUNT(*) FROM kalos_jobs "
                "WHERE tenant = %s AND campaign_id = %s AND status IN ('queued', 'running')",
                (tenant, campaign_id),
            )
            row = cur.fetchone()
            return int(row[0]) if row is not None else 0

    def has_active_campaign_job(self, *, tenant: str, campaign_id: str) -> bool:
        return self.count_active_by_campaign(tenant=tenant, campaign_id=campaign_id) > 0

    def list_jobs(
        self,
        *,
        tenant: str,
        campaign_id: str | None = None,
        limit: int = 50,
    ) -> list[JobRecord]:
        validate_tenant_id(tenant)
        capped = max(1, min(int(limit), 200))
        with self._transaction() as cur:
            if campaign_id is not None:
                _validate_non_empty("campaign_id", campaign_id)
                cur.execute(
                    f"SELECT {_JOB_COLUMNS} FROM kalos_jobs "  # noqa: S608
                    "WHERE tenant = %s AND campaign_id = %s "
                    "ORDER BY created_at DESC, id DESC LIMIT %s",
                    (tenant, campaign_id, capped),
                )
            else:
                cur.execute(
                    f"SELECT {_JOB_COLUMNS} FROM kalos_jobs "  # noqa: S608
                    "WHERE tenant = %s ORDER BY created_at DESC, id DESC LIMIT %s",
                    (tenant, capped),
                )
            rows = cur.fetchall()
            return [_row_to_record(r) for r in rows]

    def queued_tenants(self) -> list[str]:
        with self._transaction() as cur:
            cur.execute(
                "SELECT tenant FROM kalos_jobs "
                "WHERE status = 'queued' GROUP BY tenant ORDER BY MIN(created_at) ASC"
            )
            return [str(r[0]) for r in cur.fetchall()]

    def cancel(
        self,
        *,
        tenant: str,
        job_id: str,
        force: bool = False,
    ) -> JobRecord | None:
        """Cancel a queued job immediately, or mark/force-cancel a running job."""
        validate_tenant_id(tenant)
        if not isinstance(job_id, str) or not job_id:
            return None
        now = float(self._clock())
        cancel_marker = json.dumps(
            {"code": "cancel_requested", "message": "job cancellation requested"},
            sort_keys=True,
        )
        with self._transaction() as cur:
            cur.execute(
                f"SELECT {_JOB_COLUMNS} FROM kalos_jobs WHERE id = %s AND tenant = %s",  # noqa: S608
                (job_id, tenant),
            )
            existing = cur.fetchone()
            if existing is None:
                return None
            rec = _row_to_record(existing)
            if rec.status == "queued":
                cur.execute(
                    "UPDATE kalos_jobs "  # noqa: S608
                    "SET status = 'cancelled', lease_until = NULL, updated_at = %s "
                    "WHERE id = %s AND tenant = %s AND status = 'queued' "
                    f"RETURNING {_JOB_COLUMNS}",
                    (now, job_id, tenant),
                )
                updated = cur.fetchone()
                return _row_to_record(updated) if updated is not None else rec
            if rec.status == "running":
                if force:
                    cur.execute(
                        "UPDATE kalos_jobs "  # noqa: S608
                        "SET status = 'cancelled', lease_until = NULL, error_json = %s, updated_at = %s "
                        "WHERE id = %s AND tenant = %s AND status = 'running' "
                        f"RETURNING {_JOB_COLUMNS}",
                        (cancel_marker, now, job_id, tenant),
                    )
                else:
                    cur.execute(
                        "UPDATE kalos_jobs "  # noqa: S608
                        "SET error_json = %s, updated_at = %s "
                        "WHERE id = %s AND tenant = %s AND status = 'running' "
                        f"RETURNING {_JOB_COLUMNS}",
                        (cancel_marker, now, job_id, tenant),
                    )
                updated = cur.fetchone()
                return _row_to_record(updated) if updated is not None else rec
            return rec

    def is_cancel_requested(self, *, tenant: str, job_id: str) -> bool:
        rec = self.get_job(tenant=tenant, job_id=job_id)
        if rec is None:
            return False
        if rec.status == "cancelled":
            return True
        return bool(rec.error and rec.error.get("code") == "cancel_requested")

    def timeout_job(
        self,
        *,
        job_id: str,
        worker_id: str | None = None,
        reason: str = "job exceeded execution timeout",
    ) -> bool:
        _validate_non_empty("job_id", job_id)
        now = float(self._clock())
        err_json = json.dumps({"code": "timeout", "message": reason}, sort_keys=True)
        with self._transaction() as cur:
            if worker_id is not None:
                _validate_non_empty("worker_id", worker_id)
                cur.execute(
                    "UPDATE kalos_jobs "
                    "SET status = 'timed_out', error_json = %s, lease_until = NULL, updated_at = %s "
                    "WHERE id = %s AND worker_id = %s AND status = 'running'",
                    (err_json, now, job_id, worker_id),
                )
            else:
                cur.execute(
                    "UPDATE kalos_jobs "
                    "SET status = 'timed_out', error_json = %s, lease_until = NULL, updated_at = %s "
                    "WHERE id = %s AND status IN ('queued', 'running')",
                    (err_json, now, job_id),
                )
            return int(cur.rowcount) == 1


def _default_pg_connect_fn(dsn: str) -> Callable[[], Any]:
    """Create a lazy DBAPI-2 connection factory using psycopg / psycopg2."""
    def _connect() -> Any:
        try:
            import psycopg  # type: ignore[import-not-found]

            return psycopg.connect(dsn)
        except ImportError:
            try:
                import psycopg2  # type: ignore[import-not-found]

                return psycopg2.connect(dsn)
            except ImportError as exc:
                raise ImportError(
                    "psycopg (or psycopg2) is required when using PostgreSQL without a custom conn_factory"
                ) from exc

    return _connect


def create_job_queue(
    conn_factory: Callable[[], Any] | None = None,
    *,
    backend: str | None = None,
    dsn: str | None = None,
    clock: Callable[[], float] = time.time,
) -> PostgresJobQueue | None:
    """Factory helper for `jobs/queue.py` wiring: returns `PostgresJobQueue` when
    configured for Postgres, or `None` when using the default SQLite backend."""
    selected = backend if backend is not None else job_backend_setting()
    if selected == "sqlite":
        return None
    if selected != "postgres":
        raise ValueError(
            f"unsupported KALOS_JOB_BACKEND={selected!r}; expected 'sqlite' or 'postgres'"
        )
    factory = conn_factory
    if factory is None:
        pg_dsn = (dsn or os.environ.get("KALOS_PG_DSN", "") or os.environ.get("DATABASE_URL", "")).strip()
        if not pg_dsn:
            raise ValueError(
                "conn_factory or KALOS_PG_DSN/DATABASE_URL must be provided when KALOS_JOB_BACKEND=postgres"
            )
        factory = _default_pg_connect_fn(pg_dsn)
    return PostgresJobQueue(factory, clock=clock)


def job_queue_from_env(
    conn_factory: Callable[[], Any] | None = None,
    *,
    clock: Callable[[], float] = time.time,
) -> PostgresJobQueue | None:
    """Build a `PostgresJobQueue` when `KALOS_JOB_BACKEND=postgres`, else `None` (`sqlite`)."""
    backend = job_backend_setting()
    if backend == "sqlite":
        return None
    if backend == "postgres":
        if conn_factory is None:
            raise ValueError(
                "conn_factory must be provided when KALOS_JOB_BACKEND=postgres"
            )
        return PostgresJobQueue(conn_factory, clock=clock)
    raise ValueError(
        f"unsupported KALOS_JOB_BACKEND={backend!r}; expected 'sqlite' or 'postgres'"
    )


__all__ = [
    "ACTIVE_JOB_STATUSES",
    "PG_JOBS_DDL",
    "TERMINAL_JOB_STATUSES",
    "JobQueueBackend",
    "JobRecord",
    "PostgresJobQueue",
    "ReclaimResult",
    "create_job_queue",
    "job_queue_from_env",
]
