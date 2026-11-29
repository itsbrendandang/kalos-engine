"""Unit tests for kalos.jobs.pg_queue using an in-memory DBAPI-2 fake."""
from __future__ import annotations

import threading
from typing import Any

from kalos.jobs.pg_queue import (
    PG_JOBS_DDL,
    JobQueueBackend,
    PostgresJobQueue,
    ReclaimResult,
)

_COLS = (
    "id",
    "tenant",
    "campaign_id",
    "kind",
    "payload_json",
    "status",
    "idempotency_key",
    "worker_id",
    "lease_until",
    "attempts",
    "max_attempts",
    "result_json",
    "error_json",
    "created_at",
    "updated_at",
)


class FakePGDatabase:
    """In-memory DBAPI-2 mock implementing PostgresJobQueue's SQL subset.

    Supports row-level locks (`FOR UPDATE SKIP LOCKED`) so multi-worker
    concurrent claim isolation can be exercised deterministically without a
    live PostgreSQL server.
    """

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.schema_statements: list[str] = []
        self.executed_sql: list[str] = []
        self.rows: dict[str, dict[str, Any]] = {}
        self.locked_by: dict[str, int] = {}  # job_id -> conn_id
        self._next_conn_id = 1

    def connect(self) -> FakePGConnection:
        with self.lock:
            cid = self._next_conn_id
            self._next_conn_id += 1
        return FakePGConnection(self, cid)

    def _tuple(self, row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row[c] for c in _COLS)


class FakePGConnection:
    def __init__(self, db: FakePGDatabase, conn_id: int) -> None:
        self.db = db
        self.conn_id = conn_id
        self._closed = False
        self._held_locks: set[str] = set()

    def cursor(self) -> FakePGCursor:
        return FakePGCursor(self)

    def commit(self) -> None:
        self._release_locks()

    def rollback(self) -> None:
        self._release_locks()

    def close(self) -> None:
        self._release_locks()
        self._closed = True

    def _release_locks(self) -> None:
        with self.db.lock:
            for job_id in list(self._held_locks):
                if self.db.locked_by.get(job_id) == self.conn_id:
                    del self.db.locked_by[job_id]
            self._held_locks.clear()


class FakePGCursor:
    def __init__(self, conn: FakePGConnection) -> None:
        self.conn = conn
        self.db = conn.db
        self.rowcount: int = 0
        self._results: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        with self.db.lock:
            self.db.executed_sql.append(norm)
            self._results = []
            self.rowcount = 0

            if norm.startswith("CREATE TABLE") or norm.startswith("CREATE INDEX") or norm.startswith("CREATE UNIQUE INDEX"):
                self.db.schema_statements.append(norm)
                return

            if "WHERE tenant = %s AND idempotency_key = %s AND status IN ('queued', 'running')" in norm:
                tenant, key = params
                for row in self.db.rows.values():
                    if (
                        row["tenant"] == tenant
                        and row["idempotency_key"] == key
                        and row["status"] in ("queued", "running")
                    ):
                        self._results = [self.db._tuple(row)]
                        self.rowcount = 1
                        break
                return

            if norm.startswith("INSERT INTO kalos_jobs"):
                (
                    job_id,
                    tenant,
                    campaign_id,
                    kind,
                    payload_json,
                    idempotency_key,
                    max_attempts,
                    created_at,
                    updated_at,
                ) = params
                row = {
                    "id": job_id,
                    "tenant": tenant,
                    "campaign_id": campaign_id,
                    "kind": kind,
                    "payload_json": payload_json,
                    "status": "queued",
                    "idempotency_key": idempotency_key,
                    "worker_id": None,
                    "lease_until": None,
                    "attempts": 0,
                    "max_attempts": max_attempts,
                    "result_json": None,
                    "error_json": None,
                    "created_at": created_at,
                    "updated_at": updated_at,
                }
                self.db.rows[job_id] = row
                self._results = [self.db._tuple(row)]
                self.rowcount = 1
                return

            if "FOR UPDATE SKIP LOCKED LIMIT 1" in norm:
                queued = [
                    r
                    for r in self.db.rows.values()
                    if r["status"] == "queued"
                    and (
                        r["id"] not in self.db.locked_by
                        or self.db.locked_by[r["id"]] == self.conn.conn_id
                    )
                ]
                queued.sort(key=lambda r: (r["created_at"], r["id"]))
                if queued:
                    chosen = queued[0]
                    self.db.locked_by[chosen["id"]] = self.conn.conn_id
                    self.conn._held_locks.add(chosen["id"])
                    self._results = [(chosen["id"],)]
                    self.rowcount = 1
                return

            if "SET status = 'running', worker_id = %s, lease_until = %s, attempts = attempts + 1" in norm:
                worker_id, lease_until, updated_at, job_id = params
                row = self.db.rows.get(job_id)
                if row is not None and row["status"] == "queued":
                    row["status"] = "running"
                    row["worker_id"] = worker_id
                    row["lease_until"] = lease_until
                    row["attempts"] += 1
                    row["updated_at"] = updated_at
                    self._results = [self.db._tuple(row)]
                    self.rowcount = 1
                return

            if "SET lease_until = %s, updated_at = %s WHERE id = %s AND worker_id = %s AND status = 'running'" in norm:
                lease_until, updated_at, job_id, worker_id = params
                row = self.db.rows.get(job_id)
                if row is not None and row["status"] == "running" and row["worker_id"] == worker_id:
                    row["lease_until"] = lease_until
                    row["updated_at"] = updated_at
                    self.rowcount = 1
                return

            if "SET status = 'succeeded', result_json = %s" in norm:
                result_json, updated_at, job_id, worker_id = params
                row = self.db.rows.get(job_id)
                if row is not None and row["status"] == "running" and row["worker_id"] == worker_id:
                    row["status"] = "succeeded"
                    row["result_json"] = result_json
                    row["error_json"] = None
                    row["lease_until"] = None
                    row["updated_at"] = updated_at
                    self.rowcount = 1
                return

            if "SET status = 'failed', error_json = %s, lease_until = NULL, updated_at = %s WHERE id = %s AND worker_id = %s" in norm:
                error_json, updated_at, job_id, worker_id = params
                row = self.db.rows.get(job_id)
                if row is not None and row["status"] == "running" and row["worker_id"] == worker_id:
                    row["status"] = "failed"
                    row["error_json"] = error_json
                    row["lease_until"] = None
                    row["updated_at"] = updated_at
                    self.rowcount = 1
                return

            if "SET status = 'queued', worker_id = NULL, lease_until = NULL, updated_at = %s WHERE status = 'running'" in norm:
                updated_at, now = params
                count = 0
                for row in self.db.rows.values():
                    if (
                        row["status"] == "running"
                        and row["lease_until"] is not None
                        and row["lease_until"] <= now
                        and row["attempts"] < row["max_attempts"]
                    ):
                        row["status"] = "queued"
                        row["worker_id"] = None
                        row["lease_until"] = None
                        row["updated_at"] = updated_at
                        count += 1
                self.rowcount = count
                return

            if "SET status = 'failed', error_json = %s, lease_until = NULL, updated_at = %s WHERE status = 'running'" in norm:
                error_json, updated_at, now = params
                count = 0
                for row in self.db.rows.values():
                    if (
                        row["status"] == "running"
                        and row["lease_until"] is not None
                        and row["lease_until"] <= now
                        and row["attempts"] >= row["max_attempts"]
                    ):
                        row["status"] = "failed"
                        row["error_json"] = error_json
                        row["lease_until"] = None
                        row["updated_at"] = updated_at
                        count += 1
                self.rowcount = count
                return

            if norm.startswith("SELECT COUNT(*) FROM kalos_jobs WHERE tenant = %s"):
                (tenant,) = params
                count = sum(
                    1
                    for r in self.db.rows.values()
                    if r["tenant"] == tenant and r["status"] in ("queued", "running")
                )
                self._results = [(count,)]
                self.rowcount = 1
                return

            if norm.startswith("SELECT COUNT(*) FROM kalos_jobs WHERE status IN"):
                count = sum(1 for r in self.db.rows.values() if r["status"] in ("queued", "running"))
                self._results = [(count,)]
                self.rowcount = 1
                return

            if "WHERE id = %s AND tenant = %s" in norm:
                job_id, tenant = params
                row = self.db.rows.get(job_id)
                if row is not None and row["tenant"] == tenant:
                    self._results = [self.db._tuple(row)]
                    self.rowcount = 1
                return

            raise AssertionError(f"Unhandled SQL in fake DB: {norm}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._results.pop(0) if self._results else None

    def close(self) -> None:
        pass


class _ManualClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def test_schema_ddl_and_protocol() -> None:
    db = FakePGDatabase()
    queue = PostgresJobQueue(db.connect)
    assert isinstance(queue, JobQueueBackend)

    queue.ensure_schema()
    assert len(db.schema_statements) == 3
    assert "CREATE TABLE IF NOT EXISTS kalos_jobs" in PG_JOBS_DDL
    assert "WHERE status = 'queued'" in PG_JOBS_DDL
    assert "ON kalos_jobs (tenant, idempotency_key)" in PG_JOBS_DDL


def test_claim_uses_skip_locked_and_isolates_two_workers() -> None:
    db = FakePGDatabase()
    clock = _ManualClock(1000.0)
    queue = PostgresJobQueue(db.connect, clock=clock)

    j1 = queue.enqueue(tenant="acme", campaign_id="cmp_1", kind="analysis", payload={"n": 1})
    clock.advance(1.0)
    j2 = queue.enqueue(tenant="acme", campaign_id="cmp_2", kind="analysis", payload={"n": 2})

    # Simulate another connection already holding a row lock on j1 (FOR UPDATE SKIP LOCKED)
    holder_conn = db.connect()
    db.locked_by[j1.id] = holder_conn.conn_id
    holder_conn._held_locks.add(j1.id)

    claimed_by_w2 = queue.claim_next(worker_id="worker-2", lease_seconds=60.0)
    assert claimed_by_w2 is not None
    assert claimed_by_w2.id == j2.id
    assert claimed_by_w2.worker_id == "worker-2"
    assert claimed_by_w2.status == "running"
    assert claimed_by_w2.attempts == 1
    assert any("FOR UPDATE SKIP LOCKED LIMIT 1" in sql for sql in db.executed_sql)

    # Release lock on j1 -> worker-1 now claims j1
    holder_conn.commit()
    claimed_by_w1 = queue.claim_next(worker_id="worker-1", lease_seconds=60.0)
    assert claimed_by_w1 is not None
    assert claimed_by_w1.id == j1.id
    assert claimed_by_w1.worker_id == "worker-1"

    # Queue is now empty
    assert queue.claim_next(worker_id="worker-3", lease_seconds=60.0) is None


def test_idempotency_deduplication() -> None:
    db = FakePGDatabase()
    queue = PostgresJobQueue(db.connect)

    first = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"file": "a.csv"},
        idempotency_key="req-123",
    )
    dup = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"file": "a.csv"},
        idempotency_key="req-123",
    )
    assert dup.id == first.id

    # Different tenant with the same idempotency_key gets its own job
    other = queue.enqueue(
        tenant="beta",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"file": "a.csv"},
        idempotency_key="req-123",
    )
    assert other.id != first.id

    # Once first job succeeds, the same key can be enqueued again
    claimed = queue.claim_next(worker_id="w1")
    assert claimed is not None and claimed.id == first.id
    assert queue.complete(job_id=first.id, worker_id="w1", result={"ok": True}) is True

    requeued_new = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"file": "a.csv"},
        idempotency_key="req-123",
    )
    assert requeued_new.id != first.id


def test_heartbeat_complete_and_fail_ownership_guards() -> None:
    db = FakePGDatabase()
    clock = _ManualClock(2000.0)
    queue = PostgresJobQueue(db.connect, clock=clock)

    job = queue.enqueue(tenant="acme", campaign_id="cmp_1", kind="analysis", payload={})
    claimed = queue.claim_next(worker_id="w1", lease_seconds=30.0)
    assert claimed is not None
    assert claimed.lease_until == 2030.0

    clock.advance(10.0)
    assert queue.heartbeat(job_id=job.id, worker_id="wrong-worker", lease_seconds=60.0) is False
    assert queue.heartbeat(job_id=job.id, worker_id="w1", lease_seconds=60.0) is True
    refreshed = queue.get_job(tenant="acme", job_id=job.id)
    assert refreshed is not None
    assert refreshed.lease_until == 2070.0

    # Wrong worker cannot complete or fail
    assert queue.complete(job_id=job.id, worker_id="w2", result={"x": 1}) is False
    assert queue.fail(job_id=job.id, worker_id="w2", error_code="err", error_message="bad") is False

    # Owner completes; subsequent terminal calls return False
    assert queue.complete(job_id=job.id, worker_id="w1", result={"gen": "g1"}) is True
    assert queue.complete(job_id=job.id, worker_id="w1", result={"gen": "g2"}) is False
    assert queue.heartbeat(job_id=job.id, worker_id="w1", lease_seconds=60.0) is False

    done = queue.get_job(tenant="acme", job_id=job.id)
    assert done is not None
    assert done.status == "succeeded"
    assert done.result == {"gen": "g1"}
    assert done.lease_until is None


def test_reclaim_expired_requeues_and_fails_exhausted() -> None:
    db = FakePGDatabase()
    clock = _ManualClock(5000.0)
    queue = PostgresJobQueue(db.connect, clock=clock)

    j_retry = queue.enqueue(
        tenant="acme", campaign_id="cmp_1", kind="analysis", payload={}, max_attempts=2
    )
    clock.advance(1.0)
    j_once = queue.enqueue(
        tenant="acme", campaign_id="cmp_2", kind="analysis", payload={}, max_attempts=1
    )
    clock.advance(1.0)
    j_fresh = queue.enqueue(
        tenant="acme", campaign_id="cmp_3", kind="analysis", payload={}, max_attempts=2
    )

    assert queue.claim_next(worker_id="w1", lease_seconds=10.0) is not None
    assert queue.claim_next(worker_id="w2", lease_seconds=10.0) is not None
    assert queue.claim_next(worker_id="w3", lease_seconds=100.0) is not None

    # Advance past 10s lease, before 100s lease
    clock.advance(20.0)
    res = queue.reclaim_expired()
    assert res == ReclaimResult(requeued=1, failed=1)

    r_retry = queue.get_job(tenant="acme", job_id=j_retry.id)
    r_once = queue.get_job(tenant="acme", job_id=j_once.id)
    r_fresh = queue.get_job(tenant="acme", job_id=j_fresh.id)
    assert r_retry is not None and r_retry.status == "queued" and r_retry.worker_id is None
    assert r_once is not None and r_once.status == "failed"
    assert r_once.error is not None and r_once.error["code"] == "lease_expired"
    assert r_fresh is not None and r_fresh.status == "running" and r_fresh.worker_id == "w3"

    # Reclaimed job can be claimed again; if it expires a 2nd time (attempts==2==max_attempts), it fails
    reclaimed = queue.claim_next(worker_id="w4", lease_seconds=10.0)
    assert reclaimed is not None
    assert reclaimed.id == j_retry.id
    assert reclaimed.attempts == 2

    clock.advance(20.0)
    res2 = queue.reclaim_expired()
    assert res2 == ReclaimResult(requeued=0, failed=1)
    r_retry_final = queue.get_job(tenant="acme", job_id=j_retry.id)
    assert r_retry_final is not None and r_retry_final.status == "failed"


def test_tenant_isolation_and_count_active() -> None:
    db = FakePGDatabase()
    queue = PostgresJobQueue(db.connect)

    j_a1 = queue.enqueue(tenant="acme", campaign_id="cmp_1", kind="analysis", payload={})
    j_a2 = queue.enqueue(tenant="acme", campaign_id="cmp_2", kind="analysis", payload={})
    j_b1 = queue.enqueue(tenant="beta", campaign_id="cmp_3", kind="analysis", payload={})

    assert queue.get_job(tenant="beta", job_id=j_a1.id) is None
    assert queue.get_job(tenant="acme", job_id=j_a1.id) is not None
    assert queue.count_active(tenant="acme") == 2
    assert queue.count_active(tenant="beta") == 1
    assert queue.count_active() == 3

    claimed = queue.claim_next(worker_id="w1")
    assert claimed is not None
    assert queue.fail(
        job_id=claimed.id, worker_id="w1", error_code="parse_error", error_message="bad csv"
    ) is True
    assert queue.count_active(tenant="acme") == 1
    assert queue.count_active() == 2
    assert j_a2.id != j_b1.id
