"""Hardening regression tests for model_cache, pg_queue, and audit_chain."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kalos.core import model_cache as model_cache_mod
from kalos.core.model_cache import SurrogateCache
from kalos.jobs.pg_queue import PostgresJobQueue
from kalos.storage.audit_chain import (
    GENESIS_HASH,
    AuditChainRecord,
    append_audit_hash,
    compute_entry_hash,
    verify_audit_chain,
)
from kalos.storage.blob_store import LocalBlobStore, MemoryBlobStore

# ---------------------------------------------------------------------------
# 1. SurrogateCache hardening
# ---------------------------------------------------------------------------


def _fit_simple_surrogate(seed: int = 0, offset: float = 0.0) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    pytest.importorskip("botorch")
    from kalos.core.surrogate import Surrogate

    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 2.0, size=(8, 2))
    y = X[:, 0] - 0.5 * X[:, 1] + offset
    bounds = np.array([[0.0, 0.0], [2.0, 2.0]])
    surrogate = Surrogate().fit(X, y, bounds=bounds, restarts=1, restart_seed=0)
    return surrogate, X, y, bounds


def test_surrogate_cache_key_changes_with_ml_stack_versions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    X = np.array([[0.1, 0.2], [0.4, 0.8], [0.9, 0.3]])
    y = np.array([1.0, 2.0, 1.5])
    bounds = np.array([[0.0, 0.0], [1.0, 1.0]])
    cache = SurrogateCache(tmp_path)

    monkeypatch.setattr(
        model_cache_mod,
        "_ml_stack_versions",
        lambda: {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2"},
    )
    k1 = cache.cache_key(X, y, bounds, engine_version="0.1.0")

    monkeypatch.setattr(
        model_cache_mod,
        "_ml_stack_versions",
        lambda: {"torch": "2.14.0", "botorch": "0.18.1", "gpytorch": "1.15.2"},
    )
    k2 = cache.cache_key(X, y, bounds, engine_version="0.1.0")
    assert k1 != k2


class _ListDeleteBlobStore:
    """Duck-typed blob store exposing `.list()` + `.delete()`."""

    def __init__(self) -> None:
        self.data: dict[tuple[str, str], bytes] = {}

    def put(self, tenant: str, key: str, payload: bytes) -> None:
        self.data[(tenant, key)] = payload

    def get(self, tenant: str, key: str) -> bytes:
        return self.data[(tenant, key)]

    def list(self, tenant: str, prefix: str = "") -> list[str]:
        return sorted(k for (t, k) in self.data if t == tenant and k.startswith(prefix))

    def delete(self, tenant: str, key: str) -> bool:
        return self.data.pop((tenant, key), None) is not None


class _FailingEvictBlobStore(_ListDeleteBlobStore):
    """Blob store whose `.list()` fails to verify `put()` never fails on eviction errors."""

    def list(self, tenant: str, prefix: str = "") -> list[str]:
        raise RuntimeError("simulated listing failure")


def test_surrogate_cache_blob_store_enforces_max_entries_and_tolerates_failures(
    tmp_path: Path,
) -> None:
    s0, X, y0, bounds = _fit_simple_surrogate(offset=0.0)
    s1, _, y1, _ = _fit_simple_surrogate(offset=1.0)
    s2, _, y2, _ = _fit_simple_surrogate(offset=2.0)

    # 1. Duck-typed .list() + .delete() blob store enforces max_entries=2
    duck_blobs = _ListDeleteBlobStore()
    duck_cache = SurrogateCache(tmp_path / "unused1", max_entries=2, blob_store=duck_blobs, tenant="acme")
    k0 = duck_cache.put(s0, X, y0, bounds)
    k1 = duck_cache.put(s1, X, y1, bounds)
    k2 = duck_cache.put(s2, X, y2, bounds)
    assert k0 is not None and k1 is not None and k2 is not None
    json_keys = [k for k in duck_blobs.list("acme", "models/") if k.endswith(".json")]
    assert len(json_keys) == 2
    assert f"models/{k0}.json" not in json_keys
    assert f"models/{k0}.pt" not in duck_blobs.list("acme", "models/")
    assert duck_cache.get(X, y1, bounds) is not None
    assert duck_cache.get(X, y2, bounds) is not None

    # 2. MemoryBlobStore and LocalBlobStore also enforce max_entries=2 cleanly
    for store in (MemoryBlobStore(), LocalBlobStore(tmp_path / "local_blobs")):
        b_cache = SurrogateCache(tmp_path / "unused2", max_entries=2, blob_store=store, tenant="acme")
        bk0 = b_cache.put(s0, X, y0, bounds)
        bk1 = b_cache.put(s1, X, y1, bounds)
        bk2 = b_cache.put(s2, X, y2, bounds)
        assert bk0 is not None and bk1 is not None and bk2 is not None
        meta_blobs = [k for k in store.list_keys("acme", "models/") if k.endswith(".json")]
        assert len(meta_blobs) == 2
        assert not store.exists("acme", f"models/{bk0}.json")
        assert not store.exists("acme", f"models/{bk0}.pt")
        assert store.exists("acme", f"models/{bk1}.json")
        assert store.exists("acme", f"models/{bk2}.json")

    # 3. Failing eviction never breaks put()
    failing_blobs = _FailingEvictBlobStore()
    f_cache = SurrogateCache(tmp_path / "unused3", max_entries=1, blob_store=failing_blobs, tenant="acme")
    fk0 = f_cache.put(s0, X, y0, bounds)
    fk1 = f_cache.put(s1, X, y1, bounds)
    assert fk0 is not None and fk1 is not None
    assert f_cache.get(X, y1, bounds) is not None


def test_surrogate_cache_disk_eviction_uses_lock(tmp_path: Path) -> None:
    s0, X, y0, bounds = _fit_simple_surrogate(offset=0.0)
    s1, _, y1, _ = _fit_simple_surrogate(offset=1.0)
    s2, _, y2, _ = _fit_simple_surrogate(offset=2.0)

    cache_dir = tmp_path / "disk_cache"
    cache = SurrogateCache(cache_dir, max_entries=2)
    k0 = cache.put(s0, X, y0, bounds)
    k1 = cache.put(s1, X, y1, bounds)
    k2 = cache.put(s2, X, y2, bounds)
    assert k0 is not None and k1 is not None and k2 is not None

    assert (cache_dir / ".cache.lock").exists()
    remaining_stems = sorted(p.stem for p in cache_dir.glob("*.json"))
    assert remaining_stems == sorted([k1, k2])
    assert not (cache_dir / f"{k0}.pt").exists()


# ---------------------------------------------------------------------------
# 2. PostgresJobQueue.enqueue race-safety & idempotency conflict verification
# ---------------------------------------------------------------------------


class UniqueViolation(Exception):
    """Duck-typed DBAPI unique constraint error."""

    sqlstate = "23505"


class _RaceSimPGDatabase:
    """Fake PG DB simulating concurrent active idempotency inserts."""

    def __init__(self, *, conflict_mode: str) -> None:
        self.conflict_mode = conflict_mode  # "do_nothing" | "unique_violation"
        self.active_row: tuple[Any, ...] | None = None
        self.select_calls = 0
        self.insert_sqls: list[str] = []

    def set_concurrent_winner(
        self,
        *,
        job_id: str = "job_winner",
        tenant: str = "acme",
        campaign_id: str = "cmp_1",
        kind: str = "analysis",
        payload: dict[str, Any] | None = None,
        idempotency_key: str = "idem-1",
    ) -> None:
        self.active_row = (
            job_id,
            tenant,
            campaign_id,
            kind,
            json.dumps(payload or {"n": 1}, sort_keys=True),
            "queued",
            idempotency_key,
            None,
            None,
            0,
            3,
            None,
            None,
            1000.0,
            1000.0,
        )

    def connect(self) -> _RaceSimPGConn:
        return _RaceSimPGConn(self)


class _RaceSimPGConn:
    def __init__(self, db: _RaceSimPGDatabase) -> None:
        self.db = db
        self.rolled_back = False

    def cursor(self) -> _RaceSimPGCursor:
        return _RaceSimPGCursor(self.db)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        self.rolled_back = True

    def close(self) -> None:
        pass


class _RaceSimPGCursor:
    def __init__(self, db: _RaceSimPGDatabase) -> None:
        self.db = db
        self._result: tuple[Any, ...] | None = None

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._result = None
        if norm.startswith("SELECT ") and "AND idempotency_key = %s" in norm:
            self.db.select_calls += 1
            # First SELECT misses (simulating race window before concurrent winner commits);
            # second SELECT after conflict sees the winner row.
            if self.db.select_calls >= 2:
                self._result = self.db.active_row
            return
        if norm.startswith("INSERT INTO kalos_jobs"):
            self.db.insert_sqls.append(norm)
            if self.db.conflict_mode == "do_nothing":
                self._result = None
                return
            if self.db.conflict_mode == "unique_violation":
                raise UniqueViolation("duplicate key value violates unique constraint")
        raise AssertionError(f"Unexpected SQL: {norm}")

    def fetchone(self) -> tuple[Any, ...] | None:
        out = self._result
        self._result = None
        return out

    def close(self) -> None:
        pass


@pytest.mark.parametrize("conflict_mode", ["do_nothing", "unique_violation"])
def test_pg_queue_enqueue_handles_concurrent_idempotency_race(conflict_mode: str) -> None:
    db = _RaceSimPGDatabase(conflict_mode=conflict_mode)
    db.set_concurrent_winner(
        job_id="job_winner_123",
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"n": 1},
        idempotency_key="idem-1",
    )
    queue = PostgresJobQueue(db.connect)

    rec = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"n": 1},
        idempotency_key="idem-1",
    )
    assert rec.id == "job_winner_123"
    assert db.select_calls == 2
    assert len(db.insert_sqls) == 1
    assert (
        "ON CONFLICT (tenant, idempotency_key) "
        "WHERE status IN ('queued', 'running') AND idempotency_key IS NOT NULL DO NOTHING"
    ) in db.insert_sqls[0]


def test_pg_queue_enqueue_rejects_mismatched_parameters_on_idempotency_key() -> None:
    # 1. Mismatch on initial SELECT (existing active row with different payload / kind / campaign_id)
    from tests.test_pg_queue import FakePGDatabase

    db = FakePGDatabase()
    queue = PostgresJobQueue(db.connect)
    first = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"alpha": 1},
        idempotency_key="req-dup",
    )
    assert first.id.startswith("job_")

    with pytest.raises(ValueError, match="idempotency_key conflict: active job parameters differ"):
        queue.enqueue(
            tenant="acme",
            campaign_id="cmp_1",
            kind="analysis",
            payload={"alpha": 2},
            idempotency_key="req-dup",
        )

    with pytest.raises(ValueError, match="idempotency_key conflict: active job parameters differ"):
        queue.enqueue(
            tenant="acme",
            campaign_id="cmp_2",
            kind="analysis",
            payload={"alpha": 1},
            idempotency_key="req-dup",
        )

    with pytest.raises(ValueError, match="idempotency_key conflict: active job parameters differ"):
        queue.enqueue(
            tenant="acme",
            campaign_id="cmp_1",
            kind="reanalyze",
            payload={"alpha": 1},
            idempotency_key="req-dup",
        )

    # 2. Mismatch discovered on conflict fallback path also raises ValueError
    race_db = _RaceSimPGDatabase(conflict_mode="do_nothing")
    race_db.set_concurrent_winner(
        job_id="job_winner_999",
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"alpha": 1},
        idempotency_key="req-race",
    )
    race_queue = PostgresJobQueue(race_db.connect)
    with pytest.raises(ValueError, match="idempotency_key conflict: active job parameters differ"):
        race_queue.enqueue(
            tenant="acme",
            campaign_id="cmp_1",
            kind="analysis",
            payload={"alpha": 999},
            idempotency_key="req-race",
        )


# ---------------------------------------------------------------------------
# 3. audit_chain hardening
# ---------------------------------------------------------------------------


def test_audit_chain_rejects_nan_and_unhashable_payloads() -> None:
    with pytest.raises(ValueError):
        compute_entry_hash({"metric": float("nan")}, GENESIS_HASH)

    with pytest.raises(ValueError):
        append_audit_hash([], {"nested": {"bad": float("inf")}})

    forged = AuditChainRecord(
        index=0,
        payload={"metric": float("nan")},
        prev_hash=GENESIS_HASH,
        entry_hash="a" * 64,
    )
    res = verify_audit_chain([forged])
    assert res.valid is False
    assert res.checked == 0
    assert res.failed_index == 0
    assert res.reason is not None and "unhashable audit payload" in res.reason


def test_audit_chain_deepcopy_isolates_nested_caller_mutations() -> None:
    caller_payload: dict[str, Any] = {
        "action": "campaign.seed",
        "meta": {"features": ["pH", "temp"], "counts": {"rows": 12}},
    }
    rec = append_audit_hash([], caller_payload)

    # Mutate nested structures in caller memory after append_audit_hash
    caller_payload["meta"]["features"].append("corrupted")
    caller_payload["meta"]["counts"]["rows"] = 9999

    assert rec.payload["meta"]["features"] == ["pH", "temp"]
    assert rec.payload["meta"]["counts"]["rows"] == 12
    assert verify_audit_chain([rec]).valid is True

    # Dict-coerced records during verification are also deep-copied
    raw_entry: dict[str, Any] = {
        "index": rec.index,
        "payload": {"action": "campaign.seed", "meta": {"features": ["pH", "temp"], "counts": {"rows": 12}}},
        "prev_hash": rec.prev_hash,
        "entry_hash": rec.entry_hash,
    }
    assert verify_audit_chain([raw_entry]).valid is True


def test_audit_chain_expected_length_and_head_hash_detect_tail_truncation() -> None:
    # Empty chain checks
    assert verify_audit_chain([], expected_length=0, expected_head_hash=GENESIS_HASH).valid is True

    empty_bad_head = verify_audit_chain([], expected_head_hash="f" * 64)
    assert empty_bad_head.valid is False
    assert empty_bad_head.reason == "head_hash mismatch (possible tail truncation)"

    chain: list[AuditChainRecord] = []
    for i in range(4):
        chain.append(append_audit_hash(chain, {"seq": i, "tenant": "acme"}))
    head_hash = chain[-1].entry_hash

    # Intact chain passes both expected_length and expected_head_hash
    ok = verify_audit_chain(chain, expected_length=4, expected_head_hash=head_hash)
    assert ok.valid is True
    assert ok.checked == 4

    # Tail-truncated chain (last record dropped) passes internal linkage alone,
    # but fails both expected_length and expected_head_hash!
    truncated = chain[:3]
    assert verify_audit_chain(truncated).valid is True

    bad_len = verify_audit_chain(truncated, expected_length=4)
    assert bad_len.valid is False
    assert bad_len.checked == 3
    assert bad_len.reason == "chain length mismatch: expected 4, got 3"

    bad_head = verify_audit_chain(truncated, expected_head_hash=head_hash)
    assert bad_head.valid is False
    assert bad_head.checked == 3
    assert bad_head.reason == "head_hash mismatch (possible tail truncation)"
