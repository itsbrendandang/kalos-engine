"""Factory guardrail tests covering replay safety, caching, idempotency, audit chain, and paid-call refusal."""
from __future__ import annotations

import os
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from kalos.assist import swarm as assist_swarm
from kalos.assist.index import Chunk, Hit
from kalos.assist.llm import ModelUnavailable
from kalos.assist.swarm import ROLES, review
from kalos.config.paid import PaidCallsOff, child_env, no_paid_calls, refuse_paid
from kalos.core.model_cache import SurrogateCache
from kalos.jobs.pg_queue import PostgresJobQueue
from kalos.providers.ollama_provider import OllamaProvider, OllamaUnavailable
from kalos.storage.audit_chain import (
    GENESIS_HASH,
    AuditChainRecord,
    append_audit_hash,
    verify_audit_chain,
)


class _CountingFakeChatModel:
    """Offline fake ChatModel that records every call per role."""

    provider = "fake"
    model = "factory-guardrail-v1"
    local = True

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.role_counts: Counter[str] = Counter()

    def complete(self, system: str, prompt: str) -> str:
        if "Write at most five claims" in system:
            role = "planner"
            reply = "C1: Measured titer is 4.2 [S1]."
        elif "Review only the supplied claims" in system:
            role = "critic"
            reply = "C1: ok: matches cited source"
        elif "Summarise only the supplied supported claims" in system:
            role = "reporter"
            reply = "Measured titer is 4.2 [S1]."
        else:  # pragma: no cover - defensive
            raise AssertionError(f"Unexpected role system prompt: {system!r}")
        self.calls.append((role, prompt))
        self.role_counts[role] += 1
        return reply


def test_swarm_review_replay_call_count_is_one(tmp_path: Path) -> None:
    model = _CountingFakeChatModel()
    hits = [
        Hit(
            Chunk("c1", "doc", "doc-1", None, "Titer", "Measured titer is 4.2."),
            1.0,
        )
    ]
    guide = {"step": "Upload a sheet", "why": "Need data"}

    first = review("What is the measured titer?", hits, guide, model, tmp_path, tenant="acme")
    second = review("What is the measured titer?", hits, guide, model, tmp_path, tenant="acme")

    assert second == first
    assert first["abstained"] is False
    assert first["claims"][0]["verdict"] == "supported"
    assert len(model.calls) == 3
    assert dict(model.role_counts) == {"planner": 1, "critic": 1, "reporter": 1}
    assert len(list((tmp_path / "assist").glob("*/swarm/*.json"))) == 3


def test_surrogate_cache_replay_hit_and_invalidation(tmp_path: Path) -> None:
    pytest.importorskip("botorch")
    from kalos.core.surrogate import Surrogate

    rng = np.random.default_rng(7)
    X = rng.uniform(0.0, 4.0, size=(10, 2))
    y = 2.0 * X[:, 0] - 0.5 * X[:, 1] + rng.normal(0.0, 0.05, size=10)
    bounds = np.array([[0.0, 0.0], [4.0, 4.0]])
    X_probe = np.array([[1.0, 2.0], [3.0, 0.5]])

    cache = SurrogateCache(tmp_path / "models")
    fit_count = 0

    def fit_or_load(
        x_data: np.ndarray,
        y_data: np.ndarray,
        b_data: np.ndarray,
        *,
        noise: float | None = 0.02,
        restarts: int = 1,
        restart_seed: int = 0,
        engine_version: str = "0.1.0",
    ) -> Any:
        nonlocal fit_count
        cached = cache.get(
            x_data,
            y_data,
            b_data,
            noise=noise,
            restarts=restarts,
            restart_seed=restart_seed,
            engine_version=engine_version,
        )
        if cached is not None:
            return cached
        fit_count += 1
        fitted = Surrogate().fit(
            x_data,
            y_data,
            bounds=b_data,
            noise=noise,
            restarts=restarts,
            restart_seed=restart_seed,
        )
        cache.put(
            fitted,
            x_data,
            y_data,
            b_data,
            noise=noise,
            restarts=restarts,
            restart_seed=restart_seed,
            engine_version=engine_version,
        )
        return fitted

    s1 = fit_or_load(X, y, bounds)
    s2 = fit_or_load(X, y, bounds)
    assert fit_count == 1

    m1, sd1 = s1.posterior(X_probe)
    m2, sd2 = s2.posterior(X_probe)
    assert np.allclose(m1, m2, atol=1e-12, rtol=1e-12)
    assert np.allclose(sd1, sd2, atol=1e-12, rtol=1e-12)

    base_key = cache.cache_key(X, y, bounds, noise=0.02, restarts=1, restart_seed=0, engine_version="0.1.0")
    X_changed = X.copy()
    X_changed[0, 0] += 0.01
    y_changed = y.copy()
    y_changed[0] += 0.01
    b_changed = bounds.copy()
    b_changed[1, 0] += 0.5

    assert cache.cache_key(X_changed, y, bounds, noise=0.02, restarts=1, restart_seed=0, engine_version="0.1.0") != base_key
    assert cache.cache_key(X, y_changed, bounds, noise=0.02, restarts=1, restart_seed=0, engine_version="0.1.0") != base_key
    assert cache.cache_key(X, y, b_changed, noise=0.02, restarts=1, restart_seed=0, engine_version="0.1.0") != base_key
    assert cache.cache_key(X, y, bounds, noise=0.05, restarts=1, restart_seed=0, engine_version="0.1.0") != base_key
    assert cache.cache_key(X, y, bounds, noise=0.02, restarts=2, restart_seed=0, engine_version="0.1.0") != base_key
    assert cache.cache_key(X, y, bounds, noise=0.02, restarts=1, restart_seed=9, engine_version="0.1.0") != base_key
    assert cache.cache_key(X, y, bounds, noise=0.02, restarts=1, restart_seed=0, engine_version="0.2.0") != base_key
    assert cache.get(X_changed, y, bounds, noise=0.02, restarts=1, restart_seed=0, engine_version="0.1.0") is None
    assert cache.get(X, y, bounds, noise=0.05, restarts=1, restart_seed=0, engine_version="0.1.0") is None


_PG_COLS = (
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


class _MinimalFakePGDatabase:
    """In-memory DBAPI-2 fake implementing enqueue/claim active idempotency SQL."""

    def __init__(self) -> None:
        self.rows: dict[str, dict[str, Any]] = {}
        self.insert_count = 0

    def connect(self) -> _MinimalFakePGConnection:
        return _MinimalFakePGConnection(self)

    def row_tuple(self, row: dict[str, Any]) -> tuple[Any, ...]:
        return tuple(row[col] for col in _PG_COLS)


class _MinimalFakePGConnection:
    def __init__(self, db: _MinimalFakePGDatabase) -> None:
        self.db = db

    def cursor(self) -> _MinimalFakePGCursor:
        return _MinimalFakePGCursor(self.db)

    def commit(self) -> None:
        pass

    def rollback(self) -> None:
        pass

    def close(self) -> None:
        pass


class _MinimalFakePGCursor:
    def __init__(self, db: _MinimalFakePGDatabase) -> None:
        self.db = db
        self.rowcount = 0
        self._results: list[tuple[Any, ...]] = []

    def execute(self, sql: str, params: tuple[Any, ...] = ()) -> None:
        norm = " ".join(sql.split())
        self._results = []
        self.rowcount = 0

        if "WHERE tenant = %s AND idempotency_key = %s AND status IN ('queued', 'running')" in norm:
            tenant, key = params
            for row in self.db.rows.values():
                if (
                    row["tenant"] == tenant
                    and row["idempotency_key"] == key
                    and row["status"] in ("queued", "running")
                ):
                    self._results = [self.db.row_tuple(row)]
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
            self.db.insert_count += 1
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
            self._results = [self.db.row_tuple(row)]
            self.rowcount = 1
            return

        if "FOR UPDATE SKIP LOCKED LIMIT 1" in norm:
            queued = [r for r in self.db.rows.values() if r["status"] == "queued"]
            if queued:
                self._results = [(queued[0]["id"],)]
                self.rowcount = 1
            return

        if "SET status = 'running', worker_id = %s, lease_until = %s, attempts = attempts + 1" in norm:
            worker_id, lease_until, updated_at, job_id = params
            row = self.db.rows[job_id]
            row["status"] = "running"
            row["worker_id"] = worker_id
            row["lease_until"] = lease_until
            row["attempts"] += 1
            row["updated_at"] = updated_at
            self._results = [self.db.row_tuple(row)]
            self.rowcount = 1
            return

        raise AssertionError(f"Unhandled SQL in fake DB: {norm}")

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._results.pop(0) if self._results else None

    def close(self) -> None:
        pass


def test_pg_queue_active_idempotency_deduplication() -> None:
    db = _MinimalFakePGDatabase()
    queue = PostgresJobQueue(db.connect, clock=lambda: 1000.0)

    first = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"sheet": "round1.csv"},
        idempotency_key="idem-001",
    )
    dup_queued = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"sheet": "round1.csv"},
        idempotency_key="idem-001",
    )
    assert dup_queued.id == first.id
    assert db.insert_count == 1
    assert len(db.rows) == 1

    claimed = queue.claim_next(worker_id="w1", lease_seconds=60.0)
    assert claimed is not None and claimed.id == first.id and claimed.status == "running"

    dup_running = queue.enqueue(
        tenant="acme",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"sheet": "round1.csv"},
        idempotency_key="idem-001",
    )
    assert dup_running.id == first.id
    assert dup_running.status == "running"
    assert db.insert_count == 1

    other_tenant = queue.enqueue(
        tenant="beta",
        campaign_id="cmp_1",
        kind="analysis",
        payload={"sheet": "round1.csv"},
        idempotency_key="idem-001",
    )
    assert other_tenant.id != first.id
    assert db.insert_count == 2


def test_audit_chain_verification_and_tamper_detection() -> None:
    chain: list[AuditChainRecord] = []
    for event in (
        {"action": "campaign.create", "campaign_id": "cmp_1"},
        {"action": "run.start", "run_id": "run_1"},
        {"action": "run.result", "run_id": "run_1", "measured": 4.2},
    ):
        chain.append(append_audit_hash(chain, event))

    ok = verify_audit_chain(chain)
    assert ok.valid is True
    assert ok.checked == 3
    assert ok.failed_index is None

    # Mutating a payload fails at the tampered entry.
    bad_payload = list(chain)
    bad_payload[1] = AuditChainRecord(
        index=chain[1].index,
        payload={"action": "run.start", "run_id": "run_999"},
        prev_hash=chain[1].prev_hash,
        entry_hash=chain[1].entry_hash,
    )
    res_payload = verify_audit_chain(bad_payload)
    assert res_payload.valid is False
    assert res_payload.failed_index == 1
    assert "entry_hash" in (res_payload.reason or "")

    # Mutating an entry_hash fails at that index.
    bad_hash = list(chain)
    bad_hash[2] = AuditChainRecord(
        index=chain[2].index,
        payload=dict(chain[2].payload),
        prev_hash=chain[2].prev_hash,
        entry_hash="f" * 64,
    )
    res_hash = verify_audit_chain(bad_hash)
    assert res_hash.valid is False
    assert res_hash.failed_index == 2
    assert "entry_hash" in (res_hash.reason or "")

    # Mutating prev_hash linkage fails cleanly.
    bad_prev = list(chain)
    bad_prev[0] = AuditChainRecord(
        index=0,
        payload=dict(chain[0].payload),
        prev_hash="a" * 64 if GENESIS_HASH != "a" * 64 else "b" * 64,
        entry_hash=chain[0].entry_hash,
    )
    res_prev = verify_audit_chain(bad_prev)
    assert res_prev.valid is False
    assert res_prev.failed_index == 0
    assert "prev_hash" in (res_prev.reason or "")


@pytest.mark.parametrize("env_var", ["KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED"])
@pytest.mark.parametrize("value", ["1", "true", "YES", " on "])
def test_paid_calls_refused_by_safety_env(
    monkeypatch: pytest.MonkeyPatch, env_var: str, value: str
) -> None:
    for var in ("KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv(env_var, value)
    assert no_paid_calls() is True
    with pytest.raises(PaidCallsOff, match=env_var):
        refuse_paid("guardrail check")


def test_paid_calls_allowed_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KALOS_NO_PAID_CALLS", raising=False)
    monkeypatch.delenv("NO_PAID_CALLS", raising=False)
    monkeypatch.delenv("PAID_SWITCH_LOCKED", raising=False)
    assert no_paid_calls() is False
    refuse_paid("guardrail check")


def test_child_env_propagates_paid_safety_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    for var in ("KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED"):
        monkeypatch.delenv(var, raising=False)

    # Unset everywhere -> does not inject KALOS_NO_PAID_CALLS.
    clean_base = {"PATH": "/usr/bin"}
    clean_out = child_env(clean_base)
    assert clean_out == {"PATH": "/usr/bin"}
    assert clean_out is not clean_base

    # Parent NO_PAID_CALLS=1 and PAID_SWITCH_LOCKED=1 propagate and override base.
    monkeypatch.setenv("NO_PAID_CALLS", "1")
    monkeypatch.setenv("PAID_SWITCH_LOCKED", "1")
    base = {"PATH": "/usr/bin", "KALOS_NO_PAID_CALLS": "0", "NO_PAID_CALLS": "0"}
    out = child_env(base)
    assert out["KALOS_NO_PAID_CALLS"] == "1"
    assert out["NO_PAID_CALLS"] == "1"
    assert out["PAID_SWITCH_LOCKED"] == "1"
    # Caller's mapping is never mutated.
    assert base["KALOS_NO_PAID_CALLS"] == "0"
    assert base["NO_PAID_CALLS"] == "0"
    assert "PAID_SWITCH_LOCKED" not in base

    # Truthy flag only in `base` also normalizes KALOS_NO_PAID_CALLS=1.
    monkeypatch.delenv("NO_PAID_CALLS", raising=False)
    monkeypatch.delenv("PAID_SWITCH_LOCKED", raising=False)
    assert child_env({"PAID_SWITCH_LOCKED": "true"})["KALOS_NO_PAID_CALLS"] == "1"
    assert child_env({"NO_PAID_CALLS": "yes"})["KALOS_NO_PAID_CALLS"] == "1"


def test_child_env_default_copies_os_environ(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "1")
    monkeypatch.setenv("PAID_SWITCH_LOCKED", "1")
    out = child_env()
    assert out["KALOS_NO_PAID_CALLS"] == "1"
    assert out["NO_PAID_CALLS"] == "1"
    assert out["PAID_SWITCH_LOCKED"] == "1"
    out["TEST_MUTATION_CHECK"] = "x"
    assert "TEST_MUTATION_CHECK" not in child_env()


def test_swarm_call_refuses_non_local_model_when_paid_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _RemoteFakeModel:
        provider = "remote-fake"
        model = "hosted-v1"
        local = False
        url = "https://hosted.example/v1"

        def __init__(self) -> None:
            self.calls = 0

        def complete(self, system: str, prompt: str) -> str:
            self.calls += 1
            return f"reply-{self.calls}"

    remote = _RemoteFakeModel()
    for var in ("KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "1")

    with pytest.raises(ModelUnavailable, match="assistant swarm: refused"):
        assist_swarm._call(tmp_path / "swarm_cache", ROLES[1], remote, "prompt-1")
    assert remote.calls == 0

    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "0")
    assert assist_swarm._call(tmp_path / "swarm_cache", ROLES[1], remote, "prompt-1") == "reply-1"
    assert remote.calls == 1

    # Re-enabling paid-call refusal still refuses even when a cached file exists on disk.
    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "1")
    with pytest.raises(ModelUnavailable, match="assistant swarm: refused"):
        assist_swarm._call(tmp_path / "swarm_cache", ROLES[1], remote, "prompt-1")
    assert remote.calls == 1


def test_swarm_call_cache_key_changes_with_url_and_cascade_env(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _EndpointFakeModel:
        provider = "fake"
        model = "tier-model"
        local = True

        def __init__(self, url: str) -> None:
            self.url = url
            self.calls = 0

        def complete(self, system: str, prompt: str) -> str:
            self.calls += 1
            return f"{self.url}:{os.environ.get('KALOS_LLM_FAST_MODEL', '')}:{self.calls}"

    monkeypatch.setenv("KALOS_LLM_FAST_MODEL", "fast-a")
    monkeypatch.setenv("KALOS_LLM_QUALITY_MODEL", "qual-a")
    monkeypatch.setenv("KALOS_LLM_CASCADE", "1")

    cache_dir = tmp_path / "cache"
    m1 = _EndpointFakeModel("http://localhost:11434")
    r1 = assist_swarm._call(cache_dir, ROLES[1], m1, "same-prompt")
    assert assist_swarm._call(cache_dir, ROLES[1], m1, "same-prompt") == r1
    assert m1.calls == 1

    # Endpoint URL change invalidates cache key.
    m2 = _EndpointFakeModel("http://127.0.0.1:22434")
    r2 = assist_swarm._call(cache_dir, ROLES[1], m2, "same-prompt")
    assert r2 != r1
    assert m2.calls == 1

    # KALOS_LLM_FAST_MODEL change invalidates cache key for same URL.
    monkeypatch.setenv("KALOS_LLM_FAST_MODEL", "fast-b")
    r3 = assist_swarm._call(cache_dir, ROLES[1], m1, "same-prompt")
    assert r3 != r1
    assert m1.calls == 2


def test_swarm_call_cache_hit_updates_mtime_for_lru_eviction(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class _EchoFakeModel:
        provider = "fake"
        model = "lru-test"
        local = True

        def __init__(self) -> None:
            self.calls: list[str] = []

        def complete(self, system: str, prompt: str) -> str:
            self.calls.append(prompt)
            return f"reply:{prompt}"

    monkeypatch.setattr(assist_swarm, "MAX_CACHED_REPLIES", 2)
    cache_dir = tmp_path / "lru_cache"
    model = _EchoFakeModel()

    assert assist_swarm._call(cache_dir, ROLES[1], model, "first") == "reply:first"
    first_file = next(cache_dir.glob("*.json"))
    os.utime(first_file, ns=(1_000, 1_000))

    assert assist_swarm._call(cache_dir, ROLES[1], model, "second") == "reply:second"
    second_file = next(f for f in cache_dir.glob("*.json") if f != first_file)
    os.utime(second_file, ns=(2_000, 2_000))

    # Hitting "first" bumps its mtime past "second".
    assert assist_swarm._call(cache_dir, ROLES[1], model, "first") == "reply:first"
    assert first_file.stat().st_mtime_ns > second_file.stat().st_mtime_ns

    # Inserting "third" evicts "second" (least-recently-used), preserving "first".
    assert assist_swarm._call(cache_dir, ROLES[1], model, "third") == "reply:third"
    assert first_file.exists()
    assert not second_file.exists()
    assert assist_swarm._call(cache_dir, ROLES[1], model, "first") == "reply:first"
    assert model.calls == ["first", "second", "third"]
    assert not list(cache_dir.glob("*.tmp"))


def test_ollama_remote_blocked_by_paid_switch_while_loopback_works(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for var in ("KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "1")

    opened: list[str] = []

    def _fake_open(request: Any, timeout: float) -> bytes:
        opened.append(request.full_url)
        if request.full_url.endswith("/api/embed"):
            return b'{"embeddings":[[0.1,0.2,0.3]]}'
        return b'{"message":{"content":"local-ok"}}'

    monkeypatch.setattr("kalos.providers.ollama_provider._open", _fake_open)
    provider = OllamaProvider()

    # Remote non-loopback Ollama calls are refused before touching transport.
    monkeypatch.setenv("KALOS_OLLAMA_URL", "http://192.0.2.10:11434")
    with pytest.raises(OllamaUnavailable, match="KALOS_NO_PAID_CALLS"):
        provider.chat("sys", "prompt")
    with pytest.raises(OllamaUnavailable, match="KALOS_NO_PAID_CALLS"):
        provider.embed(["hello"], model="nomic-embed-text")
    assert opened == []

    # Loopback Ollama URLs remain allowed even with KALOS_NO_PAID_CALLS=1.
    monkeypatch.setenv("KALOS_OLLAMA_URL", "http://127.0.0.1:11434")
    assert provider.chat("sys", "prompt") == "local-ok"
    assert provider.embed(["hello"], model="nomic-embed-text") == [[0.1, 0.2, 0.3]]
    assert opened == [
        "http://127.0.0.1:11434/api/chat",
        "http://127.0.0.1:11434/api/embed",
    ]


def test_child_env_mirrors_paid_vars_and_strips_hosted_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret_keys = ("ANTHROPIC_API_KEY", "KALOS_OPENAI_API_KEY", "OPENAI_API_KEY")
    paid_vars = ("KALOS_NO_PAID_CALLS", "NO_PAID_CALLS", "PAID_SWITCH_LOCKED")

    for var in (*paid_vars, *secret_keys):
        monkeypatch.delenv(var, raising=False)

    # When paid calls are allowed, hosted API keys are preserved and paid-off vars stay absent.
    allowed_base = {
        "PATH": "/usr/bin",
        "ANTHROPIC_API_KEY": "sk-ant-test",
        "KALOS_OPENAI_API_KEY": "sk-kalos-test",
        "OPENAI_API_KEY": "sk-oai-test",
    }
    allowed_out = child_env(allowed_base)
    for key in secret_keys:
        assert allowed_out[key] == allowed_base[key]
    for var in paid_vars:
        assert var not in allowed_out

    # When any single paid-off var is truthy (in base or os.environ), all 3 paid-off vars
    # are mirrored to "1" and all 3 hosted secret keys are stripped.
    for trigger in paid_vars:
        off_from_base = child_env({**allowed_base, trigger: "true"})
        for var in paid_vars:
            assert off_from_base[var] == "1"
        for key in secret_keys:
            assert key not in off_from_base

    monkeypatch.setenv("NO_PAID_CALLS", "1")
    for key in secret_keys:
        monkeypatch.setenv(key, "secret-in-environ")
    off_default = child_env()
    for var in paid_vars:
        assert off_default[var] == "1"
    for key in secret_keys:
        assert key not in off_default
