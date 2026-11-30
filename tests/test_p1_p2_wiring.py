"""Unit and integration tests for P1/P2 live wiring."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from kalos.config.env import ConfigError
from kalos.config.settings import check_env_settings, job_backend_setting
from kalos.core.mechanistic import HybridSurrogate
from kalos.core.model_cache import SurrogateCache
from kalos.core.surrogate import Surrogate
from kalos.jobs.pg_queue import PostgresJobQueue, job_queue_from_env
from kalos.storage.audit_chain import GENESIS_HASH
from kalos.storage.blob_store import MemoryBlobStore
from kalos.storage.campaign_repo import verify_tenant_audit_chain

# --- 1. Live SHA-256 hash-chaining on audit_log ----------------------------- #


def test_live_audit_log_hash_chain_and_tamper_detection(tmp_path):
    from kalos.campaigns.campaign import CampaignStore

    store = CampaignStore(tmp_path)
    store.record_audit(
        tenant="acme",
        action="campaign.create",
        outcome="ok",
        subject="alice@acme",
        auth_method="static",
        detail=None,
    )
    store.record_audit(
        tenant="acme",
        action="campaign.upload",
        outcome="ok",
        subject="alice@acme",
        auth_method="static",
        detail="runs=20",
    )
    store.record_audit(
        tenant="acme",
        action="campaign.result",
        outcome="ok",
        subject="alice@acme",
        auth_method="static",
        detail=json.dumps({"run_id": "a" * 32, "version": 1, "new_value": 4.2}),
    )
    store.record_audit(
        tenant="globex",
        action="campaign.create",
        outcome="ok",
        subject="gina@globex",
        auth_method="static",
        detail=None,
    )

    # Public audit_entries unwraps _chain so callers see their original detail values.
    acme_entries = store.audit_entries(tenant="acme")
    assert len(acme_entries) == 3
    by_action = {e["action"]: e["detail"] for e in acme_entries}
    assert by_action["campaign.create"] is None
    assert by_action["campaign.upload"] == "runs=20"
    assert json.loads(by_action["campaign.result"]) == {
        "run_id": "a" * 32,
        "version": 1,
        "new_value": 4.2,
    }

    # Raw SQLite detail stores _chain metadata linked from GENESIS_HASH.
    raw_rows = store._conn.execute(
        "SELECT detail FROM audit_log WHERE tenant = ? ORDER BY id ASC",
        ("acme",),
    ).fetchall()
    parsed = [json.loads(r[0]) for r in raw_rows]
    assert parsed[0]["_chain"]["prev_hash"] == GENESIS_HASH
    assert parsed[1]["_chain"]["prev_hash"] == parsed[0]["_chain"]["entry_hash"]
    assert parsed[2]["_chain"]["prev_hash"] == parsed[1]["_chain"]["entry_hash"]
    assert parsed[2]["run_id"] == "a" * 32

    # End-to-end chain verification passes for both tenants independently.
    res_acme = verify_tenant_audit_chain(store._conn, "acme")
    assert res_acme.valid is True and res_acme.checked == 3
    res_globex = verify_tenant_audit_chain(store._conn, "globex")
    assert res_globex.valid is True and res_globex.checked == 1

    # Tampering with a stored row (even after bypassing the append-only trigger)
    # is immediately detected.
    store._conn.execute("DROP TRIGGER audit_log_no_update")
    store._conn.execute(
        "UPDATE audit_log SET outcome = 'forged' WHERE tenant = 'acme' AND action = 'campaign.upload'"
    )
    store._conn.commit()

    tampered = verify_tenant_audit_chain(store._conn, "acme")
    assert tampered.valid is False
    assert tampered.failed_index == 1
    assert tampered.reason is not None and "entry_hash mismatch" in tampered.reason

    # Other tenant's chain remains unaffected.
    assert verify_tenant_audit_chain(store._conn, "globex").valid is True


# --- 2. TenantGovernance external LLM egress control on assist routes ------- #


class _FakeRemoteModel:
    provider = "anthropic"
    model = "claude-test"
    local = False

    def complete(self, system: str, prompt: str) -> str:
        return "fake reply"


class _FakeLocalModel:
    provider = "ollama"
    model = "llama-local"
    local = True

    def complete(self, system: str, prompt: str) -> str:
        return "fake local reply"


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def test_external_llm_denied_returns_403_on_assist_routes(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from kalos.assist.llm import get_chat_model
    from kalos.campaigns import campaign as campaign_module
    from kalos.campaigns.campaign import CampaignStore, get_campaign_store
    from kalos.portal import app as portal_module
    from kalos.portal.app import app

    tokens = [
        {
            "token_sha256": _sha("acme-tok"),
            "subject": "alice@acme",
            "tenant": "acme",
            "scopes": ["read", "write"],
        },
        {
            "token_sha256": _sha("globex-tok"),
            "subject": "gina@globex",
            "tenant": "globex",
            "scopes": ["read", "write"],
        },
    ]
    quotas = {
        "default": {"allow_external_llm": True},
        "tenants": {"acme": {"allow_external_llm": False}},
    }

    store = CampaignStore(tmp_path)
    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps(tokens))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setenv("KALOS_TENANT_QUOTAS_JSON", json.dumps(quotas))
    monkeypatch.setenv("KALOS_LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(portal_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(portal_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)

    # Seed a campaign for acme so setup/suggestions and sop/revise reach the LLM check.
    cid = store.create_campaign(tenant="acme", name="c1", created_by="alice@acme")["id"]
    df = pd.DataFrame(
        {
            "Methanol": [1.0, 2.0, 3.0, 4.0, 1.5, 2.5],
            "pH": [5.5, 6.0, 6.5, 6.0, 5.8, 6.2],
            "lipase_titer": [1.2, 2.5, 3.8, 4.1, 1.9, 3.0],
        }
    )
    store.seed(df, "lipase_titer", ["Methanol", "pH"], tenant="acme", campaign_id=cid)
    run = store.start(
        [{"recipe": {"Methanol": 2.0, "pH": 6.0}, "pred": 2.5, "std": 0.1, "mode": "explore", "reason": "x"}],
        tenant="acme",
        campaign_id=cid,
    )[0]

    app.dependency_overrides[get_campaign_store] = lambda: store
    app.dependency_overrides[get_chat_model] = lambda: _FakeRemoteModel()
    try:
        tc = TestClient(app)
        headers_acme = {"Authorization": "Bearer acme-tok"}

        # /api/assist/ask -> 403
        r_ask = tc.post("/api/assist/ask", json={"question": "What next?"}, headers=headers_acme)
        assert r_ask.status_code == 403
        assert r_ask.json()["code"] == "external_llm_denied"
        assert r_ask.json()["tenant"] == "acme"

        # /api/assist/review -> 403
        r_rev = tc.post("/api/assist/review", json={"question": "Review round"}, headers=headers_acme)
        assert r_rev.status_code == 403
        assert r_rev.json()["code"] == "external_llm_denied"

        # /api/campaigns/{id}/setup/suggestions -> 403
        r_sug = tc.post(f"/api/campaigns/{cid}/setup/suggestions", headers=headers_acme)
        assert r_sug.status_code == 403
        assert r_sug.json()["code"] == "external_llm_denied"

        # /api/assist/sop/{draft_id}/revise -> 403
        r_draft = tc.post(
            "/api/assist/sop/draft",
            json={"campaign_id": cid, "source": {"run_ids": [run["id"]]}, "template": "batch_recipe"},
            headers=headers_acme,
        )
        assert r_draft.status_code == 201, r_draft.text
        draft_id = r_draft.json()["draft_id"]
        r_sop = tc.post(
            f"/api/assist/sop/{draft_id}/revise",
            json={"instruction": "Make the tone concise"},
            headers=headers_acme,
        )
        assert r_sop.status_code == 403
        assert r_sop.json()["code"] == "external_llm_denied"

        # Local model is NOT blocked even when allow_external_llm=False.
        app.dependency_overrides[get_chat_model] = lambda: _FakeLocalModel()
        r_local_sug = tc.post(f"/api/campaigns/{cid}/setup/suggestions", headers=headers_acme)
        assert r_local_sug.status_code == 200
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)
        app.dependency_overrides.pop(get_chat_model, None)


# --- 3. SurrogateCache backed by MemoryBlobStore ---------------------------- #


def test_surrogate_cache_backed_by_memory_blob_store(tmp_path):
    rng = np.random.default_rng(42)
    X = rng.uniform(0.0, 1.0, size=(12, 2))
    y = np.sin(3.0 * X[:, 0]) + 0.5 * X[:, 1]
    bounds = np.array([[0.0, 0.0], [1.0, 1.0]])

    model = Surrogate().fit(X, y, bounds=bounds, restarts=1, restart_seed=0)
    blobs = MemoryBlobStore()
    unused_dir = tmp_path / "never_created"

    cache_acme = SurrogateCache(unused_dir, blob_store=blobs, tenant="acme")
    key = cache_acme.put(model, X, y, bounds=bounds, restarts=1, restart_seed=0)
    assert key is not None
    assert not unused_dir.exists()  # stored in blob store, not local disk
    assert blobs.exists("acme", f"models/{key}.pt")
    assert blobs.exists("acme", f"models/{key}.json")

    loaded = cache_acme.get(X, y, bounds=bounds, restarts=1, restart_seed=0)
    assert loaded is not None

    X_test = np.array([[0.25, 0.75], [0.8, 0.2]])
    mu_orig, sd_orig = model.posterior(X_test)
    mu_loaded, sd_loaded = loaded.posterior(X_test)
    np.testing.assert_allclose(mu_loaded, mu_orig, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sd_loaded, sd_orig, rtol=1e-6, atol=1e-6)

    # Tenant isolation: another tenant cannot see acme's cached surrogate.
    cache_globex = SurrogateCache(unused_dir, blob_store=blobs, tenant="globex")
    assert cache_globex.get(X, y, bounds=bounds, restarts=1, restart_seed=0) is None


# --- 4. job_backend_setting() + job_queue_from_env() ------------------------ #


def test_job_backend_setting_and_job_queue_from_env(monkeypatch):
    monkeypatch.delenv("KALOS_JOB_BACKEND", raising=False)
    assert job_backend_setting() == "sqlite"
    assert job_queue_from_env() is None
    check_env_settings()

    monkeypatch.setenv("KALOS_JOB_BACKEND", "postgres")
    assert job_backend_setting() == "postgres"
    check_env_settings()

    with pytest.raises(ValueError, match="conn_factory"):
        job_queue_from_env()

    q = job_queue_from_env(conn_factory=lambda: None)
    assert isinstance(q, PostgresJobQueue)

    monkeypatch.setenv("KALOS_JOB_BACKEND", "redis")
    with pytest.raises(ConfigError):
        job_backend_setting()
    with pytest.raises(ConfigError):
        check_env_settings()


# --- 5. HybridSurrogate non-zero NaN fallback ------------------------------- #


def test_hybrid_surrogate_nan_fallback_avoids_zero_cliff():
    def mech_with_failure(X: np.ndarray) -> np.ndarray:
        Xa = np.atleast_2d(np.asarray(X, float))
        # Valid region has mechanistic baseline ~100.0; x0 > 0.85 fails (NaN).
        out = 100.0 + 5.0 * Xa[:, 0]
        out[Xa[:, 0] > 0.85] = np.nan
        return out

    X = np.linspace(0.0, 0.9, 10).reshape(-1, 1)  # last point (0.9) fails ODE -> NaN
    y = 100.0 + 5.0 * X[:, 0]
    bounds = np.array([[0.0], [1.0]])

    hybrid = HybridSurrogate(mech_with_failure).fit(X, y, bounds=bounds)
    assert hybrid.nan_fallback_count == 1
    assert hybrid.fit_diagnostics["nan_fallback_count"] == 1
    assert hybrid._mech_fallback > 95.0  # median of valid ~102.0, not 0.0

    # Predict at a failing point: must stay near ~100 instead of cliffing to ~0.
    mean_fail, sd_fail = hybrid.predict(np.array([[0.95]]))
    assert np.isfinite(mean_fail[0]) and np.isfinite(sd_fail[0])
    assert mean_fail[0] > 90.0
    assert hybrid.nan_fallback_count == 2
    assert hybrid.fit_diagnostics["nan_fallback_count"] == 2

    # When ALL mechanistic outputs are non-finite, fallback cleanly degrades to 0.0.
    hybrid_all_nan = HybridSurrogate(lambda X: np.full(len(np.atleast_2d(X)), np.nan)).fit(
        X, y, bounds=bounds
    )
    assert hybrid_all_nan._mech_fallback == 0.0
    assert hybrid_all_nan.nan_fallback_count == len(X)
