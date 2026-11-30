"""Unit and integration tests for P0 wiring + P1 governance, request-ID, and metrics."""
from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from kalos.api.app import app, current_request_id
from kalos.api.auth import AUTH_JWT, AUTH_STATIC, READ, WRITE, Principal
from kalos.api.governance import TenantGovernance
from kalos.api.routers import campaign_routes
from kalos.campaigns.campaign import CampaignStore, get_campaign_store
from kalos.config.env import ConfigError
from kalos.config.settings import (
    blob_store_setting,
    check_env_settings,
    cors_config,
    feas_onehot_cat_setting,
    s3_bucket_setting,
    s3_prefix_setting,
    tenant_quotas_json_setting,
)
from kalos.runtime.metrics import MetricsRegistry, render_prometheus, reset_metrics


@pytest.fixture()
def isolated_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """TestClient backed by a fresh temp CampaignStore with open local access."""
    monkeypatch.setenv("KALOS_STATE_DIR", str(tmp_path))
    monkeypatch.delenv("KALOS_AUTH_TOKENS", raising=False)
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.delenv("KALOS_JWT_PUBLIC_KEYS_FILE", raising=False)
    monkeypatch.delenv("KALOS_TENANT_QUOTAS_JSON", raising=False)
    store = CampaignStore(tmp_path)
    app.dependency_overrides[get_campaign_store] = lambda: store
    reset_metrics()
    try:
        with TestClient(app) as client:
            yield client, store
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)
        store.close()


# --- Task 1: SurrogateCache wired in /operating-ranges ---------------------- #


def test_operating_ranges_passes_cache_dir_to_fit_and_score(
    isolated_client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, store = isolated_client
    info = store.create_campaign(tenant="default", name="Cache Test")
    cid = info["id"]

    # Seed minimal campaign state + analysis so _load succeeds.
    store.seed(
        pd.DataFrame(
            [
                {"pH": 6.8, "feed": 2.0, "titer": 3.0},
                {"pH": 7.0, "feed": 3.0, "titer": 4.2},
                {"pH": 7.2, "feed": 4.0, "titer": 5.1},
            ]
        ),
        target="titer",
        features=["pH", "feed"],
        tenant="default",
        campaign_id=cid,
        analysis={
            "target": "titer",
            "d": 2,
            "run": {"anonymize": False},
            "campaign_generation": "gen1",
            "engine_version": "test",
        },
    )

    captured: dict[str, Any] = {}

    class _FakePlan:
        def __init__(self) -> None:
            self.cat_names: list[str] = []

    from kalos.analysis import operating_ranges as orng

    monkeypatch.setattr(orng, "check_preconditions", lambda *_a, **_kw: {"spearman": 0.9})
    monkeypatch.setattr(orng, "resolve_goal", lambda *_a, **_kw: ("maximize", "default"))
    monkeypatch.setattr(orng, "build_plan", lambda *_a, **_kw: _FakePlan())

    def _fake_fit_and_score(plan: Any, cache_dir: Path | None = None) -> dict[str, Any]:
        captured["cache_dir"] = cache_dir
        return {"computed": True, "ranges": []}

    monkeypatch.setattr(orng, "fit_and_score", _fake_fit_and_score)

    resp = client.post(
        f"/api/campaigns/{cid}/operating-ranges",
        json={"threshold": 4.0, "probability": 0.9},
    )
    assert resp.status_code == 200
    assert resp.json()["computed"] is True
    assert captured["cache_dir"] == store.state_dir / "models"


# --- Task 2: Config centralization & defaults ------------------------------- #


def test_config_defaults_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    # KALOS_FEAS_ONEHOT_CAT now defaults to True.
    monkeypatch.delenv("KALOS_FEAS_ONEHOT_CAT", raising=False)
    assert feas_onehot_cat_setting() is True

    monkeypatch.setenv("KALOS_FEAS_ONEHOT_CAT", "0")
    assert feas_onehot_cat_setting() is False

    # check_env_settings validates KALOS_FRONTIER_ENGINE.
    monkeypatch.setenv("KALOS_FRONTIER_ENGINE", "1")
    check_env_settings()

    monkeypatch.setenv("KALOS_FRONTIER_ENGINE", "invalid_value")
    with pytest.raises(ConfigError, match="KALOS_FRONTIER_ENGINE"):
        check_env_settings()
    monkeypatch.delenv("KALOS_FRONTIER_ENGINE", raising=False)

    # Centralized getters for blob store & tenant quotas.
    monkeypatch.setenv("KALOS_BLOB_STORE", "S3")
    monkeypatch.setenv("KALOS_S3_BUCKET", "my-bucket")
    monkeypatch.setenv("KALOS_S3_PREFIX", "prefix/a")
    monkeypatch.setenv("KALOS_TENANT_QUOTAS_JSON", '{"default":{"max_campaigns":7}}')
    assert blob_store_setting() == "s3"
    assert s3_bucket_setting() == "my-bucket"
    assert s3_prefix_setting() == "prefix/a"
    assert tenant_quotas_json_setting() == '{"default":{"max_campaigns":7}}'
    assert TenantGovernance.from_env().default_quota.max_campaigns == 7


def test_cors_config_uses_explicit_methods_and_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KALOS_CORS_ORIGINS", raising=False)
    cfg = cors_config()
    assert cfg["allow_methods"] == ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
    assert cfg["allow_headers"] == ["Authorization", "Content-Type", "X-Request-Id"]
    assert "*" not in cfg["allow_methods"]
    assert "*" not in cfg["allow_headers"]


# --- Task 3: Request-ID middleware & accurate audit_log metadata ------------ #


def test_request_id_middleware_echoes_and_sanitizes(isolated_client) -> None:
    client, store = isolated_client
    assert current_request_id() is None

    # Valid incoming X-Request-Id is echoed and recorded in audit_log.
    resp = client.post(
        "/api/campaigns",
        json={"name": "ReqID Campaign"},
        headers={"X-Request-Id": "req-abc.123_xyz"},
    )
    assert resp.status_code == 201
    assert resp.headers["x-request-id"] == "req-abc.123_xyz"

    with sqlite3.connect(store.state_dir / "portal.db") as conn:
        row = conn.execute(
            "SELECT request_id, auth_method FROM audit_log ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row is not None
    assert row[0] == "req-abc.123_xyz"
    assert row[1] == "anonymous"

    # Malformed X-Request-Id is sanitized to a fresh generated hex ID.
    bad_resp = client.get("/healthz", headers={"X-Request-Id": "bad id; drop table"})
    assert bad_resp.status_code == 200
    generated = bad_resp.headers["x-request-id"]
    assert len(generated) == 16
    assert all(ch in "0123456789abcdef" for ch in generated)

    # Missing X-Request-Id also gets a generated hex ID.
    no_hdr = client.get("/healthz")
    assert no_hdr.status_code == 200
    assert len(no_hdr.headers["x-request-id"]) == 16


def test_legacy_audit_records_principal_auth_method(tmp_path: Path) -> None:
    store = CampaignStore(tmp_path)
    try:
        jwt_principal = Principal(
            subject="alice",
            tenant="acme",
            scopes=frozenset({READ, WRITE}),
            auth_method=AUTH_JWT,
        )
        static_principal = Principal(
            subject="svc-bot",
            tenant="acme",
            scopes=frozenset({READ, WRITE}),
            auth_method=AUTH_STATIC,
        )
        campaign_routes.audit(store, jwt_principal, "campaign.start", 200, detail="runs=1")
        campaign_routes.audit(store, static_principal, "campaign.start", 200, detail="runs=2")

        with sqlite3.connect(store.state_dir / "portal.db") as conn:
            rows = conn.execute(
                "SELECT subject, auth_method FROM audit_log ORDER BY id ASC"
            ).fetchall()
        assert rows == [("alice", AUTH_JWT), ("svc-bot", AUTH_STATIC)]
    finally:
        store.close()


# --- Task 4: TenantGovernance wired into campaign creation & upload --------- #


def test_campaign_creation_enforces_tenant_quota(
    isolated_client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _store = isolated_client
    monkeypatch.setenv(
        "KALOS_TENANT_QUOTAS_JSON",
        json.dumps({"default": {"max_campaigns": 1}}),
    )

    r1 = client.post("/api/campaigns", json={"name": "First"})
    assert r1.status_code == 201

    r2 = client.post("/api/campaigns", json={"name": "Second"})
    assert r2.status_code == 429
    body = r2.json()
    assert body["code"] == "campaign_quota_exceeded"
    assert body["resource"] == "campaigns"
    assert body["limit"] == 1
    assert body["current"] == 1
    assert body["tenant"] == "default"
    assert "error" in body and "message" in body


def test_upload_enforces_row_quota_without_fitting(
    isolated_client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _store = isolated_client
    monkeypatch.setenv(
        "KALOS_TENANT_QUOTAS_JSON",
        json.dumps({"default": {"max_rows_per_campaign": 3}}),
    )

    from kalos.api import app as app_mod

    called = False

    def _boom(*_a: Any, **_kw: Any) -> dict[str, Any]:
        nonlocal called
        called = True
        raise AssertionError("_analyze should not be called when row quota is exceeded")

    monkeypatch.setattr(app_mod, "_analyze", _boom)

    csv_bytes = (
        b"pH,feed,titer\n"
        b"6.8,1.0,2.1\n"
        b"6.9,2.0,3.1\n"
        b"7.0,3.0,4.1\n"
        b"7.1,4.0,5.1\n"
        b"7.2,5.0,6.1\n"
    )

    resp = client.post(
        "/api/run",
        files={"file": ("runs.csv", csv_bytes, "text/csv")},
        data={"target": "titer"},
    )
    assert resp.status_code == 429
    assert called is False
    body = resp.json()
    assert body["code"] == "row_quota_exceeded"
    assert body["resource"] == "rows_per_campaign"
    assert body["limit"] == 3
    assert body["current"] == 5
    assert body["tenant"] == "default"


# --- Task 5: Lightweight Prometheus metrics --------------------------------- #


def test_metrics_registry_thread_safe_and_prometheus_format() -> None:
    reg = MetricsRegistry()

    def _worker() -> None:
        for _ in range(50):
            reg.record_http_request("get", 200)
            reg.record_http_request("POST", 429)
            reg.record_http_request("POST", 503)
            reg.record_http_request("GET", 401)
            reg.record_fit_duration(0.25)

    threads = [threading.Thread(target=_worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    text = reg.render_prometheus()
    assert 'kalos_http_requests_total{method="GET",status_class="2xx"} 200' in text
    assert 'kalos_http_requests_total{method="GET",status_class="4xx"} 200' in text
    assert 'kalos_http_requests_total{method="POST",status_class="4xx"} 200' in text
    assert 'kalos_http_requests_total{method="POST",status_class="5xx"} 200' in text
    assert "kalos_http_responses_401_total 200" in text
    assert "kalos_http_responses_429_total 200" in text
    assert "kalos_http_responses_503_total 200" in text
    assert "kalos_analysis_fit_duration_seconds_count 200" in text
    assert "kalos_analysis_fit_duration_seconds_sum 50.000000" in text


def test_middleware_records_metrics_and_metrics_endpoint_renders(
    isolated_client, monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _store = isolated_client
    monkeypatch.setenv(
        "KALOS_TENANT_QUOTAS_JSON",
        json.dumps({"default": {"max_campaigns": 0}}),
    )

    assert client.get("/healthz").status_code == 200
    assert client.post("/api/campaigns", json={"name": "Blocked"}).status_code == 429

    metrics_resp = client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "text/plain" in metrics_resp.headers["content-type"]
    body = metrics_resp.text
    assert 'kalos_http_requests_total{method="GET",status_class="2xx"}' in body
    assert 'kalos_http_requests_total{method="POST",status_class="4xx"} 1' in body
    assert "kalos_http_responses_429_total 1" in body
    assert "kalos_http_responses_503_total 0" in body
    assert "kalos_analysis_fit_duration_seconds_count 0" in body
    # render_prometheus() helper also matches.
    assert "kalos_http_responses_429_total 1" in render_prometheus()
