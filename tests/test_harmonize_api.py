"""HTTP API tests for `/api/harmonize/*` and `/api/campaigns/{id}/harmonize`."""
from __future__ import annotations

import csv
import hashlib
import io
import json
from typing import Any

import numpy as np
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from kalos.api import app as api_app_module
from kalos.api.app import app
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign import CampaignStore, get_campaign_store


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


TOKENS = [
    {
        "token_sha256": _sha("a-admin"),
        "subject": "alice@acme",
        "tenant": "acme",
        "scopes": ["read", "write", "admin"],
    },
    {
        "token_sha256": _sha("a-read"),
        "subject": "carol@acme",
        "tenant": "acme",
        "scopes": ["read"],
    },
]


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _packet_multipart() -> list[tuple[str, tuple[str, bytes, str]]]:
    rng = np.random.default_rng(77)
    media_bytes = _csv_bytes(
        ["Media_Code", "Glucose_Base (g/L)"],
        [["CD-CHO-A", 4.5], ["ActiPro", 6.0]],
    )
    meta_rows: list[list[Any]] = []
    ts_rows: list[list[Any]] = []
    cqa_rows: list[list[Any]] = []
    lots = ["L1", "L2", "L3", "L4"]
    for i in range(16):
        rid = f"V-{i + 1:03d}"
        medium = "CD-CHO-A" if i % 2 == 0 else "ActiPro"
        feed = round(0.35 + 0.05 * (i % 5), 3)
        temp_f = 98.6 if i % 2 == 0 else 93.2
        meta_rows.append(
            [
                rid,
                "CLN-A" if i % 2 == 0 else "CLN-B",
                lots[i % 4],
                medium,
                f"{temp_f} F",
                feed,
                f"op{i % 2}@lab.example",
            ]
        )
        for t_h in (0, 72, 144):
            ts_rows.append([rid, t_h, round(1.0 + 0.05 * t_h, 2), 95.0 - 0.05 * t_h])
        if i == 3:
            cqa_rows.append([rid, "<LOD", 3.5])
        else:
            titer_mg_l = round((2.0 + 0.8 * (medium == "ActiPro") + 4.0 * (feed - 0.35) + float(rng.normal(0, 0.08))) * 1000.0, 1)
            cqa_rows.append([rid, titer_mg_l, 1.2])

    return [
        ("files", ("run_metadata.csv", _csv_bytes(["Vessel_ID", "Clone", "Batch_Lot", "Base_Medium", "Temp_Setpoint", "Feed_Rate_mL_h", "Operator_Email"], meta_rows), "text/csv")),
        ("files", ("media_recipes.csv", media_bytes, "text/csv")),
        ("files", ("bioreactor_timeseries.csv", _csv_bytes(["Vessel_ID", "Elapsed_Hours", "VCD (1e6 cells/mL)", "Viability (%)"], ts_rows), "text/csv")),
        ("files", ("analytical_cqas.csv", _csv_bytes(["Vessel_ID", "Harvest Titer (mg/L)", "HMW_Aggregates (%)"], cqa_rows), "text/csv")),
    ]


@pytest.fixture
def client_env(tmp_path: Any, monkeypatch: Any):
    store = CampaignStore(tmp_path)
    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setattr(api_app_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(api_app_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)
    app.dependency_overrides[get_campaign_store] = lambda: store
    try:
        yield TestClient(app), store
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)


def test_harmonize_draft_apply_and_campaign_commit(client_env: Any) -> None:
    client, _store = client_env
    files = _packet_multipart()

    # 1. Read-only token is refused on all three endpoints
    assert client.post("/api/harmonize/draft", files=files, headers=_headers("a-read")).status_code == 403
    assert client.post("/api/harmonize/apply", files=files, data={"spec_json": "{}"}, headers=_headers("a-read")).status_code == 403

    # 2. Draft spec (offline mode)
    draft_resp = client.post(
        "/api/harmonize/draft",
        files=files,
        data={"mode": "offline"},
        headers=_headers("a-admin"),
    )
    assert draft_resp.status_code == 200, draft_resp.text
    draft_body = draft_resp.json()
    assert draft_body["created_by"] == "offline"
    assert len(draft_body["source_hashes"]) == 4
    assert draft_body["spec"]["primary_target"] == "harvest_titer_g_l"

    spec_json = json.dumps(draft_body["spec"])

    # 3. Apply dry-run preview
    apply_resp = client.post(
        "/api/harmonize/apply",
        files=files,
        data={"spec_json": spec_json, "include_csv": "true"},
        headers=_headers("a-admin"),
    )
    assert apply_resp.status_code == 200, apply_resp.text
    apply_body = apply_resp.json()
    assert apply_body["provenance"]["n_runs"] == 16
    assert apply_body["censored_total"] == 1
    assert apply_body["suggested_roles"]["target"] == "harvest_titer_g_l"
    assert "Operator_Email" in apply_body["dropped_columns"]["run_metadata"]
    assert len(apply_body["preview_rows"]) == 16
    assert "harvest_titer_g_l" in apply_body["csv"]

    # Bad spec_json returns 400 invalid_spec
    bad_apply = client.post(
        "/api/harmonize/apply",
        files=files,
        data={"spec_json": "{not-json"},
        headers=_headers("a-admin"),
    )
    assert bad_apply.status_code == 400
    assert bad_apply.json()["code"] == "invalid_spec"

    # 4. Create campaign and commit harmonized packet
    cid = client.post("/api/campaigns", json={"name": "Stage 2 Packet"}, headers=_headers("a-admin")).json()["id"]
    assert client.post(f"/api/campaigns/{cid}/harmonize", files=files, data={"spec_json": spec_json}, headers=_headers("a-read")).status_code == 403

    commit_resp = client.post(
        f"/api/campaigns/{cid}/harmonize",
        files=files,
        data={"spec_json": spec_json},
        headers=_headers("a-admin"),
    )
    assert commit_resp.status_code == 200, commit_resp.text
    commit_body = commit_resp.json()
    assert commit_body["rows_stored"] is True
    assert commit_body["target"] == "harvest_titer_g_l"
    assert commit_body["n"] == 15
    assert commit_body["harmonize"]["provenance"]["n_runs"] == 16
    assert commit_body["harmonize"]["censored_total"] == 1

    # Persisted on GET /api/campaigns/{id}/analysis
    analysis_resp = client.get(f"/api/campaigns/{cid}/analysis", headers=_headers("a-read"))
    assert analysis_resp.status_code == 200
    assert analysis_resp.json()["has_data"] is True
    assert analysis_resp.json()["target"] == "harvest_titer_g_l"

    # Unknown campaign -> 404; archived campaign -> 409
    assert client.post("/api/campaigns/cmp_00000000000000000000000000000000/harmonize", files=files, data={"spec_json": spec_json}, headers=_headers("a-admin")).status_code == 404
    client.patch(f"/api/campaigns/{cid}", json={"archived": True}, headers=_headers("a-admin"))
    assert client.post(f"/api/campaigns/{cid}/harmonize", files=files, data={"spec_json": spec_json}, headers=_headers("a-admin")).status_code == 409
