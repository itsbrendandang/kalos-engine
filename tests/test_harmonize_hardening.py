"""Behavioral tests for Day 1-30 harmonize hardening & governance."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from typing import Any

import pandas as pd
import pytest

from kalos.api import app as api_app_module
from kalos.api.app import app
from kalos.campaigns import campaign as campaign_module
from kalos.campaigns.campaign import CampaignStore, get_campaign_store
from kalos.normalize.config import load_config
from kalos.normalize.harmonize_llm import (
    draft_harmonize_spec,
    draft_harmonize_spec_offline,
)
from kalos.normalize.harmonize_spec import (
    HarmonizeColumnSpec,
    HarmonizeSpec,
    TableSpec,
    execute_harmonize_spec,
    unpivot_wide_timepoints,
)
from kalos.normalize.timeseries import SignalMapping, extract_timeseries_features
from kalos.providers.ollama_provider import generate as ollama_generate


def _sha(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


TOKENS = [
    {
        "token_sha256": _sha("a-admin"),
        "subject": "alice@acme",
        "tenant": "acme",
        "scopes": ["read", "write", "admin"],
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


# --- 1. feed_mode & multi-channel signals ---------------------------------- #


def test_cumulative_vs_bolus_feed_modes_and_multi_channels() -> None:
    df = pd.DataFrame(
        {
            "Vessel": ["R1", "R1", "R1", "R1", "R2", "R2", "R2", "R2"],
            "Day": [0.0, 2.0, 4.0, 6.0, 0.0, 2.0, 4.0, 6.0],
            # Cumulative totalizer starting at 0 -> net 12.0 (NOT 0+5+10+12=27.0)
            "Feed_A_Total_g": [0.0, 5.0, 10.0, 12.0, 100.0, 105.0, 110.0, 112.0],
            # Gravimetric bottle weight decreasing -> net 8.0
            "Base_Bottle_Weight_g": [500.0, 497.0, 494.0, 492.0, 500.0, 498.0, 496.0, 495.0],
            # Incremental bolus -> sum 9.0 and 4.0
            "Feed_B_Bolus_mL": [0.0, 4.0, 3.0, 2.0, 1.0, 1.0, 1.0, 1.0],
            # Dual pH channels (online + offline)
            "pH_Online": [7.10, 7.05, 7.00, 6.95, 7.20, 7.15, 7.10, 7.05],
            "pH_Offline": [7.12, 7.04, 7.02, 6.96, 7.22, 7.14, 7.12, 7.04],
        }
    )

    res = extract_timeseries_features(
        df,
        run_id_column="Vessel",
        time_column="Day",
        time_unit="d",
        signals=[
            SignalMapping("Feed_A_Total_g", "feed", feed_mode="auto"),
            SignalMapping("Base_Bottle_Weight_g", "feed", feed_mode="cumulative"),
            SignalMapping("Feed_B_Bolus_mL", "feed", feed_mode="auto"),
            SignalMapping("pH_Online", "ph"),
            SignalMapping("pH_Offline", "ph"),
        ],
    )
    r1 = res.frame.loc[res.frame["run_id"] == "R1"].iloc[0]
    r2 = res.frame.loc[res.frame["run_id"] == "R2"].iloc[0]

    assert r1["cumulative_feed__feed_a_total_g"] == pytest.approx(12.0)
    assert r2["cumulative_feed__feed_a_total_g"] == pytest.approx(12.0)
    assert r1["cumulative_feed__base_bottle_weight_g"] == pytest.approx(8.0)
    assert r2["cumulative_feed__base_bottle_weight_g"] == pytest.approx(5.0)
    assert r1["cumulative_feed__feed_b_bolus_ml"] == pytest.approx(9.0)
    assert r2["cumulative_feed__feed_b_bolus_ml"] == pytest.approx(4.0)
    # Aggregate cumulative_feed sums across channels cleanly
    assert r1["cumulative_feed"] == pytest.approx(12.0 + 8.0 + 9.0)
    assert r2["cumulative_feed"] == pytest.approx(12.0 + 5.0 + 4.0)
    # Multi-channel pH keeps both per-channel and backward-compatible primary ph_mean
    assert r1["ph_mean__ph_online"] == pytest.approx(7.025)
    assert r1["ph_mean__ph_offline"] == pytest.approx(7.035)
    assert r1["ph_mean"] == pytest.approx(7.025)


def test_cumulative_feed_reset_and_ambiguous_auto_mode_refusal() -> None:
    # Neutral header with escalating trajectory [10, 20, 30] could be escalating bolus OR cumulative -> refuse
    ambiguous_df = pd.DataFrame(
        {
            "Vessel": ["R1", "R1", "R1"],
            "Day": [0.0, 1.0, 2.0],
            "Feed_mL": [10.0, 20.0, 30.0],
        }
    )
    with pytest.raises(ValueError, match="Feed_mL"):
        extract_timeseries_features(
            ambiguous_df,
            run_id_column="Vessel",
            time_column="Day",
            time_unit="d",
            signals=[SignalMapping("Feed_mL", "feed", feed_mode="auto")],
        )

    # Explicit bolus vs cumulative resolves the escalating schedule cleanly
    bolus_res = extract_timeseries_features(
        ambiguous_df,
        run_id_column="Vessel",
        time_column="Day",
        time_unit="d",
        signals=[SignalMapping("Feed_mL", "feed", feed_mode="bolus")],
    )
    assert bolus_res.frame.iloc[0]["cumulative_feed"] == pytest.approx(60.0)

    cum_res = extract_timeseries_features(
        ambiguous_df,
        run_id_column="Vessel",
        time_column="Day",
        time_unit="d",
        signals=[SignalMapping("Feed_mL", "feed", feed_mode="cumulative")],
    )
    assert cum_res.frame.iloc[0]["cumulative_feed"] == pytest.approx(20.0)

    # Reset mid-run in explicit cumulative mode + unambiguous cumulative header -> (5-0)+(10-5)+(4-0) = 14
    df_reset = pd.DataFrame(
        {
            "Vessel": ["R1"] * 5,
            "Day": [0.0, 1.0, 2.0, 3.0, 4.0],
            "Feed_Total_mL": [0.0, 5.0, 10.0, 12.0, 14.0],
            "Feed_Reset": [0.0, 5.0, 10.0, 0.0, 4.0],
        }
    )
    res = extract_timeseries_features(
        df_reset,
        run_id_column="Vessel",
        time_column="Day",
        time_unit="d",
        signals=[
            SignalMapping("Feed_Total_mL", "feed", feed_mode="auto"),
            SignalMapping("Feed_Reset", "feed", feed_mode="cumulative"),
        ],
    )
    row = res.frame.iloc[0]
    assert row["cumulative_feed__feed_total_ml"] == pytest.approx(14.0)
    assert row["cumulative_feed__feed_reset"] == pytest.approx(14.0)
    assert row["cumulative_feed"] == pytest.approx(28.0)


# --- 2. Longitudinal offline assay aggregation --------------------------- #


@pytest.mark.parametrize(
    ("agg", "expected_r1", "expected_r2_is_nan"),
    [
        ("latest", 3.6, True),   # R2 day 7 is <LOD -> must stay NaN, not backfilled
        ("final", 3.6, True),
        ("mean", (0.4 + 2.0 + 3.6) / 3.0, False),
        ("max", 3.6, False),
        ("min", 0.4, False),
        # Unsorted rows (D7, D0, D3) -> sorted D0=0.4, D3=2.0, D7=3.6
        # Trapz = 0.5*(0.4+2.0)*3 + 0.5*(2.0+3.6)*4 = 3.6 + 11.2 = 14.8
        ("auc", 14.8, False),
    ],
)
def test_longitudinal_assay_aggregation_modes(
    agg: str, expected_r1: float, expected_r2_is_nan: bool
) -> None:
    meta = pd.DataFrame({"Vessel_ID": ["R1", "R2"], "Clone": ["C1", "C2"]})
    assays = pd.DataFrame(
        {
            "Vessel_ID": ["R1", "R1", "R1", "R2", "R2"],
            "Sample_Day": [7.0, 0.0, 3.0, 0.0, 7.0],  # deliberately unsorted
            "Titer (mg/L)": [3600.0, 400.0, 2000.0, 500.0, "<LOD"],
            "HMW (%)": [1.8, 0.5, 1.0, 0.6, 2.2],
        }
    )
    spec = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="meta",
                kind="run_metadata",
                join_key="Vessel_ID",
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Clone", "clone", "clone"),
                ],
            ),
            TableSpec(
                table_id="assays",
                kind="assay_endpoints",
                join_key="Vessel_ID",
                time_column="Sample_Day",
                time_unit="d",
                assay_aggregation=agg,  # type: ignore[arg-type]
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Sample_Day", "time_d", "time"),
                    HarmonizeColumnSpec("Titer (mg/L)", "titer_g_l", "target", unit_token="mg/L", to_base=True),
                    HarmonizeColumnSpec("HMW (%)", "hmw_pct", "cqa"),
                ],
            ),
        ],
        primary_target="titer_g_l",
        cqa_columns=["hmw_pct"],
    )
    rebuilt = HarmonizeSpec.from_json(spec.to_json())
    rebuilt.validate()
    res = execute_harmonize_spec({"meta": meta, "assays": assays}, rebuilt)
    assert len(res.frame) == 2
    r1 = res.frame.loc[res.frame["run_id"] == "R1"].iloc[0]
    r2 = res.frame.loc[res.frame["run_id"] == "R2"].iloc[0]
    assert r1["titer_g_l"] == pytest.approx(expected_r1)
    if expected_r2_is_nan:
        assert math.isnan(r2["titer_g_l"])
    elif agg == "mean":
        assert r2["titer_g_l"] == pytest.approx(0.5)


def test_offline_draft_detects_longitudinal_assay_table() -> None:
    meta = pd.DataFrame({"Vessel_ID": ["R1", "R2"], "Clone": ["C1", "C2"]})
    assays = pd.DataFrame(
        {
            "Vessel_ID": ["R1", "R1", "R2", "R2"],
            "Sample_Day": [3.0, 7.0, 3.0, 7.0],
            "Titer (g/L)": [1.2, 3.4, 1.0, 2.9],
            "HMW (%)": [1.0, 1.5, 1.1, 1.8],
        }
    )
    spec = draft_harmonize_spec_offline({"run_metadata": meta, "analytical_assays": assays})
    assay_t = next(t for t in spec.tables if t.table_id == "analytical_assays")
    assert assay_t.kind == "assay_endpoints"
    assert assay_t.assay_aggregation == "latest"
    res = execute_harmonize_spec({"run_metadata": meta, "analytical_assays": assays}, spec)
    assert len(res.frame) == 2
    assert res.frame.loc[res.frame["run_id"] == "R1", "titer_g_l"].iloc[0] == pytest.approx(3.4)


# --- 3. Wide-to-long timepoint unpivoting ---------------------------------- #


def test_wide_to_long_timepoint_unpivoting_offline_and_direct() -> None:
    wide_df = pd.DataFrame(
        {
            "Vessel_ID": ["R1", "R2"],
            "Clone": ["CLN-A", "CLN-B"],
            "VCD_D0": [1.0, 1.0],
            "VCD_D3": [4.0, 3.0],
            "VCD_D6": [7.0, 5.0],
            "Titer_D3": [0.8, 0.6],
            "Titer_D6": [2.8, 2.0],
            "FeedA_D0": [0.0, 0.0],
            "FeedA_D3": [5.0, 4.0],
            "FeedA_D6": [5.0, 4.0],
            "FeedB_D0": [0.0, 0.0],
            "FeedB_D3": [2.0, 1.0],
            "FeedB_D6": [2.0, 1.0],
        }
    )
    long_df, grouped = unpivot_wide_timepoints(wide_df, id_columns=["Vessel_ID"])
    assert set(grouped) == {"VCD", "Titer", "FeedA", "FeedB"}
    assert len(long_df) == 6

    spec = draft_harmonize_spec_offline({"wide_runs": wide_df})
    assert spec.tables[0].kind == "timeseries"
    assert spec.tables[0].unpivot_timepoints is True
    assert spec.primary_target == "harvest_titer_g_l"

    # FeedA [0, 5, 5] reads as escalating bolus (10) or totalizer (5): refused until set explicitly.
    with pytest.raises(ValueError, match="ambiguous feed trajectory"):
        execute_harmonize_spec({"wide_runs": wide_df}, HarmonizeSpec.from_json(spec.to_json()))
    spec_obj = json.loads(spec.to_json())
    for col in spec_obj["tables"][0]["columns"]:
        if col["raw_name"].startswith("Feed"):
            col["feed_mode"] = "bolus"
    rebuilt = HarmonizeSpec.from_json(json.dumps(spec_obj))
    res = execute_harmonize_spec({"wide_runs": wide_df}, rebuilt)
    assert len(res.frame) == 2
    r1 = res.frame.loc[res.frame["run_id"] == "R1"].iloc[0]
    # R1 VCD trapezoid: 0.5*(1+4)*3 + 0.5*(4+7)*3 = 7.5 + 16.5 = 24.0
    assert r1["clone"] == "CLN-A"
    assert r1["ivcd_e6_cell_days_ml"] == pytest.approx(24.0)
    assert r1["harvest_titer_g_l"] == pytest.approx(2.8)
    assert r1["qp_pg_cell_day"] == pytest.approx(1000.0 * 2.8 / 24.0)
    assert r1["cumulative_feed__feeda"] == pytest.approx(10.0)
    assert r1["cumulative_feed__feedb"] == pytest.approx(4.0)


# --- 4. OpenAI provider & Ollama deterministic seed=0 ---------------------- #


def test_openai_provider_in_normalize_config_and_draft_harmonize(monkeypatch: Any) -> None:
    monkeypatch.setenv("KALOS_LLM_PROVIDER", "openai")
    monkeypatch.setenv("KALOS_OPENAI_BASE_URL", "http://127.0.0.1:8080/v1")
    monkeypatch.setenv("KALOS_OPENAI_MODEL", "qwen2.5:7b-instruct")
    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "1")

    cfg = load_config()
    assert cfg.provider == "openai"
    assert cfg.enabled_live is True  # loopback OpenAI-compatible runtime stays allowed
    assert cfg.openai_model == "qwen2.5:7b-instruct"

    tables = {
        "run_metadata": pd.DataFrame({"Vessel_ID": ["R1", "R2"], "Feed_Rate": [0.4, 0.5]}),
        "analytical_cqas": pd.DataFrame({"Vessel_ID": ["R1", "R2"], "Titer_g_L": [2.1, 2.8]}),
    }
    valid_json = json.loads(draft_harmonize_spec_offline(tables).to_json())
    for t in valid_json["tables"]:
        for c in t["columns"]:
            c["note"] = ""

    captured: dict[str, Any] = {}

    def fake_chat(self: Any, system: str, prompt: str, *, model: str | None = None) -> str:
        captured["model"] = model
        return json.dumps(valid_json)

    monkeypatch.setattr(
        "kalos.providers.openai_compatible_provider.OpenAICompatibleProvider.chat",
        fake_chat,
    )
    spec = draft_harmonize_spec(tables, config=cfg)
    assert captured["model"] == "qwen2.5:7b-instruct"
    assert spec.created_by == "llm"
    assert spec.provider_attempts[0]["provider"] == "openai"
    assert spec.provider_attempts[0]["outcome"] == "ok"

    # Remote OpenAI URL blocked by KALOS_NO_PAID_CALLS -> falls back to offline
    monkeypatch.setenv("KALOS_OPENAI_BASE_URL", "https://api.example.com/v1")
    remote_cfg = load_config()
    assert remote_cfg.provider == "openai"
    assert remote_cfg.enabled_live is False


def test_ollama_generate_defaults_seed_zero_and_allows_override(monkeypatch: Any) -> None:
    seen_payloads: list[dict[str, Any]] = []

    class _FakeResp:
        status = 200

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: Any) -> None:
            return None

        def read(self) -> bytes:
            return b'{"response": "{}"}'

    def fake_open(req: Any, *, timeout: float) -> _FakeResp:
        seen_payloads.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    monkeypatch.setattr("kalos.providers.ollama_provider._open_response", fake_open)
    assert ollama_generate("http://127.0.0.1:11434", "qwen2.5:7b", "hello") == "{}"
    assert seen_payloads[-1]["options"] == {"temperature": 0.0, "seed": 0}

    assert ollama_generate("http://127.0.0.1:11434", "qwen2.5:7b", "hello", seed=42) == "{}"
    assert seen_payloads[-1]["options"] == {"temperature": 0.0, "seed": 42}

    assert ollama_generate("http://127.0.0.1:11434", "qwen2.5:7b", "hello", seed=None) == "{}"
    assert seen_payloads[-1]["options"] == {"temperature": 0.0}


# --- 5. Structured HarmonizeSpec accessors & API router hardening ---------- #


def test_harmonize_spec_setup_accessors() -> None:
    spec = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="meta",
                kind="run_metadata",
                join_key="Vessel_ID",
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Temp_C", "temp_c", "cpp"),
                    HarmonizeColumnSpec("Titer_g_L", "titer_g_l", "target"),
                    HarmonizeColumnSpec("HMW_pct", "hmw_pct", "cqa"),
                ],
            )
        ],
        primary_target="titer_g_l",
        cqa_columns=["hmw_pct", "hmw_pct"],
        operating_bounds={
            "temp_c": (32.0, 38.0),
            "hmw_pct": (None, 5.0),
        },
    )
    assert spec.cqa_targets() == ["hmw_pct"]
    assert spec.cqa_bounds() == {"hmw_pct": {"lo": None, "hi": 5.0}}
    assert spec.setup_bounds(continuous_features={"temp_c"}) == {
        "temp_c": {"lo": 32.0, "hi": 38.0}
    }
    doc = spec.to_setup_document(continuous_features={"temp_c"})
    assert doc["bounds"] == {"temp_c": {"lo": 32.0, "hi": 38.0}}


@pytest.fixture
def api_env(tmp_path: Any, monkeypatch: Any):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    store = CampaignStore(tmp_path)
    monkeypatch.setenv("KALOS_AUTH_TOKENS", json.dumps(TOKENS))
    monkeypatch.delenv("KALOS_AUTH_TOKENS_FILE", raising=False)
    monkeypatch.setenv("KALOS_STATE_DIR", str(tmp_path))
    monkeypatch.setattr(api_app_module, "_STATE_DIR", tmp_path)
    monkeypatch.setattr(api_app_module, "_LATEST_DIR", tmp_path / "latest")
    monkeypatch.setattr(campaign_module, "_STORE", store)
    app.dependency_overrides[get_campaign_store] = lambda: store
    try:
        yield TestClient(app), store
    finally:
        app.dependency_overrides.pop(get_campaign_store, None)


def _small_packet_files() -> list[tuple[str, tuple[str, bytes, str]]]:
    meta_rows = [
        [f"R{i + 1}", 33.0 + (i % 5), 0.3 + 0.05 * (i % 4)]
        for i in range(12)
    ]
    cqa_rows = [
        [f"R{i + 1}", 2.0 + 0.2 * (i % 5), 1.0 + 0.1 * (i % 3)]
        for i in range(12)
    ]
    return [
        ("files", ("run_metadata.csv", _csv_bytes(["Vessel_ID", "Temp_C", "Feed_Rate"], meta_rows), "text/csv")),
        ("files", ("analytical_cqas.csv", _csv_bytes(["Vessel_ID", "Titer_g_L", "HMW_pct"], cqa_rows), "text/csv")),
    ]


def test_harmonize_draft_enforces_tenant_external_llm_policy_and_audits(
    api_env: Any, monkeypatch: Any
) -> None:
    client, store = api_env
    files = _small_packet_files()

    monkeypatch.setenv(
        "KALOS_TENANT_QUOTAS_JSON",
        json.dumps({"tenants": {"acme": {"allow_external_llm": False}}}),
    )
    monkeypatch.setenv("KALOS_LLM_PROVIDER", "anthropic")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy-key")
    monkeypatch.delenv("KALOS_NO_PAID_CALLS", raising=False)

    denied = client.post(
        "/api/harmonize/draft",
        files=files,
        data={"mode": "auto"},
        headers=_headers("a-admin"),
    )
    assert denied.status_code == 403, denied.text
    assert denied.json()["code"] == "external_llm_denied"

    # Offline mode still succeeds when external LLM is disabled
    offline_ok = client.post(
        "/api/harmonize/draft",
        files=files,
        data={"mode": "offline"},
        headers=_headers("a-admin"),
    )
    assert offline_ok.status_code == 200, offline_ok.text

    # Local loopback Ollama also succeeds when allow_external_llm=False
    monkeypatch.setenv("KALOS_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("KALOS_OLLAMA_URL", "http://127.0.0.1:11434")
    monkeypatch.setattr("kalos.providers.ollama_provider.health_check", lambda *a, **kw: False)
    local_ok = client.post(
        "/api/harmonize/draft",
        files=files,
        data={"mode": "auto"},
        headers=_headers("a-admin"),
    )
    assert local_ok.status_code == 200, local_ok.text

    entries = store.audit_entries(tenant="acme")
    draft_audits = [e for e in entries if e["action"] == "harmonize.draft"]
    assert len(draft_audits) >= 3
    assert any(e["outcome"] == "http_403" for e in draft_audits)
    assert any(e["outcome"] == "ok" for e in draft_audits)


def test_harmonize_apply_and_campaign_setup_forwarding_audit_and_async_job(
    api_env: Any, monkeypatch: Any
) -> None:
    client, store = api_env
    files = _small_packet_files()

    draft = client.post(
        "/api/harmonize/draft",
        files=files,
        data={"mode": "offline"},
        headers=_headers("a-admin"),
    ).json()
    spec_obj = draft["spec"]
    meta_t = next(t for t in spec_obj["tables"] if t["table_id"] == "run_metadata")
    temp_canon = next(c["canonical_name"] for c in meta_t["columns"] if c["raw_name"] == "Temp_C")
    spec_obj["operating_bounds"] = {
        temp_canon: [34.0, 36.5],
        "hmw_pct": [None, 2.5],
    }
    spec_json = json.dumps(spec_obj)

    # /apply previews operating_bounds, cqa_columns, setup_preview, and writes audit row
    apply_resp = client.post(
        "/api/harmonize/apply",
        files=files,
        data={"spec_json": spec_json},
        headers=_headers("a-admin"),
    )
    assert apply_resp.status_code == 200, apply_resp.text
    apply_body = apply_resp.json()
    assert apply_body["cqa_columns"] == ["hmw_pct"]
    assert apply_body["setup_preview"]["bounds"] == {temp_canon: {"lo": 34.0, "hi": 36.5}}
    assert any(e["action"] == "harmonize.apply" and e["outcome"] == "ok" for e in store.audit_entries(tenant="acme"))

    # Sync campaign harmonize forwards continuous bounds to campaign setup
    cid_sync = client.post("/api/campaigns", json={"name": "Sync Forward"}, headers=_headers("a-admin")).json()["id"]
    sync_resp = client.post(
        f"/api/campaigns/{cid_sync}/harmonize",
        files=files,
        data={"spec_json": spec_json},
        headers=_headers("a-admin"),
    )
    assert sync_resp.status_code == 200, sync_resp.text
    sync_body = sync_resp.json()
    assert sync_body["harmonize"]["setup_forwarded"]["applied"] is True
    assert sync_body["harmonize"]["setup_forwarded"]["bounds"] == {temp_canon: {"lo": 34.0, "hi": 36.5}}
    assert sync_body["harmonize"]["setup_forwarded"]["cqa_columns"] == ["hmw_pct"]

    setup_resp = client.get(f"/api/campaigns/{cid_sync}/setup", headers=_headers("a-admin"))
    assert setup_resp.status_code == 200
    assert setup_resp.json()["setup"]["bounds"] == {temp_canon: {"lo": 34.0, "hi": 36.5}}
    assert setup_resp.json()["settings_in_sync"] is True

    # Verify engine-computed provenance & harmonize_spec are persisted in stored campaign analysis
    stored_analysis = store.load_analysis(tenant="acme", campaign_id=cid_sync)
    assert stored_analysis is not None
    assert stored_analysis["harmonize"]["provenance"]["source_hashes"] == draft["source_hashes"]
    assert stored_analysis["harmonize"]["harmonize_spec"]["primary_target"] == spec_obj["primary_target"]

    # Anonymized harmonize keeps content hashes only: no spec, raw names, bounds or file names.
    cid_anon = client.post("/api/campaigns", json={"name": "Anon"}, headers=_headers("a-admin")).json()["id"]
    anon_resp = client.post(
        f"/api/campaigns/{cid_anon}/harmonize",
        files=files,
        data={"spec_json": spec_json, "anonymize": "true"},
        headers=_headers("a-admin"),
    )
    assert anon_resp.status_code == 200, anon_resp.text
    anon_block = store.load_analysis(tenant="acme", campaign_id=cid_anon)["harmonize"]
    anon_text = json.dumps(anon_block)
    for raw_name in (temp_canon, "hmw_pct", "Vessel_ID", "run_metadata.csv", "analytical_cqas.csv"):
        assert raw_name not in anon_text
    assert anon_block["anonymized"] is True
    assert sorted(anon_block["provenance"]["source_hashes"].values()) == sorted(draft["source_hashes"].values())
    anon_cmc = client.post(
        f"/api/campaigns/{cid_anon}/export/cmc-package", json={"format": "json"}, headers=_headers("a-admin")
    )
    assert anon_cmc.status_code == 200, anon_cmc.text
    anon_dossier = client.get(anon_cmc.json()["download_path"], headers=_headers("a-admin")).json()
    assert anon_dossier["setup"]["omitted"] is True
    assert anon_dossier["harmonize_spec"] is None
    assert temp_canon not in json.dumps(anon_dossier["setup"])

    # Ambiguous feed trajectory in /apply surfaces cleanly as 400 ambiguous_feed_mode
    ts_ambig_files = [
        ("files", ("meta.csv", _csv_bytes(["Vessel_ID", "Clone"], [["R1", "A"], ["R2", "B"]]), "text/csv")),
        ("files", ("ts.csv", _csv_bytes(["Vessel_ID", "Day", "Feed_mL", "Titer_g_L"], [
            ["R1", 0, 10.0, 0.5], ["R1", 1, 20.0, 1.5], ["R1", 2, 30.0, 2.5],
            ["R2", 0, 10.0, 0.4], ["R2", 1, 20.0, 1.2], ["R2", 2, 30.0, 2.0],
        ]), "text/csv")),
    ]
    ts_draft = client.post(
        "/api/harmonize/draft", files=ts_ambig_files, data={"mode": "offline"}, headers=_headers("a-admin")
    ).json()
    ambig_resp = client.post(
        "/api/harmonize/apply",
        files=ts_ambig_files,
        data={"spec_json": json.dumps(ts_draft["spec"])},
        headers=_headers("a-admin"),
    )
    assert ambig_resp.status_code == 400
    assert ambig_resp.json()["code"] == "ambiguous_feed_mode"

    # Failed campaign harmonize (e.g. AnalysisBusy 503) must NOT persist forwarded setup
    cid_fail = client.post("/api/campaigns", json={"name": "Fail No Setup"}, headers=_headers("a-admin")).json()["id"]
    from kalos.runtime.busy import AnalysisBusy

    def _busy_slot(*_args: Any, **_kwargs: Any) -> Any:
        raise AnalysisBusy()

    monkeypatch.setattr("kalos.api.routers.harmonize.run_in_slot", _busy_slot)
    busy_resp = client.post(
        f"/api/campaigns/{cid_fail}/harmonize",
        files=files,
        data={"spec_json": spec_json},
        headers=_headers("a-admin"),
    )
    assert busy_resp.status_code == 503
    assert client.get(f"/api/campaigns/{cid_fail}/setup", headers=_headers("a-admin")).json()["source"] == "default"

    # Async campaign harmonize enqueues background job & returns 202 with Location
    cid_async = client.post("/api/campaigns", json={"name": "Async Queue"}, headers=_headers("a-admin")).json()["id"]
    async_resp = client.post(
        f"/api/campaigns/{cid_async}/harmonize?async_job=true",
        files=files,
        data={"spec_json": spec_json},
        headers=_headers("a-admin"),
    )
    assert async_resp.status_code == 202, async_resp.text
    async_body = async_resp.json()
    job_id = async_body["job"]["id"]
    assert async_resp.headers["location"] == f"/api/jobs/{job_id}"
    assert async_body["job"]["state"] == "queued"
    assert async_body["harmonize"]["setup_forwarded"]["applied"] is False
    assert async_body["harmonize"]["setup_forwarded"]["applies_on_job_success"] is True
    assert async_body["harmonize"]["provenance"]["source_hashes"] == draft["source_hashes"]
    assert any(
        e["action"] == "campaign.harmonize.submit" and e["campaign_id"] == cid_async and e["outcome"] == "ok"
        for e in store.audit_entries(tenant="acme")
    )
    # A queued job has not changed the setup: the worker writes it when it publishes.
    assert client.get(f"/api/campaigns/{cid_async}/setup", headers=_headers("a-admin")).json()["source"] == "default"
    # A setup edit made while the job is queued must survive the job's setup write.
    put_goal = client.put(
        f"/api/campaigns/{cid_async}/setup", json={"goal": "minimize"}, headers=_headers("a-admin")
    )
    assert put_goal.status_code == 200, put_goal.text

    from kalos.jobs import queue as jobs
    from kalos.jobs import worker as job_worker

    assert jobs.claim(store, tenant="acme", runner_id="test")["id"] == job_id
    assert job_worker.run_job(store, job_id) == "succeeded"
    async_setup = client.get(f"/api/campaigns/{cid_async}/setup", headers=_headers("a-admin")).json()
    assert async_setup["setup"]["bounds"] == {temp_canon: {"lo": 34.0, "hi": 36.5}}
    assert async_setup["setup"]["goal"] == "minimize"
    async_analysis = store.load_analysis(tenant="acme", campaign_id=cid_async)
    assert async_analysis is not None
    assert async_analysis["harmonize"]["setup_forwarded"]["applied"] is True
    assert async_analysis["harmonize"]["provenance"]["source_hashes"] == draft["source_hashes"]
    cmc = client.post(
        f"/api/campaigns/{cid_async}/export/cmc-package", json={"format": "json"}, headers=_headers("a-admin")
    )
    assert cmc.status_code == 200, cmc.text
    cmc_dossier = client.get(cmc.json()["download_path"], headers=_headers("a-admin")).json()
    assert cmc_dossier["harmonize_spec"]["caller_supplied"] is False
    assert cmc_dossier["harmonize_spec"]["spec"]["primary_target"] == spec_obj["primary_target"]
    assert cmc_dossier["source_hashes"]["packet_source_hashes"] == draft["source_hashes"]


    # Disabled background jobs -> 503 service_unavailable AND must NOT mutate setup
    monkeypatch.setenv("KALOS_JOBS_ENABLED", "0")
    cid_dis = client.post("/api/campaigns", json={"name": "Disabled Jobs"}, headers=_headers("a-admin")).json()["id"]
    dis_resp = client.post(
        f"/api/campaigns/{cid_dis}/harmonize",
        files=files,
        data={"spec_json": spec_json, "async_job": "true"},
        headers=_headers("a-admin"),
    )
    assert dis_resp.status_code == 503
    assert dis_resp.json()["code"] == "service_unavailable"
    assert client.get(f"/api/campaigns/{cid_dis}/setup", headers=_headers("a-admin")).json()["source"] == "default"
