"""Tests for `kalos.normalize.harmonize_llm` (privacy, offline, Ollama cascade)."""
from __future__ import annotations

import json
from typing import Any

import pandas as pd
import pytest

from kalos.normalize.config import NormalizeConfig
from kalos.normalize.harmonize_llm import (
    build_packet_payload,
    draft_harmonize_spec,
    draft_harmonize_spec_offline,
    harmonize_spec_validator,
)
from kalos.normalize.payload import REDACTED
from kalos.providers.cascade import ValidationFailed


def _sample_tables() -> dict[str, pd.DataFrame]:
    meta = pd.DataFrame(
        {
            "Vessel_ID": ["V-1", "V-2", "V-3", "V-4"],
            "Clone": ["CLN-A", "CLN-B", "CLN-A", "CLN-B"],
            "Base_Medium": ["CD-CHO-A", "ActiPro", "CD-CHO-A", "ActiPro"],
            "Temp_Setpoint": ["98.6 F", "93.2 F", "98.6 F", "93.2 F"],
            "Operator_Email": [
                "alice@kalos-lab.example",
                "bob@kalos-lab.example",
                "alice@kalos-lab.example",
                "bob@kalos-lab.example",
            ],
            "Lab_Notes": [
                "Routine fed-batch inoculation completed normally for V-1.",
                "Routine fed-batch inoculation completed normally for V-2.",
                "Routine fed-batch inoculation completed normally for V-3.",
                "Routine fed-batch inoculation completed normally for V-4.",
            ],
        }
    )
    media = pd.DataFrame(
        {
            "Media_Code": ["CD-CHO-A", "ActiPro"],
            "Glucose_Base (g/L)": [4.5, 6.0],
        }
    )
    ts = pd.DataFrame(
        {
            "Vessel_ID": ["V-1", "V-1", "V-2", "V-2", "V-3", "V-3", "V-4", "V-4"],
            "Elapsed_Hours": [0, 72, 0, 72, 0, 72, 0, 72],
            "VCD (1e6 cells/mL)": [0.5, 10.0, 0.5, 12.0, 0.5, 9.5, 0.5, 11.0],
        }
    )
    cqas = pd.DataFrame(
        {
            "Vessel_ID": ["V-1", "V-2", "V-3", "V-4"],
            "Harvest Titer (mg/L)": [2400.0, 3100.0, "<LOD", 2900.0],
        }
    )
    return {
        "run_metadata": meta,
        "media_recipes": media,
        "bioreactor_timeseries": ts,
        "analytical_cqas": cqas,
    }


def _valid_llm_json_from_offline(tables: dict[str, pd.DataFrame]) -> str:
    raw = json.loads(draft_harmonize_spec_offline(tables).to_json())
    for t in raw["tables"]:
        t["columns"] = [
            {**c, "note": ""} for c in t["columns"] if c["semantic_role"] != "identity"
        ]
    return json.dumps(raw)


def test_payload_strips_identity_and_redacts_freetext() -> None:
    tables = _sample_tables()
    payload, dropped = build_packet_payload(tables)
    assert "Operator_Email" in dropped["run_metadata"]
    serialized = json.dumps(payload)
    assert "Operator_Email" not in serialized
    assert "@kalos-lab.example" not in serialized
    assert "Routine fed-batch inoculation" not in serialized

    meta_entry = next(t for t in payload["tables"] if t["table_id"] == "run_metadata")
    notes_col = next(c for c in meta_entry["columns"] if c["header"] == "Lab_Notes")
    assert notes_col["dtype"] == "freetext"
    assert notes_col["sample"] == [REDACTED]


def test_validator_rejects_hallucinated_column_and_hallucinated_number() -> None:
    tables = _sample_tables()
    payload, dropped = build_packet_payload(tables)
    validate = harmonize_spec_validator(tables, payload, dropped)

    good_obj = json.loads(_valid_llm_json_from_offline(tables))
    spec = validate(f"<think>checking columns</think>\n{json.dumps(good_obj)}")
    assert spec.created_by == "llm"
    assert any(
        c.raw_name == "Operator_Email" and c.semantic_role == "identity"
        for c in next(t for t in spec.tables if t.table_id == "run_metadata").columns
    )

    bad_col = json.loads(json.dumps(good_obj))
    bad_col["tables"][0]["columns"][0]["raw_name"] = "Phantom_Col"
    with pytest.raises(ValidationFailed) as exc_col:
        validate(json.dumps(bad_col))
    assert exc_col.value.reason == "unknown_column"

    bad_num = json.loads(json.dumps(good_obj))
    bad_num["tables"][0]["columns"][0]["note"] = "scaled by 99999.5"
    with pytest.raises(ValidationFailed) as exc_num:
        validate(json.dumps(bad_num))
    assert exc_num.value.reason == "mismatched_number"


def test_timestamp_payload_serialization_and_validator_edge_cases() -> None:
    tables = {
        "media_summary": pd.DataFrame(
            {
                "Vessel_ID": ["V-1", "V-2", ""],
                "Clone": ["A", "B", "A"],
                "Run_Date": pd.to_datetime(["2026-11-01", "2026-11-02", "2026-11-03"], utc=True),
                "Titer (g/L)": [2.1, 3.2, 2.5],
            }
        ),
        "media_recipes": pd.DataFrame(
            {"Media_Code": ["M1", "M2"], "Glucose (g/L)": [4.0, 5.0]}
        ),
    }
    # Single-table media-named metadata must not self-join as media_bom
    offline = draft_harmonize_spec_offline({"media_summary": tables["media_summary"]})
    assert offline.tables[0].kind == "run_metadata"

    # Timestamp cells serialize cleanly in build_packet_payload
    sample_tables = _sample_tables()
    sample_tables["run_metadata"]["Inoc_Date"] = pd.to_datetime(
        ["2026-11-01", "2026-11-02", "2026-11-03", "2026-11-04"], utc=True
    )
    payload, dropped = build_packet_payload(sample_tables)
    json.dumps(payload)
    validate = harmonize_spec_validator(sample_tables, payload, dropped)
    good = json.loads(_valid_llm_json_from_offline(sample_tables))

    # Reject string "false" on to_base
    bad_bool = json.loads(json.dumps(good))
    bad_bool["tables"][0]["columns"][1]["to_base"] = "false"
    with pytest.raises(ValidationFailed) as exc_bool:
        validate(json.dumps(bad_bool))
    assert exc_bool.value.reason == "schema"

    # Reject hallucinated media_bom join_target_key
    bad_join = json.loads(json.dumps(good))
    media_t = next(t for t in bad_join["tables"] if t["kind"] == "media_bom")
    media_t["join_target_key"] = "Nonexistent_Key"
    with pytest.raises(ValidationFailed) as exc_join:
        validate(json.dumps(bad_join))
    assert exc_join.value.reason == "unknown_column"

    # Reject qp_pg_cell_day as primary_target when vcd is absent
    bad_qp = json.loads(json.dumps(good))
    ts_t = next(t for t in bad_qp["tables"] if t["kind"] == "timeseries")
    for c in ts_t["columns"]:
        if c.get("signal_kind") == "vcd":
            c["signal_kind"] = None
    bad_qp["primary_target"] = "qp_pg_cell_day"
    with pytest.raises(ValidationFailed) as exc_qp:
        validate(json.dumps(bad_qp))
    assert exc_qp.value.reason == "unknown_column"


def test_ollama_cascade_escalation_and_unreachable_fallback(monkeypatch: Any) -> None:
    tables = _sample_tables()
    valid_reply = _valid_llm_json_from_offline(tables)
    cfg = NormalizeConfig(
        model="claude-sonnet-5",
        max_sample=5,
        enabled_live=True,
        provider="ollama",
        ollama_url="http://127.0.0.1:11434",
        ollama_model="qwen2.5:14b",
    )

    monkeypatch.setattr("kalos.providers.ollama_provider.health_check", lambda *a, **kw: False)
    off = draft_harmonize_spec(tables, config=cfg)
    assert off.created_by == "offline"
    assert off.provider_path == "offline"

    monkeypatch.setattr("kalos.providers.ollama_provider.health_check", lambda *a, **kw: True)
    monkeypatch.setenv("KALOS_LLM_FAST_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("KALOS_LLM_QUALITY_MODEL", "qwen2.5:14b")
    calls: list[str] = []

    def fake_generate(url: str, model: str, prompt: str, **kwargs: Any) -> str:
        calls.append(model)
        if model == "qwen2.5:7b":
            return "{not valid json"
        return f"<think>reasoning</think>\n{valid_reply}"

    monkeypatch.setattr("kalos.providers.ollama_provider.generate", fake_generate)
    spec = draft_harmonize_spec(tables, config=cfg)
    assert calls == ["qwen2.5:7b", "qwen2.5:14b"]
    assert spec.created_by == "llm"
    assert spec.model == "qwen2.5:14b"
    assert spec.provider_path == "fast>quality"
