"""Tests for `kalos.normalize.harmonize_spec` and `kalos.ingest.packet`."""
from __future__ import annotations

import csv
import io
import math
from typing import Any

import numpy as np
import pandas as pd
import pytest

from kalos.analysis.run import _analyze
from kalos.domains import ColumnRoles
from kalos.ingest.packet import load_packet_bytes
from kalos.normalize.harmonize_llm import draft_harmonize_spec_offline
from kalos.normalize.harmonize_spec import (
    HarmonizeColumnSpec,
    HarmonizeSpec,
    TableSpec,
    execute_harmonize_spec,
)


def _csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def _build_packet_bytes() -> dict[str, bytes]:
    rng = np.random.default_rng(20261201)
    media_bytes = _csv_bytes(
        ["Media_Code", "Glucose_Base (g/L)", "Glutamine (mM)", "Soy_Hydrolysate (g/L)"],
        [
            ["CD-CHO-A", 4.5, 4.0, 1.5],
            ["ActiPro", 6.0, 6.0, 2.5],
            ["BalanCD", 5.2, 5.0, 2.0],
        ],
    )
    clones = ["CLN-A", "CLN-B", "CLN-C"]
    media_names = ["CD-CHO-A", "ActiPro", "BalanCD"]
    lots = ["LOT-2026-01", "LOT-2026-02", "LOT-2026-03", "LOT-2026-04"]
    scales = [0.002, 0.25]
    meta_rows: list[list[Any]] = []
    ts_rows: list[list[Any]] = []
    cqa_rows: list[list[Any]] = []
    for i in range(24):
        rid = f"V-{i + 1:03d}"
        clone = clones[i % 3]
        medium = media_names[(i // 2) % 3]
        lot = lots[i % 4]
        scale_l = scales[i // 12]
        passage = 4 + (i % 6)
        feed_rate = round(float(0.35 + 0.05 * (i % 7) + rng.normal(0.0, 0.01)), 3)
        temp_sp_f = 98.6 if i % 3 == 0 else 93.2
        meta_rows.append(
            [
                rid,
                clone,
                scale_l,
                lot,
                medium,
                f"{temp_sp_f} F",
                feed_rate,
                passage,
                f"operator{i % 4}@kalos-lab.example",
                f"Inoculated {rid} with {clone}; routine sampling completed.",
            ]
        )
        crashed = i in (5, 19)
        for t_h in (0, 96, 168, 240, 336):
            day = t_h / 24.0
            vcd = 1.5 if crashed and day >= 7 else round(12.0 * math.exp(-0.04 * (day - 7.0) ** 2), 2)
            lac = round(2.2 - 0.15 * max(0.0, day - 4.0), 2)
            ts_rows.append([rid, t_h, "<LOD" if (crashed and t_h == 336) else vcd, 92.0, lac, 37.0 if t_h < 120 else 33.5, 40.0, 1.0])
        if i == 5:
            cqa_rows.append([rid, "<LOD", 4.9, 2400.0])
        elif i == 19:
            cqa_rows.append([rid, "BLQ", 5.4, 2800.0])
        else:
            titer_g_l = (
                2.2
                + 0.9 * (clone == "CLN-A")
                + 0.6 * (medium == "ActiPro")
                + 4.5 * (feed_rate - 0.35)
                + float(rng.normal(0.0, 0.12))
            )
            cqa_rows.append([rid, round(titer_g_l * 1000.0, 1), 1.2, 420.0])
    return {
        "run_metadata.csv": _csv_bytes(
            [
                "Vessel_ID",
                "Clone",
                "Working_Vol_L",
                "Batch_Lot",
                "Base_Medium",
                "Temp_Setpoint",
                "Feed_Rate_mL_h",
                "Passage",
                "Operator_Email",
                "Lab_Notes",
            ],
            meta_rows,
        ),
        "media_recipes.csv": media_bytes,
        "bioreactor_timeseries.csv": _csv_bytes(
            [
                "Vessel_ID",
                "Elapsed_Hours",
                "VCD (1e6 cells/mL)",
                "Viability (%)",
                "Lactate (g/L)",
                "Temp (C)",
                "DO (%)",
                "Feed_Bolus_mL",
            ],
            ts_rows,
        ),
        "analytical_cqas.csv": _csv_bytes(
            ["Vessel_ID", "Harvest Titer (mg/L)", "HMW_Aggregates (%)", "HCP (ppm)"],
            cqa_rows,
        ),
    }


def test_spec_json_roundtrip_sha_and_validation() -> None:
    spec = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="meta",
                kind="run_metadata",
                join_key="Vessel_ID",
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Temp", "temp_c", "cpp", unit_token="F", to_base=True),
                    HarmonizeColumnSpec("Email", None, "identity", is_identity=True),
                ],
            )
        ],
        primary_target="titer_g_l",
        cqa_columns=["hmw_pct"],
        operating_bounds={"temp_c": (32.0, 38.0)},
    )
    spec.validate()
    raw = spec.to_json()
    rebuilt = HarmonizeSpec.from_json(raw)
    assert rebuilt.spec_sha256() == spec.spec_sha256()

    bad = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="meta",
                kind="run_metadata",
                join_key="Vessel_ID",
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Email", "email", "identity", is_identity=True),
                ],
            )
        ]
    )
    with pytest.raises(ValueError, match="canonical_name"):
        bad.validate()

    bad_join = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="meta",
                kind="run_metadata",
                join_key="Vessel_ID",
                columns=[HarmonizeColumnSpec("Vessel_ID", None, "identity", is_identity=True)],
            )
        ]
    )
    with pytest.raises(ValueError, match="join_key"):
        bad_join.validate()


def test_duplicate_join_key_refused() -> None:
    meta = pd.DataFrame({"Vessel_ID": ["R1", "R1"], "Feed": [1.0, 2.0]})
    spec = draft_harmonize_spec_offline({"run_metadata": meta})
    with pytest.raises(ValueError, match="duplicate join keys"):
        execute_harmonize_spec({"run_metadata": meta}, spec)


def test_multitable_xlsx_and_csv_packet_harmonize_and_analyze() -> None:
    files = _build_packet_bytes()
    packet = load_packet_bytes(files)
    assert set(packet.tables) == {
        "run_metadata",
        "media_recipes",
        "bioreactor_timeseries",
        "analytical_cqas",
    }

    spec = draft_harmonize_spec_offline(packet.tables)
    assert spec.primary_target == "harvest_titer_g_l"

    res1 = execute_harmonize_spec(packet.tables, spec, source_hashes=packet.source_hashes)
    res2 = execute_harmonize_spec(packet.tables, spec, source_hashes=packet.source_hashes)
    pd.testing.assert_frame_equal(res1.frame, res2.frame)
    assert res1.provenance["packet_sha256"] == res2.provenance["packet_sha256"]

    df = res1.frame
    assert len(df) == 24
    assert "Operator_Email" not in df.columns
    assert "Lab_Notes" not in df.columns
    assert "Operator_Email" in res1.dropped_columns["run_metadata"]
    assert "Lab_Notes" in res1.dropped_columns["run_metadata"]
    assert all(str(v).startswith("cmp_") for v in df["batch_lot"])
    assert "media_glucose_base_g_l" in df.columns
    assert df["temp_setpoint_c"].between(33.0, 38.0).all()
    valid_titers = df["harvest_titer_g_l"].dropna()
    assert len(valid_titers) == 22
    assert valid_titers.between(1.0, 7.0).all()
    cqa_censored = [c for c in res1.censored_cells if c["table_id"] == "analytical_cqas"]
    assert {c["raw_value"] for c in cqa_censored} == {"<LOD", "BLQ"}
    assert math.isnan(df.loc[df["run_id"] == "V-006", "harvest_titer_g_l"].iloc[0])

    assert set(spec.cqa_columns).issubset(set(df.columns))
    roles = ColumnRoles.from_dict(res1.column_roles_dict())
    analysis = _analyze(df, roles.target, roles=roles)
    assert analysis["target"] == "harvest_titer_g_l"
    assert analysis["n"] == 22
    assert analysis["reliability"]["verdict"] in ("clears_floor", "reliable", "not_yet")
    assert len(analysis["proposals"]) > 0


def test_load_multisheet_xlsx_packet() -> None:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        pd.DataFrame({"Vessel_ID": ["R1", "R2"], "Clone": ["C1", "C2"]}).to_excel(
            writer, sheet_name="Meta", index=False
        )
        pd.DataFrame({"Vessel_ID": ["R1", "R2"], "Titer (g/L)": [2.1, 3.4]}).to_excel(
            writer, sheet_name="Assays", index=False
        )
    pkt = load_packet_bytes({"workbook.xlsx": buf.getvalue()})
    assert set(pkt.tables) == {"workbook__Meta", "workbook__Assays"}


def test_null_join_keys_no_fanout_and_categorical_gt_not_censored() -> None:
    meta = pd.DataFrame(
        {
            "Vessel_ID": ["R1", "R2", None, ""],
            "Scale_Label": ["50L", "50L", ">200L", "100L"],
        }
    )
    assays = pd.DataFrame(
        {
            "Vessel_ID": ["R1", None, ""],
            "Titer (g/L)": [2.5, 9.9, 8.8],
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
                    HarmonizeColumnSpec("Scale_Label", "scale_label", "scale"),
                ],
            ),
            TableSpec(
                table_id="assays",
                kind="assay_endpoints",
                join_key="Vessel_ID",
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Titer (g/L)", "titer_g_l", "target"),
                ],
            ),
        ],
        primary_target="titer_g_l",
    )
    res = execute_harmonize_spec({"meta": meta, "assays": assays}, spec)
    assert len(res.frame) == 4
    assert res.censored_cells == []
    assert list(res.frame["scale_label"]) == ["50L", "50L", ">200L", "100L"]
    assert res.frame.loc[res.frame["run_id"].isna(), "titer_g_l"].isna().all()


def test_all_media_bom_rejected_and_backbone_timeseries_preserves_table_id() -> None:
    bom_only = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="bom",
                kind="media_bom",
                join_key="Media_Code",
                join_target_key="Base_Medium",
                columns=[HarmonizeColumnSpec("Media_Code", "media_code", "media_key")],
            )
        ]
    )
    with pytest.raises(ValueError, match="non-media_bom"):
        bom_only.validate()

    ts = pd.DataFrame(
        {
            "Vessel_ID": ["R1", "R1"],
            "Day": [0.0, 2.0],
            "Titer": [0.5, "<LOD"],
        }
    )
    ts_spec = HarmonizeSpec(
        tables=[
            TableSpec(
                table_id="ts_only",
                kind="timeseries",
                join_key="Vessel_ID",
                time_column="Day",
                time_unit="d",
                columns=[
                    HarmonizeColumnSpec("Vessel_ID", "run_id", "run_id"),
                    HarmonizeColumnSpec("Day", "time_d", "time"),
                    HarmonizeColumnSpec("Titer", "titer", "kpp", signal_kind="titer"),
                ],
            )
        ],
        primary_target="harvest_titer_g_l",
    )
    res = execute_harmonize_spec({"ts_only": ts}, ts_spec)
    assert res.censored_cells[0]["table_id"] == "ts_only"
    assert res.column_roles["harvest_titer_g_l"] == "target"
