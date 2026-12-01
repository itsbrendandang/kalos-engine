#!/usr/bin/env python3
"""Smoke test & demo for multi-file biomanufacturing packet harmonization.

Builds a synthetic 4-table Stage 2->3 fed-batch mAb packet (run metadata with
Fahrenheit setpoints + PII + freetext notes, media BOM lookup, 14-day hourly
bioreactor time-series with temp shift & lactate shift, and analytical CQAs
in mg/L with <LOD/BLQ crashed runs), drafts a HarmonizeSpec (offline or live
via local Ollama Qwen), executes it deterministically, and runs `kalos.analysis`.

Usage:
  uv run python scripts/demo_harmonize_packet.py --offline
  KALOS_LLM_PROVIDER=ollama KALOS_LLM_FAST_MODEL=qwen2.5:7b KALOS_LLM_QUALITY_MODEL=qwen2.5:14b \\
    uv run python scripts/demo_harmonize_packet.py --live-ollama
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
from typing import Any

import numpy as np

from kalos.analysis.run import _analyze
from kalos.domains import ColumnRoles
from kalos.ingest.packet import load_packet_bytes
from kalos.normalize import draft_harmonize_spec, execute_harmonize_spec
from kalos.normalize.config import load_config


def _csv_bytes(headers: list[str], rows: list[list[Any]]) -> bytes:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    writer.writerows(rows)
    return buf.getvalue().encode("utf-8")


def build_synthetic_bioprocess_packet_bytes() -> dict[str, bytes]:
    """Generate a realistic 24-vessel 4-table Stage 2->3 fed-batch mAb packet."""
    rng = np.random.default_rng(20261201)

    media_rows = [
        ["CD-CHO-A", 4.5, 4.0, 1.5],
        ["ActiPro", 6.0, 6.0, 2.5],
        ["BalanCD", 5.2, 5.0, 2.0],
    ]
    media_bytes = _csv_bytes(
        ["Media_Code", "Glucose_Base (g/L)", "Glutamine (mM)", "Soy_Hydrolysate (g/L)"],
        media_rows,
    )

    clones = ["CLN-A", "CLN-B", "CLN-C"]
    media_names = ["CD-CHO-A", "ActiPro", "BalanCD"]
    lots = ["LOT-2026-01", "LOT-2026-02", "LOT-2026-03", "LOT-2026-04"]
    scales = [0.002, 0.25]

    meta_rows: list[list[Any]] = []
    ts_rows: list[list[Any]] = []
    cqa_rows: list[list[Any]] = []

    timepoints_h = [0, 48, 96, 120, 168, 216, 264, 336]

    for i in range(24):
        rid = f"V-{i + 1:03d}"
        clone = clones[i % len(clones)]
        medium = media_names[(i // 2) % len(media_names)]
        lot = lots[i % len(lots)]
        scale_l = scales[i // 12]
        passage = 4 + (i % 6)
        feed_rate = round(float(0.35 + 0.05 * (i % 7) + rng.normal(0.0, 0.01)), 3)
        temp_sp_f = 98.6 if i % 3 == 0 else 93.2  # 37.0 C or 34.0 C shift target
        email = f"operator{i % 4}@kalos-lab.example"
        note = f"Inoculated {rid} with {clone} in {medium}; routine sampling completed."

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
                email,
                note,
            ]
        )

        # Simulate realistic fed-batch trajectory over 14 days (336 h)
        peak_vcd = 14.0 + 3.0 * (medium == "ActiPro") + 2.5 * (clone == "CLN-A") + 6.0 * (feed_rate - 0.35)
        peak_vcd += float(rng.normal(0.0, 0.4))
        shifted_temp = i % 3 != 0
        crashed = i in (5, 19)

        for t_h in timepoints_h:
            day = t_h / 24.0
            if crashed and day >= 7.0:
                vcd = max(0.3, peak_vcd * 0.15)
                viab = 38.0
                lac = 3.8
            else:
                vcd = max(0.5, peak_vcd * float(np.exp(-0.5 * ((day - 8.0) / 3.8) ** 2)))
                viab = max(55.0, 99.0 - 0.14 * (day ** 1.7))
                if day <= 5.0:
                    lac = 0.2 + 0.42 * day
                else:
                    # CHO lactate consumption shift on healthy runs
                    lac = max(0.25, 2.3 - 0.21 * (day - 5.0))
            temp_c = 37.0 if (not shifted_temp or t_h < 120) else 33.5
            do_pct = max(12.0, 42.0 - 15.0 * (feed_rate - 0.35) - (8.0 if t_h == 168 and i % 5 == 0 else 0.0))
            bolus = 0.0 if t_h == 0 else round(feed_rate * 2.5, 3)

            vcd_cell = "<LOD" if (crashed and t_h == 336) else round(vcd, 2)
            ts_rows.append([rid, t_h, vcd_cell, round(viab, 1), round(lac, 2), temp_c, round(do_pct, 1), bolus])

        if i == 5:
            titer_cell: Any = "<LOD"
            hmw = 4.9
            hcp = 2400.0
        elif i == 19:
            titer_cell = "BLQ"
            hmw = 5.4
            hcp = 2800.0
        else:
            base_g_l = (
                2.2
                + 0.9 * (clone == "CLN-A")
                + 0.4 * (clone == "CLN-B")
                + 0.6 * (medium == "ActiPro")
                + 0.5 * shifted_temp
                + 4.5 * (feed_rate - 0.35)
                - 0.15 * (scale_l > 0.1)
                + float(rng.normal(0.0, 0.12))
            )
            titer_cell = round(base_g_l * 1000.0, 1)  # reported in mg/L
            hmw = round(float(1.1 + 0.8 * (feed_rate - 0.35) + rng.normal(0.0, 0.1)), 2)
            hcp = round(float(350.0 + 400.0 * (feed_rate - 0.35) + rng.normal(0.0, 25.0)), 1)

        cqa_rows.append([rid, titer_cell, hmw, hcp])

    meta_bytes = _csv_bytes(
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
    )
    ts_bytes = _csv_bytes(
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
    )
    cqa_bytes = _csv_bytes(
        ["Vessel_ID", "Harvest Titer (mg/L)", "HMW_Aggregates (%)", "HCP (ppm)"],
        cqa_rows,
    )
    return {
        "run_metadata.csv": meta_bytes,
        "media_recipes.csv": media_bytes,
        "bioreactor_timeseries.csv": ts_bytes,
        "analytical_cqas.csv": cqa_bytes,
    }


def run_demo(*, live_ollama: bool) -> dict[str, Any]:
    if live_ollama:
        os.environ["KALOS_LLM_PROVIDER"] = "ollama"
        os.environ.setdefault("KALOS_LLM_FAST_MODEL", "qwen2.5:7b")
        os.environ.setdefault("KALOS_LLM_QUALITY_MODEL", "qwen2.5:14b")
    else:
        os.environ["KALOS_LLM_PROVIDER"] = "none"

    files = build_synthetic_bioprocess_packet_bytes()
    packet = load_packet_bytes(files)
    cfg = load_config()
    spec = draft_harmonize_spec(packet.tables, config=cfg)
    harmonized = execute_harmonize_spec(
        packet.tables, spec, source_hashes=packet.source_hashes
    )

    roles_dict = harmonized.column_roles_dict()
    roles = ColumnRoles.from_dict(roles_dict)
    analysis = _analyze(harmonized.frame, roles.target, roles=roles)

    summary = {
        "created_by": spec.created_by,
        "model": spec.model,
        "provider_path": spec.provider_path,
        "provider_attempts": spec.provider_attempts,
        "spec_sha256": harmonized.provenance["spec_sha256"],
        "packet_sha256": harmonized.provenance["packet_sha256"],
        "n_runs": harmonized.provenance["n_runs"],
        "n_columns": harmonized.provenance["n_columns"],
        "primary_target": spec.primary_target,
        "cqa_columns": spec.cqa_columns,
        "dropped_columns": harmonized.dropped_columns,
        "censored_count": len(harmonized.censored_cells),
        "join_audit": harmonized.join_audit,
        "analysis_verdict": (analysis.get("reliability") or {}).get("verdict"),
        "analysis_spearman": (analysis.get("reliability") or {}).get("spearman"),
        "n_proposals": len(analysis.get("proposals") or []),
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true", help="Force deterministic offline drafter")
    mode.add_argument("--live-ollama", action="store_true", help="Use local Ollama Qwen models")
    args = parser.parse_args()
    summary = run_demo(live_ollama=args.live_ollama)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
