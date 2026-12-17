"""Exercise both model reply paths against the original, unsampled measurements."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from kalos.normalize import (
    HarmonizeSpec,
    NormalizationPlan,
    apply_plan,
    draft_harmonize_spec_offline,
    execute_harmonize_spec,
    offline_plan,
)


def _convert(path, name, values, token):
    df = pd.DataFrame({"run_id": ["r1", "r2", "r3"], name: values})
    if path == "plan":
        reply = {"created_by": "llm", "columns": [
            {"raw_name": "run_id", "canonical_name": None, "role": "identity"},
            {"raw_name": name, "canonical_name": "measurement", "role": "target",
             "unit_token": token, "to_base": True},
        ]}
        return apply_plan(df, NormalizationPlan.from_json(json.dumps(reply))).frame["measurement"].tolist()

    tables = {"runs": df}
    reply = {"created_by": "llm", "tables": [{
        "table_id": "runs", "kind": "run_metadata", "join_key": "run_id",
        "columns": [
            {"raw_name": "run_id", "semantic_role": "run_id"},
            {"raw_name": name, "canonical_name": "measurement", "semantic_role": "cpp",
             "unit_token": token, "to_base": True},
        ],
    }]}
    return execute_harmonize_spec(tables, HarmonizeSpec.from_json(json.dumps(reply))).frame["measurement"].tolist()


@pytest.mark.parametrize("path", ["packet", "plan"])
@pytest.mark.parametrize(("name", "values", "token", "header"), [
    ("temp_C", [37, 36.5, 38], "F", "C"),
    ("temp_C", [30, 31, 32], "f", "C"),
    ("temp", [37, 36.5, 38], "F", "none"),
    ("yield_C", [37, 36.5, 38], "C", "none"),
    ("temp", ["37 C", "36.5 C", "38 C"], "F", "none"),
    ("temp", ["37 C", "36.5 C", "38 kg"], "C", "none"),
    ("titer_g_L", [1, 2, 3], "mg/L", "g/L"),
    ("titer_g_L", [1, 2, 3], "mg_l", "g/L"),
    ("titer_g_L", [1, 2, 3], "kg", "g/L"),
    ("temp (F)", ["37 C", "36.5 C", "38 C"], "C", "F"),
    ("temp (K)", [310, 309, 312], "C", "K"),
])
def test_refuse_ungrounded_unit(path, name, values, token, header):
    with pytest.raises(ValueError) as error:
        _convert(path, name, values, token)
    message = str(error.value)
    assert name in message and repr(token) in message
    assert f"header unit {header}" in message
    assert "column header or in the cells" in message


@pytest.mark.parametrize("path", ["packet", "plan"])
@pytest.mark.parametrize(("name", "values", "token", "expected"), [
    ("temp_C", [37, 36.5, 38], "celsius", [37, 36.5, 38]),
    ("temp (°F)", [32, 50, 68], "F", [0, 10, 20]),
    ("temperature_F", [32, 50, 68], "f", [0, 10, 20]),
    ("titer_g_L", [1, 2, 3], "mg/mL", [1, 2, 3]),
    ("titer_mg_L", [1000, 2000, 3000], "mg/L", [1, 2, 3]),
    ("temp", ["32 F", "50 F", "68 F"], "F", [0, 10, 20]),
    ("temp_C", ["32 F", "10 C", 20], "C", [0, 10, 20]),
])
def test_grounded_units_and_explicit_cell_overrides(path, name, values, token, expected):
    assert _convert(path, name, values, token) == pytest.approx(expected)


def test_offline_header_and_cell_evidence():
    df = pd.DataFrame({"run_id": ["r1", "r2", "r3"], "temp": ["32 F", "50 F", "68 F"],
                       "titer_mg_L": [1000, 2000, 3000]})
    tables = {"runs": df}
    result = execute_harmonize_spec(tables, draft_harmonize_spec_offline(tables))
    assert result.frame[result.spec.primary_target].tolist() == pytest.approx([1, 2, 3])
    plan = offline_plan(df, target_column="titer_mg_L")
    temp = next(c for c in plan.columns if c.raw_name == "temp")
    assert apply_plan(df, plan).frame[temp.canonical_name].tolist() == pytest.approx([0, 10, 20])


def _wide(name, value, unit):
    df = pd.DataFrame({"run_id": ["r1", "r2", "r3"], "VCD_d0": [1, 2, 3], name: [3, 4, 5]})
    tables = {"runs": df}
    reply = {"created_by": "llm", "tables": [{
        "table_id": "runs", "kind": "timeseries", "join_key": "run_id",
        "unpivot_timepoints": True, "time_unit": "d",
        "columns": [
            {"raw_name": "run_id", "semantic_role": "run_id"},
            {"raw_name": "VCD_d0", "semantic_role": "kpp", "signal_kind": "vcd",
             "timepoint_value": 0, "timepoint_unit": "d"},
            {"raw_name": name, "semantic_role": "kpp", "signal_kind": "vcd",
             "timepoint_value": float(value), "timepoint_unit": unit},
        ],
    }]}
    return execute_harmonize_spec(tables, HarmonizeSpec.from_json(json.dumps(reply)))


@pytest.mark.parametrize(("name", "value", "unit", "parsed"), [
    ("VCD_d7", 5, "d", "7.0 d"),
    ("VCD_final", 5, "d", "none"),
    ("VCD_72h", 72, "d", "72.0 h"),
])
def test_wide_time_cannot_be_invented_or_relabelled(name, value, unit, parsed):
    with pytest.raises(ValueError) as error:
        _wide(name, value, unit)
    message = str(error.value)
    assert name in message and f"{value}.0 {unit}" in message and f"parsed {parsed}" in message


def test_wide_time_and_scale_come_from_each_source_header():
    assert _wide("VCD_d7", 7, "d").frame["duration_d"].tolist() == [7, 7, 7]
    assert _wide("VCD_72h", 72, "h").frame["duration_d"].tolist() == [3, 3, 3]
    df = pd.DataFrame({"run_id": ["r1", "r2", "r3"], "Titer_d0 (mg/L)": [1000, 2000, 3000],
                       "Titer_d7 (g/L)": [2, 3, 4]})
    tables = {"runs": df}
    result = execute_harmonize_spec(tables, draft_harmonize_spec_offline(tables))
    assert result.frame["harvest_titer_g_l"].tolist() == pytest.approx([2, 3, 4])
