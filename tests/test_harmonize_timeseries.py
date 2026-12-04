"""Unit tests for `kalos.normalize.timeseries`."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from kalos.normalize.timeseries import (
    SignalMapping,
    extract_timeseries_features,
    is_censored_token,
    is_null_token,
    parse_bioprocess_value,
)


def test_exact_ivcd_qp_sty_and_time_units() -> None:
    # Linear VCD ramp: 1.0 -> 5.0 over 2 days (48 h) => trapezoid IVCD = 0.5 * (1 + 5) * 2 = 6.0
    # Final titer = 1.2 g/L => STY = 1.2 / 2 = 0.6 g/L/day; qP = 1000 * 1.2 / 6.0 = 200.0 pg/cell/day
    df_hours = pd.DataFrame(
        {
            "Vessel_ID": ["R1", "R1", "R1"],
            "Time_h": [48, 0, 24],  # deliberately unsorted
            "VCD": [5.0, 1.0, 3.0],
            "Titer_mg_L": [1200.0, 100.0, 500.0],
            "Viab": [82.0, 98.0, 92.0],
        }
    )
    res = extract_timeseries_features(
        df_hours,
        run_id_column="Vessel_ID",
        time_column="Time_h",
        time_unit="h",
        signals=[
            SignalMapping("VCD", "vcd"),
            SignalMapping("Titer_mg_L", "titer", unit_token="mg/L", to_base=True),
            SignalMapping("Viab", "viability"),
        ],
    )
    row = res.frame.iloc[0]
    assert row["run_id"] == "R1"
    assert row["n_timepoints"] == 3
    assert row["duration_d"] == pytest.approx(2.0)
    assert row["peak_vcd_e6_ml"] == pytest.approx(5.0)
    assert row["final_vcd_e6_ml"] == pytest.approx(5.0)
    assert row["day_of_peak_vcd_d"] == pytest.approx(2.0)
    assert row["ivcd_e6_cell_days_ml"] == pytest.approx(6.0)
    assert row["harvest_titer_g_l"] == pytest.approx(1.2)
    assert row["sty_g_l_day"] == pytest.approx(0.6)
    assert row["qp_pg_cell_day"] == pytest.approx(200.0)
    assert row["harvest_viability_pct"] == pytest.approx(82.0)
    assert row["days_above_viab_threshold_d"] == pytest.approx(2.0)


def test_lactate_shift_temp_shift_and_do_excursion() -> None:
    df = pd.DataFrame(
        {
            "run": ["A", "A", "A", "A", "B", "B", "B", "B"],
            "day": [0, 4, 8, 12, 0, 4, 8, 12],
            "Lac": [0.2, 2.5, 1.4, 0.8, 0.3, 1.8, 2.2, 2.6],
            "Temp_F": [98.6, 98.6, 91.4, 91.4, 98.6, 98.6, 98.6, 98.6],
            "DO": [40.0, 15.0, 35.0, 45.0, 40.0, 42.0, 38.0, 41.0],
            "Feed": [0.0, 5.0, 5.0, 2.0, 0.0, 4.0, 4.0, 4.0],
        }
    )
    res = extract_timeseries_features(
        df,
        run_id_column="run",
        time_column="day",
        time_unit="d",
        signals=[
            SignalMapping("Lac", "lactate"),
            SignalMapping("Temp_F", "temperature", unit_token="F", to_base=True),
            SignalMapping("DO", "do"),
            SignalMapping("Feed", "feed", feed_mode="bolus"),
        ],
    )
    a = res.frame.loc[res.frame["run_id"] == "A"].iloc[0]
    b = res.frame.loc[res.frame["run_id"] == "B"].iloc[0]
    assert a["lactate_shift_detected"] == 1.0
    assert a["day_of_peak_lactate_d"] == pytest.approx(4.0)
    assert b["lactate_shift_detected"] == 0.0
    assert a["temp_initial_c"] == pytest.approx(37.0)
    assert a["temp_final_c"] == pytest.approx(33.0)
    assert a["temp_shift_day_d"] == pytest.approx(8.0)
    assert math.isnan(b["temp_shift_day_d"])
    assert a["do_frac_below_low"] == pytest.approx(0.25)
    assert a["cumulative_feed"] == pytest.approx(12.0)


def test_censored_and_iso_timestamps_no_silent_imputation() -> None:
    df = pd.DataFrame(
        {
            "Vessel": ["R1", "R1", "R2", "R2"],
            "TS": [
                "2026-11-01T00:00:00Z",
                "2026-11-03T00:00:00Z",
                "2026-11-01T00:00:00Z",
                "2026-11-03T00:00:00Z",
            ],
            "VCD": ["1.0e6 cells/mL", "5.0e6 cells/mL", "1.0e6 cells/mL", "<LOD"],
            "Titer": [0.5, "<LOD", 0.4, 1.0],
        }
    )
    assert is_censored_token("<LOD")
    assert is_censored_token("BLQ")
    res = extract_timeseries_features(
        df,
        run_id_column="Vessel",
        time_column="TS",
        time_unit="iso",
        signals=[
            SignalMapping("VCD", "vcd", unit_token="cells/mL", to_base=True),
            SignalMapping("Titer", "titer"),
        ],
    )
    r1 = res.frame.loc[res.frame["run_id"] == "R1"].iloc[0]
    r2 = res.frame.loc[res.frame["run_id"] == "R2"].iloc[0]
    assert r1["duration_d"] == pytest.approx(2.0)
    assert r1["ivcd_e6_cell_days_ml"] == pytest.approx(6.0)
    assert r2["duration_d"] == pytest.approx(2.0)
    # R1 harvest titer was censored at final timepoint -> must stay NaN (not imputed from day 0)
    assert math.isnan(r1["harvest_titer_g_l"])
    assert math.isnan(r1["qp_pg_cell_day"])
    # R2 had only 1 valid VCD point -> IVCD must stay NaN
    assert math.isnan(r2["ivcd_e6_cell_days_ml"])
    assert r2["harvest_titer_g_l"] == pytest.approx(1.0)
    assert len(res.censored_cells) == 2
    # Byte-identical repeatability
    res2 = extract_timeseries_features(
        df,
        run_id_column="Vessel",
        time_column="TS",
        time_unit="iso",
        signals=[
            SignalMapping("VCD", "vcd", unit_token="cells/mL", to_base=True),
            SignalMapping("Titer", "titer"),
        ],
    )
    pd.testing.assert_frame_equal(res.frame, res2.frame)


def test_single_point_and_empty_timeseries() -> None:
    empty = pd.DataFrame(columns=["run", "t", "vcd"])
    res_empty = extract_timeseries_features(
        empty,
        run_id_column="run",
        time_column="t",
        time_unit="min",
        signals=[SignalMapping("vcd", "vcd")],
    )
    assert res_empty.frame.empty

    single = pd.DataFrame({"run": ["S1"], "t": [60.0], "vcd": [2.0]})
    res_single = extract_timeseries_features(
        single,
        run_id_column="run",
        time_column="t",
        time_unit="min",
        signals=[SignalMapping("vcd", "vcd")],
    )
    assert res_single.frame.iloc[0]["duration_d"] == pytest.approx(0.0)
    assert math.isnan(res_single.frame.iloc[0]["ivcd_e6_cell_days_ml"])


def test_unrecognized_units_dates_nat_and_cell_unit_override() -> None:
    assert parse_bioprocess_value("5L") == (None, None)
    assert parse_bioprocess_value("500L") == (None, None)
    assert parse_bioprocess_value("2026-11-01") == (None, None)
    assert parse_bioprocess_value("1A") == (None, None)
    assert parse_bioprocess_value("1.5e7 cells/mL") == (1.5e7, "cells/mL")
    assert is_null_token(pd.NaT)

    # Cell unit ("mg/L") must take precedence over column header unit ("g/L")
    df = pd.DataFrame(
        {
            "Vessel": ["R1", "R1"],
            "Day": [0.0, 2.0],
            "Titer": ["1000 mg/L", "500 mg/L"],
        }
    )
    res = extract_timeseries_features(
        df,
        run_id_column="Vessel",
        time_column="Day",
        time_unit="d",
        signals=[SignalMapping("Titer", "titer", unit_token="g/L", to_base=True)],
    )
    assert res.frame.iloc[0]["harvest_titer_g_l"] == pytest.approx(0.5)
    assert res.frame.iloc[0]["max_titer_g_l"] == pytest.approx(1.0)


def _feed_total(values: list[float], feed_mode: str = "auto") -> float:
    df = pd.DataFrame({"run": ["A"] * len(values), "day": list(range(len(values))), "Feed_mL": values})
    res = extract_timeseries_features(
        df, run_id_column="run", time_column="day", time_unit="d",
        signals=[SignalMapping("Feed_mL", "feed", feed_mode=feed_mode)],  # type: ignore[arg-type]
    )
    return float(res.frame.iloc[0]["cumulative_feed"])


@pytest.mark.parametrize("values", [[5.0, 10.0], [0.0, 50.0, 100.0, 0.0, 40.0]])
def test_unhinted_totalizer_shaped_feed_is_refused_in_auto_mode(values: list[float]) -> None:
    # [5, 10] is 15 as boluses or 5 as a totalizer; [0, 50, 100, 0, 40] is 190 or 140 (reset).
    with pytest.raises(ValueError, match="ambiguous feed trajectory"):
        _feed_total(values)
    assert _feed_total([0.0, 50.0, 100.0, 0.0, 40.0], "cumulative") == pytest.approx(140.0)
    assert _feed_total([0.0, 50.0, 100.0, 0.0, 40.0], "bolus") == pytest.approx(190.0)


def test_auto_feed_mode_keeps_series_whose_readings_agree() -> None:
    # Alternating bolus days total 20 under both readings, so nothing is ambiguous.
    assert _feed_total([0.0, 10.0, 0.0, 10.0]) == pytest.approx(20.0)
