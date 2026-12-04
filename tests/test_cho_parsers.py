"""Tests for European semicolon CSVs and Top-3 CHO instrument export parsers."""
from __future__ import annotations

import pytest

from kalos.ingest.cho_parsers import (
    detect_cho_instrument,
    parse_ambr_export,
    parse_cho_export,
    parse_dasgip_mfcs_export,
    parse_nova_vicell_export,
)
from kalos.ingest.packet import load_packet_bytes
from kalos.ingest.uploads import UploadRejected, parse_upload
from kalos.normalize.harmonize_llm import draft_harmonize_spec_offline
from kalos.normalize.harmonize_spec import execute_harmonize_spec


def test_semicolon_european_csv_dot_and_comma_decimals() -> None:
    dot_csv = (
        b"Vessel_ID;Temp_C;pH;Titer_g_L\n"
        b"001;37.0;7.10;2.45\n"
        b"002;36.5;7.05;2.80\n"
        b"003;37.2;7.15;<LOD\n"
    )
    parsed_dot = parse_upload(dot_csv, filename="eu_dot.csv")
    assert list(parsed_dot.df.columns) == ["Vessel_ID", "Temp_C", "pH", "Titer_g_L"]
    assert list(parsed_dot.df["Vessel_ID"]) == ["001", "002", "003"]
    assert parsed_dot.df["Temp_C"].tolist() == pytest.approx([37.0, 36.5, 37.2])
    assert parsed_dot.df["Titer_g_L"].iloc[2] == "<LOD"

    comma_csv = (
        b"Vessel_ID;Temp_C;pH;Titer_g_L\n"
        b"001;37,0;7,10;2,45\n"
        b"002;36,5;7,05;2,80\n"
        b"003;37,2;7,15;<LOD\n"
    )
    parsed_comma = parse_upload(comma_csv, filename="eu_comma.csv")
    assert list(parsed_comma.df["Vessel_ID"]) == ["001", "002", "003"]
    assert parsed_comma.df["Temp_C"].tolist() == pytest.approx([37.0, 36.5, 37.2])
    assert parsed_comma.df["pH"].tolist() == pytest.approx([7.10, 7.05, 7.15])
    assert float(parsed_comma.df["Titer_g_L"].iloc[0]) == pytest.approx(2.45)
    assert parsed_comma.df["Titer_g_L"].iloc[2] == "<LOD"


def test_semicolon_csv_with_merged_group_row_and_comma_with_quoted_semicolons() -> None:
    merged_eu = (
        b"Process;;Analytics;\n"
        b"Vessel_ID;Temp_C;pH;Titer_g_L\n"
        b"R1;37,0;7,1;2,5\n"
        b"R2;36,8;7,0;2,9\n"
    )
    parsed_merged = parse_upload(merged_eu, filename="merged_eu.csv")
    assert list(parsed_merged.df.columns) == ["Vessel_ID", "Temp_C", "pH", "Titer_g_L"]
    assert parsed_merged.df.attrs["kalos_header"]["header_row"] == 1
    assert parsed_merged.df["Temp_C"].tolist() == pytest.approx([37.0, 36.8])

    quoted_comma = (
        b'Vessel_ID,Note,Titer\n'
        b'R1,"step 1; pH=7.1; DO=40%; ok",2.5\n'
        b'R2,"step 2; pH=7.0; DO=35%; ok",3.1\n'
    )
    parsed_comma = parse_upload(quoted_comma, filename="notes.csv")
    assert list(parsed_comma.df.columns) == ["Vessel_ID", "Note", "Titer"]
    assert parsed_comma.df["Titer"].tolist() == pytest.approx([2.5, 3.1])


def test_ambr_15_250_multiheader_metadata_and_event_export() -> None:
    ambr_csv = (
        b"System,Ambr 250\n"
        b"Experiment Name,CHO_FedBatch_Screen\n"
        b"Culture Station,CS1\n"
        b"Vessel,Bioreactor,Time,pH,DO,Temp,Stirrer Speed,Feed Volume\n"
        b"-, -, h, pH, %, degC, rpm, mL\n"
        b"B01,BR01,0,7.10,45.0,37.0,300,0.0\n"
        b"B01,BR01,24,7.05,40.0,37.0,300,5.0\n"
        b"B01,BR01,48,7.00,42.0,33.5,320,5.0\n"
    )
    assert detect_cho_instrument(ambr_csv.decode("utf-8")) == "ambr"

    res = parse_ambr_export(ambr_csv, filename="ambr250_process.csv")
    assert res.instrument == "ambr"
    assert res.family == "ambr"
    assert res.metadata["System"] == "Ambr 250"
    assert res.metadata["Experiment Name"] == "CHO_FedBatch_Screen"
    assert "Time (h)" in res.df.columns
    assert "DO (%)" in res.df.columns
    assert "Temp (degC)" in res.df.columns
    assert "Feed Volume (mL)" in res.df.columns
    assert res.df["Time (h)"].tolist() == pytest.approx([0.0, 24.0, 48.0])
    assert res.df["Temp (degC)"].tolist() == pytest.approx([37.0, 37.0, 33.5])

    # Ambr event log with Vessel only in metadata header
    ambr_events = (
        b"System,Ambr 15\n"
        b"Vessel,AMBR-07\n"
        b"Time,Event,Volume\n"
        b"h,-,mL\n"
        b"0.0,Inoculation,0.0\n"
        b"72.0,Bolus Feed,0.45\n"
    )
    ev_res = parse_ambr_export(ambr_events, filename="ambr_events.csv")
    assert "Vessel_ID" in ev_res.df.columns
    assert list(ev_res.df["Vessel_ID"]) == ["AMBR-07", "AMBR-07"]
    assert ev_res.df["Volume (mL)"].tolist() == pytest.approx([0.0, 0.45])


def test_dasgip_and_mfcs_header_data_and_semicolon_exports() -> None:
    dasgip_csv = (
        b"[Header]\n"
        b"Version;2.0\n"
        b"Experiment;CHO_ScaleUp_2L\n"
        b"Unit;Unit 1\n"
        b"StartTime;01.11.2026 08:00:00\n"
        b"[Data]\n"
        b"Timestamp;Duration;Unit 1.pH1.PV;Unit 1.DO1.PV;Unit 1.T1.PV;Unit 1.FA1.PV\n"
        b"--;[h];[pH];[%];[degC];[mL]\n"
        b"01.11.2026 08:00:00;0,0;7,10;45,0;37,0;0,0\n"
        b"02.11.2026 08:00:00;24,0;7,02;38,5;37,0;12,5\n"
        b"03.11.2026 08:00:00;48,0;6,98;41,0;33,0;25,0\n"
    )
    assert detect_cho_instrument(dasgip_csv.decode("utf-8")) == "dasgip_mfcs"

    res = parse_dasgip_mfcs_export(dasgip_csv, filename="dasgip_unit1.csv")
    assert res.instrument == "dasgip_mfcs"
    assert res.metadata["Unit"] == "Unit 1"
    assert res.metadata["Experiment"] == "CHO_ScaleUp_2L"
    assert "Run_ID" in res.df.columns
    assert list(res.df["Run_ID"]) == ["Unit 1", "Unit 1", "Unit 1"]
    assert "Duration (h)" in res.df.columns
    assert res.df["Duration (h)"].tolist() == pytest.approx([0.0, 24.0, 48.0])
    assert res.df["Unit 1.T1.PV (degC)"].tolist() == pytest.approx([37.0, 37.0, 33.0])
    assert res.df["Timestamp"].iloc[0] == "2026-11-01T08:00:00"

    # MFCS historian tag export without [Header]/[Data] markers
    mfcs_csv = (
        b"Batch;Time;R1.pH.PV;R1.DO.PV;R1.Temp.PV\n"
        b"B01;0;7,1;40,0;37,0\n"
        b"B01;24;7,0;39,0;37,0\n"
    )
    assert detect_cho_instrument(mfcs_csv.decode("utf-8")) == "dasgip_mfcs"
    mfcs_res = parse_dasgip_mfcs_export(mfcs_csv, filename="mfcs_hist.csv")
    assert list(mfcs_res.df["Batch"]) == ["B01", "B01"]
    assert mfcs_res.df["R1.Temp.PV"].tolist() == pytest.approx([37.0, 37.0])


def test_nova_flex2_and_vicell_blu_sample_logs() -> None:
    nova_csv = (
        b"Instrument,BioProfile FLEX2\n"
        b"Export Date,2026-11-05\n"
        b"Sample ID,Gluc,Lac,NH4+,Osm,VCD,Viability,Titer\n"
        b"-,g/L,g/L,mmol/L,mOsm/kg,10^6 cells/mL,%,mg/L\n"
        b"BR01_D00,4.5,0.2,1.1,305,0.5,98.0,<LOD\n"
        b"BR01_D04,3.2,1.8,2.4,320,8.5,94.0,1200\n"
        b"BR01_D07,2.8,0.9,3.1,335,11.2,89.0,3400\n"
        b"BR02_D00,4.4,0.3,1.0,304,0.5,97.5,BLQ\n"
        b"Average,3.7,0.8,1.9,316,5.2,94.6,2300\n"
    )
    assert detect_cho_instrument(nova_csv.decode("utf-8")) == "nova_flex2"
    nova_res = parse_nova_vicell_export(nova_csv, filename="flex2_samples.csv")
    assert nova_res.instrument == "nova_flex2"
    assert len(nova_res.df) == 4  # trailing Average row dropped
    assert any("trailing summary/blank row" in w and "[4]" in w for w in nova_res.warnings)
    assert list(nova_res.df["Run_ID"]) == ["BR01", "BR01", "BR01", "BR02"]
    assert nova_res.df["Sample_Day (d)"].tolist() == pytest.approx([0.0, 4.0, 7.0, 0.0])
    assert nova_res.df["Titer (mg/L)"].iloc[0] == "<LOD"
    assert nova_res.df["Titer (mg/L)"].iloc[3] == "BLQ"
    assert float(nova_res.df["Titer (mg/L)"].iloc[2]) == pytest.approx(3400.0)

    # Non-trailing row named "Mean" in the middle of real samples is NOT dropped,
    # whereas a trailing Mean + StdDev block IS dropped with explicit row warnings.
    nova_mid_summary = (
        b"Instrument,BioProfile FLEX2\n"
        b"Sample ID,Gluc,Lac,VCD,Viability\n"
        b"BR01_D00,4.5,0.2,0.5,98.0\n"
        b"Mean,4.1,0.5,3.5,96.0\n"
        b"BR02_D00,4.4,0.3,0.6,97.5\n"
        b"Average,4.3,0.3,1.5,97.2\n"
        b"StdDev,0.2,0.1,1.7,1.0\n"
    )
    mid_res = parse_nova_vicell_export(nova_mid_summary, filename="flex2_mid.csv")
    assert len(mid_res.df) == 3
    assert "Mean" in list(mid_res.df["Sample ID"])
    assert any("[3, 4]" in w and "Average" in w and "StdDev" in w for w in mid_res.warnings)

    vicell_csv = (
        b"Vi-CELL BLU\n"
        b"Software Version,1.3\n"
        b"Sample ID,Analysis date/time,Viable cells/mL (x10^6),Viability (%),Average diameter (microns)\n"
        b"BR01_D03,2026-11-01 09:00:00,3.8,95.2,14.8\n"
        b"BR02_D03,2026-11-01 09:05:00,4.1,96.0,14.5\n"
    )
    assert detect_cho_instrument(vicell_csv.decode("utf-8")) == "vicell_blu"
    vc_res = parse_nova_vicell_export(vicell_csv, filename="vicell_run.csv")
    assert vc_res.instrument == "vicell_blu"
    assert list(vc_res.df["Run_ID"]) == ["BR01", "BR02"]
    assert vc_res.df["Sample_Day (d)"].tolist() == pytest.approx([3.0, 3.0])
    assert vc_res.df["Viable cells/mL (x10^6)"].tolist() == pytest.approx([3.8, 4.1])


def test_generic_csv_not_misclassified_and_allotrope_json_still_rejected() -> None:
    generic = (
        "Vessel_ID,Clone,Feed_Rate_mL_h,Titer_g_L\n"
        "R1,CLN-A,0.40,2.5\n"
        "R2,CLN-B,0.50,3.1\n"
    )
    assert detect_cho_instrument(generic, filename="runs.csv") is None
    assert parse_cho_export(generic, filename="runs.csv") is None

    with pytest.raises(UploadRejected) as exc_info:
        load_packet_bytes({"allotrope.json": b'{"$asm.manifest": "http://purl.allotrope.org"}'})
    assert exc_info.value.code == "unsupported_file_type"


def test_end_to_end_cho_packet_harmonization() -> None:
    files = {
        "run_metadata.csv": (
            b"Vessel_ID;Clone;Working_Vol_L;Temp_Setpoint\n"
            b"BR01;CLN-A;0.25;37,0\n"
            b"BR02;CLN-B;0.25;33,5\n"
        ),
        "dasgip_online.csv": (
            b"[Header]\n"
            b"Experiment;CHO_MultiInstrument\n"
            b"[Data]\n"
            b"Vessel_ID;Duration;pH.PV;DO.PV\n"
            b"-;[h];[pH];[%]\n"
            b"BR01;0;7,10;45,0\n"
            b"BR01;72;7,00;35,0\n"
            b"BR02;0;7,15;48,0\n"
            b"BR02;72;7,05;42,0\n"
        ),
        "nova_samples.csv": (
            b"Instrument,BioProfile FLEX2\n"
            b"Sample ID,Gluc,Lac,VCD,Viability,Titer\n"
            b"-,g/L,g/L,10^6 cells/mL,%,mg/L\n"
            b"BR01_D00,4.5,0.2,0.5,98.0,100\n"
            b"BR01_D03,3.0,1.5,6.5,93.0,2200\n"
            b"BR02_D00,4.5,0.2,0.5,98.0,120\n"
            b"BR02_D03,3.5,1.1,5.2,95.0,1900\n"
        ),
    }
    pkt = load_packet_bytes(files)
    assert pkt.detected_instruments["dasgip_online"] == "dasgip_mfcs"
    assert pkt.detected_instruments["nova_samples"] == "nova_flex2"

    spec = draft_harmonize_spec_offline(pkt.tables)
    res = execute_harmonize_spec(pkt.tables, spec, source_hashes=pkt.source_hashes)
    assert len(res.frame) == 2
    assert set(res.frame["run_id"]) == {"BR01", "BR02"}
    assert "ph_mean" in res.frame.columns
    assert "do_mean_pct" in res.frame.columns
    assert "harvest_titer_g_l" in res.frame.columns
    # BR01 titer 2200 mg/L -> 2.2 g/L; BR02 titer 1900 mg/L -> 1.9 g/L
    r1 = res.frame.loc[res.frame["run_id"] == "BR01"].iloc[0]
    assert r1["harvest_titer_g_l"] == pytest.approx(2.2)


def test_parse_upload_wires_cho_parsers_and_carries_warnings() -> None:
    dasgip_upload = (
        b"[Header]\n"
        b"Experiment;CHO_SingleUpload\n"
        b"Unit;BR-09\n"
        b"[Data]\n"
        b"Duration;pH.PV;DO.PV;VCD\n"
        b"[h];[pH];[%];[1e6 cells/mL]\n"
        b"0;7,10;45,0;0,5\n"
        b"24;7,05;40,0;2,5\n"
        b"48;7,00;42,0;6,0\n"
    )
    parsed = parse_upload(dasgip_upload, filename="dasgip_export.csv")
    assert parsed.instrument == "dasgip_mfcs"
    assert list(parsed.df["Run_ID"]) == ["BR-09", "BR-09", "BR-09"]
    assert "Duration (h)" in parsed.df.columns
    assert parsed.df["Duration (h)"].tolist() == pytest.approx([0.0, 24.0, 48.0])
    assert parsed.warnings
    assert parsed.context()["upload_warnings"] == parsed.warnings
    assert parsed.df.attrs["kalos_upload_warnings"] == parsed.warnings



def test_generic_upload_with_metabolite_columns_is_not_reshaped() -> None:
    """A plain feed sheet that only *looks* like a Nova table (sample IDs plus glucose/lactate)
    must parse as a generic CSV: same columns, no synthetic Run_ID/Day, no instrument."""
    generic = (
        b"Sample ID,Glucose,Lactate,pH,Titer\n"
        b"BR01_D04,5.1,1.2,7.0,0.8\n"
        b"BR02_D04,4.8,1.5,6.9,0.9\n"
    )
    parsed = parse_upload(generic, filename="feeds.csv")
    assert parsed.instrument is None
    assert list(parsed.df.columns) == ["Sample ID", "Glucose", "Lactate", "pH", "Titer"]
    assert parsed.df["Sample ID"].tolist() == ["BR01_D04", "BR02_D04"]


def test_cells_beyond_header_width_are_reported_with_location() -> None:
    dasgip_upload = (
        b"[Header]\n"
        b"Unit;BR-09\n"
        b"[Data]\n"
        b"Duration;pH.PV\n"
        b"0;7,10\n"
        b"24;7,05;99\n"
    )
    parsed = parse_upload(dasgip_upload, filename="dasgip_export.csv")
    assert parsed.instrument == "dasgip_mfcs"
    assert any("1 data row(s)" in w and "columns 3-3" in w and "data rows 2" in w for w in parsed.warnings)


def test_cells_beyond_header_width_give_one_bounded_warning() -> None:
    body = "".join(f"{h};7,0;tag{h}\n" for h in range(500))
    upload = ("[Header]\nUnit;BR-09\n[Data]\nDuration;pH.PV\n" + body).encode()
    parsed = parse_upload(upload, filename="dasgip_export.csv")
    extra = [w for w in parsed.warnings if "beyond the 2 header columns" in w]
    assert len(extra) == 1
    assert extra[0].startswith("500 data row(s)")
    assert extra[0].endswith("data rows 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...")


@pytest.mark.parametrize("header", ["Vi-CELL VCD", "BioProfile Glucose", "Culture Station", "DASGIP pH"])
def test_generic_upload_with_vendor_named_column_is_not_reshaped(header: str) -> None:
    """A vendor name in a column header is not an export marker: the generic sheet keeps
    its columns and rows (no synthetic Run_ID / Sample_Day, no instrument)."""
    upload = f"Sample ID,{header},Titer\nBR01_D04,5.1,0.8\nBR02_D04,4.9,0.7\n".encode()
    parsed = parse_upload(upload, filename="feeds.csv")
    assert parsed.instrument is None
    assert list(parsed.df.columns) == ["Sample ID", header, "Titer"]
    assert parsed.df["Sample ID"].tolist() == ["BR01_D04", "BR02_D04"]
