"""Deterministic bioreactor time-series feature extraction and bioprocess unit helpers.

Converts longitudinal bioreactor trajectories (e.g., Ambr, DASGIP, BioLector,
offline Vi-CELL / Nova / HPLC exports) into run-level process summaries
(IVCD, qP, STY, lactate shift, temperature shift, DO/pH excursions,
cumulative feed) without silent imputation or torch dependencies.
"""
from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np
import pandas as pd

from . import units

TimeUnit = Literal["h", "d", "min", "iso"]
SignalKind = Literal[
    "vcd",
    "viability",
    "titer",
    "glucose",
    "lactate",
    "ammonia",
    "ph",
    "do",
    "pco2",
    "osmolality",
    "temperature",
    "feed",
]

VALID_TIME_UNITS: tuple[TimeUnit, ...] = ("h", "d", "min", "iso")
VALID_SIGNAL_KINDS: tuple[SignalKind, ...] = (
    "vcd",
    "viability",
    "titer",
    "glucose",
    "lactate",
    "ammonia",
    "ph",
    "do",
    "pco2",
    "osmolality",
    "temperature",
    "feed",
)

_NULL_TOKENS = frozenset({"", "n/a", "na", "n.a.", "nan", "null", "none", "-", "--", "?", "#n/a"})
_CENSORED_PREFIX_RE = re.compile(r"^\s*(?:<=?|>=?|\u2264|\u2265)")
_CENSORED_WORDS = frozenset({"lod", "loq", "bloq", "bql", "bdl", "blq"})
_STRICT_NUMBER_RE = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
_VALUE_UNIT_SCI_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*(.+?)\s*$"
)
_MICRO_RE = re.compile(r"[\u00b5\u03bc]")
_EPOCH_UTC = pd.Timestamp("1970-01-01", tz="UTC")
_ONE_DAY = pd.Timedelta(days=1)


class _BioUnitDef(NamedTuple):
    to_base: Callable[[float], float]
    suffix: str


# Unambiguous bioprocess-specific units kept separate from `units._UNIT_TABLE`
# so bare `"L"` / `"mL"` vessel-label exclusions in `units.py` stay untouched.
_BIOPROCESS_UNITS: dict[str, _BioUnitDef] = {
    "mg/l": _BioUnitDef(lambda v: v / 1000.0, "_g_l"),
    "ug/ml": _BioUnitDef(lambda v: v / 1000.0, "_g_l"),
    "ug/l": _BioUnitDef(lambda v: v / 1_000_000.0, "_g_l"),
    "cells/ml": _BioUnitDef(lambda v: v / 1_000_000.0, "_e6_ml"),
    "1e6 cells/ml": _BioUnitDef(lambda v: v, "_e6_ml"),
    "e6 cells/ml": _BioUnitDef(lambda v: v, "_e6_ml"),
    "10^6 cells/ml": _BioUnitDef(lambda v: v, "_e6_ml"),
    "mm": _BioUnitDef(lambda v: v, "_mm"),
    "mmol/l": _BioUnitDef(lambda v: v, "_mm"),
    "mosm/kg": _BioUnitDef(lambda v: v, "_mosm_kg"),
    "mosm": _BioUnitDef(lambda v: v, "_mosm_kg"),
    "mmhg": _BioUnitDef(lambda v: v, "_mmhg"),
    "ppm": _BioUnitDef(lambda v: v, "_ppm"),
    "pg/cell/day": _BioUnitDef(lambda v: v, "_pg_cell_day"),
    "pg/cell/d": _BioUnitDef(lambda v: v, "_pg_cell_day"),
    "g/l/day": _BioUnitDef(lambda v: v, "_g_l_day"),
    "g/l/d": _BioUnitDef(lambda v: v, "_g_l_day"),
    "degc": _BioUnitDef(lambda v: v, "_c"),
    "degf": _BioUnitDef(lambda v: (v - 32.0) * 5.0 / 9.0, "_c"),
    "\u00b0c": _BioUnitDef(lambda v: v, "_c"),
    "\u00b0f": _BioUnitDef(lambda v: (v - 32.0) * 5.0 / 9.0, "_c"),
    "percent": _BioUnitDef(lambda v: v, "_pct"),
}


def _norm_token(token: str) -> str:
    return " ".join(_MICRO_RE.sub("u", token).strip().lower().split())


def is_censored_token(value: object) -> bool:
    """Return True iff `value` represents a detection-limit or range-censored token."""
    if value is None or isinstance(value, (bool, int, float, np.integer, np.floating)):
        return False
    text = str(value).strip()
    if not text:
        return False
    low = text.lower()
    if low in _NULL_TOKENS:
        return False
    return bool(_CENSORED_PREFIX_RE.match(text)) or low in _CENSORED_WORDS


def is_null_token(value: object) -> bool:
    """Return True iff `value` is NaN, None, pd.NA, pd.NaT, blank, or a null token."""
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, (float, np.floating)):
        return bool(math.isnan(float(value)))
    if isinstance(value, (bool, int, np.integer)):
        return False
    return str(value).strip().lower() in _NULL_TOKENS


def parse_strict_number(value: object) -> float | None:
    """Parse a finite plain number strictly; return None for blanks, censored, or text."""
    if value is None or value is pd.NA or value is pd.NaT or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        return out if math.isfinite(out) else None
    text = str(value).strip()
    if not _STRICT_NUMBER_RE.fullmatch(text):
        return None
    out = float(text)
    return out if math.isfinite(out) else None


def parse_bioprocess_value(raw: object) -> tuple[float | None, str | None]:
    """Parse `(value, unit_token)` from a cell, rejecting unrecognized unit tokens."""
    if raw is None or raw is pd.NA or raw is pd.NaT or isinstance(raw, bool):
        return None, None
    if isinstance(raw, (int, float, np.integer, np.floating)):
        v = float(raw)
        return (v, None) if math.isfinite(v) else (None, None)
    text = str(raw).strip()
    if not text or text.lower() in _NULL_TOKENS or is_censored_token(text):
        return None, None
    plain = parse_strict_number(text)
    if plain is not None:
        return plain, None
    match = _VALUE_UNIT_SCI_RE.match(text)
    if not match:
        return None, None
    try:
        num = float(match.group(1))
    except ValueError:
        return None, None
    if not math.isfinite(num):
        return None, None
    unit_tok = match.group(2).strip()
    if not is_known_bioprocess_unit(unit_tok):
        return None, None
    return num, unit_tok


def is_known_bioprocess_unit(unit_token: str | None) -> bool:
    """Whether `unit_token` is recognized by either `units.py` or `_BIOPROCESS_UNITS`."""
    if not unit_token:
        return False
    return units.is_known_unit(unit_token) or _norm_token(unit_token) in _BIOPROCESS_UNITS


def canonical_bioprocess_suffix(unit_token: str | None) -> str:
    """Canonical column suffix for `unit_token`, delegating to `units.py` first."""
    if not unit_token:
        return ""
    if units.is_known_unit(unit_token):
        return units.canonical_suffix(unit_token)
    entry = _BIOPROCESS_UNITS.get(_norm_token(unit_token))
    return entry.suffix if entry is not None else ""


def convert_bioprocess_value(value: float, unit_token: str | None) -> tuple[float, str]:
    """Convert `value` from `unit_token` to canonical base units."""
    if not unit_token:
        return float(value), ""
    if units.is_known_unit(unit_token):
        return units.convert(float(value), unit_token)
    entry = _BIOPROCESS_UNITS.get(_norm_token(unit_token))
    if entry is None:
        return float(value), ""
    return float(entry.to_base(float(value))), entry.suffix


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    fn = getattr(np, "trapezoid", None)
    if fn is not None:
        return float(fn(y, x))
    return float(np.trapz(y, x))  # type: ignore[attr-defined]


@dataclass(frozen=True)
class SignalMapping:
    """Mapping of one raw time-series column to a bioprocess signal kind."""

    raw_name: str
    signal_kind: SignalKind
    unit_token: str | None = None
    to_base: bool = False


@dataclass
class RunTimeseriesProvenance:
    """Audit summary for a single run's extracted time-series features."""

    run_id: str
    n_rows: int
    t_start_d: float | None
    t_end_d: float | None
    duration_d: float | None
    signal_counts: dict[str, dict[str, int]]
    censored_events: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TimeseriesExtractionResult:
    """Extracted run-level feature table plus full per-run audit provenance."""

    frame: pd.DataFrame
    provenance: list[RunTimeseriesProvenance]
    censored_cells: list[dict[str, Any]]
    warnings: list[str]


def _parse_times_to_days(series: pd.Series, time_unit: TimeUnit) -> np.ndarray:
    """Parse a raw time column to numeric days (`NaN` where unparseable)."""
    if time_unit == "iso":
        parsed = pd.to_datetime(series, errors="coerce", utc=True)
        return ((parsed - _EPOCH_UTC) / _ONE_DAY).to_numpy(dtype=float)
    scale = {"d": 1.0, "h": 1.0 / 24.0, "min": 1.0 / 1440.0}.get(time_unit)
    if scale is None:
        raise ValueError(f"unsupported time_unit {time_unit!r}")
    out = np.full(len(series), np.nan, dtype=float)
    for idx, raw in enumerate(series.tolist()):
        num, cell_unit = parse_bioprocess_value(raw)
        if num is None:
            continue
        if cell_unit is not None and units.is_known_unit(cell_unit):
            base_h, suffix = units.convert(num, cell_unit)
            if suffix == "_h":
                out[idx] = base_h / 24.0
                continue
        out[idx] = num * scale
    return out


def _parse_signal_series(
    series: pd.Series,
    mapping: SignalMapping,
    run_ids: Sequence[str],
    time_days: np.ndarray,
    run_t0: Mapping[str, float],
) -> tuple[np.ndarray, list[dict[str, Any]], set[int], dict[str, dict[str, int]]]:
    """Parse one signal column into float array, censored records, row indices, and counts."""
    n = len(series)
    values = np.full(n, np.nan, dtype=float)
    censored: list[dict[str, Any]] = []
    censored_indices: set[int] = set()
    counts: dict[str, dict[str, int]] = {}
    for idx, (rid, raw, t_d) in enumerate(zip(run_ids, series.tolist(), time_days, strict=True)):
        c = counts.setdefault(
            rid, {"numeric": 0, "censored": 0, "missing": 0, "non_numeric": 0}
        )
        if is_null_token(raw):
            c["missing"] += 1
            continue
        if is_censored_token(raw):
            c["censored"] += 1
            censored_indices.add(idx)
            rel_t = None if not math.isfinite(float(t_d)) else float(t_d) - run_t0.get(rid, 0.0)
            censored.append(
                {
                    "run_id": rid,
                    "column": mapping.raw_name,
                    "signal_kind": mapping.signal_kind,
                    "time_d": rel_t,
                    "raw_value": str(raw).strip(),
                }
            )
            continue
        num, cell_unit = parse_bioprocess_value(raw)
        if num is None:
            c["non_numeric"] += 1
            continue
        if mapping.to_base:
            tok = cell_unit if is_known_bioprocess_unit(cell_unit) else mapping.unit_token
            num, _ = convert_bioprocess_value(num, tok)
        values[idx] = float(num)
        c["numeric"] += 1
    return values, censored, censored_indices, counts


def _time_above_threshold_days(t: np.ndarray, v: np.ndarray, threshold: float) -> float:
    """Piecewise-linear elapsed time in days where `v(t) >= threshold`."""
    if len(t) < 2:
        return math.nan
    total = 0.0
    for i in range(len(t) - 1):
        dt = float(t[i + 1] - t[i])
        if dt <= 0.0:
            continue
        v0, v1 = float(v[i]), float(v[i + 1])
        above0, above1 = v0 >= threshold, v1 >= threshold
        if above0 and above1:
            total += dt
        elif above0 != above1:
            frac = min(1.0, max(0.0, (threshold - v0) / (v1 - v0)))
            total += dt * (frac if above0 else 1.0 - frac)
    return total


def extract_timeseries_features(
    df: pd.DataFrame,
    *,
    run_id_column: str,
    time_column: str,
    time_unit: TimeUnit,
    signals: Sequence[SignalMapping],
    viability_threshold_pct: float = 80.0,
    do_low_threshold_pct: float = 20.0,
    temp_shift_delta_c: float = 1.0,
) -> TimeseriesExtractionResult:
    """Extract deterministic run-level bioprocess features from a time-series dataframe."""
    if run_id_column not in df.columns:
        raise KeyError(f"missing run_id column {run_id_column!r}")
    if time_column not in df.columns:
        raise KeyError(f"missing time column {time_column!r}")
    if time_unit not in VALID_TIME_UNITS:
        raise ValueError(f"invalid time_unit {time_unit!r}")

    for sig in signals:
        if sig.signal_kind not in VALID_SIGNAL_KINDS:
            raise ValueError(f"invalid signal_kind {sig.signal_kind!r}")
        if sig.raw_name not in df.columns:
            raise KeyError(f"missing signal column {sig.raw_name!r}")

    seen_kinds = [s.signal_kind for s in signals]
    if len(set(seen_kinds)) != len(seen_kinds):
        raise ValueError("duplicate signal_kind mappings in time-series extraction")

    if len(df) == 0:
        return TimeseriesExtractionResult(
            frame=pd.DataFrame(columns=["run_id", "n_timepoints", "duration_d"]),
            provenance=[],
            censored_cells=[],
            warnings=["time-series table has 0 rows"],
        )

    raw_ids = ["" if is_null_token(v) else str(v).strip() for v in df[run_id_column].tolist()]
    valid_id_mask = np.array([rid != "" for rid in raw_ids], dtype=bool)
    warnings: list[str] = []
    if not valid_id_mask.all():
        warnings.append(f"dropped {int((~valid_id_mask).sum())} time-series row(s) with blank run_id")

    work = df.loc[valid_id_mask].reset_index(drop=True)
    run_ids = [rid for rid, keep in zip(raw_ids, valid_id_mask, strict=True) if keep]
    time_days_all = _parse_times_to_days(work[time_column], time_unit)

    ordered_runs = list(dict.fromkeys(run_ids))
    run_to_indices: dict[str, list[int]] = {rid: [] for rid in ordered_runs}
    for idx, rid in enumerate(run_ids):
        run_to_indices[rid].append(idx)

    run_t0: dict[str, float] = {}
    if time_unit == "iso":
        for rid, idxs_list in run_to_indices.items():
            t_vals = time_days_all[np.array(idxs_list, dtype=int)]
            fin = t_vals[np.isfinite(t_vals)]
            if len(fin) > 0:
                run_t0[rid] = float(np.min(fin))

    parsed_signals: dict[SignalKind, np.ndarray] = {}
    signal_censored_indices: dict[SignalKind, set[int]] = {}
    signal_counts: dict[SignalKind, dict[str, dict[str, int]]] = {}
    all_censored: list[dict[str, Any]] = []
    censored_by_run: dict[str, list[dict[str, Any]]] = {}

    for sig in signals:
        vals, cens, cens_idxs, cnts = _parse_signal_series(
            work[sig.raw_name], sig, run_ids, time_days_all, run_t0
        )
        parsed_signals[sig.signal_kind] = vals
        signal_censored_indices[sig.signal_kind] = cens_idxs
        signal_counts[sig.signal_kind] = cnts
        all_censored.extend(cens)
        for item in cens:
            censored_by_run.setdefault(str(item["run_id"]), []).append(item)

    rows_out: list[dict[str, Any]] = []
    provenance_out: list[RunTimeseriesProvenance] = []

    for rid in ordered_runs:
        idxs = np.array(run_to_indices[rid], dtype=int)
        t_raw = time_days_all[idxs]
        finite_t_mask = np.isfinite(t_raw)
        run_warnings: list[str] = []
        if not finite_t_mask.all():
            run_warnings.append(
                f"ignored {int((~finite_t_mask).sum())} row(s) with non-finite timestamps"
            )
        valid_idxs = idxs[finite_t_mask]
        t_valid = t_raw[finite_t_mask]
        if len(t_valid) > 0:
            order = np.argsort(t_valid, kind="mergesort")
            valid_idxs = valid_idxs[order]
            t_valid = t_valid[order]
            if time_unit == "iso":
                t_valid = t_valid - float(t_valid[0])
            t0_val = float(t_valid[0])
            t1_val = float(t_valid[-1])
            t_start = t0_val
            t_end = t1_val
            duration_d = t1_val - t0_val
        else:
            t_start = None
            t_end = None
            duration_d = None

        row: dict[str, Any] = {
            "run_id": rid,
            "n_timepoints": int(len(valid_idxs)),
            "duration_d": math.nan if duration_d is None else duration_d,
        }

        def _valid_pair(
            kind: SignalKind,
            _idxs: np.ndarray = valid_idxs,
            _tv: np.ndarray = t_valid,
        ) -> tuple[np.ndarray, np.ndarray]:
            arr = parsed_signals[kind][_idxs]
            mask = np.isfinite(arr)
            return _tv[mask], arr[mask]

        ivcd_val = math.nan
        if "vcd" in parsed_signals:
            tv, vv = _valid_pair("vcd")
            if len(vv) > 0:
                peak_idx = int(np.argmax(vv))
                row["peak_vcd_e6_ml"] = float(vv[peak_idx])
                row["final_vcd_e6_ml"] = float(vv[-1])
                row["day_of_peak_vcd_d"] = float(tv[peak_idx])
            else:
                row["peak_vcd_e6_ml"] = math.nan
                row["final_vcd_e6_ml"] = math.nan
                row["day_of_peak_vcd_d"] = math.nan
            if len(vv) >= 2 and float(tv[-1]) > float(tv[0]):
                ivcd_val = _trapezoid(vv, tv)
            row["ivcd_e6_cell_days_ml"] = ivcd_val

        if "viability" in parsed_signals:
            tv, vv = _valid_pair("viability")
            if len(vv) > 0:
                row["harvest_viability_pct"] = float(vv[-1])
                row["min_viability_pct"] = float(np.min(vv))
                row["days_above_viab_threshold_d"] = (
                    _time_above_threshold_days(tv, vv, viability_threshold_pct)
                    if len(vv) >= 2
                    else math.nan
                )
            else:
                row["harvest_viability_pct"] = math.nan
                row["min_viability_pct"] = math.nan
                row["days_above_viab_threshold_d"] = math.nan

        if "titer" in parsed_signals:
            titer_all = parsed_signals["titer"][valid_idxs]
            _, vv = _valid_pair("titer")
            final_censored = (
                len(valid_idxs) > 0
                and int(valid_idxs[-1]) in signal_censored_indices["titer"]
            )
            if len(titer_all) > 0 and math.isfinite(float(titer_all[-1])):
                final_titer = float(titer_all[-1])
            elif final_censored or len(vv) == 0:
                final_titer = math.nan
            else:
                final_titer = float(vv[-1])
            row["harvest_titer_g_l"] = final_titer
            row["max_titer_g_l"] = float(np.max(vv)) if len(vv) > 0 else math.nan
            row["sty_g_l_day"] = (
                final_titer / duration_d
                if math.isfinite(final_titer) and duration_d is not None and duration_d > 0.0
                else math.nan
            )
            if "vcd" in parsed_signals:
                row["qp_pg_cell_day"] = (
                    1000.0 * final_titer / ivcd_val
                    if math.isfinite(final_titer) and math.isfinite(ivcd_val) and ivcd_val > 0.0
                    else math.nan
                )

        for simple_kind in ("glucose", "ammonia", "osmolality", "pco2"):
            if simple_kind in parsed_signals:
                _, vv = _valid_pair(simple_kind)
                if len(vv) > 0:
                    row[f"final_{simple_kind}"] = float(vv[-1])
                    row[f"max_{simple_kind}"] = float(np.max(vv))
                    row[f"mean_{simple_kind}"] = float(np.mean(vv))
                else:
                    row[f"final_{simple_kind}"] = math.nan
                    row[f"max_{simple_kind}"] = math.nan
                    row[f"mean_{simple_kind}"] = math.nan

        if "lactate" in parsed_signals:
            tv, vv = _valid_pair("lactate")
            if len(vv) > 0:
                peak_idx = int(np.argmax(vv))
                peak_lac = float(vv[peak_idx])
                final_lac = float(vv[-1])
                row["final_lactate_g_l"] = final_lac
                row["peak_lactate_g_l"] = peak_lac
                row["day_of_peak_lactate_d"] = float(tv[peak_idx])
                if len(vv) >= 2 and peak_lac > 0.0:
                    shifted = peak_idx < len(vv) - 1 and final_lac <= 0.8 * peak_lac
                    row["lactate_shift_detected"] = 1.0 if shifted else 0.0
                else:
                    row["lactate_shift_detected"] = math.nan
            else:
                row["final_lactate_g_l"] = math.nan
                row["peak_lactate_g_l"] = math.nan
                row["day_of_peak_lactate_d"] = math.nan
                row["lactate_shift_detected"] = math.nan

        if "temperature" in parsed_signals:
            tv, vv = _valid_pair("temperature")
            if len(vv) > 0:
                t0_temp = float(vv[0])
                tf_temp = float(vv[-1])
                row["temp_initial_c"] = t0_temp
                row["temp_final_c"] = tf_temp
                row["temp_mean_c"] = float(np.mean(vv))
                shift_day = math.nan
                if len(vv) >= 2 and (t0_temp - tf_temp) >= temp_shift_delta_c:
                    for idx_t in range(1, len(vv)):
                        if (t0_temp - float(vv[idx_t])) >= temp_shift_delta_c:
                            shift_day = float(tv[idx_t])
                            break
                row["temp_shift_day_d"] = shift_day
            else:
                row["temp_initial_c"] = math.nan
                row["temp_final_c"] = math.nan
                row["temp_mean_c"] = math.nan
                row["temp_shift_day_d"] = math.nan

        if "ph" in parsed_signals:
            _, vv = _valid_pair("ph")
            if len(vv) > 0:
                ph_min = float(np.min(vv))
                ph_max = float(np.max(vv))
                row["ph_mean"] = float(np.mean(vv))
                row["ph_min"] = ph_min
                row["ph_max"] = ph_max
                row["ph_range"] = ph_max - ph_min
            else:
                row["ph_mean"] = math.nan
                row["ph_min"] = math.nan
                row["ph_max"] = math.nan
                row["ph_range"] = math.nan

        if "do" in parsed_signals:
            _, vv = _valid_pair("do")
            if len(vv) > 0:
                row["do_mean_pct"] = float(np.mean(vv))
                row["do_min_pct"] = float(np.min(vv))
                row["do_frac_below_low"] = float(np.mean(vv < do_low_threshold_pct))
            else:
                row["do_mean_pct"] = math.nan
                row["do_min_pct"] = math.nan
                row["do_frac_below_low"] = math.nan

        if "feed" in parsed_signals:
            _, vv = _valid_pair("feed")
            row["cumulative_feed"] = float(np.sum(np.maximum(vv, 0.0))) if len(vv) > 0 else math.nan

        rows_out.append(row)
        run_sig_counts: dict[str, dict[str, int]] = {
            str(sig.signal_kind): signal_counts[sig.signal_kind].get(
                rid, {"numeric": 0, "censored": 0, "missing": 0, "non_numeric": 0}
            )
            for sig in signals
        }
        provenance_out.append(
            RunTimeseriesProvenance(
                run_id=rid,
                n_rows=int(len(idxs)),
                t_start_d=t_start,
                t_end_d=t_end,
                duration_d=duration_d,
                signal_counts=run_sig_counts,
                censored_events=list(censored_by_run.get(rid, ())),
                warnings=run_warnings,
            )
        )

    return TimeseriesExtractionResult(
        frame=pd.DataFrame(rows_out),
        provenance=provenance_out,
        censored_cells=all_censored,
        warnings=warnings,
    )


__all__ = [
    "VALID_SIGNAL_KINDS",
    "VALID_TIME_UNITS",
    "RunTimeseriesProvenance",
    "SignalKind",
    "SignalMapping",
    "TimeUnit",
    "TimeseriesExtractionResult",
    "canonical_bioprocess_suffix",
    "convert_bioprocess_value",
    "extract_timeseries_features",
    "is_censored_token",
    "is_known_bioprocess_unit",
    "is_null_token",
    "parse_bioprocess_value",
    "parse_strict_number",
]
