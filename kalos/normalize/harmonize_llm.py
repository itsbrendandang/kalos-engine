"""Offline heuristic + grounded LLM (Ollama/Qwen & Anthropic) HarmonizeSpec drafting.

Privacy & safety contract:
  - Identity columns (`kalos.data.anonymizer.DROP_EXACT` / `DROP_SUBSTR`) and
    email-like columns are stripped BEFORE any payload is constructed; they
    never reach an LLM and are always re-attached as dropped identity specs.
  - Freetext columns have sample values replaced with `"<redacted>"`.
  - Any LLM-proposed JSON spec must pass `harmonize_spec_validator` (exact
    table IDs, exact raw column names, valid enums, no hallucinated numbers in
    notes, valid `HarmonizeSpec.validate()`, valid `join_target_key`, and
    existing output target). On any failure or unreachable server,
    `draft_harmonize_spec` falls back cleanly to `draft_harmonize_spec_offline`
    and records `provider_path` + attempts.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from kalos.config.paid import no_paid_calls, refuse_paid
from kalos.data.anonymizer import HASH_EXACT, HASH_SUBSTR, Anonymizer
from kalos.providers.text import strip_thinking

from .config import NormalizeConfig, load_config
from .harmonize_spec import (
    HARMONIZE_SCHEMA_VERSION,
    VALID_ASSAY_AGGREGATIONS,
    VALID_SEMANTIC_ROLES,
    VALID_TABLE_KINDS,
    AssayAggregation,
    HarmonizeColumnSpec,
    HarmonizeSpec,
    SemanticRole,
    TableKind,
    TableSpec,
    parse_wide_timepoint_header,
)
from .header_units import parse_header_unit
from .payload import REDACTED, _is_identity_header, _to_json_safe
from .synonyms import SYNONYMS, snake_canonical
from .timeseries import (
    VALID_FEED_MODES,
    VALID_SIGNAL_KINDS,
    VALID_TIME_UNITS,
    FeedMode,
    SignalKind,
    TimeUnit,
    canonical_bioprocess_suffix,
    channel_slug,
    is_censored_token,
    is_known_bioprocess_unit,
    is_null_token,
    parse_bioprocess_value,
)

log = logging.getLogger("kalos.normalize.harmonize_llm")

_EMAIL_VALUE_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_RUN_ID_HEADER_RE = re.compile(r"(?:^|_)(?:run_?id|vessel|bioreactor|reactor|well_?id|unit_?id|run)(?:$|_)", re.I)
_TIME_HEADER_RE = re.compile(r"(?:^|_)(?:time|elapsed|duration|day|days|hour|hours|hr|hrs|min|timestamp|culture_time)(?:$|_)", re.I)
_CLONE_HEADER_RE = re.compile(r"(?:^|_)(?:clone|cell_line|subclone|line)(?:$|_)", re.I)
_SCALE_HEADER_RE = re.compile(r"(?:^|_)(?:scale|working_vol|volume|vol)(?:$|_)", re.I)
_COVARIATE_HEADER_RE = re.compile(r"(?:passage|pdl|seed_train|inoculum_age|bank_age)", re.I)
_MEDIA_KEY_HEADER_RE = re.compile(r"(?:media_?code|medium_?code|base_?medi(?:um|a)|formulation|recipe)", re.I)
_CQA_HEADER_RE = re.compile(r"(?:hmw|lmw|aggregate|monomer|charge|acidic|basic|glycan|afucos|galactos|hcp|dna|purity|endotoxin|viab)", re.I)
_TARGET_HEADER_RE = re.compile(r"(?:titer|titre|productivity|qp|sty|yield)", re.I)
_CPP_HEADER_RE = re.compile(r"(?:temp|temperature|ph_setpoint|do_setpoint|agitation|rpm|sparge|airflow|feed|glucose_target|shift)", re.I)
_KPP_HEADER_RE = re.compile(r"(?:vcd|lactate|ammonia|nh4|osmol|pco2|glucose|od600|biomass)", re.I)

_SIGNAL_PATTERNS: tuple[tuple[SignalKind, re.Pattern[str]], ...] = (
    ("vcd", re.compile(r"(?:^|_)(?:vcd|viable_cell|viable_cells|cell_density)(?:$|_)", re.I)),
    ("viability", re.compile(r"(?:^|_)(?:viab|viability)(?:$|_)", re.I)),
    ("titer", re.compile(r"(?:titer|titre|igg|mab)", re.I)),
    ("glucose", re.compile(r"(?:glucose|glc)", re.I)),
    ("lactate", re.compile(r"(?:lactate|lac)", re.I)),
    ("ammonia", re.compile(r"(?:ammonia|ammonium|nh4|nh3)", re.I)),
    ("osmolality", re.compile(r"(?:osmol)", re.I)),
    ("pco2", re.compile(r"(?:pco2|co2)", re.I)),
    ("temperature", re.compile(r"(?:temp|temperature)", re.I)),
    ("ph", re.compile(r"(?:^|_)ph(?:$|_)", re.I)),
    ("do", re.compile(r"(?:^|_)(?:do|dissolved_o2|dissolved_oxygen)(?:$|_)", re.I)),
    ("feed", re.compile(r"(?:feed|bolus)", re.I)),
)

_DERIVED_TS_COLS: dict[SignalKind, tuple[str, ...]] = {
    "vcd": ("peak_vcd_e6_ml", "final_vcd_e6_ml", "day_of_peak_vcd_d", "ivcd_e6_cell_days_ml"),
    "viability": ("harvest_viability_pct", "min_viability_pct", "days_above_viab_threshold_d"),
    "titer": ("harvest_titer_g_l", "max_titer_g_l", "sty_g_l_day"),
    "glucose": ("final_glucose", "max_glucose", "mean_glucose"),
    "ammonia": ("final_ammonia", "max_ammonia", "mean_ammonia"),
    "osmolality": ("final_osmolality", "max_osmolality", "mean_osmolality"),
    "pco2": ("final_pco2", "max_pco2", "mean_pco2"),
    "lactate": ("final_lactate_g_l", "peak_lactate_g_l", "day_of_peak_lactate_d", "lactate_shift_detected"),
    "temperature": ("temp_initial_c", "temp_final_c", "temp_mean_c", "temp_shift_day_d"),
    "ph": ("ph_mean", "ph_min", "ph_max", "ph_range"),
    "do": ("do_mean_pct", "do_min_pct", "do_frac_below_low"),
    "feed": ("cumulative_feed",),
}

_OLLAMA_GENERATE_TIMEOUT = 120.0
_OLLAMA_TEMPERATURE = 0.0

_SYSTEM_PROMPT = """You are a biomanufacturing data harmonization planner for Kalos.
Given metadata and non-PII sample values from multiple CSV/Excel tables, emit ONE JSON object defining a HarmonizeSpec.

Allowed enums:
- table kind: "run_metadata", "timeseries", "assay_endpoints", "media_bom"
- time_unit (only when kind=="timeseries", else null): "h", "d", "min", "iso"
- semantic_role:
  - "run_id": vessel/run/bioreactor join ID column (NEVER mark a join_key as "identity"!)
  - "media_key": media/formulation code linking run_metadata and media_bom
  - "time": elapsed time or timestamp column in a timeseries table
  - "cpp": controlled process parameters, setpoints, feed rates, and media_bom recipe ingredients (e.g. Temp_Setpoint, Feed_Rate_mL_h, Glucose_Base, Glutamine)
  - "kpp": measured in-process trajectory/physiological indicators (VCD, lactate, DO, pH, temperature actual, feed bolus)
  - "cqa": product quality attributes (HMW_Aggregates, HCP, purity, glycan, viability)
  - "target": primary optimization outcome (e.g. Harvest Titer)
  - "covariate": recorded non-controlled run covariates (e.g. Passage, PDL, seed age)
  - "clone", "scale", "batch": strain/clone label, working volume/scale, lot/batch id
  - "identity": ONLY PII/operator/client columns (never join_key!)
  - "freetext": narrative notes/comments
  - "metadata": non-numeric administrative codes only
- signal_kind (for numeric time-series measurement columns, else null): "vcd", "viability", "titer", "glucose", "lactate", "ammonia", "ph", "do", "pco2", "osmolality", "temperature", "feed"

Strict rules:
1. Return ONLY valid JSON matching:
   {
     "primary_target": "<canonical output column name or null>",
     "cqa_columns": ["<canonical cqa column>"],
     "tables": [
       {
         "table_id": "<exact table_id from input>",
         "kind": "<TableKind>",
         "join_key": "<exact header INSIDE THIS TABLE>",
         "join_target_key": "<matching header in run_metadata ONLY for media_bom, else null>",
         "time_column": "<exact raw header if timeseries, else null>",
         "time_unit": "<h|d|min|iso if timeseries, else null>",
         "columns": [
           {
             "raw_name": "<exact header from input>",
             "canonical_name": "<snake_case name, or null if identity/freetext>",
             "semantic_role": "<SemanticRole>",
             "signal_kind": "<SignalKind or null>",
             "unit_token": "<unit string or null>",
             "to_base": true/false,
             "note": ""
           }
         ]
       }
     ]
   }
2. Cover EVERY input table_id once and EVERY header in that table once, in exact spelling.
3. join_key MUST be a column INSIDE THAT TABLE (for example "Media_Code" inside media_recipes, "Vessel_ID" inside run_metadata/timeseries/analytical_cqas) and MUST use semantic_role "run_id" (or "media_key" for media_bom), NEVER "identity".
4. For timeseries tables, map every measurement column to its signal_kind (including "do" for DO and "feed" for Feed_Bolus); extracted outputs include "n_timepoints", "duration_d", and per mapped signal_kind:
   - titer -> "harvest_titer_g_l", "max_titer_g_l", "sty_g_l_day" (plus "qp_pg_cell_day" when vcd is also mapped)
   - vcd -> "peak_vcd_e6_ml", "final_vcd_e6_ml", "day_of_peak_vcd_d", "ivcd_e6_cell_days_ml"
   - viability -> "harvest_viability_pct", "min_viability_pct", "days_above_viab_threshold_d"
   - lactate -> "final_lactate_g_l", "peak_lactate_g_l", "day_of_peak_lactate_d", "lactate_shift_detected"
   - temperature -> "temp_initial_c", "temp_final_c", "temp_mean_c", "temp_shift_day_d"
   - do -> "do_mean_pct", "do_min_pct", "do_frac_below_low"; feed -> "cumulative_feed"
5. For assay_endpoints/run_metadata/media_bom, set canonical_name with its base unit suffix when to_base=true (e.g., "harvest_titer_g_l" for mg/L->g/L, "temp_setpoint_c" for F->C).
6. primary_target MUST be an existing output column name (for example "harvest_titer_g_l" or a target canonical_name), or null. cqa_columns must list only actual output columns (e.g. "hmw_aggregates_pct", "harvest_viability_pct").
7. identity and freetext columns MUST have canonical_name: null. Always leave "note" as "" (empty string)."""


def _is_identity_column(header: str, series: pd.Series, anonymizer: Anonymizer) -> bool:
    key = header.strip().lower()
    if key in anonymizer.drop_meta_keys or any(tok in key for tok in anonymizer._drop_substr):
        return True
    if _is_identity_header(header):
        return True
    non_null = [str(v).strip() for v in series.tolist() if not is_null_token(v)][:10]
    return bool(non_null and any(_EMAIL_VALUE_RE.match(v) for v in non_null))


def _is_batch_header(header: str) -> bool:
    key = header.strip().lower()
    return key in HASH_EXACT or any(tok in key for tok in HASH_SUBSTR)


def _column_stats(header: str, series: pd.Series, max_sample: int) -> dict[str, Any]:
    non_null = [v for v in series.tolist() if not is_null_token(v)]
    n_non_null = len(non_null)
    n_numeric = 0
    n_censored = 0
    cell_units: list[str] = []
    for v in non_null:
        if is_censored_token(v):
            n_censored += 1
            continue
        num, tok = parse_bioprocess_value(v)
        if num is not None:
            n_numeric += 1
            if tok is not None:
                cell_units.append(tok)

    numeric_rate = round(n_numeric / n_non_null, 3) if n_non_null > 0 else 0.0
    unique_vals = {str(v).strip() for v in non_null}
    n_unique = len(unique_vals)
    header_unit = parse_header_unit(header)
    inferred_cell_unit = cell_units[0] if len(set(cell_units)) == 1 and cell_units else None

    is_freetext = (
        n_non_null > 0
        and numeric_rate < 0.2
        and n_censored == 0
        and (
            any(len(str(v)) > 48 for v in non_null[:10])
            or (n_unique > max(8, int(0.8 * n_non_null)) and "note" in header.lower())
        )
    )
    if is_freetext:
        dtype = "freetext"
        samples: list[Any] = [REDACTED]
    elif numeric_rate >= 0.6 or (n_numeric > 0 and n_numeric + n_censored >= 0.8 * max(n_non_null, 1)):
        dtype = "numeric+unit" if (header_unit or inferred_cell_unit) else "numeric"
        samples = [
            safe.strip() if isinstance((safe := _to_json_safe(v)), str) else safe
            for v in non_null[:max_sample]
        ]
    else:
        dtype = "categorical"
        samples = sorted(unique_vals)[:max_sample]

    return {
        "header": str(header),
        "dtype": dtype,
        "n_unique": n_unique,
        "numeric_rate": numeric_rate,
        "censored_count": n_censored,
        "header_unit": header_unit or inferred_cell_unit,
        "sample": samples,
    }


def build_packet_payload(
    tables: Mapping[str, pd.DataFrame],
    *,
    max_sample: int = 5,
    anonymizer: Anonymizer | None = None,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """Build an identity-screened, JSON-serializable multi-table summary payload."""
    anon = anonymizer if anonymizer is not None else Anonymizer()
    dropped_identity: dict[str, list[str]] = {}
    table_summaries: list[dict[str, Any]] = []
    surviving_sets: dict[str, dict[str, set[str]]] = {}

    for table_id, df in tables.items():
        dropped: list[str] = []
        col_summaries: list[dict[str, Any]] = []
        repeated_candidates: list[str] = []
        time_candidates: list[str] = []
        val_sets: dict[str, set[str]] = {}

        for col_raw in df.columns:
            col = str(col_raw)
            series = df[col_raw]
            if _is_identity_column(col, series, anon):
                dropped.append(col)
                continue
            stat = _column_stats(col, series, max_sample=max_sample)
            col_summaries.append(stat)

            non_null_vals = [str(v).strip() for v in series.tolist() if not is_null_token(v)]
            non_null_set = set(non_null_vals)
            if len(non_null_set) <= 200 and stat["dtype"] != "freetext":
                val_sets[col] = non_null_set
            if 0 < len(non_null_set) < len(non_null_vals) and (
                _RUN_ID_HEADER_RE.search(col) or stat["dtype"] == "categorical"
            ):
                repeated_candidates.append(col)
            if _TIME_HEADER_RE.search(col):
                time_candidates.append(col)

        for item in col_summaries:
            if _is_identity_header(item["header"]):
                raise ValueError(f"identity column {item['header']!r} leaked into packet payload")

        dropped_identity[table_id] = dropped
        surviving_sets[table_id] = val_sets
        table_summaries.append(
            {
                "table_id": table_id,
                "n_rows": int(len(df)),
                "n_cols": int(len(col_summaries)),
                "repeated_key_candidates": repeated_candidates,
                "time_candidates": time_candidates,
                "columns": col_summaries,
            }
        )

    cross_matches: list[dict[str, Any]] = []
    t_ids = list(tables.keys())
    for i, left_id in enumerate(t_ids):
        for right_id in t_ids[i + 1:]:
            for lc, lvals in surviving_sets[left_id].items():
                if not lvals:
                    continue
                for rc, rvals in surviving_sets[right_id].items():
                    if not rvals:
                        continue
                    overlap = len(lvals & rvals)
                    if overlap >= max(2, min(len(lvals), len(rvals))):
                        cross_matches.append(
                            {
                                "left_table": left_id,
                                "left_col": lc,
                                "right_table": right_id,
                                "right_col": rc,
                                "overlap": overlap,
                            }
                        )

    payload: dict[str, Any] = {
        "schema_version": HARMONIZE_SCHEMA_VERSION,
        "tables": table_summaries,
        "cross_table_key_matches": cross_matches,
    }
    json.dumps(payload)
    return payload, dropped_identity


def _canonical_base(raw_name: str) -> str:
    snake = snake_canonical(raw_name)
    for canonical, aliases in SYNONYMS.items():
        if snake in aliases:
            return canonical
    return snake


def _canonical_with_suffix(raw_name: str, unit_token: str | None, to_base: bool) -> str:
    base = _canonical_base(raw_name)
    if not to_base or not unit_token:
        return base
    suffix = canonical_bioprocess_suffix(unit_token)
    if suffix and not base.endswith(suffix):
        return f"{base}{suffix}"
    return base


def _infer_signal_kind(header: str) -> SignalKind | None:
    snake = snake_canonical(header)
    for kind, pattern in _SIGNAL_PATTERNS:
        if pattern.search(snake) or pattern.search(header):
            return kind
    return None


def _infer_time_unit(header: str, series: pd.Series) -> TimeUnit:
    unit = parse_header_unit(header)
    if unit in ("h", "hr", "hrs"):
        return "h"
    if unit in ("d", "day", "days"):
        return "d"
    if unit == "min":
        return "min"
    low = header.lower()
    if any(tok in low for tok in ("timestamp", "date", "utc", "iso")):
        return "iso"
    if any(tok in low for tok in ("_h", "(h)", "hour", "hr")):
        return "h"
    if any(tok in low for tok in ("_d", "(d)", "day")):
        return "d"
    if any(tok in low for tok in ("_min", "(min)", "minute")):
        return "min"
    for v in series.dropna().head(5).tolist():
        text = str(v)
        if "T" in text or ("-" in text and ":" in text):
            return "iso"
    return "h"


def _detect_unit_for_column(header: str, series: pd.Series) -> tuple[str | None, bool]:
    unit = parse_header_unit(header)
    if unit is None:
        units_found: list[str] = []
        for v in series.dropna().head(20).tolist():
            if is_censored_token(v) or is_null_token(v):
                continue
            _, tok = parse_bioprocess_value(v)
            if tok:
                units_found.append(tok)
        if units_found and len(set(units_found)) == 1:
            unit = units_found[0]
    return (unit, True) if (unit and is_known_bioprocess_unit(unit)) else (unit, False)


def _has_repeated_non_null_keys(series: pd.Series) -> bool:
    vals = [str(v).strip() for v in series.tolist() if not is_null_token(v)]
    return len(vals) > 0 and len(set(vals)) < len(vals)


def _detect_wide_timepoint_columns(
    df: pd.DataFrame,
    *,
    identity_cache: Mapping[tuple[str, str], bool],
    tid: str,
) -> dict[str, tuple[SignalKind, str, float, TimeUnit]]:
    """Detect wide timepoint columns (e.g. `VCD_D0..D14`, `Titer_D3..D14`).

    Returns `{raw_col: (signal_kind, series_prefix, time_value, time_unit)}` only
    for series prefixes that appear at >= 2 distinct timepoints and map to a
    known `SignalKind`.
    """
    by_prefix: dict[str, list[tuple[str, SignalKind, float, TimeUnit]]] = {}
    for col_raw in df.columns:
        col = str(col_raw)
        if identity_cache.get((tid, col), False):
            continue
        parsed = parse_wide_timepoint_header(col)
        if parsed is None:
            continue
        prefix, t_val, t_unit = parsed
        sig = _infer_signal_kind(prefix)
        if sig is None:
            continue
        by_prefix.setdefault(prefix, []).append((col, sig, t_val, t_unit))

    matched: dict[str, tuple[SignalKind, str, float, TimeUnit]] = {}
    for prefix, items in by_prefix.items():
        if len({(t_val, t_unit) for _, _, t_val, t_unit in items}) >= 2:
            for col, sig, t_val, t_unit in items:
                matched[col] = (sig, prefix, t_val, t_unit)
    return matched


def _infer_table_kind(
    tid: str,
    df: pd.DataFrame,
    *,
    meta_tid: str | None,
    rid_col: str | None,
    t_col: str | None,
    non_id_values: Mapping[tuple[str, str], set[str]],
    tables: Mapping[str, pd.DataFrame],
    wide_tp_cols: Mapping[str, tuple[SignalKind, str, float, TimeUnit]] | None = None,
) -> tuple[TableKind, str, str | None, str | None, TimeUnit | None, AssayAggregation | None, bool]:
    """Infer `(kind, join_key, join_target_key, time_column, time_unit, assay_aggregation, unpivot_timepoints)`."""
    if wide_tp_cols:
        return (
            "timeseries",
            rid_col or str(df.columns[0]),
            None,
            None,
            "d",
            None,
            True,
        )

    is_repeated_id = rid_col is not None and _has_repeated_non_null_keys(df[rid_col])
    low_tid = tid.lower()
    is_explicit_assay_table = any(tok in low_tid for tok in ("assay", "hplc", "elisa", "cqa"))
    if t_col is not None and not is_explicit_assay_table and (
        is_repeated_id or "time" in low_tid or "online" in low_tid
    ):
        return (
            "timeseries",
            rid_col or str(df.columns[0]),
            None,
            t_col,
            _infer_time_unit(t_col, df[t_col]),
            None,
            False,
        )

    if rid_col is None or "media" in low_tid or "bom" in low_tid:
        best_key: str | None = None
        best_target: str | None = None
        best_overlap = 0
        target_tid = meta_tid if (meta_tid and meta_tid != tid) else next(
            (k for k in tables if k != tid), None
        )
        if target_tid is not None and target_tid != tid:
            for col_raw in df.columns:
                col = str(col_raw)
                vals = non_id_values.get((tid, col), set())
                if not vals or len(vals) != len(df):
                    continue
                for o_raw in tables[target_tid].columns:
                    o_col = str(o_raw)
                    ovals = non_id_values.get((target_tid, o_col), set())
                    ov = len(vals & ovals)
                    if ov > best_overlap and (
                        _MEDIA_KEY_HEADER_RE.search(col)
                        or _MEDIA_KEY_HEADER_RE.search(o_col)
                        or ov >= 2
                    ):
                        best_overlap = ov
                        best_key = col
                        best_target = o_col
        if best_key is not None and best_target is not None:
            return "media_bom", best_key, best_target, None, None, None, False

    kind: TableKind = "run_metadata" if tid == meta_tid else "assay_endpoints"
    agg: AssayAggregation | None = None
    out_t_col: str | None = None
    out_t_unit: TimeUnit | None = None
    if kind == "assay_endpoints" and is_repeated_id:
        if t_col is not None:
            agg = "latest"
            out_t_col = t_col
            out_t_unit = _infer_time_unit(t_col, df[t_col])
        else:
            agg = "mean"
    return kind, rid_col or str(df.columns[0]), None, out_t_col, out_t_unit, agg, False


def draft_harmonize_spec_offline(
    tables: Mapping[str, pd.DataFrame],
    *,
    anonymizer: Anonymizer | None = None,
) -> HarmonizeSpec:
    """Deterministically draft a `HarmonizeSpec` across multi-file biomanufacturing tables."""
    if not tables:
        raise ValueError("tables must not be empty")
    anon = anonymizer if anonymizer is not None else Anonymizer()

    identity_cache: dict[tuple[str, str], bool] = {}
    non_id_values: dict[tuple[str, str], set[str]] = {}
    for tid, df in tables.items():
        for col_raw in df.columns:
            col = str(col_raw)
            is_id = _is_identity_column(col, df[col_raw], anon)
            identity_cache[(tid, col)] = is_id
            if not is_id:
                vals = {str(v).strip() for v in df[col_raw].tolist() if not is_null_token(v)}
                if vals:
                    non_id_values[(tid, col)] = vals

    run_id_cols = {
        tid: next((str(c) for c in df.columns if _RUN_ID_HEADER_RE.search(snake_canonical(str(c)))), None)
        for tid, df in tables.items()
    }
    time_cols = {
        tid: next((str(c) for c in df.columns if _TIME_HEADER_RE.search(snake_canonical(str(c)))), None)
        for tid, df in tables.items()
    }
    wide_tp_by_table = {
        tid: _detect_wide_timepoint_columns(df, identity_cache=identity_cache, tid=tid)
        for tid, df in tables.items()
    }

    meta_tid: str | None = None
    best_meta_score = -1
    for tid, df in tables.items():
        rid_col = run_id_cols[tid]
        if rid_col is None:
            continue
        if wide_tp_by_table[tid]:
            continue
        if time_cols[tid] is not None and _has_repeated_non_null_keys(df[rid_col]):
            continue
        score = 0
        if "meta" in tid.lower() or "run" in tid.lower():
            score += 2
        if any(_CLONE_HEADER_RE.search(str(c)) or _SCALE_HEADER_RE.search(str(c)) for c in df.columns):
            score += 3
        if score > best_meta_score:
            best_meta_score = score
            meta_tid = tid

    table_specs: list[TableSpec] = []
    cqa_cols: list[str] = []
    target_candidates: list[str] = []

    for tid, df in tables.items():
        wide_tp = wide_tp_by_table[tid]
        kind, join_key, join_target_key, t_col, time_unit, assay_agg, unpivot_tp = _infer_table_kind(
            tid,
            df,
            meta_tid=meta_tid,
            rid_col=run_id_cols[tid],
            t_col=time_cols[tid],
            non_id_values=non_id_values,
            tables=tables,
            wide_tp_cols=wide_tp,
        )

        # Track whether a wide table has multiple prefixes for the same signal_kind (e.g. FeedA vs FeedB)
        wide_prefixes_by_kind: dict[SignalKind, set[str]] = {}
        for _col, (w_sig, w_prefix, _t_val, _t_unit) in wide_tp.items():
            wide_prefixes_by_kind.setdefault(w_sig, set()).add(w_prefix)

        col_specs: list[HarmonizeColumnSpec] = []
        used_canon: set[str] = set()

        def _register_canon(base: str, _used: set[str] = used_canon) -> str:
            cand = base
            suffix_idx = 2
            while cand in _used:
                cand = f"{base}_{suffix_idx}"
                suffix_idx += 1
            _used.add(cand)
            return cand

        for col_raw in df.columns:
            col = str(col_raw)
            series = df[col_raw]
            if identity_cache[(tid, col)]:
                col_specs.append(
                    HarmonizeColumnSpec(
                        raw_name=col,
                        canonical_name=None,
                        semantic_role="identity",
                        is_identity=True,
                        note="dropped by identity screen",
                    )
                )
                continue

            if col == join_key:
                role: SemanticRole = "media_key" if kind == "media_bom" else "run_id"
                canon = "run_id" if role == "run_id" else _register_canon(_canonical_base(col))
                if role == "run_id":
                    used_canon.add(canon)
                col_specs.append(
                    HarmonizeColumnSpec(raw_name=col, canonical_name=canon, semantic_role=role)
                )
                continue

            if t_col is not None and col == t_col and (kind == "timeseries" or assay_agg is not None):
                used_canon.add("time_d")
                col_specs.append(
                    HarmonizeColumnSpec(
                        raw_name=col,
                        canonical_name="time_d",
                        semantic_role="time",
                        unit_token=parse_header_unit(col),
                    )
                )
                continue

            stat = _column_stats(col, series, max_sample=3)
            if stat["dtype"] == "freetext":
                col_specs.append(
                    HarmonizeColumnSpec(
                        raw_name=col,
                        canonical_name=None,
                        semantic_role="freetext",
                        note="freetext notes dropped",
                    )
                )
                continue

            unit_tok, to_base = _detect_unit_for_column(col, series)
            sig: SignalKind | None = None
            tp_val: float | None = None
            tp_unit: TimeUnit | None = None
            chan_name: str | None = None
            if col in wide_tp:
                sig, w_prefix, tp_val, tp_unit = wide_tp[col]
                if len(wide_prefixes_by_kind.get(sig, set())) > 1:
                    chan_name = channel_slug(w_prefix)
            elif kind == "timeseries" and stat["dtype"] in ("numeric", "numeric+unit"):
                cand_sig = _infer_signal_kind(col)
                if cand_sig is not None:
                    sig = cand_sig

            low_col = col.lower()
            if _CLONE_HEADER_RE.search(low_col):
                role = "clone"
                to_base = False
            elif _SCALE_HEADER_RE.search(low_col):
                role = "scale"
                to_base = False
            elif _is_batch_header(col):
                role = "batch"
                to_base = False
            elif _COVARIATE_HEADER_RE.search(low_col):
                role = "covariate"
            elif _MEDIA_KEY_HEADER_RE.search(low_col) and stat["dtype"] == "categorical":
                role = "media_key"
                to_base = False
            elif _TARGET_HEADER_RE.search(low_col) and stat["dtype"] in ("numeric", "numeric+unit"):
                role = "target"
            elif _CQA_HEADER_RE.search(low_col) and stat["dtype"] in ("numeric", "numeric+unit"):
                role = "cqa"
            elif _KPP_HEADER_RE.search(low_col) or (kind == "timeseries" and sig is not None):
                role = "kpp"
            elif (
                _CPP_HEADER_RE.search(low_col)
                or kind == "media_bom"
                or stat["dtype"] in ("numeric", "numeric+unit")
            ):
                role = "cpp"
            else:
                role = "metadata"

            canon_base = _canonical_with_suffix(col, unit_tok, to_base)
            if kind == "media_bom" and not canon_base.startswith("media_"):
                canon_base = f"media_{canon_base}"
            canon = _register_canon(canon_base)

            if role == "cqa":
                if kind == "timeseries" and sig is not None:
                    if sig == "viability":
                        cqa_cols.append("harvest_viability_pct")
                else:
                    cqa_cols.append(canon)
            if role == "target" and (kind != "timeseries" or (unpivot_tp and sig is None)):
                target_candidates.append(canon)

            col_specs.append(
                HarmonizeColumnSpec(
                    raw_name=col,
                    canonical_name=canon,
                    semantic_role=role,
                    signal_kind=sig,
                    unit_token=unit_tok,
                    to_base=to_base,
                    channel_name=chan_name,
                    timepoint_value=tp_val,
                    timepoint_unit=tp_unit,
                )
            )

        if kind == "timeseries" and any(c.signal_kind == "titer" for c in col_specs):
            target_candidates.append("harvest_titer_g_l")

        table_specs.append(
            TableSpec(
                table_id=tid,
                kind=kind,
                join_key=join_key,
                join_target_key=join_target_key,
                time_column=t_col if (kind == "timeseries" or assay_agg is not None) else None,
                time_unit=time_unit if (kind == "timeseries" or assay_agg is not None) else None,
                assay_aggregation=assay_agg,
                unpivot_timepoints=unpivot_tp,
                columns=col_specs,
            )
        )

    primary_target: str | None = None
    if target_candidates:
        titer_pref = [c for c in target_candidates if "titer" in c or "titre" in c]
        primary_target = titer_pref[0] if titer_pref else target_candidates[0]

    spec = HarmonizeSpec(
        tables=table_specs,
        primary_target=primary_target,
        cqa_columns=list(dict.fromkeys(cqa_cols)),
        created_by="offline",
        provider_path="offline",
    )
    spec.validate()
    return spec


def _expected_output_columns(tables: list[TableSpec]) -> set[str]:
    out: set[str] = set()
    for t in tables:
        if t.kind == "timeseries":
            out.update({"run_id", "n_timepoints", "duration_d"})
            mapped_cols = [c for c in t.columns if c.signal_kind is not None]
            mapped_kinds = {c.signal_kind for c in mapped_cols if c.signal_kind is not None}
            for kind in mapped_kinds:
                out.update(_DERIVED_TS_COLS.get(kind, ()))
            # Multi-channel timeseries columns emit `<feat>__<slug>`
            by_kind: dict[SignalKind, list[HarmonizeColumnSpec]] = {}
            for c in mapped_cols:
                assert c.signal_kind is not None
                by_kind.setdefault(c.signal_kind, []).append(c)
            for kind, cols in by_kind.items():
                distinct_channels = (
                    {c.channel_name or c.raw_name for c in cols}
                    if not t.unpivot_timepoints
                    else {c.channel_name or str(kind) for c in cols}
                )
                if len(distinct_channels) > 1:
                    used_slugs: set[str] = set()
                    for ch_raw in distinct_channels:
                        slug = channel_slug(ch_raw, used=used_slugs)
                        for base_feat in _DERIVED_TS_COLS.get(kind, ()):
                            out.add(f"{base_feat}__{slug}")
            if {"titer", "vcd"} <= mapped_kinds:
                out.add("qp_pg_cell_day")
            if t.unpivot_timepoints:
                for c in t.columns:
                    if c.timepoint_value is not None or c.semantic_role in ("identity", "freetext") or c.is_identity:
                        continue
                    if c.raw_name != t.join_key:
                        out.add(c.canonical_name if c.canonical_name else c.raw_name)
        else:
            for c in t.columns:
                if c.semantic_role in ("identity", "freetext") or c.is_identity:
                    continue
                if c.raw_name == t.join_key and t.kind != "media_bom":
                    out.add("run_id")
                elif t.time_column and c.raw_name == t.time_column:
                    continue
                else:
                    out.add(c.canonical_name if c.canonical_name else c.raw_name)
    return out


def harmonize_spec_validator(
    tables: Mapping[str, pd.DataFrame],
    payload: dict[str, Any],
    dropped_identity_by_table: Mapping[str, list[str]],
) -> Callable[[str], HarmonizeSpec]:
    """Build a fail-closed validator checking an LLM-proposed `HarmonizeSpec` JSON reply."""
    from kalos.providers.cascade import ValidationFailed
    from kalos.providers.grounding import (
        check_columns,
        check_numbers,
        numbers_from,
        parse_json_object,
    )

    payload_tables: dict[str, dict[str, Any]] = {str(t["table_id"]): t for t in payload["tables"]}
    allowed_numbers = numbers_from(
        v
        for t in payload["tables"]
        for c in t["columns"]
        for v in [
            c.get("header"),
            c.get("header_unit"),
            c.get("n_unique"),
            c.get("numeric_rate"),
            c.get("censored_count"),
            *(c.get("sample") or []),
        ]
        if v is not None
    ) | numbers_from(
        v
        for t in payload["tables"]
        for v in (t.get("n_rows"), t.get("n_cols"))
        if v is not None
    )

    def validate(text: str) -> HarmonizeSpec:
        raw_obj = parse_json_object(strip_thinking(text))
        raw_tables = raw_obj.get("tables")
        if not isinstance(raw_tables, list) or not raw_tables:
            raise ValidationFailed("schema", "missing or empty 'tables' list")

        seen_tids: list[str] = []
        table_specs: list[TableSpec] = []
        for t_item in raw_tables:
            if not isinstance(t_item, dict):
                raise ValidationFailed("schema", "table entry must be an object")
            tid = str(t_item.get("table_id") or "")
            if tid not in payload_tables:
                raise ValidationFailed("unknown_column", f"unknown table_id {tid!r}")
            seen_tids.append(tid)

            kind = t_item.get("kind")
            if kind not in VALID_TABLE_KINDS:
                raise ValidationFailed("schema", f"invalid table kind {kind!r}")

            pt = payload_tables[tid]
            expected_headers = [str(c["header"]) for c in pt["columns"]]
            raw_cols = t_item.get("columns")
            if not isinstance(raw_cols, list):
                raise ValidationFailed("schema", f"columns in {tid!r} must be a list")

            item_headers = [str(c.get("raw_name") or "") for c in raw_cols if isinstance(c, dict)]
            if len(item_headers) != len(raw_cols):
                raise ValidationFailed("schema", "column entry must be an object")
            check_columns(item_headers, expected_headers)
            if len(set(item_headers)) != len(item_headers) or set(item_headers) != set(expected_headers):
                raise ValidationFailed("schema", f"table {tid!r} must cover every visible column once")

            join_key = str(t_item.get("join_key") or "")
            if join_key not in set(expected_headers):
                raise ValidationFailed("unknown_column", f"join_key {join_key!r} not in {tid!r}")

            join_target_key_raw = t_item.get("join_target_key")
            join_target_key = str(join_target_key_raw).strip() if join_target_key_raw else None
            time_column_raw = t_item.get("time_column")
            time_column = str(time_column_raw).strip() if time_column_raw else None
            time_unit_raw = t_item.get("time_unit")
            time_unit: TimeUnit | None = None
            unpivot_raw = t_item.get("unpivot_timepoints", False)
            if not isinstance(unpivot_raw, bool):
                raise ValidationFailed("schema", "unpivot_timepoints must be a boolean")
            assay_agg_raw = t_item.get("assay_aggregation")
            assay_agg: AssayAggregation | None = None
            if assay_agg_raw not in (None, "", "null"):
                if assay_agg_raw not in VALID_ASSAY_AGGREGATIONS:
                    raise ValidationFailed("schema", f"invalid assay_aggregation {assay_agg_raw!r}")
                assay_agg = assay_agg_raw
            if kind == "timeseries" and not unpivot_raw:
                if not time_column or time_column not in set(expected_headers):
                    raise ValidationFailed("schema", f"timeseries table {tid!r} needs valid time_column")
                if time_unit_raw not in VALID_TIME_UNITS:
                    raise ValidationFailed("schema", f"timeseries table {tid!r} needs valid time_unit")
                time_unit = time_unit_raw
            elif time_unit_raw in VALID_TIME_UNITS:
                time_unit = time_unit_raw

            col_specs: list[HarmonizeColumnSpec] = []
            for c_item in raw_cols:
                raw_name = str(c_item["raw_name"])
                role = c_item.get("semantic_role")
                if role not in VALID_SEMANTIC_ROLES:
                    raise ValidationFailed("schema", f"invalid semantic_role {role!r}")
                canon_raw = c_item.get("canonical_name")
                canon = None if canon_raw in (None, "") else str(canon_raw).strip()
                if role in ("identity", "freetext"):
                    canon = None
                sig_raw = c_item.get("signal_kind")
                sig: SignalKind | None = None
                if sig_raw not in (None, "", "null"):
                    if sig_raw not in VALID_SIGNAL_KINDS:
                        raise ValidationFailed("schema", f"invalid signal_kind {sig_raw!r}")
                    sig = sig_raw
                unit_raw = c_item.get("unit_token")
                unit_token = None if unit_raw in (None, "", "null") else str(unit_raw).strip()
                tb_raw = c_item.get("to_base", False)
                if not isinstance(tb_raw, bool):
                    raise ValidationFailed("schema", "to_base must be a boolean")
                fm_raw = c_item.get("feed_mode")
                feed_mode_val: FeedMode | None = None
                if fm_raw not in (None, "", "null"):
                    if fm_raw not in VALID_FEED_MODES:
                        raise ValidationFailed("schema", f"invalid feed_mode {fm_raw!r}")
                    feed_mode_val = fm_raw
                chan_raw = c_item.get("channel_name")
                channel_name_val = None if chan_raw in (None, "", "null") else str(chan_raw).strip()
                tp_val_raw = c_item.get("timepoint_value")
                tp_val: float | None = None
                if tp_val_raw is not None:
                    if isinstance(tp_val_raw, bool) or not isinstance(tp_val_raw, (int, float)):
                        raise ValidationFailed("schema", "timepoint_value must be a number")
                    tp_val = float(tp_val_raw)
                tp_unit_raw = c_item.get("timepoint_unit")
                tp_unit: TimeUnit | None = None
                if tp_unit_raw not in (None, "", "null"):
                    if tp_unit_raw not in VALID_TIME_UNITS:
                        raise ValidationFailed("schema", f"invalid timepoint_unit {tp_unit_raw!r}")
                    tp_unit = tp_unit_raw
                note = str(c_item.get("note") or "")
                check_numbers(note, allowed_numbers, what="a column note")
                col_specs.append(
                    HarmonizeColumnSpec(
                        raw_name=raw_name,
                        canonical_name=canon,
                        semantic_role=role,
                        signal_kind=sig,
                        unit_token=unit_token,
                        to_base=tb_raw,
                        is_identity=(role == "identity"),
                        note=note,
                        feed_mode=feed_mode_val,
                        channel_name=channel_name_val,
                        timepoint_value=tp_val,
                        timepoint_unit=tp_unit,
                    )
                )

            dropped_set = set(dropped_identity_by_table.get(tid, ()))
            by_raw = {c.raw_name: c for c in col_specs}
            merged_cols: list[HarmonizeColumnSpec] = []
            for orig_col in tables[tid].columns:
                name = str(orig_col)
                if name in dropped_set:
                    merged_cols.append(
                        HarmonizeColumnSpec(
                            raw_name=name,
                            canonical_name=None,
                            semantic_role="identity",
                            is_identity=True,
                            note="dropped by deterministic identity pre-screen",
                        )
                    )
                elif name in by_raw:
                    merged_cols.append(by_raw[name])

            table_specs.append(
                TableSpec(
                    table_id=tid,
                    kind=kind,
                    join_key=join_key,
                    join_target_key=join_target_key,
                    time_column=time_column if (kind == "timeseries" or assay_agg is not None) else None,
                    time_unit=time_unit if (kind == "timeseries" or assay_agg is not None) else None,
                    assay_aggregation=assay_agg,
                    unpivot_timepoints=unpivot_raw,
                    columns=merged_cols,
                )
            )

        if len(set(seen_tids)) != len(seen_tids) or set(seen_tids) != set(payload_tables):
            raise ValidationFailed("schema", "tables list must cover every input table once")

        for t_spec in table_specs:
            if t_spec.kind == "media_bom":
                other_keys = {
                    name
                    for ot in table_specs
                    if ot.table_id != t_spec.table_id
                    for c in ot.columns
                    if c.semantic_role not in ("identity", "freetext") and not c.is_identity
                    for name in (c.raw_name, c.canonical_name)
                    if name
                }
                if t_spec.join_target_key not in other_keys:
                    raise ValidationFailed(
                        "unknown_column",
                        f"media_bom join_target_key {t_spec.join_target_key!r} not in other tables",
                    )

        primary_raw = raw_obj.get("primary_target")
        primary_target = None if primary_raw in (None, "", "null") else str(primary_raw).strip()
        raw_cqas = raw_obj.get("cqa_columns") or []
        if not isinstance(raw_cqas, list):
            raise ValidationFailed("schema", "cqa_columns must be a list")
        cqa_columns = [str(c).strip() for c in raw_cqas if str(c).strip()]

        spec = HarmonizeSpec(
            tables=table_specs,
            primary_target=primary_target,
            cqa_columns=cqa_columns,
            created_by="llm",
        )
        try:
            spec.validate()
        except ValueError as exc:
            raise ValidationFailed("schema", f"spec validation failed: {exc}") from exc

        expected_out = _expected_output_columns(table_specs)
        if primary_target is not None and primary_target not in expected_out:
            raise ValidationFailed(
                "unknown_column", f"primary_target {primary_target!r} is not an output column"
            )
        unknown_cqa = [c for c in cqa_columns if c not in expected_out]
        if unknown_cqa:
            raise ValidationFailed("unknown_column", f"cqa_columns {unknown_cqa!r} not in outputs")
        return spec

    return validate


@dataclass
class _OllamaGenerateTier:
    model: str
    url: str
    provider: str = "ollama"
    local: bool = True

    def complete(self, system: str, prompt: str) -> str:
        from kalos.providers.ollama_provider import generate

        text = generate(
            self.url,
            self.model,
            f"{system}\n\n{prompt}",
            timeout=_OLLAMA_GENERATE_TIMEOUT,
            temperature=_OLLAMA_TEMPERATURE,
            json_mode=True,
        )
        if text is None:
            raise ConnectionError("ollama /api/generate request failed")
        return text


def _draft_ollama(
    tables: Mapping[str, pd.DataFrame],
    config: NormalizeConfig,
    payload: dict[str, Any],
    dropped_identity: dict[str, list[str]],
    anonymizer: Anonymizer,
) -> HarmonizeSpec:
    from kalos.providers.cascade import Cascade, escalation_enabled, fast_model
    from kalos.providers.ollama_provider import health_check

    if not health_check(config.ollama_url):
        raise ConnectionError(f"ollama server unreachable at {config.ollama_url!r}")

    prompt = f"Input multi-table packet:\n{json.dumps(payload, sort_keys=True)}"
    cascade = Cascade(
        fast=_OllamaGenerateTier(fast_model(), config.ollama_url),
        quality=_OllamaGenerateTier(config.ollama_model, config.ollama_url),
        escalate=escalation_enabled(),
    )
    validate = harmonize_spec_validator(tables, payload, dropped_identity)
    result = cascade.run(
        "header_mapping",
        _SYSTEM_PROMPT,
        prompt,
        validate,
        fallback=lambda: draft_harmonize_spec_offline(tables, anonymizer=anonymizer),
    )
    spec = result.value
    report = result.report()
    spec.provider_path = result.provider_path
    spec.provider_attempts = report["attempts"]
    if result.offline:
        spec.created_by = "offline"
        spec.model = None
    else:
        spec.created_by = "llm"
        spec.model = result.model or config.ollama_model
    return spec


def _draft_anthropic(
    tables: Mapping[str, pd.DataFrame],
    config: NormalizeConfig,
    payload: dict[str, Any],
    dropped_identity: dict[str, list[str]],
) -> HarmonizeSpec:
    refuse_paid("Anthropic packet harmonization")
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=config.model,
        max_tokens=4096,
        system=_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": json.dumps(payload, sort_keys=True)}],
        thinking={"type": "disabled"},
    )
    text = next((block.text for block in response.content if block.type == "text"), "")
    spec = harmonize_spec_validator(tables, payload, dropped_identity)(text)
    spec.model = config.model
    spec.provider_path = "quality"
    spec.provider_attempts = [
        {
            "tier": "quality",
            "provider": "anthropic",
            "model": config.model,
            "outcome": "ok",
            "reason": None,
            "detail": None,
        }
    ]
    return spec


def _draft_openai(
    tables: Mapping[str, pd.DataFrame],
    config: NormalizeConfig,
    payload: dict[str, Any],
    dropped_identity: dict[str, list[str]],
) -> HarmonizeSpec:
    from kalos.providers.openai_compatible_provider import (
        OpenAICompatibleProvider,
        openai_model,
    )

    chosen_model = config.openai_model or openai_model()
    prompt = f"Input multi-table packet:\n{json.dumps(payload, sort_keys=True)}"
    text = OpenAICompatibleProvider().chat(
        _SYSTEM_PROMPT,
        prompt,
        model=chosen_model or None,
    )
    spec = harmonize_spec_validator(tables, payload, dropped_identity)(text)
    spec.model = chosen_model or None
    spec.provider_path = "quality"
    spec.provider_attempts = [
        {
            "tier": "quality",
            "provider": "openai",
            "model": chosen_model,
            "outcome": "ok",
            "reason": None,
            "detail": None,
        }
    ]
    return spec


def draft_harmonize_spec(
    tables: Mapping[str, pd.DataFrame],
    *,
    config: NormalizeConfig | None = None,
    anonymizer: Anonymizer | None = None,
) -> HarmonizeSpec:
    """Draft a `HarmonizeSpec` using the configured LLM cascade, falling back offline on any failure."""
    anon = anonymizer if anonymizer is not None else Anonymizer()
    cfg = config if config is not None else load_config()
    if not cfg.enabled_live or (cfg.provider == "anthropic" and no_paid_calls()):
        return draft_harmonize_spec_offline(tables, anonymizer=anon)

    payload, dropped_identity = build_packet_payload(
        tables, max_sample=cfg.max_sample, anonymizer=anon
    )
    try:
        if cfg.provider == "ollama":
            return _draft_ollama(tables, cfg, payload, dropped_identity, anon)
        if cfg.provider == "openai":
            return _draft_openai(tables, cfg, payload, dropped_identity)
        if cfg.provider == "anthropic":
            return _draft_anthropic(tables, cfg, payload, dropped_identity)
        return draft_harmonize_spec_offline(tables, anonymizer=anon)
    except Exception as exc:  # noqa: BLE001 - fail safe to deterministic offline spec
        log.warning("harmonize spec LLM draft unavailable (%s); falling back offline", type(exc).__name__)
        spec = draft_harmonize_spec_offline(tables, anonymizer=anon)
        spec.provider_path = "offline"
        fail_model = (
            cfg.ollama_model
            if cfg.provider == "ollama"
            else (cfg.openai_model if cfg.provider == "openai" else cfg.model)
        )
        spec.provider_attempts = [
            {
                "tier": "quality" if cfg.provider in ("anthropic", "openai") else "fast",
                "provider": cfg.provider,
                "model": fail_model,
                "outcome": "unavailable",
                "reason": None,
                "detail": type(exc).__name__,
            }
        ]
        return spec


__all__ = [
    "build_packet_payload",
    "draft_harmonize_spec",
    "draft_harmonize_spec_offline",
    "harmonize_spec_validator",
]
