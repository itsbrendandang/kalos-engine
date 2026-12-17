"""Declarative multi-table Harmonization Spec and deterministic relational executor.

Turns messy multi-file / multi-sheet biomanufacturing packets (run metadata,
media BOMs, longitudinal bioreactor time-series, and analytical CQA endpoints)
into one analysis-ready, unit-consistent, PII-screened dataframe with full
SHA-256 and cell-level censored provenance.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Collection, Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from kalos.data.anonymizer import Anonymizer, _hash, default_salt

from .timeseries import (
    VALID_FEED_MODES,
    VALID_SIGNAL_KINDS,
    VALID_TIME_UNITS,
    FeedMode,
    SignalKind,
    SignalMapping,
    TimeUnit,
    _parse_times_to_days,
    _trapezoid,
    channel_slug,
    convert_bioprocess_value,
    extract_timeseries_features,
    is_censored_token,
    is_known_bioprocess_unit,
    is_null_token,
    parse_bioprocess_value,
)
from .unit_grounding import GroundingError, check_unit_grounding

HARMONIZE_SCHEMA_VERSION = "kalos-harmonize/1"

TableKind = Literal["run_metadata", "timeseries", "assay_endpoints", "media_bom"]
AssayAggregation = Literal["latest", "final", "mean", "max", "min", "auc"]
SemanticRole = Literal[
    "run_id",
    "time",
    "cpp",
    "kpp",
    "cqa",
    "target",
    "covariate",
    "clone",
    "scale",
    "batch",
    "media_key",
    "identity",
    "freetext",
    "metadata",
]

VALID_TABLE_KINDS: tuple[TableKind, ...] = (
    "run_metadata",
    "timeseries",
    "assay_endpoints",
    "media_bom",
)
VALID_ASSAY_AGGREGATIONS: tuple[AssayAggregation, ...] = (
    "latest",
    "final",
    "mean",
    "max",
    "min",
    "auc",
)
VALID_SEMANTIC_ROLES: tuple[SemanticRole, ...] = (
    "run_id",
    "time",
    "cpp",
    "kpp",
    "cqa",
    "target",
    "covariate",
    "clone",
    "scale",
    "batch",
    "media_key",
    "identity",
    "freetext",
    "metadata",
)

_NUMERIC_ROLES = frozenset({"target", "cqa", "kpp"})
_MAYBE_NUMERIC_ROLES = frozenset({"cpp", "covariate", "scale"})
_HASHED_GROUP_PREFIX = "cmp_"


@dataclass(frozen=True)
class HarmonizeColumnSpec:
    """Declarative rule for one raw column inside a packet table."""

    raw_name: str
    canonical_name: str | None
    semantic_role: SemanticRole
    signal_kind: SignalKind | None = None
    unit_token: str | None = None
    to_base: bool = False
    is_identity: bool = False
    note: str = ""
    feed_mode: FeedMode | None = None
    channel_name: str | None = None
    timepoint_value: float | None = None
    timepoint_unit: TimeUnit | None = None


@dataclass(frozen=True)
class TableSpec:
    """Declarative rule for one source table in a biomanufacturing packet."""

    table_id: str
    kind: TableKind
    join_key: str
    columns: list[HarmonizeColumnSpec]
    join_target_key: str | None = None
    time_column: str | None = None
    time_unit: TimeUnit | None = None
    assay_aggregation: AssayAggregation | None = None
    unpivot_timepoints: bool = False


@dataclass
class HarmonizeSpec:
    """Serializable, replayable multi-table harmonization specification."""

    tables: list[TableSpec]
    primary_target: str | None = None
    cqa_columns: list[str] = field(default_factory=list)
    operating_bounds: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)
    created_by: Literal["llm", "offline"] = "offline"
    model: str | None = None
    provider_path: str | None = None
    provider_attempts: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = HARMONIZE_SCHEMA_VERSION

    def validate(self) -> None:
        """Fail closed on any structural contradiction in the spec."""
        if self.schema_version != HARMONIZE_SCHEMA_VERSION:
            raise ValueError(f"unsupported schema_version {self.schema_version!r}")
        if not self.tables:
            raise ValueError("HarmonizeSpec must contain at least one table")
        if all(t.kind == "media_bom" for t in self.tables):
            raise ValueError("HarmonizeSpec requires at least one non-media_bom run table")

        seen_table_ids: set[str] = set()
        for table in self.tables:
            if not table.table_id:
                raise ValueError("table_id must not be empty")
            if table.table_id in seen_table_ids:
                raise ValueError(f"duplicate table_id {table.table_id!r}")
            seen_table_ids.add(table.table_id)

            if table.kind not in VALID_TABLE_KINDS:
                raise ValueError(f"invalid table kind {table.kind!r} in table {table.table_id!r}")
            if not table.columns:
                raise ValueError(f"table {table.table_id!r} has no columns")

            raw_names = [c.raw_name for c in table.columns]
            if len(set(raw_names)) != len(raw_names):
                raise ValueError(f"duplicate raw_name in table {table.table_id!r}")
            raw_set = set(raw_names)

            if table.join_key not in raw_set:
                raise ValueError(
                    f"join_key {table.join_key!r} is not in columns of table {table.table_id!r}"
                )
            join_col = next(c for c in table.columns if c.raw_name == table.join_key)
            if join_col.semantic_role in ("identity", "freetext") or join_col.is_identity:
                raise ValueError(
                    f"join_key {table.join_key!r} in table {table.table_id!r} cannot have "
                    f"semantic_role {join_col.semantic_role!r} or is_identity=True"
                )

            if table.kind == "media_bom" and not (table.join_target_key and table.join_target_key.strip()):
                raise ValueError(
                    f"media_bom table {table.table_id!r} requires a non-empty join_target_key"
                )

            if table.assay_aggregation is not None:
                if table.kind != "assay_endpoints":
                    raise ValueError(
                        f"assay_aggregation is only supported on assay_endpoints tables, got {table.kind!r}"
                    )
                if table.assay_aggregation not in VALID_ASSAY_AGGREGATIONS:
                    raise ValueError(
                        f"invalid assay_aggregation {table.assay_aggregation!r} in table {table.table_id!r}"
                    )
                if table.assay_aggregation == "auc" and (
                    not table.time_column or table.time_column not in raw_set
                ):
                    raise ValueError(
                        f"assay_endpoints table {table.table_id!r} with assay_aggregation='auc' requires time_column"
                    )
            if table.kind == "assay_endpoints" and table.time_column is not None:
                if table.time_column not in raw_set:
                    raise ValueError(
                        f"time_column {table.time_column!r} is not in columns of table {table.table_id!r}"
                    )
                if table.time_unit is not None and table.time_unit not in VALID_TIME_UNITS:
                    raise ValueError(
                        f"invalid time_unit {table.time_unit!r} in table {table.table_id!r}"
                    )

            if table.unpivot_timepoints:
                if table.kind != "timeseries":
                    raise ValueError(
                        f"unpivot_timepoints is only supported on timeseries tables, got {table.kind!r}"
                    )
                if not any(
                    c.timepoint_value is not None and c.signal_kind is not None
                    for c in table.columns
                ):
                    raise ValueError(
                        f"unpivot_timepoints table {table.table_id!r} requires at least one column with timepoint_value and signal_kind"
                    )
            elif table.kind == "timeseries":
                if not table.time_column or table.time_column not in raw_set:
                    raise ValueError(
                        f"timeseries table {table.table_id!r} requires time_column in its columns"
                    )
                if table.time_unit not in VALID_TIME_UNITS:
                    raise ValueError(
                        f"timeseries table {table.table_id!r} requires valid time_unit, got {table.time_unit!r}"
                    )

            seen_canon: dict[str, str] = {}
            for col in table.columns:
                if col.semantic_role not in VALID_SEMANTIC_ROLES:
                    raise ValueError(
                        f"invalid semantic_role {col.semantic_role!r} on {table.table_id}.{col.raw_name}"
                    )
                if (col.semantic_role in ("identity", "freetext") or col.is_identity) and (
                    col.canonical_name is not None
                ):
                    raise ValueError(
                        f"{table.table_id}.{col.raw_name} is identity/freetext and must not carry a canonical_name"
                    )
                if col.feed_mode is not None and col.feed_mode not in VALID_FEED_MODES:
                    raise ValueError(
                        f"invalid feed_mode {col.feed_mode!r} on {table.table_id}.{col.raw_name}"
                    )
                if col.timepoint_unit is not None and col.timepoint_unit not in VALID_TIME_UNITS:
                    raise ValueError(
                        f"invalid timepoint_unit {col.timepoint_unit!r} on {table.table_id}.{col.raw_name}"
                    )
                if col.timepoint_value is not None and not math.isfinite(float(col.timepoint_value)):
                    raise ValueError(
                        f"non-finite timepoint_value on {table.table_id}.{col.raw_name}"
                    )
                if col.signal_kind is not None and col.signal_kind not in VALID_SIGNAL_KINDS:
                    raise ValueError(
                        f"invalid signal_kind {col.signal_kind!r} on {table.table_id}.{col.raw_name}"
                    )
                if col.canonical_name is not None and col.semantic_role not in ("run_id", "media_key"):
                    if col.canonical_name in seen_canon:
                        raise ValueError(
                            f"duplicate canonical_name {col.canonical_name!r} in table {table.table_id!r}"
                        )
                    seen_canon[col.canonical_name] = col.raw_name

    def _canonical_dict(self, *, include_attempts: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "primary_target": self.primary_target,
            "cqa_columns": list(self.cqa_columns),
            "operating_bounds": {
                k: [v[0], v[1]] for k, v in sorted(self.operating_bounds.items())
            },
            "created_by": self.created_by,
            "model": self.model,
            "provider_path": self.provider_path,
            "tables": [asdict(t) for t in self.tables],
        }
        if include_attempts:
            payload["provider_attempts"] = list(self.provider_attempts)
        return payload

    def to_json(self) -> str:
        """Serialize to deterministic JSON (round-trips via `from_json`)."""
        return json.dumps(self._canonical_dict(include_attempts=True), sort_keys=True)

    @classmethod
    def from_json(cls, raw: str) -> HarmonizeSpec:
        """Deserialize a `HarmonizeSpec` from JSON."""
        data = json.loads(raw)
        tables = [
            TableSpec(
                table_id=t["table_id"],
                kind=t["kind"],
                join_key=t["join_key"],
                join_target_key=t.get("join_target_key"),
                time_column=t.get("time_column"),
                time_unit=t.get("time_unit"),
                assay_aggregation=t.get("assay_aggregation"),
                unpivot_timepoints=bool(t.get("unpivot_timepoints", False)),
                columns=[
                    HarmonizeColumnSpec(
                        raw_name=c["raw_name"],
                        canonical_name=c.get("canonical_name"),
                        semantic_role=c["semantic_role"],
                        signal_kind=c.get("signal_kind"),
                        unit_token=c.get("unit_token"),
                        to_base=bool(c.get("to_base", False)),
                        is_identity=bool(c.get("is_identity", False)),
                        note=str(c.get("note") or ""),
                        feed_mode=c.get("feed_mode"),
                        channel_name=c.get("channel_name"),
                        timepoint_value=c.get("timepoint_value"),
                        timepoint_unit=c.get("timepoint_unit"),
                    )
                    for c in t["columns"]
                ],
            )
            for t in data["tables"]
        ]
        bounds = {
            str(k): (
                None if v[0] is None else float(v[0]),
                None if v[1] is None else float(v[1]),
            )
            for k, v in (data.get("operating_bounds") or {}).items()
        }
        return cls(
            tables=tables,
            primary_target=data.get("primary_target"),
            cqa_columns=list(data.get("cqa_columns") or []),
            operating_bounds=bounds,
            created_by=data.get("created_by", "offline"),
            model=data.get("model"),
            provider_path=data.get("provider_path"),
            provider_attempts=list(data.get("provider_attempts") or []),
            schema_version=data.get("schema_version", HARMONIZE_SCHEMA_VERSION),
        )

    def spec_sha256(self) -> str:
        """Content hash of the harmonization rules (independent of runtime attempts)."""
        canonical = json.dumps(self._canonical_dict(include_attempts=False), sort_keys=True)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def bounded_features(self) -> dict[str, dict[str, float | None]]:
        """Structured `{feature: {"lo": ..., "hi": ...}}` view of `operating_bounds`."""
        return {
            str(k): {
                "lo": None if lo is None else float(lo),
                "hi": None if hi is None else float(hi),
            }
            for k, (lo, hi) in sorted(self.operating_bounds.items())
        }

    def setup_bounds(
        self, *, continuous_features: Collection[str] | None = None
    ) -> dict[str, dict[str, float]]:
        """Closed finite bounds ready for campaign `setup.bounds` (`lo < hi`)."""
        allowed = set(continuous_features) if continuous_features is not None else None
        out: dict[str, dict[str, float]] = {}
        for name, (lo, hi) in sorted(self.operating_bounds.items()):
            if allowed is not None and name not in allowed:
                continue
            if lo is None or hi is None:
                continue
            lo_f, hi_f = float(lo), float(hi)
            if math.isfinite(lo_f) and math.isfinite(hi_f) and lo_f < hi_f:
                out[str(name)] = {"lo": lo_f, "hi": hi_f}
        return out

    def cqa_targets(self) -> list[str]:
        """Ordered deduplicated list of declared CQA columns."""
        return list(dict.fromkeys(str(c) for c in self.cqa_columns if str(c).strip()))

    def cqa_bounds(self) -> dict[str, dict[str, float | None]]:
        """Operating bounds restricted to declared CQA columns."""
        cqas = set(self.cqa_targets())
        return {k: v for k, v in self.bounded_features().items() if k in cqas}

    def to_setup_document(
        self,
        *,
        goal: Literal["maximize", "minimize"] = "maximize",
        target_unit: str | None = None,
        continuous_features: Collection[str] | None = None,
    ) -> dict[str, Any]:
        """Build a `setup_settings.normalize_setup`-compatible setup document."""
        return {
            "goal": goal,
            "bounds": self.setup_bounds(continuous_features=continuous_features),
            "linear_constraints": [],
            "target_unit": target_unit,
        }


@dataclass
class HarmonizedPacketResult:
    """Unified run-level frame plus join, unit, censored, and time-series provenance."""

    frame: pd.DataFrame
    column_roles: dict[str, str]
    censored_cells: list[dict[str, Any]]
    join_audit: list[dict[str, Any]]
    timeseries_provenance: dict[str, list[dict[str, Any]]]
    dropped_columns: dict[str, list[str]]
    provenance: dict[str, Any]
    spec: HarmonizeSpec

    def column_roles_dict(self, *, target: str | None = None) -> dict[str, Any]:
        """Build a `kalos.domains.ColumnRoles.from_dict`-compatible schema dict."""
        tgt = target or self.spec.primary_target
        if not tgt or tgt not in self.frame.columns:
            raise ValueError(f"target {tgt!r} is not present in harmonized frame")
        features: list[str] = []
        categoricals: list[str] = []
        ids: list[str] = []
        covariates: list[str] = []
        outputs: list[str] = []
        groups: str | None = None
        strain: str | None = None

        for col_raw in self.frame.columns:
            col = str(col_raw)
            if col == tgt:
                continue
            role = self.column_roles.get(col, "metadata")
            if role == "clone" and strain is None:
                strain = col
            elif role == "batch" and groups is None:
                groups = col
            elif role in ("run_id", "metadata", "clone", "batch"):
                ids.append(col)
            elif role == "covariate":
                covariates.append(col)
            elif role in ("kpp", "cqa", "target"):
                outputs.append(col)
            elif role in ("cpp", "scale", "media_key"):
                features.append(col)
                if not pd.api.types.is_numeric_dtype(self.frame[col]):
                    categoricals.append(col)

        out: dict[str, Any] = {
            "target": tgt,
            "features": features,
            "categoricals": categoricals,
            "ids": ids,
            "covariates": covariates,
            "outputs": outputs,
        }
        if groups is not None:
            out["groups"] = groups
        if strain is not None:
            out["strain"] = strain
        return out


def _clean_key_series(series: pd.Series) -> pd.Series:
    return pd.Series(
        [None if is_null_token(v) else str(v).strip() for v in series.tolist()],
        index=series.index,
        dtype=object,
    )


def _check_unique_keys(keys: pd.Series, *, table_id: str, join_key: str) -> None:
    non_null = [k for k in keys.tolist() if k is not None and k != ""]
    if len(set(non_null)) != len(non_null):
        raise ValueError(
            f"table {table_id!r} has duplicate join keys in {join_key!r}; refusing fan-out join"
        )


def _normalize_tabular_columns(
    df: pd.DataFrame,
    table: TableSpec,
    *,
    anonymizer: Anonymizer,
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]], list[str]]:
    """Transform a non-timeseries table according to its column specs."""
    out_cols: dict[str, pd.Series] = {}
    roles: dict[str, str] = {}
    censored: list[dict[str, Any]] = []
    dropped: list[str] = []

    join_keys = _clean_key_series(df[table.join_key])
    salt: str | None = None

    for col in table.columns:
        if col.raw_name not in df.columns:
            raise KeyError(f"column {col.raw_name!r} missing from table {table.table_id!r}")
        series = df[col.raw_name]

        if col.semantic_role in ("identity", "freetext") or col.is_identity:
            dropped.append(col.raw_name)
            continue

        out_name = col.canonical_name if col.canonical_name else col.raw_name
        if col.raw_name == table.join_key:
            out_name = "run_id" if table.kind != "media_bom" else out_name
            out_cols[out_name] = join_keys
            roles[out_name] = col.semantic_role
            continue

        if col.semantic_role == "batch":
            if salt is None:
                salt = anonymizer.salt if anonymizer.salt is not None else default_salt()
            hashed = [
                None
                if is_null_token(v)
                else f"{_HASHED_GROUP_PREFIX}{_hash(str(v).strip(), salt)}"
                for v in series.tolist()
            ]
            out_cols[out_name] = pd.Series(hashed, index=df.index, dtype=object)
            roles[out_name] = col.semantic_role
            continue

        if col.semantic_role in ("clone", "media_key", "metadata"):
            out_cols[out_name] = _clean_key_series(series)
            roles[out_name] = col.semantic_role
            continue

        parsed_nums: list[float] = []
        col_censored: list[dict[str, Any]] = []
        n_numeric = 0
        n_text = 0
        raw_list = series.tolist()
        for row_idx, raw in enumerate(raw_list):
            if is_null_token(raw):
                parsed_nums.append(math.nan)
                continue
            if is_censored_token(raw):
                col_censored.append(
                    {
                        "table_id": table.table_id,
                        "run_id": join_keys.iloc[row_idx],
                        "column": out_name,
                        "raw_column": col.raw_name,
                        "raw_value": str(raw).strip(),
                    }
                )
                parsed_nums.append(math.nan)
                continue
            num, cell_unit = parse_bioprocess_value(raw)
            if num is None:
                n_text += 1
                parsed_nums.append(math.nan)
                continue
            n_numeric += 1
            if col.to_base:
                tok = cell_unit if is_known_bioprocess_unit(cell_unit) else col.unit_token
                num, _ = convert_bioprocess_value(num, tok)
            parsed_nums.append(float(num))

        force_numeric = col.semantic_role in _NUMERIC_ROLES or col.to_base
        treat_numeric = force_numeric or (
            col.semantic_role in _MAYBE_NUMERIC_ROLES and n_numeric > 0 and n_text == 0
        )
        if treat_numeric:
            out_cols[out_name] = pd.Series(parsed_nums, index=df.index, dtype="float64")
            censored.extend(col_censored)
        else:
            out_cols[out_name] = _clean_key_series(series)
        roles[out_name] = col.semantic_role

    return pd.DataFrame(out_cols, index=df.index), roles, censored, dropped


_WIDE_TIMEPOINT_D_RE = re.compile(
    r"^(?P<prefix>.+?)[_\s-]+(?:d|day)(?P<val>\d+(?:\.\d+)?)(?:\s*[\(\[](?P<unit>[^)\]]+)[\)\]])?$",
    re.I,
)
_WIDE_TIMEPOINT_U_RE = re.compile(
    r"^(?P<prefix>.+?)[_\s-]+(?P<val>\d+(?:\.\d+)?)(?P<u_tok>h|hr|hrs|d|day|days|min)(?:\s*[\(\[](?P<unit>[^)\]]+)[\)\]])?$",
    re.I,
)


def parse_wide_timepoint_header(header: str) -> tuple[str, float, TimeUnit] | None:
    """Parse a wide timepoint header (e.g. `VCD_D0`, `Titer_D14`, `Glucose_72h`)
    into `(signal_prefix, time_value, time_unit)` or `None`."""
    s = header.strip()
    m = _WIDE_TIMEPOINT_D_RE.match(s)
    if m:
        return m.group("prefix").strip(), float(m.group("val")), "d"
    m = _WIDE_TIMEPOINT_U_RE.match(s)
    if m:
        tok = m.group("u_tok").lower()
        t_unit: TimeUnit = "h" if tok.startswith("h") else ("min" if tok == "min" else "d")
        return m.group("prefix").strip(), float(m.group("val")), t_unit
    return None


def validate_harmonize_sources(tables: Mapping[str, pd.DataFrame], spec: HarmonizeSpec) -> None:
    """Check source columns before any joins, conversion or unpivoting."""
    for table in spec.tables:
        if table.table_id not in tables:
            raise KeyError(f"table {table.table_id!r} missing from input tables")
        frame = tables[table.table_id]
        for col in table.columns:
            if col.to_base and col.unit_token is not None:
                check_unit_grounding(col.raw_name, frame[col.raw_name], col.unit_token)
            if not table.unpivot_timepoints or col.timepoint_value is None:
                continue
            parsed = parse_wide_timepoint_header(col.raw_name)
            unit = col.timepoint_unit or table.time_unit or "d"
            if parsed is None or (col.timepoint_value, unit) != parsed[1:]:
                found = f"{parsed[1]} {parsed[2]}" if parsed else "none"
                raise GroundingError(
                    f"Column {col.raw_name[:100]!r}, declared timepoint {col.timepoint_value} {unit}, "
                    f"parsed {found}. State the time in the column header and match its value and unit."
                )


def _timepoint_to_days(value: float, unit: TimeUnit | None) -> float:
    if unit is None or unit == "d":
        return float(value)
    if unit == "h":
        return float(value) / 24.0
    if unit == "min":
        return float(value) / 1440.0
    return float(value)


def unpivot_wide_timepoints(
    df: pd.DataFrame,
    *,
    id_columns: Collection[str],
    time_column: str = "time_d",
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Unpivot wide timepoint columns (e.g. `VCD_D0..D14`, `Titer_D3..D14`) into
    long format `(id_columns..., time_d, <prefix_1>, <prefix_2>, ...)`.

    Returns `(long_df, grouped_columns_by_prefix)`.
    """
    id_cols = [c for c in id_columns if c in df.columns]
    groups: dict[str, list[tuple[str, float]]] = {}
    for col_raw in df.columns:
        col = str(col_raw)
        if col in id_cols:
            continue
        parsed = parse_wide_timepoint_header(col)
        if parsed is None:
            continue
        prefix, val, t_unit = parsed
        groups.setdefault(prefix, []).append((col, _timepoint_to_days(val, t_unit)))

    # Keep only prefixes with >= 2 distinct timepoints (avoids false positives on single-column names)
    matched = {
        prefix: cols
        for prefix, cols in groups.items()
        if len({t_d for _, t_d in cols}) >= 2
    }
    if not matched:
        return pd.DataFrame(columns=[*id_cols, time_column]), {}

    all_times = sorted({t_d for cols in matched.values() for _, t_d in cols})
    lookup: dict[tuple[str, float], str] = {
        (prefix, t_d): col_name
        for prefix, cols in matched.items()
        for col_name, t_d in cols
    }
    prefixes = list(matched.keys())
    long_rows: list[dict[str, Any]] = []
    for row_idx in range(len(df)):
        base = {id_c: df.iloc[row_idx][id_c] for id_c in id_cols}
        for t_d in all_times:
            rec: dict[str, Any] = {**base, time_column: t_d}
            has_any = False
            for prefix in prefixes:
                src_col = lookup.get((prefix, t_d))
                if src_col is not None:
                    val = df.iloc[row_idx][src_col]
                    rec[prefix] = val
                    if not is_null_token(val):
                        has_any = True
                else:
                    rec[prefix] = None
            if has_any:
                long_rows.append(rec)

    long_df = pd.DataFrame(long_rows, columns=[*id_cols, time_column, *prefixes])
    grouped_cols = {prefix: [c for c, _ in cols] for prefix, cols in matched.items()}
    return long_df, grouped_cols


def _aggregate_longitudinal_assays(
    raw_df: pd.DataFrame,
    t_spec: TableSpec,
    *,
    anonymizer: Anonymizer,
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]], list[str], list[str]]:
    """Aggregate repeated-key longitudinal `assay_endpoints` rows per `run_id`
    according to `t_spec.assay_aggregation` (`latest`, `final`, `mean`, `max`, `min`, `auc`)."""
    agg = t_spec.assay_aggregation
    if agg is None:
        raise ValueError("assay_aggregation is required for longitudinal assay aggregation")

    norm_df, roles, censored, dropped = _normalize_tabular_columns(
        raw_df, t_spec, anonymizer=anonymizer
    )
    warnings: list[str] = []
    raw_ids = ["" if is_null_token(v) else str(v).strip() for v in raw_df[t_spec.join_key].tolist()]
    valid_mask = [rid != "" for rid in raw_ids]
    if not all(valid_mask):
        warnings.append(
            f"dropped {sum(1 for keep in valid_mask if not keep)} longitudinal assay row(s) with blank {t_spec.join_key!r}"
        )

    keep_indices = [i for i, keep in enumerate(valid_mask) if keep]
    if not keep_indices:
        empty_cols = [c for c in norm_df.columns]
        return pd.DataFrame(columns=empty_cols), roles, censored, dropped, warnings

    time_days_all: np.ndarray | None = None
    if t_spec.time_column and t_spec.time_column in raw_df.columns:
        time_days_all = _parse_times_to_days(raw_df[t_spec.time_column], t_spec.time_unit or "d")

    # Exclude raw time_column from run-level aggregated outputs so it doesn't leak as a cpp feature.
    time_out_col: str | None = None
    if t_spec.time_column:
        t_col_spec = next((c for c in t_spec.columns if c.raw_name == t_spec.time_column), None)
        if t_col_spec is not None and t_col_spec.raw_name != t_spec.join_key:
            time_out_col = t_col_spec.canonical_name if t_col_spec.canonical_name else t_col_spec.raw_name

    # Build censored index lookup `(row_idx, out_col)` to preserve `<LOD`/`BLQ` at final timepoint.
    censored_positions: set[tuple[int, str]] = set()
    col_specs_by_out: dict[str, HarmonizeColumnSpec] = {}
    for col in t_spec.columns:
        if col.semantic_role in ("identity", "freetext") or col.is_identity:
            continue
        out_name = "run_id" if col.raw_name == t_spec.join_key else (col.canonical_name or col.raw_name)
        col_specs_by_out[out_name] = col
        if pd.api.types.is_float_dtype(norm_df[out_name].dtype) if out_name in norm_df.columns else False:
            for idx in keep_indices:
                if is_censored_token(raw_df.iloc[idx][col.raw_name]):
                    censored_positions.add((idx, out_name))

    if time_days_all is not None:
        for item in censored:
            # Enrich censored records with time_d when matching row time is finite.
            rid = item.get("run_id")
            raw_col = item.get("raw_column")
            if rid is not None and isinstance(raw_col, str) and raw_col in raw_df.columns:
                matching = [
                    i for i in keep_indices
                    if raw_ids[i] == rid and str(raw_df.iloc[i][raw_col]).strip() == item.get("raw_value")
                ]
                if matching and math.isfinite(float(time_days_all[matching[0]])):
                    item.setdefault("time_d", float(time_days_all[matching[0]]))

    ordered_runs = list(dict.fromkeys(raw_ids[i] for i in keep_indices))
    run_to_indices: dict[str, list[int]] = {rid: [] for rid in ordered_runs}
    for idx in keep_indices:
        run_to_indices[raw_ids[idx]].append(idx)

    out_columns = [str(c) for c in norm_df.columns if str(c) != time_out_col]
    out_roles = {k: v for k, v in roles.items() if k != time_out_col}
    rows_out: list[dict[str, Any]] = []

    for rid in ordered_runs:
        idxs = np.array(run_to_indices[rid], dtype=int)
        if time_days_all is not None:
            t_raw = time_days_all[idxs]
            fin_t = np.isfinite(t_raw)
            if not fin_t.all():
                warnings.append(
                    f"ignored {int((~fin_t).sum())} longitudinal assay row(s) with non-finite time for {rid!r}"
                )
            valid_idxs = idxs[fin_t]
            t_valid = t_raw[fin_t]
            if len(t_valid) > 0:
                order = np.argsort(t_valid, kind="mergesort")
                valid_idxs = valid_idxs[order]
                t_valid = t_valid[order]
        else:
            valid_idxs = idxs
            t_valid = np.arange(len(idxs), dtype=float)

        rec: dict[str, Any] = {"run_id": rid}
        for col_name in out_columns:
            if col_name == "run_id":
                continue
            series = norm_df[col_name]
            is_num = pd.api.types.is_numeric_dtype(series.dtype)
            if not is_num:
                series_vals = series.tolist()
                non_null_vals = [
                    series_vals[int(i)]
                    for i in valid_idxs.tolist()
                    if not is_null_token(series_vals[int(i)])
                ]
                rec[col_name] = non_null_vals[-1] if non_null_vals else None
                continue

            raw_name = col_specs_by_out[col_name].raw_name
            vals = series.to_numpy(dtype=float)[valid_idxs]
            fin_mask = np.isfinite(vals)
            fin_vals = vals[fin_mask]

            if agg in ("latest", "final"):
                # Pick the latest row where the raw cell was non-null (either numeric or censored).
                # If that latest measurement is censored (<LOD/BLQ), keep NaN rather than backfilling.
                chosen = math.nan
                for pos in range(len(valid_idxs) - 1, -1, -1):
                    row_i = int(valid_idxs[pos])
                    if (row_i, col_name) in censored_positions:
                        chosen = math.nan
                        break
                    if math.isfinite(float(vals[pos])):
                        chosen = float(vals[pos])
                        break
                    if not is_null_token(raw_df.iloc[row_i][raw_name]):
                        chosen = math.nan
                        break
                rec[col_name] = chosen
            elif agg == "mean":
                rec[col_name] = float(np.mean(fin_vals)) if len(fin_vals) > 0 else math.nan
            elif agg == "max":
                rec[col_name] = float(np.max(fin_vals)) if len(fin_vals) > 0 else math.nan
            elif agg == "min":
                rec[col_name] = float(np.min(fin_vals)) if len(fin_vals) > 0 else math.nan
            elif agg == "auc":
                fin_t_vals = t_valid[fin_mask]
                if len(fin_vals) >= 2 and float(fin_t_vals[-1]) > float(fin_t_vals[0]):
                    rec[col_name] = _trapezoid(fin_vals, fin_t_vals)
                else:
                    rec[col_name] = math.nan

        rows_out.append(rec)

    agg_df = pd.DataFrame(rows_out, columns=out_columns)
    for col_name in out_columns:
        if col_name != "run_id" and pd.api.types.is_numeric_dtype(norm_df[col_name].dtype):
            agg_df[col_name] = agg_df[col_name].astype("float64")
    return agg_df, out_roles, censored, dropped, warnings


def _extract_unpivoted_timeseries_table(
    raw_df: pd.DataFrame,
    t_spec: TableSpec,
    primary_target: str | None,
    *,
    cqa_columns: Collection[str] = (),
    anonymizer: Anonymizer | None = None,
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Unpivot wide timepoint columns (e.g. `VCD_D0..D14`) into long format and extract
    time-series features, preserving any static run-level columns in the same table."""
    anon = anonymizer if anonymizer is not None else Anonymizer()
    cqa_set = set(cqa_columns)
    tp_cols = [c for c in t_spec.columns if c.timepoint_value is not None and c.signal_kind is not None]
    static_cols = [
        c
        for c in t_spec.columns
        if c.raw_name == t_spec.join_key
        or (c.timepoint_value is None and c.semantic_role not in ("identity", "freetext") and not c.is_identity)
    ]
    dropped = [
        c.raw_name
        for c in t_spec.columns
        if c.semantic_role in ("identity", "freetext") or c.is_identity
    ]

    # Group wide timepoint columns into logical signal series `(signal_kind, series_key)`.
    def _series_key(col: HarmonizeColumnSpec) -> str:
        if col.channel_name:
            return col.channel_name
        parsed = parse_wide_timepoint_header(col.raw_name)
        if parsed is not None:
            return parsed[0]
        return col.signal_kind or col.raw_name

    # First check if a signal_kind has >1 distinct series prefix (e.g. FeedA vs FeedB)
    prefixes_by_kind: dict[SignalKind, list[str]] = {}
    for c in tp_cols:
        assert c.signal_kind is not None
        sk = _series_key(c)
        plist = prefixes_by_kind.setdefault(c.signal_kind, [])
        if sk not in plist:
            plist.append(sk)

    series_map: dict[tuple[SignalKind, str], list[HarmonizeColumnSpec]] = {}
    for c in tp_cols:
        assert c.signal_kind is not None
        sk = _series_key(c)
        series_map.setdefault((c.signal_kind, sk), []).append(c)

    all_times = sorted(
        {
            _timepoint_to_days(float(c.timepoint_value), c.timepoint_unit or t_spec.time_unit)
            for c in tp_cols
            if c.timepoint_value is not None
        }
    )
    time_col_name = "__kalos_unpivot_time_d__"
    series_names: dict[tuple[SignalKind, str], str] = {}
    used_col_names: set[str] = {t_spec.join_key, time_col_name}
    for key in series_map:
        kind, sk = key
        base = sk if len(prefixes_by_kind[kind]) > 1 else str(kind)
        cand = base
        idx = 2
        while cand in used_col_names:
            cand = f"{base}_{idx}"
            idx += 1
        used_col_names.add(cand)
        series_names[key] = cand

    cell_lookup: dict[tuple[tuple[SignalKind, str], float], HarmonizeColumnSpec] = {}
    for key, cols in series_map.items():
        for c in cols:
            assert c.timepoint_value is not None
            t_d = _timepoint_to_days(float(c.timepoint_value), c.timepoint_unit or t_spec.time_unit)
            cell_lookup[(key, t_d)] = c

    long_rows: list[dict[str, Any]] = []
    for row_idx in range(len(raw_df)):
        rid = raw_df.iloc[row_idx][t_spec.join_key]
        for t_d in all_times:
            rec: dict[str, Any] = {t_spec.join_key: rid, time_col_name: t_d}
            has_any = False
            for key, out_col in series_names.items():
                src = cell_lookup.get((key, t_d))
                if src is not None:
                    val = raw_df.iloc[row_idx][src.raw_name]
                    # Each timepoint has its own grounded default. Converting
                    # after stacking would apply the first header to every day.
                    if src.to_base:
                        num, cell_unit = parse_bioprocess_value(val)
                        if num is not None:
                            val, _ = convert_bioprocess_value(num, cell_unit or src.unit_token)
                    rec[out_col] = val
                    if not is_null_token(val):
                        has_any = True
                else:
                    rec[out_col] = None
            if has_any:
                long_rows.append(rec)

    long_df = pd.DataFrame(
        long_rows,
        columns=[t_spec.join_key, time_col_name, *series_names.values()],
    )
    sigs: list[SignalMapping] = []
    for key, cols in series_map.items():
        kind, sk = key
        rep = cols[0]
        multi = len(prefixes_by_kind[kind]) > 1
        sigs.append(
            SignalMapping(
                raw_name=series_names[key],
                signal_kind=kind,
                feed_mode=rep.feed_mode or "auto",
                channel_name=(rep.channel_name or (channel_slug(sk) if multi else None)),
            )
        )

    ts_res = extract_timeseries_features(
        long_df,
        run_id_column=t_spec.join_key,
        time_column=time_col_name,
        time_unit="d",
        signals=sigs,
    )
    frame = ts_res.frame
    roles = {"run_id": "run_id"} | {
        str(col): (
            "target"
            if str(col) == primary_target
            else ("cqa" if str(col) in cqa_set else "kpp")
        )
        for col in frame.columns
        if str(col) != "run_id"
    }
    censored = [{"table_id": t_spec.table_id, **c} for c in ts_res.censored_cells]
    prov = [p.to_dict() for p in ts_res.provenance]
    warnings = list(ts_res.warnings)

    # Merge any static columns (e.g. Clone, Scale, Media) from the wide table
    non_key_static = [c for c in static_cols if c.raw_name != t_spec.join_key]
    if non_key_static:
        static_spec = TableSpec(
            table_id=t_spec.table_id,
            kind="run_metadata",
            join_key=t_spec.join_key,
            columns=static_cols,
        )
        st_df, st_roles, st_cens, _st_drop = _normalize_tabular_columns(
            raw_df, static_spec, anonymizer=anon
        )
        _check_unique_keys(st_df["run_id"], table_id=t_spec.table_id, join_key=t_spec.join_key)
        censored.extend(st_cens)
        # Keep static columns first after run_id, then extracted timeseries features
        st_valid = st_df[st_df["run_id"].notna()]
        frame = st_valid.merge(frame, on="run_id", how="left", sort=False)
        for col, role in st_roles.items():
            roles[col] = role

    return frame, roles, censored, prov, dropped, warnings


def _extract_timeseries_table(
    raw_df: pd.DataFrame,
    t_spec: TableSpec,
    primary_target: str | None,
    *,
    cqa_columns: Collection[str] = (),
    anonymizer: Anonymizer | None = None,
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Run `extract_timeseries_features` for one timeseries `TableSpec`."""
    if t_spec.unpivot_timepoints:
        return _extract_unpivoted_timeseries_table(
            raw_df,
            t_spec,
            primary_target,
            cqa_columns=cqa_columns,
            anonymizer=anonymizer,
        )

    cqa_set = set(cqa_columns)
    sigs = [
        SignalMapping(
            raw_name=c.raw_name,
            signal_kind=c.signal_kind,
            unit_token=c.unit_token,
            to_base=c.to_base,
            feed_mode=c.feed_mode or "auto",
            channel_name=c.channel_name,
        )
        for c in t_spec.columns
        if c.signal_kind is not None
    ]
    ts_res = extract_timeseries_features(
        raw_df,
        run_id_column=t_spec.join_key,
        time_column=t_spec.time_column or "",
        time_unit=t_spec.time_unit or "h",
        signals=sigs,
    )
    frame = ts_res.frame
    roles = {"run_id": "run_id"} | {
        str(col): (
            "target"
            if str(col) == primary_target
            else ("cqa" if str(col) in cqa_set else "kpp")
        )
        for col in frame.columns
        if str(col) != "run_id"
    }
    censored = [{"table_id": t_spec.table_id, **c} for c in ts_res.censored_cells]
    prov = [p.to_dict() for p in ts_res.provenance]
    dropped = [
        c.raw_name
        for c in t_spec.columns
        if c.semantic_role in ("identity", "freetext") or c.is_identity
    ]
    return frame, roles, censored, prov, dropped, ts_res.warnings


def _select_backbone_index(tables: list[TableSpec]) -> int:
    for idx, t in enumerate(tables):
        if t.kind == "run_metadata":
            return idx
    for idx, t in enumerate(tables):
        if t.kind in ("assay_endpoints", "timeseries"):
            return idx
    return 0


def _resolve_join_target_column(
    backbone: pd.DataFrame,
    backbone_spec: TableSpec,
    target_key: str,
) -> str:
    if target_key in backbone.columns:
        return target_key
    for col in backbone_spec.columns:
        if col.raw_name == target_key and col.canonical_name and col.canonical_name in backbone.columns:
            return col.canonical_name
    raise KeyError(f"join_target_key {target_key!r} not found in backbone table")


def _merge_secondary_with_audit(
    backbone: pd.DataFrame,
    secondary: pd.DataFrame,
    *,
    left_on: str,
    right_on: str,
    t_spec: TableSpec,
    secondary_roles: dict[str, str],
    column_roles: dict[str, str],
    join_audit: list[dict[str, Any]],
    warnings: list[str],
) -> pd.DataFrame:
    left_vals = {str(v).strip() for v in backbone[left_on].tolist() if not is_null_token(v)}
    right_vals = {str(v).strip() for v in secondary[right_on].tolist() if not is_null_token(v)}
    join_audit.append(
        {
            "table_id": t_spec.table_id,
            "kind": t_spec.kind,
            "left_key": left_on,
            "right_key": t_spec.join_key if t_spec.kind != "media_bom" else right_on,
            "matched_count": len(left_vals & right_vals),
            "unmatched_backbone": sorted(left_vals - right_vals),
            "orphan_secondary": sorted(right_vals - left_vals),
        }
    )

    sec_valid = secondary[secondary[right_on].notna()]
    rename_map: dict[str, str] = {}
    existing = set(backbone.columns)
    for col in sec_valid.columns:
        if col == right_on:
            continue
        if col in existing:
            new_name = f"{t_spec.table_id}__{col}"
            rename_map[col] = new_name
            warnings.append(
                f"column {col!r} from table {t_spec.table_id!r} collided with backbone; renamed to {new_name!r}"
            )
    renamed_sec = sec_valid.rename(columns=rename_map) if rename_map else sec_valid
    for orig_col, role in secondary_roles.items():
        if orig_col == right_on:
            continue
        column_roles[rename_map.get(orig_col, orig_col)] = role

    if left_on == right_on:
        return backbone.merge(renamed_sec, on=left_on, how="left", sort=False)
    merged = backbone.merge(renamed_sec, left_on=left_on, right_on=right_on, how="left", sort=False)
    if right_on in merged.columns and right_on not in backbone.columns:
        merged = merged.drop(columns=[right_on])
    return merged


def _frame_digest(df: pd.DataFrame) -> str:
    payload = df.to_json(orient="split", double_precision=12)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def execute_harmonize_spec(
    tables: Mapping[str, pd.DataFrame],
    spec: HarmonizeSpec,
    *,
    source_hashes: Mapping[str, str] | None = None,
    anonymizer: Anonymizer | None = None,
) -> HarmonizedPacketResult:
    """Deterministically execute `spec` across `tables`, returning a unified frame + provenance."""
    spec.validate()
    anon = anonymizer if anonymizer is not None else Anonymizer()

    validate_harmonize_sources(tables, spec)

    backbone_idx = _select_backbone_index(spec.tables)
    backbone_spec = spec.tables[backbone_idx]
    backbone_df_raw = tables[backbone_spec.table_id]

    all_censored: list[dict[str, Any]] = []
    dropped_by_table: dict[str, list[str]] = {}
    ts_provenance: dict[str, list[dict[str, Any]]] = {}
    join_audit: list[dict[str, Any]] = []
    warnings: list[str] = []
    column_roles: dict[str, str] = {}

    if backbone_spec.kind == "timeseries":
        backbone, b_roles, b_cens, b_prov, b_drop, b_warn = _extract_timeseries_table(
            backbone_df_raw,
            backbone_spec,
            spec.primary_target,
            cqa_columns=spec.cqa_columns,
            anonymizer=anon,
        )
        column_roles.update(b_roles)
        all_censored.extend(b_cens)
        ts_provenance[backbone_spec.table_id] = b_prov
        dropped_by_table[backbone_spec.table_id] = b_drop
        warnings.extend(b_warn)
    elif backbone_spec.kind == "assay_endpoints" and backbone_spec.assay_aggregation is not None:
        backbone, b_roles, b_cens, b_drop, b_warn = _aggregate_longitudinal_assays(
            backbone_df_raw, backbone_spec, anonymizer=anon
        )
        column_roles.update(b_roles)
        all_censored.extend(b_cens)
        dropped_by_table[backbone_spec.table_id] = b_drop
        warnings.extend(b_warn)
    else:
        backbone, b_roles, b_cens, b_drop = _normalize_tabular_columns(
            backbone_df_raw, backbone_spec, anonymizer=anon
        )
        _check_unique_keys(
            backbone["run_id"], table_id=backbone_spec.table_id, join_key=backbone_spec.join_key
        )
        column_roles.update(b_roles)
        all_censored.extend(b_cens)
        dropped_by_table[backbone_spec.table_id] = b_drop

    ordered_secondary = [t for i, t in enumerate(spec.tables) if i != backbone_idx]
    ordered_secondary.sort(key=lambda t: (0 if t.kind == "media_bom" else 1, t.table_id))

    for t_spec in ordered_secondary:
        raw_df = tables[t_spec.table_id]
        if t_spec.kind == "timeseries":
            sec_df, sec_roles, sec_cens, sec_prov, sec_drop, sec_warn = _extract_timeseries_table(
                raw_df,
                t_spec,
                spec.primary_target,
                cqa_columns=spec.cqa_columns,
                anonymizer=anon,
            )
            all_censored.extend(sec_cens)
            ts_provenance[t_spec.table_id] = sec_prov
            dropped_by_table[t_spec.table_id] = sec_drop
            warnings.extend(sec_warn)
            left_on, right_on = "run_id", "run_id"
        elif t_spec.kind == "assay_endpoints" and t_spec.assay_aggregation is not None:
            sec_df, sec_roles, sec_cens, sec_drop, sec_warn = _aggregate_longitudinal_assays(
                raw_df, t_spec, anonymizer=anon
            )
            all_censored.extend(sec_cens)
            dropped_by_table[t_spec.table_id] = sec_drop
            warnings.extend(sec_warn)
            left_on, right_on = "run_id", "run_id"
        else:
            sec_df, sec_roles, sec_cens, sec_drop = _normalize_tabular_columns(
                raw_df, t_spec, anonymizer=anon
            )
            all_censored.extend(sec_cens)
            dropped_by_table[t_spec.table_id] = sec_drop
            if t_spec.kind == "media_bom":
                key_spec = next(c for c in t_spec.columns if c.raw_name == t_spec.join_key)
                right_on = key_spec.canonical_name if key_spec.canonical_name else key_spec.raw_name
                _check_unique_keys(sec_df[right_on], table_id=t_spec.table_id, join_key=t_spec.join_key)
                left_on = _resolve_join_target_column(
                    backbone, backbone_spec, t_spec.join_target_key or ""
                )
            else:
                left_on, right_on = "run_id", "run_id"
                _check_unique_keys(sec_df[right_on], table_id=t_spec.table_id, join_key=t_spec.join_key)

        backbone = _merge_secondary_with_audit(
            backbone,
            sec_df,
            left_on=left_on,
            right_on=right_on,
            t_spec=t_spec,
            secondary_roles=sec_roles,
            column_roles=column_roles,
            join_audit=join_audit,
            warnings=warnings,
        )

    spec_hash = spec.spec_sha256()
    sorted_sources = dict(sorted((source_hashes or {}).items()))
    packet_hash_input = json.dumps(
        {
            "spec_sha256": spec_hash,
            "source_hashes": sorted_sources,
            "frame_sha256": _frame_digest(backbone),
        },
        sort_keys=True,
    )
    packet_sha256 = hashlib.sha256(packet_hash_input.encode("utf-8")).hexdigest()

    provenance = {
        "schema_version": HARMONIZE_SCHEMA_VERSION,
        "spec_sha256": spec_hash,
        "packet_sha256": packet_sha256,
        "source_hashes": sorted_sources,
        "n_runs": int(len(backbone)),
        "n_columns": int(len(backbone.columns)),
        "primary_target": spec.primary_target,
        "cqa_columns": list(spec.cqa_columns),
        "warnings": list(warnings),
    }

    return HarmonizedPacketResult(
        frame=backbone,
        column_roles=column_roles,
        censored_cells=all_censored,
        join_audit=join_audit,
        timeseries_provenance=ts_provenance,
        dropped_columns=dropped_by_table,
        provenance=provenance,
        spec=spec,
    )


__all__ = [
    "HARMONIZE_SCHEMA_VERSION",
    "VALID_ASSAY_AGGREGATIONS",
    "VALID_SEMANTIC_ROLES",
    "VALID_TABLE_KINDS",
    "AssayAggregation",
    "HarmonizeColumnSpec",
    "HarmonizeSpec",
    "HarmonizedPacketResult",
    "SemanticRole",
    "TableKind",
    "TableSpec",
    "execute_harmonize_spec",
    "parse_wide_timepoint_header",
    "unpivot_wide_timepoints",
]
