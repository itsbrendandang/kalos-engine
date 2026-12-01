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
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import pandas as pd

from kalos.data.anonymizer import Anonymizer, _hash, default_salt

from .timeseries import (
    VALID_SIGNAL_KINDS,
    VALID_TIME_UNITS,
    SignalKind,
    SignalMapping,
    TimeUnit,
    convert_bioprocess_value,
    extract_timeseries_features,
    is_censored_token,
    is_known_bioprocess_unit,
    is_null_token,
    parse_bioprocess_value,
)

HARMONIZE_SCHEMA_VERSION = "kalos-harmonize/1"

TableKind = Literal["run_metadata", "timeseries", "assay_endpoints", "media_bom"]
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

            if table.kind == "timeseries":
                if not table.time_column or table.time_column not in raw_set:
                    raise ValueError(
                        f"timeseries table {table.table_id!r} requires time_column in its columns"
                    )
                if table.time_unit not in VALID_TIME_UNITS:
                    raise ValueError(
                        f"timeseries table {table.table_id!r} requires valid time_unit, got {table.time_unit!r}"
                    )

            seen_canon: dict[str, str] = {}
            seen_signals: set[str] = set()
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
                if col.signal_kind is not None:
                    if col.signal_kind not in VALID_SIGNAL_KINDS:
                        raise ValueError(
                            f"invalid signal_kind {col.signal_kind!r} on {table.table_id}.{col.raw_name}"
                        )
                    if col.signal_kind in seen_signals:
                        raise ValueError(
                            f"duplicate signal_kind {col.signal_kind!r} in table {table.table_id!r}"
                        )
                    seen_signals.add(col.signal_kind)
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
                columns=[HarmonizeColumnSpec(**c) for c in t["columns"]],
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


def _extract_timeseries_table(
    raw_df: pd.DataFrame,
    t_spec: TableSpec,
    primary_target: str | None,
) -> tuple[pd.DataFrame, dict[str, str], list[dict[str, Any]], list[dict[str, Any]], list[str], list[str]]:
    """Run `extract_timeseries_features` for one timeseries `TableSpec`."""
    sigs = [
        SignalMapping(
            raw_name=c.raw_name,
            signal_kind=c.signal_kind,
            unit_token=c.unit_token,
            to_base=c.to_base,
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
        str(col): ("target" if str(col) == primary_target else "kpp")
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

    for table_spec in spec.tables:
        if table_spec.table_id not in tables:
            raise KeyError(f"table {table_spec.table_id!r} missing from input tables")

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
            backbone_df_raw, backbone_spec, spec.primary_target
        )
        column_roles.update(b_roles)
        all_censored.extend(b_cens)
        ts_provenance[backbone_spec.table_id] = b_prov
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
                raw_df, t_spec, spec.primary_target
            )
            all_censored.extend(sec_cens)
            ts_provenance[t_spec.table_id] = sec_prov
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
    "VALID_SEMANTIC_ROLES",
    "VALID_TABLE_KINDS",
    "HarmonizeColumnSpec",
    "HarmonizeSpec",
    "HarmonizedPacketResult",
    "SemanticRole",
    "TableKind",
    "TableSpec",
    "execute_harmonize_spec",
]
