"""Deterministic run-sheet normalization: units, canonical names, and a plan.

Import-light by design (stdlib + `re` + `pandas` + the anonymizer's identity
rules only) - this package must stay usable anywhere `kalos.kit` is, without
ever pulling in torch/botorch/gpytorch. No top-level import of `anthropic` or
`pydantic` happens here either (see `llm.py`) - those are lazy-imported only
inside the live LLM call, so this package stays usable without the
`normalize` extra installed. `offline_plan`/`propose_plan`'s offline fallback
never touches the network; the live LLM path only activates when
`credentials_available()` is true, and always falls back to the offline path
on any failure.
"""
from __future__ import annotations

from .apply import NormalizedResult, apply_plan
from .config import NormalizeConfig, credentials_available, load_config
from .harmonize_llm import (
    build_packet_payload,
    draft_harmonize_spec,
    draft_harmonize_spec_offline,
    harmonize_spec_validator,
)
from .harmonize_spec import (
    HARMONIZE_SCHEMA_VERSION,
    HarmonizeColumnSpec,
    HarmonizedPacketResult,
    HarmonizeSpec,
    SemanticRole,
    TableKind,
    TableSpec,
    execute_harmonize_spec,
)
from .llm import offline_plan, propose_plan
from .payload import build_payload
from .plan import ColumnPlan, ColumnProvenance, NormalizationPlan
from .synonyms import Role, guess_role, snake_canonical
from .timeseries import (
    RunTimeseriesProvenance,
    SignalKind,
    SignalMapping,
    TimeseriesExtractionResult,
    TimeUnit,
    extract_timeseries_features,
)
from .units import canonical_suffix, convert, parse_value

__all__ = [
    "HARMONIZE_SCHEMA_VERSION",
    "ColumnPlan",
    "ColumnProvenance",
    "HarmonizeColumnSpec",
    "HarmonizeSpec",
    "HarmonizedPacketResult",
    "NormalizationPlan",
    "NormalizeConfig",
    "NormalizedResult",
    "Role",
    "RunTimeseriesProvenance",
    "SemanticRole",
    "SignalKind",
    "SignalMapping",
    "TableKind",
    "TableSpec",
    "TimeUnit",
    "TimeseriesExtractionResult",
    "apply_plan",
    "build_packet_payload",
    "build_payload",
    "canonical_suffix",
    "convert",
    "credentials_available",
    "draft_harmonize_spec",
    "draft_harmonize_spec_offline",
    "execute_harmonize_spec",
    "extract_timeseries_features",
    "guess_role",
    "harmonize_spec_validator",
    "load_config",
    "offline_plan",
    "parse_value",
    "propose_plan",
    "snake_canonical",
]
