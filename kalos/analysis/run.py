"""Kalos portal — the science: run the engine on an arbitrary uploaded run sheet.

Outcome-like columns are candidate TARGETS and are excluded from input features
so the model never "predicts" titer from another measured output (leakage).

The analysis pipeline lives in `kalos.analysis.stages` (`prepare`, `trust`,
`propose`, `explain`, `assemble`). This module owns the seeded execution scope
and re-exports legacy helpers imported by callers and tests.
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd

from kalos.analysis.parts.anonymize import (
    _anonymize_result,
    anonymize_parsed,
    anonymize_rejection,
    anonymize_sheet_rejection,
    sheet_alias,
)
from kalos.analysis.parts.columns import (
    AUTO_CATEGORICAL_MAX_LEVELS,
    _dedupe_columns,
    _numeric_cols,
    _resolve_columns,
)
from kalos.analysis.parts.diagnostics import (
    _data_drops_block,
    _data_findings,
    _with_data_findings,
)
from kalos.analysis.parts.identifiers import (
    _is_identifier_name,
    identifier_pattern,
    is_identifier_name,
)
from kalos.analysis.parts.intervals import (
    calibrate_shift_weighted,
    interval_method_summary,
    proposal_interval_fields,
)
from kalos.analysis.parts.noise_blocks import (
    _alternative_scale_block,
    _noise_block,
)
from kalos.analysis.parts.policy import (
    _ERR_VALIDATION_FAILED,
    ANALYZE_SEED,
    CONFORMAL_ALPHA,
    CONSTRAINT_MIN_ROWS,
    CV_N_REPEATS,
    CV_TOPK_K,
    DRIVER_FDR_Q,
    DRIVER_TOP_K,
    GATE_MIN_N_INFEASIBLE,
    GROUP_MEAN_BASELINE_MIN_GROUPS,
    INTERVAL_LEVELS,
    LOGO_MAX_GROUPS,
    RELIABILITY_SPEARMAN_FLOOR,
    validation_mode,
)
from kalos.analysis.parts.proposals import _annotate, _encode_pending
from kalos.analysis.parts.ranges import _absent_is_zero_columns, _physical_range
from kalos.analysis.parts.refusals import (
    _ERR_NO_PROCESS_INPUTS,
    _refuse_unusable_target,
    _too_few_rows,
    _validate_constraint,
)
from kalos.analysis.stages import (
    assemble_result,
    compute_drivers,
    compute_post_fit_diagnostics,
    evaluate_trust,
    explain_surrogate,
    prepare_analysis,
    run_proposals,
)
from kalos.core.gp_shape import gp_shape_report
from kalos.data.anonymizer import _hash
from kalos.domains import BIOPROCESS_PROFILE, ColumnRoles, DomainProfile
from kalos.ingest.uploads import MAX_FIT_ROWS

# Re-exported: each name below was defined in this module before the split into
# `kalos.portal.analysis_parts`; callers and tests keep importing it from here.
__all__ = [
    "ANALYZE_SEED", "AUTO_CATEGORICAL_MAX_LEVELS", "CONFORMAL_ALPHA", "CONSTRAINT_MIN_ROWS",
    "CV_N_REPEATS", "CV_TOPK_K", "DRIVER_FDR_Q", "DRIVER_TOP_K", "GATE_MIN_N_INFEASIBLE",
    "GROUP_MEAN_BASELINE_MIN_GROUPS", "LOGO_MAX_GROUPS", "RELIABILITY_SPEARMAN_FLOOR",
    "_ERR_NO_PROCESS_INPUTS", "_ERR_VALIDATION_FAILED", "_absent_is_zero_columns",
    "_alternative_scale_block", "_annotate", "_anonymize_result", "_data_drops_block",
    "_data_findings", "_dedupe_columns", "_encode_pending", "_noise_block", "_numeric_cols",
    "_physical_range", "_refuse_unusable_target", "_resolve_columns", "_too_few_rows",
    "_validate_constraint", "_with_data_findings", "anonymize_parsed", "anonymize_rejection",
    "anonymize_sheet_rejection", "identifier_pattern", "is_identifier_name", "sheet_alias",
    "validation_mode",
]

# NOTE: `kalos.core.evaluation`, `kalos.core.optimize`, `kalos.core.surrogate`,
# and `torch` are intentionally NOT imported at module level here or in
# `kalos.analysis.stages.*` so importing `kalos.portal.analysis` stays torch-free.
PROPOSAL_FIT_RESTARTS = 3


@contextlib.contextmanager
def _seeded_analysis(seed: int = ANALYZE_SEED) -> Iterator[int]:
    """Lock-free execution scope for a seeded analysis.

    All stochastic analysis stages use explicit local RNGs (`np.random.default_rng`,
    `torch.Generator`, seeded BoTorch samplers/initializers) rather than mutating
    process-global numpy/torch RNG state, so concurrent analyses across threads
    run in parallel without a global lock.
    """
    yield int(seed)


def _validate_cqa_inputs(
    constraint: Mapping[str, Any] | None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None,
) -> None:
    """Validate `constraint` (legacy floor or lower/upper) and `cqa_constraints`."""
    if constraint is not None:
        if "floor" in constraint or ("lower" not in constraint and "upper" not in constraint):
            _validate_constraint(constraint)
        else:
            col = constraint.get("column")
            if not isinstance(col, str) or not col.strip():
                raise ValueError("constraint.column must be a non-empty column name")
            for key in ("lower", "upper"):
                val = constraint.get(key)
                if val is not None and (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    raise ValueError(f"constraint.{key} must be a finite number")
            if (
                constraint.get("lower") is not None
                and constraint.get("upper") is not None
                and float(constraint["lower"]) > float(constraint["upper"])
            ):
                raise ValueError("constraint.lower must be <= constraint.upper")
    if cqa_constraints is not None:
        for idx, item in enumerate(cqa_constraints):
            if not isinstance(item, Mapping):
                raise ValueError(f"cqa_constraints[{idx}] must be a mapping")
            col = item.get("column")
            if not isinstance(col, str) or not col.strip():
                raise ValueError(f"cqa_constraints[{idx}].column must be a non-empty column name")
            lo = item.get("lower")
            hi = item.get("upper")
            if lo is None and hi is None:
                raise ValueError(f"cqa_constraints[{idx}] must specify lower and/or upper")
            for key, val in (("lower", lo), ("upper", hi)):
                if val is not None and (
                    isinstance(val, bool)
                    or not isinstance(val, (int, float))
                    or not math.isfinite(float(val))
                ):
                    raise ValueError(f"cqa_constraints[{idx}].{key} must be a finite number")
            if lo is not None and hi is not None and float(lo) > float(hi):
                raise ValueError(f"cqa_constraints[{idx}].lower must be <= upper")


def _analyze(
    df: pd.DataFrame,
    target: str | None = None,
    *,
    anonymize: bool = False,
    roles: ColumnRoles | None = None,
    profile: DomainProfile = BIOPROCESS_PROFILE,
    pending: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    constraint: Mapping[str, Any] | None = None,
    progress: Callable[[str, float], None] | None = None,
    preflight_only: bool = False,
    user_target_unit: str | None = None,
    setup: Mapping[str, Any] | None = None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None = None,
    calibration_mode: str | None = None,
    cache_dir: Path | str | None = None,
) -> dict:
    """See `_analyze_body`. Every fitting analysis runs inside `_seeded_analysis`."""
    _validate_cqa_inputs(constraint, cqa_constraints)
    kwargs: dict[str, Any] = dict(
        anonymize=anonymize, roles=roles, profile=profile, pending=pending,
        constraint=constraint, progress=progress, preflight_only=preflight_only,
        user_target_unit=user_target_unit,
        cqa_constraints=cqa_constraints,
        calibration_mode=calibration_mode,
        cache_dir=cache_dir,
    )
    if setup is not None:
        kwargs["setup"] = setup
    return _analyze_body(df, target, **kwargs)


def _analyze_body(
    df: pd.DataFrame,
    target: str | None = None,
    *,
    anonymize: bool = False,
    roles: ColumnRoles | None = None,
    profile: DomainProfile = BIOPROCESS_PROFILE,
    pending: pd.DataFrame | Sequence[Mapping[str, Any]] | None = None,
    constraint: Mapping[str, Any] | None = None,
    progress: Callable[[str, float], None] | None = None,
    preflight_only: bool = False,
    user_target_unit: str | None = None,
    setup: Mapping[str, Any] | None = None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None = None,
    calibration_mode: str | None = None,
    cache_dir: Path | str | None = None,
) -> dict:
    """Orchestrate the five analysis stages deterministically and lock-free.

    Every stochastic operation receives an explicit local seed rather than
    mutating process-global torch/numpy RNG state, allowing concurrent
    analyses across worker threads to overlap without serialization.
    """
    _progress = progress if progress is not None else (lambda _stage, _fraction: None)
    prep = prepare_analysis(
        df, target,
        roles=roles, profile=profile, constraint=constraint,
        preflight_only=preflight_only, setup=setup, max_fit_rows=MAX_FIT_ROWS,
        cqa_constraints=cqa_constraints,
    )
    if prep is None:
        return {}
    effective_cqas = list(cqa_constraints or [])
    if prep.setup_plan is not None and prep.setup_plan.cqa_constraints:
        seen_cqa = {str(c.get("column")) for c in effective_cqas if isinstance(c, Mapping)}
        for item in prep.setup_plan.cqa_constraints:
            if str(item.get("column")) not in seen_cqa:
                effective_cqas.append(dict(item))
                seen_cqa.add(str(item.get("column")))

    with _seeded_analysis(ANALYZE_SEED):
        trust = evaluate_trust(
            prep, roles=roles, constraint=constraint, progress=_progress,
            gate_min_n_infeasible=GATE_MIN_N_INFEASIBLE,
            cqa_constraints=effective_cqas or None,
            calibration_mode=calibration_mode,
            cache_dir=cache_dir,
            setup=setup,
        )
        drivers = compute_drivers(prep, trust)
        prop = run_proposals(
            prep, trust, drivers,
            pending=pending, progress=_progress, proposal_fit_restarts=PROPOSAL_FIT_RESTARTS,
            cache_dir=cache_dir,
            setup=setup,
        )
        explanation = explain_surrogate(
            prep, trust, prop, drivers, gp_shape_fn=gp_shape_report,
        )
        post_fit = compute_post_fit_diagnostics(
            prep, trust, prop, explanation,
            anonymize=anonymize, user_target_unit=user_target_unit, setup=setup,
        )
    for c_entry in trust.cqa_surrogates:
        c_entry["surrogate"] = None
    result = assemble_result(
        prep, trust, drivers, prop, explanation, post_fit,
        roles=roles, profile=profile, anonymize=anonymize,
        user_target_unit=user_target_unit, setup=setup,
    )

    def _alias(name: str) -> str:
        if not anonymize:
            return name
        return f"col_{_hash(name)[:8]}" if _is_identifier_name(name) else name

    if prep.unmodelable_censored_cells and isinstance(result.get("data_drops"), dict):
        result["data_drops"]["unmodelable_censored_cells"] = [
            {
                **entry,
                "column": _alias(str(entry["column"])),
            }
            for entry in prep.unmodelable_censored_cells[:100]
        ]

    if prop.censored_modeled > 0:
        tobit_cal_note = (
            "CV trust metrics and conformal intervals describe the standard GP on "
            "uncensored rows, not the WarpedSparseGP Tobit posterior."
        )
        result["n"] = len(prep.y) + int(prop.censored_modeled)
        result["n_censored_excluded"] = int(prep.n_censored_unmodelable)
        result["n_censored_modeled"] = int(prop.censored_modeled)
        if isinstance(result.get("data_drops"), dict):
            result["data_drops"]["censored_rows_excluded"] = int(prep.n_censored_unmodelable)
            result["data_drops"]["censored_rows_modeled"] = int(prop.censored_modeled)
        result["censored_modeling"] = {
            "modeled": True,
            "surrogate": "warped_sparse_gp_tobit",
            "n_censored_modeled": int(prop.censored_modeled),
            "n_censored_excluded": int(prep.n_censored_unmodelable),
            "calibration_basis": "uncensored_model_held_out",
            "calibration_note": tobit_cal_note,
        }
        if isinstance(result.get("interval_method"), dict):
            result["interval_method"]["coverage_basis"] = "uncensored_model_held_out"
            result["interval_method"]["calibration_note"] = tobit_cal_note
        for p_row in result.get("proposals") or []:
            for iv in p_row.get("intervals") or []:
                if isinstance(iv, dict) and iv.get("method") != "gp_posterior":
                    iv["coverage_basis"] = "uncensored_model_held_out"
        if isinstance(result.get("reliability"), dict):
            result["reliability"]["cv_metric_basis"] = "uncensored_rows_standard_gp"
            unmodeled = list(result["reliability"].get("unmodeled") or [])
            note_unm = "tobit censored posterior uncertainty (intervals calibrated on uncensored standard GP)"
            if note_unm not in unmodeled:
                unmodeled.append(note_unm)
            result["reliability"]["unmodeled"] = unmodeled
        if isinstance(result.get("verdict"), dict):
            result["verdict"]["calibration_basis"] = "uncensored_model_held_out"
            result["verdict"]["calibration_note"] = tobit_cal_note

    if prop.batch_gp_used and trust.batch_gp_info is not None:
        batch_info = dict(trust.batch_gp_info)
        if anonymize and isinstance(batch_info.get("batch_column"), str):
            batch_info["batch_column"] = _alias(batch_info["batch_column"])
        result["batch_modeling"] = batch_info
        result["cv_metric_basis"] = batch_info.get("cv_metric_basis", "grouped_cv_spearman")
        if "within_batch_spearman" in batch_info:
            result["within_batch_spearman"] = batch_info["within_batch_spearman"]

    if prop.cqa_sobol_fill_ins > 0:
        result["cqa_sobol_fill_ins"] = int(prop.cqa_sobol_fill_ins)

    if trust.calibration_mode == "shift_weighted":
        shift_cal = calibrate_shift_weighted(
            trust.oof_a,
            trust.oof_p,
            trust.oof_s,
            INTERVAL_LEVELS,
            X_cal=trust.oof_X_cal,
            X_proposals=prop.batch,
            maximize=not prep.minimize,
        )
        result["interval_method"] = interval_method_summary(
            trust.interval_cal, prop.sigma_source, trust.selection_cal, shift_weighted=shift_cal
        )
        if result.get("proposals"):
            sw_fields = proposal_interval_fields(
                prop.p_mean,
                prop.p_std,
                prop.p_std_obs,
                trust.interval_cal,
                INTERVAL_LEVELS,
                prop.incumbent,
                "best_reproducible_mean" if prop.replicate_aware else "best_measured_single",
                maximize=not prep.minimize,
                selection=trust.selection_cal,
                shift_weighted=shift_cal,
                pred_X=prop.batch,
            )
            for row, sw_row in zip(result["proposals"], sw_fields):
                row["intervals"] = sw_row["intervals"]

    non_legacy_cqas = [c for c in trust.cqa_surrogates if not c.get("_legacy")]
    if non_legacy_cqas:
        result["cqa_constraints"] = [
            {
                "column": _alias(str(c["column"])),
                "lower": c["lower"],
                "upper": c["upper"],
                "hard": bool(c.get("hard", True)),
                "n_rows_with_value": int(c["n_rows_with_value"]),
                "applied": bool(c["applied"]),
                "reason": c["reason"],
            }
            for c in non_legacy_cqas
        ]
        non_legacy_cols = {str(c["column"]) for c in non_legacy_cqas}
        if result.get("proposals") and prop.cqa_predictions:
            for idx_p, row in enumerate(result["proposals"]):
                for c_pred in prop.cqa_predictions:
                    if str(c_pred["column"]) not in non_legacy_cols:
                        continue
                    if idx_p >= len(c_pred["mean"]):
                        continue
                    cname = _alias(str(c_pred["column"]))
                    row[f"pred_{cname}"] = {
                        "mean": round(float(c_pred["mean"][idx_p]), 3),
                        "std": round(float(c_pred["std"][idx_p]), 3),
                        "lower": c_pred["lower"],
                        "upper": c_pred["upper"],
                        "p_feasible": round(float(c_pred["p_feasible"][idx_p]), 3),
                    }

    if prop.multiobjective_info is not None:
        mo_out = dict(prop.multiobjective_info)
        if anonymize and isinstance(mo_out.get("objectives"), list):
            mo_out["objectives"] = [_alias(str(o)) for o in mo_out["objectives"]]
        result["multiobjective"] = mo_out

    return result
