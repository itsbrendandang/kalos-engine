"""The Scale-Up Readout: gate -> ladder backtest -> decision -> interval.

This module answers one question honestly: "what will this KPI read at a
target scale we have not run yet, and how much should you trust that
number." It is a thin orchestration layer over code that already exists
(`kalos.scale.evaluation.leave_one_scale_out_report`,
`kalos.scale.transfer.ScaleUpTransferModel`, `kalos.core.conformal`) - see
the design doc referenced in this repo's PR history (Kalos SaaS: Scale-Up
Readout as the first wedge) for the full decision ledger (R1-R8/D4-D11) this
module's behavior implements.

PIPELINE (see `build_readout`):
  1. `gate` - five named checks, in order; the first one that fails stops
     the pipeline and names itself, so a caller never sees a silent partial
     answer. Real tech-transfer sheets often have many bench runs and only
     one or two runs at each large scale, so the gate does not require a
     minimum run count at every scale, or a minimum row count at the rung
     scales - it only requires enough distinct scales to form a rung at
     all. Whether there is enough EVIDENCE to license a number is decided
     later, by `decide` and `MIN_RESIDUALS`/`MIN_RUNG_N_FOR_LICENSE` below,
     and insufficient evidence is a REFUSAL, not a 422.
  2. `ladder` - a nested leave-last-scale-out backtest: for every scale
     (except the smallest two, which cannot form a >=2-scale training set),
     fit on every smaller scale and predict that scale, keeping the
     per-row residuals and the naive-baseline comparison. This measures the
     model's demonstrated scale-transfer skill, at whatever step ratios the
     uploaded sheet actually lets it test. A rung's held-out scale may have
     any number of runs >= 1; a rung with fewer than `MIN_RUNG_N_FOR_LICENSE`
     runs still contributes its residuals to the pool, but is marked
     `too_few_to_judge` and can never license the reference step ratio.
  3. `decide` - NUMBER / NUMBER_WITH_WARNING / REFUSAL from the ladder's
     evidence. A number is NEVER issued without an interval. Insufficient
     evidence (too few pooled residuals, or no rung that can license a
     reference) is a REFUSAL that still shows everything computed so far,
     plus a "what it would take" data plan.
  4. Final fit (`ScaleUpTransferModel`, candidate `v0`, EXPLICIT bounds
     spanning training AND target) -> `predict` at the target -> a
     split-conformal interval calibrated on the ladder's pooled residuals
     (labeled "approximate coverage": exchangeability does not hold across
     an untested scale, so this is not called calibrated).

UNITS. `scale_L` is liters, `agitation_rpm` is rpm, `airflow_L_per_min` is
liters per minute - the same units `kalos.scale.features` assumes.

SCALE-ONLY FALLBACK (owner decision 2026-09-24). Real run sheets often do
not record `agitation_rpm`/`airflow_L_per_min`. `build_readout` reads the
uploaded sheet's own columns to choose a `feature_set` (see
`kalos.scale.transfer.ScaleFeatureConfig.feature_set`): `"physics"` when
both columns are present (unchanged behavior), `"scale_only"` when either
is absent, using only `kalos.scale.features.SCALE_ONLY_FEATURE_COLUMNS`
(`log_volume_ratio`, `hydrostatic_pressure_mmHg` - the physics features
computable from `scale_L` alone). This is a deliberate FEATURE-SET
choice, not an imputation: a missing column silently turned into an
all-NaN physics feature would make `ScaleUpTransferModel.fit`'s
no-imputation contract drop every row. `TargetSpec.agitation_rpm`/
`airflow_L_per_min` are required only in `"physics"` mode (`gate` raises
`ValueError` naming whichever is missing); in `"scale_only"` mode they are
optional, and a caller-supplied value is ignored (recorded as such) since
the sheet gives the model nothing to relate it to. `feature_set` and
`missing_physics_inputs` are carried in the returned dict and its
`provenance`, and the physics assumptions section only reports the
assumptions the selected feature set actually uses.

Every threshold below is a named module-level constant so the readout can
print exactly what gated it, rather than a caller having to reverse-engineer
a number baked into a comparison.
"""
from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from datetime import UTC
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from scipy.stats import spearmanr

from kalos import __version__ as ENGINE_VERSION
from kalos.core.conformal import conformal_interval, q_from_residuals
from kalos.normalize import NormalizationPlan, apply_plan, offline_plan
from kalos.normalize.units import base_unit_label, canonical_suffix
from kalos.versions import library_versions

from .evaluation import leave_one_scale_out_report
from .features import GeometryAssumptions, PowerNumberAssumption, VantRietParams
from .physics_range import (
    PHYSICS_REFUSE_FACTOR,
    check_physics_range,
    extrapolation_statement,
)
from .transfer import (
    DEFAULT_SCALE_FEATURE_CONFIG,
    ScaleFeatureConfig,
    ScaleUpTransferModel,
    build_category_maps,
    encode_feature_matrix,
    infer_categorical_columns,
)
from .transfer import (
    build_feature_matrix as build_feature_matrix,
)

# --- named constants (every one of these is printed in the readout's ----- #
# --- provenance section - see Code Quality review finding 1). ----------- #
MIN_SCALES = 3
MIN_RUNG_TRAIN_SCALES = 2
MIN_RUNG_TRAIN_ROWS = 4
MIN_RUNG_N_FOR_LICENSE = 3
# A rung can license the reference step ratio only if its held-out scale is
# within this many decades of the largest trained scale. A 5x step won at
# 0.05 -> 0.25 L says little about a 5x step at plant scale, where mixing and
# oxygen transfer behave differently; ratio alone ignores the scale regime.
LICENSE_WINDOW_DECADES = 1.0
MAX_DROPPED_FRACTION = 0.20
HARD_CAP_RATIO = 20.0
WARN_RATIO_MULT = 2.0
REFUSE_RATIO_MULT = 5.0
ALPHA = 0.1
MIN_RESIDUALS = 10
CANDIDATE = "v0"

_ERR_INTERPOLATION = "interpolation is out of scope for this readout"

CONSTANTS: dict[str, float | str] = {
    "MIN_SCALES": MIN_SCALES,
    "MIN_RUNG_TRAIN_SCALES": MIN_RUNG_TRAIN_SCALES,
    "MIN_RUNG_TRAIN_ROWS": MIN_RUNG_TRAIN_ROWS,
    "MIN_RUNG_N_FOR_LICENSE": MIN_RUNG_N_FOR_LICENSE,
    "LICENSE_WINDOW_DECADES": LICENSE_WINDOW_DECADES,
    "MAX_DROPPED_FRACTION": MAX_DROPPED_FRACTION,
    "HARD_CAP_RATIO": HARD_CAP_RATIO,
    "WARN_RATIO_MULT": WARN_RATIO_MULT,
    "REFUSE_RATIO_MULT": REFUSE_RATIO_MULT,
    "ALPHA": ALPHA,
    "MIN_RESIDUALS": MIN_RESIDUALS,
    "CANDIDATE": CANDIDATE,
    "PHYSICS_REFUSE_FACTOR": PHYSICS_REFUSE_FACTOR,
}


# --- input contract -------------------------------------------------------- #


@dataclass(frozen=True)
class TargetSpec:
    """The target scale plus its planned operating conditions.

    `scale_L`: target vessel volume, liters.
    `process_params`: the recipe inputs to be run at the target scale, one
    entry per column in `process_columns` (e.g. `{"ph_setpoint": 7.0,
    "temperature_C": 37.0}`) - checked against the trained range separately
    from the scale axis (see `decide`).
    `agitation_rpm`: planned impeller speed at the target scale, rpm.
    `airflow_L_per_min`: planned sparge/gas flow at the target scale, liters
    per minute.

    `agitation_rpm`/`airflow_L_per_min` are OPTIONAL (default `None`):
    `build_readout` selects the "physics" feature set only when the
    uploaded sheet records BOTH `agitation_rpm` and `airflow_L_per_min`
    columns, and `gate` then raises `ValueError` naming whichever of these
    two is `None` - a planned physics feature set with no planned value to
    feed it is a caller/target-JSON error, not a gate failure. When the
    sheet is missing either column, `build_readout` falls back to the
    "scale_only" feature set and these two fields become genuinely
    optional; a value supplied anyway is recorded as ignored (the sheet
    does not record what it would take to use it).
    """

    scale_L: float
    process_params: dict[str, float | str]
    agitation_rpm: float | None = None
    airflow_L_per_min: float | None = None
    clone: str | None = None

    def to_frame(self, config: ScaleFeatureConfig) -> pd.DataFrame:
        """A single-row frame in the shape `build_feature_matrix` expects.

        `agitation_rpm`/`airflow_L_per_min` are only written onto the row
        when not `None`. In "scale_only" mode `build_feature_matrix` never
        reads those columns anyway (see `SCALE_ONLY_FEATURE_COLUMNS`), so
        omitting them keeps this frame honest about what was actually
        supplied rather than writing a value that is silently unused.
        """
        row: dict[str, Any] = dict(self.process_params)
        if self.clone is not None and "clone" not in row:
            row["clone"] = self.clone
        row[config.scale_column] = self.scale_L
        if self.agitation_rpm is not None:
            row[config.agitation_column] = self.agitation_rpm
        if self.airflow_L_per_min is not None:
            row[config.airflow_column] = self.airflow_L_per_min
        return pd.DataFrame([row])


# --- gate ------------------------------------------------------------------- #


@dataclass(frozen=True)
class GateResult:
    """The outcome of `gate`. `clean_df` (only set when `passed`) is `df`
    with non-finite rows in the required columns already dropped - the
    same frame `ladder`/the final fit should be run on, so the row counts
    the gate promised are the row counts the pipeline actually sees."""

    passed: bool
    failed_check: str | None
    detail: str
    n_rows_dropped: int
    dropped_fraction: float
    target_ratio: float | None
    clean_df: pd.DataFrame | None = None


def _required_columns(target_column: str, process_columns: Sequence[str], config: ScaleFeatureConfig) -> list[str]:
    """`scale_L`, the process columns, and the target column.

    `agitation_rpm`/`airflow_L_per_min` are deliberately NOT required
    here: `build_readout` reads them when present to pick the "physics"
    feature set (see `kalos.scale.transfer.ScaleFeatureConfig.feature_set`)
    but falls back to "scale_only" when either is absent, rather than
    422-ing a real run sheet that simply does not record them."""
    return [target_column, config.scale_column, *process_columns]


def gate(
    df: pd.DataFrame,
    target_column: str,
    process_columns: Sequence[str],
    target: TargetSpec,
    *,
    config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
) -> GateResult:
    """Five named checks, in order; the first failure stops the pipeline.

    1. `required_columns` - every required column is present.
    2. `min_distinct_scales` - at least `MIN_SCALES` distinct scales are
       present. This is a structural minimum, not an evidence minimum: with
       fewer than `MIN_SCALES` scales no rung can ever be formed, no matter
       how many runs exist at each one. There is deliberately no minimum run
       count per scale and no minimum row count at the rung-eligible
       scales - real tech-transfer sheets routinely have dozens of bench
       runs and only one or two runs at each large scale, and that shape is
       exactly what this readout exists to read honestly. Whether the
       resulting evidence is enough to license a number is `decide`'s job,
       not the gate's; too little evidence is a REFUSAL, not a 422.
    3. `non_finite_dropped_fraction` - the fraction of rows dropped for a
       non-finite required column is at most `MAX_DROPPED_FRACTION`.
    4. `target_not_interpolation` - the target scale is strictly larger than
       every trained scale.
    5. `target_ratio_hard_cap` - the target/largest-trained-scale ratio is
       at most `HARD_CAP_RATIO`.

    If `target.process_params`' keys do not exactly match `process_columns`,
    raises `ValueError` (a caller/target-JSON error, not a gate failure - the
    portal route maps this to its own 422 before ever calling `gate`).

    Likewise raises `ValueError`, naming whichever is missing, if
    `config.feature_set == "physics"` (selected by the caller - see
    `build_readout`'s feature_set selection, based on which columns the
    uploaded sheet actually has) and `target.agitation_rpm` and/or
    `target.airflow_L_per_min` is `None`: a planned physics feature set
    with no planned value to feed it is the same kind of caller/target-JSON
    error as a `process_params` mismatch, not a gate failure.
    """
    if set(target.process_params) != set(process_columns):
        raise ValueError(
            f"target.process_params keys {sorted(target.process_params)} do not match "
            f"process_columns {sorted(process_columns)}"
        )

    if config.feature_set == "physics":
        missing_target_fields = [
            name
            for name, value in (
                ("agitation_rpm", target.agitation_rpm),
                ("airflow_L_per_min", target.airflow_L_per_min),
            )
            if value is None
        ]
        if missing_target_fields:
            raise ValueError(
                "target must supply " + ", ".join(missing_target_fields) + ": this sheet records both "
                "agitation_rpm and airflow_L_per_min, so the physics feature set needs a planned "
                "value for each"
            )

    required = _required_columns(target_column, process_columns, config)
    missing = [c for c in required if c not in df.columns]
    if missing:
        return GateResult(
            passed=False,
            failed_check="required_columns",
            detail=f"missing required column(s): {missing}",
            n_rows_dropped=0,
            dropped_fraction=0.0,
            target_ratio=None,
        )

    cat_cols = set(infer_categorical_columns(df, process_columns, config))
    for col in process_columns:
        val = target.process_params[col]
        if col in cat_cols:
            if not isinstance(val, str) or not val.strip():
                raise ValueError(f"target.process_params[{col!r}] must be a non-empty string label")
        else:
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not np.isfinite(float(val)):
                raise ValueError(f"target.process_params[{col!r}] must be a finite number")

    n_total = len(df)
    numeric_cols = [c for c in required if c not in cat_cols]
    numeric = df[numeric_cols].apply(pd.to_numeric, errors="coerce")
    finite_mask = np.isfinite(numeric.to_numpy(dtype=float)).all(axis=1)
    for col in cat_cols:
        col_ok = np.array(
            [
                v is not None
                and not (isinstance(v, float) and not np.isfinite(v))
                and not pd.isna(v)
                and bool(str(v).strip())
                for v in df[col].tolist()
            ],
            dtype=bool,
        )
        finite_mask = finite_mask & col_ok
    n_dropped = int((~finite_mask).sum())
    dropped_fraction = (n_dropped / n_total) if n_total else 1.0
    clean_df = df.loc[finite_mask].reset_index(drop=True)

    scale = clean_df[config.scale_column].to_numpy(dtype=float)
    scale = np.round(scale, 6)
    unique_scales = np.unique(scale)

    if len(unique_scales) < MIN_SCALES:
        needed_more = MIN_SCALES - len(unique_scales)
        return GateResult(
            passed=False,
            failed_check="min_distinct_scales",
            detail=(
                f"only {len(unique_scales)} distinct scale(s) present; need {needed_more} more "
                f"(at least {MIN_SCALES} distinct scales total)"
            ),
            n_rows_dropped=n_dropped,
            dropped_fraction=dropped_fraction,
            target_ratio=None,
        )

    if dropped_fraction > MAX_DROPPED_FRACTION:
        return GateResult(
            passed=False,
            failed_check="non_finite_dropped_fraction",
            detail=(
                f"{n_dropped}/{n_total} rows ({dropped_fraction:.1%}) dropped for a non-finite "
                f"required column; exceeds the {MAX_DROPPED_FRACTION:.0%} cap"
            ),
            n_rows_dropped=n_dropped,
            dropped_fraction=dropped_fraction,
            target_ratio=None,
        )

    max_trained_scale = float(unique_scales.max())
    if target.scale_L <= max_trained_scale:
        return GateResult(
            passed=False,
            failed_check="target_not_interpolation",
            detail=_ERR_INTERPOLATION,
            n_rows_dropped=n_dropped,
            dropped_fraction=dropped_fraction,
            target_ratio=target.scale_L / max_trained_scale,
        )

    target_ratio = target.scale_L / max_trained_scale
    if target_ratio > HARD_CAP_RATIO:
        return GateResult(
            passed=False,
            failed_check="target_ratio_hard_cap",
            detail=(
                f"target scale-up ratio {target_ratio:.2f}x exceeds the {HARD_CAP_RATIO:.0f}x hard cap"
            ),
            n_rows_dropped=n_dropped,
            dropped_fraction=dropped_fraction,
            target_ratio=target_ratio,
        )

    return GateResult(
        passed=True,
        failed_check=None,
        detail="passed",
        n_rows_dropped=n_dropped,
        dropped_fraction=dropped_fraction,
        target_ratio=target_ratio,
        clean_df=clean_df,
    )


# --- ladder ------------------------------------------------------------------ #


@dataclass(frozen=True)
class RungResult:
    """One backtested step: predicting `scale_L` from every smaller scale.

    `too_few_to_judge` (n < `MIN_RUNG_N_FOR_LICENSE`): the held-out scale's
    residuals still pool into the ladder's evidence, but this rung's own
    "beats both" verdict is too thin a sample to trust, and it can never
    license the reference step ratio (see `decide`).
    """

    scale_L: float
    step_ratio: float
    n: int
    mae: float
    naive_mean_mae: float
    naive_nn_mae: float
    beats_both: bool
    too_few_to_judge: bool
    # held-out scale is within LICENSE_WINDOW_DECADES of the largest trained scale
    in_license_window: bool = True


@dataclass(frozen=True)
class SkippedRung:
    scale_L: float
    reason: str


@dataclass(frozen=True)
class LadderResult:
    """The nested leave-last-scale-out backtest's full output."""

    rungs: list[RungResult]
    skipped: list[SkippedRung]
    residuals: NDArray[np.float64]  # pooled |actual - pred| across every rung
    pooled_mae: float
    pooled_naive_mean_mae: float
    pooled_naive_nn_mae: float
    pooled_beats_both: bool
    # per-row backtest output (additive, for the JSON readout's scale_points /
    # divergence): one dict per evaluated held-out row, in rung order, with
    # `scale_L`, `actual` (measured), `pred` (the rung model's prediction, fit
    # ONLY on strictly smaller scales), `naive_mean_pred`, `naive_nn_pred`.
    oof_rows: list[dict[str, float]] = field(default_factory=list)


def ladder(
    df: pd.DataFrame,
    target_column: str,
    process_columns: Sequence[str],
    bounds: NDArray[np.float64],
    *,
    config: ScaleFeatureConfig = DEFAULT_SCALE_FEATURE_CONFIG,
    candidate: str = CANDIDATE,
) -> LadderResult:
    """Nested leave-last-scale-out ladder over `df`'s distinct scales.

    For each scale k (ascending) whose strictly-smaller scales give at least
    `MIN_RUNG_TRAIN_SCALES` distinct scales and at least `MIN_RUNG_TRAIN_ROWS`
    rows, calls `leave_one_scale_out_report` on `df` truncated to scales
    `<= k` with `held_out_scales=[k]`, keeping that fold's residuals and
    baseline comparison. Every rung and the final fit both use the SAME
    `bounds` (an explicit box spanning training AND target - the caller's
    responsibility to build), so the backtest describes the same model the
    final prediction uses (R2-9 in the design's decision ledger).

    Scales ineligible for a rung (too few distinct smaller scales, or too
    few rows to train on) are recorded in `skipped`, never silently dropped.
    """
    scale_col = config.scale_column
    scales = sorted(float(s) for s in np.unique(np.round(df[scale_col].to_numpy(dtype=float), 6)))

    rungs: list[RungResult] = []
    skipped: list[SkippedRung] = []
    all_actual: list[float] = []
    all_pred: list[float] = []
    all_naive_mean: list[float] = []
    all_naive_nn: list[float] = []
    oof_rows: list[dict[str, float]] = []

    for i in range(1, len(scales)):
        k = scales[i]
        smaller = scales[:i]
        train_mask = df[scale_col].round(6).isin(smaller)
        n_train_scales = len(smaller)
        n_train_rows = int(train_mask.sum())
        if n_train_scales < MIN_RUNG_TRAIN_SCALES or n_train_rows < MIN_RUNG_TRAIN_ROWS:
            skipped.append(
                SkippedRung(
                    scale_L=k,
                    reason=(
                        f"training set has {n_train_scales} distinct scale(s) and {n_train_rows} row(s); "
                        f"need at least {MIN_RUNG_TRAIN_SCALES} scales and {MIN_RUNG_TRAIN_ROWS} rows"
                    ),
                )
            )
            continue

        sub = df.loc[train_mask | df[scale_col].round(6).eq(k)]
        report = leave_one_scale_out_report(
            sub,
            target_column,
            process_columns,
            config=config,
            bounds=bounds,
            candidate=candidate,
            include_oof=True,
            held_out_scales=[k],
        )
        if not report["per_scale"]:
            skipped.append(SkippedRung(scale_L=k, reason="fold guard skipped this scale (too few rows)"))
            continue
        row = report["per_scale"][0]
        step_ratio = k / smaller[-1]
        in_window = bool(np.log10(scales[-1] / k) <= LICENSE_WINDOW_DECADES + 1e-9)
        rungs.append(
            RungResult(
                scale_L=k,
                step_ratio=step_ratio,
                n=row["n"],
                mae=row["mae"],
                naive_mean_mae=row["naive_mean_mae"],
                naive_nn_mae=row["naive_nn_mae"],
                beats_both=bool(row["beats_naive_mean"] and row["beats_naive_nn"]),
                too_few_to_judge=row["n"] < MIN_RUNG_N_FOR_LICENSE,
                in_license_window=in_window,
            )
        )
        oof = report["oof"]
        all_actual.extend(oof["actual"])
        all_pred.extend(oof["pred"])
        all_naive_mean.extend(oof["naive_mean_pred"])
        all_naive_nn.extend(oof["naive_nn_pred"])
        oof_rows.extend(
            {
                "scale_L": float(sl),
                "actual": float(a),
                "pred": float(p),
                "naive_mean_pred": float(nm),
                "naive_nn_pred": float(nn),
            }
            for sl, a, p, nm, nn in zip(
                oof["scale_L"], oof["actual"], oof["pred"], oof["naive_mean_pred"], oof["naive_nn_pred"], strict=True
            )
        )

    actual_arr = np.asarray(all_actual, dtype=float)
    pred_arr = np.asarray(all_pred, dtype=float)
    naive_mean_arr = np.asarray(all_naive_mean, dtype=float)
    naive_nn_arr = np.asarray(all_naive_nn, dtype=float)

    residuals = np.abs(actual_arr - pred_arr)
    pooled_mae = float(np.mean(residuals)) if len(residuals) else float("nan")
    pooled_naive_mean_mae = float(np.mean(np.abs(actual_arr - naive_mean_arr))) if len(residuals) else float("nan")
    nn_finite = np.isfinite(naive_nn_arr)
    pooled_naive_nn_mae = (
        float(np.mean(np.abs(actual_arr[nn_finite] - naive_nn_arr[nn_finite]))) if nn_finite.any() else float("nan")
    )
    pooled_beats_both = bool(
        np.isfinite(pooled_mae)
        and np.isfinite(pooled_naive_mean_mae)
        and np.isfinite(pooled_naive_nn_mae)
        and pooled_mae < pooled_naive_mean_mae
        and pooled_mae < pooled_naive_nn_mae
    )

    return LadderResult(
        rungs=rungs,
        skipped=skipped,
        residuals=residuals,
        pooled_mae=pooled_mae,
        pooled_naive_mean_mae=pooled_naive_mean_mae,
        pooled_naive_nn_mae=pooled_naive_nn_mae,
        pooled_beats_both=pooled_beats_both,
        oof_rows=oof_rows,
    )


# --- decision table ----------------------------------------------------------- #

NUMBER = "NUMBER"
NUMBER_WITH_WARNING = "NUMBER_WITH_WARNING"
REFUSAL = "REFUSAL"


@dataclass(frozen=True)
class DecisionResult:
    decision: str  # NUMBER | NUMBER_WITH_WARNING | REFUSAL
    reasons: list[str]
    reference_ratio: float | None
    requested_ratio: float
    out_of_range_params: list[str]


def _can_license(rung: RungResult) -> bool:
    """A rung licenses the reference step ratio only when it beat both
    baselines, on enough runs, near the scale regime being extrapolated from."""
    return rung.beats_both and not rung.too_few_to_judge and rung.in_license_window


def decide(
    ladder_result: LadderResult,
    requested_ratio: float,
    target_process_params: Mapping[str, float | str],
    trained_param_ranges: Mapping[str, tuple[float, float]],
    *,
    trained_categorical_levels: Mapping[str, set[str]] | None = None,
) -> DecisionResult:
    """The decision table (design doc step 6). Process parameters are
    checked against the trained range separately from the scale axis - the
    scale/agitation/airflow physics inputs are EXPECTED to move outside the
    trained envelope (that is the whole point of scale-up), so only the
    recipe parameters in `target_process_params` drive the warning.
    """
    # Every refusal condition that applies is reported, not just the first:
    # a prospect reading a refusal needs the whole list to plan more runs.
    refusal_reasons: list[str] = []
    n_residuals = len(ladder_result.residuals)
    if n_residuals < MIN_RESIDUALS:
        refusal_reasons.append(f"only {n_residuals} pooled ladder residual(s); need at least {MIN_RESIDUALS}")

    # a rung with fewer than MIN_RUNG_N_FOR_LICENSE runs can beat both
    # baselines by chance on that thin a sample, so it is never allowed to
    # license the reference step ratio (see RungResult.too_few_to_judge).
    licensing_rungs = [r for r in ladder_result.rungs if _can_license(r)]
    reference_ratio = max((r.step_ratio for r in licensing_rungs), default=None)
    if reference_ratio is None:
        refusal_reasons.append(
            f"no rung with at least {MIN_RUNG_N_FOR_LICENSE} runs, within {LICENSE_WINDOW_DECADES:g} decade(s) "
            "of the largest trained scale, beat both naive baselines to license a reference step ratio"
        )

    # the pooled verdict is only a verdict with enough residuals behind it
    if n_residuals >= MIN_RESIDUALS and not ladder_result.pooled_beats_both:
        refusal_reasons.append("pooled ladder MAE does not beat both naive baselines")

    if reference_ratio is not None and requested_ratio > REFUSE_RATIO_MULT * reference_ratio:
        refusal_reasons.append(
            f"target ratio {requested_ratio:.2f}x exceeds {REFUSE_RATIO_MULT:.0f}x the reference "
            f"step ratio {reference_ratio:.2f}x"
        )

    if refusal_reasons:
        return DecisionResult(
            decision=REFUSAL,
            reasons=refusal_reasons,
            reference_ratio=reference_ratio,
            requested_ratio=requested_ratio,
            out_of_range_params=[],
        )
    assert reference_ratio is not None  # no refusal reasons implies a licensing rung

    cat_levels = trained_categorical_levels or {}
    out_of_range_set: set[str] = set()
    for name, value in target_process_params.items():
        if name in trained_param_ranges and isinstance(value, (int, float)) and not isinstance(value, bool):
            lo, hi = trained_param_ranges[name]
            if not (lo <= float(value) <= hi):
                out_of_range_set.add(name)
        elif name in cat_levels:
            if str(value).strip() not in cat_levels[name]:
                out_of_range_set.add(name)
    out_of_range = sorted(out_of_range_set)

    reasons: list[str] = []
    warn = False
    if requested_ratio > WARN_RATIO_MULT * reference_ratio:
        warn = True
        reasons.append(
            f"target ratio {requested_ratio:.2f}x exceeds {WARN_RATIO_MULT:.0f}x the reference "
            f"step ratio {reference_ratio:.2f}x"
        )
    if out_of_range:
        warn = True
        reasons.append(f"process parameter(s) outside the trained range: {', '.join(out_of_range)}")

    return DecisionResult(
        decision=NUMBER_WITH_WARNING if warn else NUMBER,
        reasons=reasons,
        reference_ratio=reference_ratio,
        requested_ratio=requested_ratio,
        out_of_range_params=out_of_range,
    )


# --- "what it would take" data plan ------------------------------------------ #


def format_liters_plain(value: float) -> str:
    """Up to 4 significant digits, never scientific notation - the same
    convention `kalos.portal.scale_routes._fmt_sig4` renders every scale
    value with (that module delegates to this function so a data-plan
    liters figure and a rendered scale figure never disagree). Magnitudes
    of 10^4 and above print as grouped integers ("40,000"); smaller values
    keep `{:.4g}` ("0.3333", "7.2", "1000")."""
    v = float(value)
    if abs(v) >= 1e4:
        return f"{v:,.0f}"
    return f"{v:.4g}"


def _smallest_rung_target_scale(clean_df: pd.DataFrame, config: ScaleFeatureConfig) -> float:
    """The smallest scale that can be a rung target: the first scale
    (ascending) whose strictly-smaller scales satisfy the rung training
    minimums (`MIN_RUNG_TRAIN_SCALES` distinct scales, `MIN_RUNG_TRAIN_ROWS`
    rows) - in practice almost always the third-smallest distinct scale,
    since that is usually enough rows. Falls back to the third-smallest
    scale if none qualifies among the scales actually present (`gate`
    guarantees at least `MIN_SCALES` distinct scales, so index 2 exists)."""
    scale_col = config.scale_column
    scales = sorted(float(s) for s in np.unique(np.round(clean_df[scale_col].to_numpy(dtype=float), 6)))
    for i in range(1, len(scales)):
        smaller = scales[:i]
        if len(smaller) < MIN_RUNG_TRAIN_SCALES:
            continue
        train_mask = clean_df[scale_col].round(6).isin(smaller)
        if int(train_mask.sum()) >= MIN_RUNG_TRAIN_ROWS:
            return scales[i]
    return scales[2]


def _build_data_plan(
    ladder_result: LadderResult,
    decision_result: DecisionResult,
    requested_scale_L: float,
    clean_df: pd.DataFrame,
    config: ScaleFeatureConfig,
) -> list[str]:
    """Plain, specific "what it would take" lines, computed straight from
    the same rules `decide` applies - never an invented statistic. Each
    condition below is checked independently of which reason `decide`
    itself returned first, so a REFUSAL page shows every gap that applies,
    not just the one that happened to short-circuit `decide`."""
    plan: list[str] = []
    n_residuals = len(ladder_result.residuals)
    x_scale = _smallest_rung_target_scale(clean_df, config)
    largest_trained_L = float(clean_df[config.scale_column].max())
    license_floor_L = max(x_scale, largest_trained_L / 10**LICENSE_WINDOW_DECADES)

    if n_residuals < MIN_RESIDUALS:
        shortfall = MIN_RESIDUALS - n_residuals
        plan.append(f"{shortfall} more run(s) at any scale of {format_liters_plain(x_scale)} L or larger")
        plan.append("runs at the largest scales also build the evidence that licenses larger steps")

    licensing_rungs = [r for r in ladder_result.rungs if _can_license(r)]
    if not licensing_rungs:
        plan.append(
            f"at least {MIN_RUNG_N_FOR_LICENSE} runs at a single scale of {format_liters_plain(license_floor_L)} L or larger "
            "whose backtest beats both baselines"
        )

    reference = decision_result.reference_ratio
    if reference is not None and decision_result.requested_ratio > WARN_RATIO_MULT * reference:
        clean_target_L = requested_scale_L / (WARN_RATIO_MULT * reference)
        line = f"for a clean prediction, add runs at {format_liters_plain(clean_target_L)} L or larger"
        # the "avoid refusal" bar only means something when the ratio is what
        # refused; on a warning the readout already cleared it.
        if decision_result.requested_ratio > REFUSE_RATIO_MULT * reference:
            refusal_target_L = requested_scale_L / (REFUSE_RATIO_MULT * reference)
            line += f"; to avoid refusal, {format_liters_plain(refusal_target_L)} L or larger"
        plan.append(line + " (assuming the reference step holds)")
    return plan


# --- chart evidence (additive; consumed by the JSON readout) ------------------ #

BACKTEST_METHOD = "nested_leave_last_scale_out"
BACKTEST_METHOD_DESCRIPTION = (
    "each held-out scale is predicted by the readout's model fit ONLY on strictly smaller scales "
    "(the ladder backtest), with the same feature bounds as the final fit"
)
DIVERGENCE_RULE = (
    "a held-out scale diverges when (a) it has at least MIN_RUNG_N_FOR_LICENSE runs and its backtest MAE "
    "does not beat both naive baselines (did_not_beat_baselines), or (b) its measured mean lies outside "
    "the backtest band: mean backtest prediction +/- the split-conformal half-width (alpha = ALPHA) "
    "computed from the ladder residuals of strictly SMALLER held-out scales only, evaluated only when "
    "those smaller scales supply at least MIN_RESIDUALS residuals (outside_backtest_band)"
)


def _scale_key(value: float) -> float:
    return round(float(value), 6)


def build_scale_points(
    clean_df: pd.DataFrame,
    target_column: str,
    ladder_result: LadderResult,
    config: ScaleFeatureConfig,
) -> list[dict[str, Any]]:
    """One point per measured row, ascending by scale. `actual` is always the
    measured value (basis `measured`). `oof_pred` is the ladder backtest
    prediction for that row (a model fit only on strictly smaller scales),
    or `None` for rows at scales the ladder did not hold out (the smallest
    scales, or skipped rungs). Rows at a held-out scale come straight from
    the backtest's own per-row output so `actual` and `oof_pred` are paired
    exactly as the backtest paired them."""
    by_scale: dict[float, list[dict[str, float]]] = {}
    for row in ladder_result.oof_rows:
        by_scale.setdefault(_scale_key(row["scale_L"]), []).append(row)

    scale = clean_df[config.scale_column].to_numpy(dtype=float)
    actual = clean_df[target_column].to_numpy(dtype=float)
    points: list[dict[str, Any]] = []
    for s in sorted({_scale_key(v) for v in scale}):
        held_out = by_scale.get(s)
        if held_out:
            points.extend(
                {
                    "scale_L": s,
                    "actual": float(r["actual"]),
                    "oof_pred": float(r["pred"]),
                    "basis": "measured",
                    "oof_pred_basis": "predicted",
                }
                for r in held_out
            )
            continue
        mask = np.round(scale, 6) == s
        points.extend(
            {"scale_L": s, "actual": float(a), "oof_pred": None, "basis": "measured", "oof_pred_basis": None}
            for a in actual[mask]
        )
    return points


def build_backtest(ladder_result: LadderResult) -> dict[str, Any]:
    """Per-held-out-scale backtest results (the ladder rungs plus each
    scale's measured and backtest-predicted means), skipped scales, and the
    pooled comparison."""
    by_scale: dict[float, list[dict[str, float]]] = {}
    for row in ladder_result.oof_rows:
        by_scale.setdefault(_scale_key(row["scale_L"]), []).append(row)
    per_scale = []
    for r in ladder_result.rungs:
        rows = by_scale.get(_scale_key(r.scale_L), [])
        per_scale.append(
            {
                **r.__dict__,
                "measured_mean": float(np.mean([x["actual"] for x in rows])) if rows else None,
                "backtest_pred_mean": float(np.mean([x["pred"] for x in rows])) if rows else None,
            }
        )
    return {
        "method": BACKTEST_METHOD,
        "method_description": BACKTEST_METHOD_DESCRIPTION,
        "per_scale": per_scale,
        "skipped": [s.__dict__ for s in ladder_result.skipped],
        "pooled": {
            "mae": ladder_result.pooled_mae,
            "naive_mean_mae": ladder_result.pooled_naive_mean_mae,
            "naive_nn_mae": ladder_result.pooled_naive_nn_mae,
            "beats_both": ladder_result.pooled_beats_both,
            "n_residuals": len(ladder_result.residuals),
            "too_few_to_judge": len(ladder_result.residuals) < MIN_RESIDUALS,
        },
    }


CLONE_SCALE_SPEARMAN_WARN = 0.5
CLONE_SCALE_SPEARMAN_CRITICAL = 0.0
_CLONE_COL_CANDIDATES = ("clone", "strain", "cell_line")


def _resolve_clone_column(df: pd.DataFrame, clone_column: str | None) -> str | None:
    if clone_column and clone_column in df.columns:
        return clone_column
    lower_map = {str(c).lower(): str(c) for c in df.columns}
    if clone_column and clone_column.lower() in lower_map:
        return lower_map[clone_column.lower()]
    for cand in _CLONE_COL_CANDIDATES:
        if cand in df.columns:
            return cand
        if cand in lower_map:
            return lower_map[cand]
    return None


def compute_clone_scale_divergence(
    df: pd.DataFrame,
    *,
    target_column: str,
    scale_column: str = "scale_L",
    clone_column: str = "clone",
    maximize: bool = True,
) -> dict[str, Any]:
    """Compute Clone x Scale rank-reversal divergence metrics when multiple
    clones span multiple scales.

    For each pair of scales ``(s_small, s_large)`` with ``s_small < s_large``
    sharing at least 2 clones, computes:
      - Spearman rank correlation of per-clone mean target across the two scales;
      - inverted top-clone detection (whether the #1 clone at ``s_small`` loses
        #1 rank to another shared clone at ``s_large``);
      - structured divergence flags and severity (critical when Spearman < 0 or
        top clone inverts; warning when 0 <= Spearman < 0.5).
    """
    resolved_clone = _resolve_clone_column(df, clone_column)
    if resolved_clone is None or scale_column not in df.columns or target_column not in df.columns:
        return {
            "available": False,
            "reason": "no clone column spanning scales",
            "diverges": False,
            "critical": False,
            "min_spearman": None,
            "top_clone_inverted": False,
            "clones": [],
            "scales_L": [],
            "scale_pairs": [],
            "codes": [],
            "flags": [],
            "summary": None,
        }

    scales_num = pd.to_numeric(df[scale_column], errors="coerce").to_numpy(dtype=float)
    targets_num = pd.to_numeric(df[target_column], errors="coerce").to_numpy(dtype=float)
    raw_clones = df[resolved_clone].tolist()

    grouped: dict[float, dict[str, list[float]]] = {}
    all_clones: set[str] = set()
    for sc, tgt, raw_c in zip(scales_num, targets_num, raw_clones, strict=True):
        if not (np.isfinite(sc) and sc > 0 and np.isfinite(tgt)):
            continue
        if raw_c is None or (isinstance(raw_c, float) and not np.isfinite(raw_c)):
            continue
        try:
            if pd.isna(raw_c):  # type: ignore[call-overload]
                continue
        except (TypeError, ValueError):
            pass
        c_lbl = str(raw_c).strip()
        if not c_lbl:
            continue
        s_key = _scale_key(float(sc))
        grouped.setdefault(s_key, {}).setdefault(c_lbl, []).append(float(tgt))
        all_clones.add(c_lbl)

    multi_clone_scales = sorted(s for s, by_c in grouped.items() if len(by_c) >= 2)
    if len(multi_clone_scales) < 2 or len(all_clones) < 2:
        return {
            "available": False,
            "reason": "fewer than 2 scales with at least 2 clones each",
            "diverges": False,
            "critical": False,
            "min_spearman": None,
            "top_clone_inverted": False,
            "clones": sorted(all_clones),
            "scales_L": multi_clone_scales,
            "scale_pairs": [],
            "codes": [],
            "flags": [],
            "summary": None,
        }

    means_by_scale: dict[float, dict[str, float]] = {
        s: {c: float(np.mean(vals)) for c, vals in grouped[s].items()}
        for s in multi_clone_scales
    }

    scale_pairs: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    spearman_vals: list[float] = []
    any_inverted = False
    any_diverges = False
    any_critical = False
    all_codes: list[str] = []

    def _best_clone(m: dict[str, float], shared: list[str]) -> str:
        if maximize:
            return max(shared, key=lambda c: (m[c], c))
        return min(shared, key=lambda c: (m[c], c))

    for i in range(len(multi_clone_scales)):
        for j in range(i + 1, len(multi_clone_scales)):
            s_small = multi_clone_scales[i]
            s_large = multi_clone_scales[j]
            m_small = means_by_scale[s_small]
            m_large = means_by_scale[s_large]
            shared = sorted(set(m_small) & set(m_large))
            if len(shared) < 2:
                continue

            vals_small = np.array([m_small[c] for c in shared], dtype=float)
            vals_large = np.array([m_large[c] for c in shared], dtype=float)
            if np.ptp(vals_small) == 0 or np.ptp(vals_large) == 0:
                rho: float | None = None
            else:
                stat = spearmanr(vals_small, vals_large).statistic
                rho = float(stat) if np.isfinite(stat) else None
            if rho is not None:
                spearman_vals.append(rho)

            top_small = _best_clone(m_small, shared)
            top_large = _best_clone(m_large, shared)
            if maximize:
                strict_small = m_small[top_small] > m_small[top_large] + 1e-12
                strict_large = m_large[top_large] > m_large[top_small] + 1e-12
            else:
                strict_small = m_small[top_small] < m_small[top_large] - 1e-12
                strict_large = m_large[top_large] < m_large[top_small] - 1e-12
            inverted = bool(top_small != top_large and strict_small and strict_large)

            pair_codes: list[str] = []
            if rho is not None and rho < CLONE_SCALE_SPEARMAN_WARN:
                pair_codes.append("clone_scale_rank_reversal")
            if inverted:
                pair_codes.append("top_clone_inverted")

            pair_critical = bool(
                inverted or (rho is not None and rho < CLONE_SCALE_SPEARMAN_CRITICAL)
            )
            pair_diverges = bool(pair_codes)
            any_inverted = any_inverted or inverted
            any_diverges = any_diverges or pair_diverges
            any_critical = any_critical or pair_critical
            for c in pair_codes:
                if c not in all_codes:
                    all_codes.append(c)

            pair_entry = {
                "small_scale_L": s_small,
                "large_scale_L": s_large,
                "shared_clones": shared,
                "spearman": round(rho, 6) if rho is not None else None,
                "top_clone_small": top_small,
                "top_clone_large": top_large,
                "top_clone_inverted": inverted,
                "small_means": {c: round(m_small[c], 6) for c in shared},
                "large_means": {c: round(m_large[c], 6) for c in shared},
                "diverges": pair_diverges,
                "critical": pair_critical,
                "codes": pair_codes,
            }
            scale_pairs.append(pair_entry)
            if pair_diverges:
                flags.append(
                    {
                        "code": "top_clone_inverted" if inverted else "clone_scale_rank_reversal",
                        "codes": pair_codes,
                        "severity": "critical" if pair_critical else "warning",
                        "small_scale_L": s_small,
                        "large_scale_L": s_large,
                        "spearman": pair_entry["spearman"],
                        "top_clone_small": top_small,
                        "top_clone_large": top_large,
                        "top_clone_inverted": inverted,
                        "message": (
                            f"Clone x Scale divergence between {s_small:g} L and {s_large:g} L: "
                            f"top clone shifted from {top_small} to {top_large}"
                            + (f" (Spearman rho={rho:.2f})" if rho is not None else "")
                            if inverted
                            else f"Clone x Scale rank reversal between {s_small:g} L and {s_large:g} L "
                            f"(Spearman rho={rho:.2f})"
                        ),
                    }
                )

    if not scale_pairs:
        return {
            "available": False,
            "reason": "no pair of scales shares at least 2 clones",
            "diverges": False,
            "critical": False,
            "min_spearman": None,
            "top_clone_inverted": False,
            "clones": sorted(all_clones),
            "scales_L": multi_clone_scales,
            "scale_pairs": [],
            "codes": [],
            "flags": [],
            "summary": None,
        }

    min_rho = round(min(spearman_vals), 6) if spearman_vals else None
    summary: str | None = None
    if flags:
        summary = "; ".join(f["message"] for f in flags)

    return {
        "available": True,
        "diverges": any_diverges,
        "critical": any_critical,
        "min_spearman": min_rho,
        "top_clone_inverted": any_inverted,
        "clones": sorted(all_clones),
        "scales_L": multi_clone_scales,
        "scale_pairs": scale_pairs,
        "codes": all_codes,
        "flags": flags,
        "summary": summary,
    }


def build_divergence(
    ladder_result: LadderResult,
    *,
    clean_df: pd.DataFrame | None = None,
    target_column: str | None = None,
    scale_column: str = "scale_L",
    clone_column: str = "clone",
) -> dict[str, Any]:
    """Flag held-out scales whose measured performance diverges from what
    the model trained on smaller scales predicted (see `DIVERGENCE_RULE`),
    and compute Clone x Scale rank-reversal divergence when multiple clones
    span scales in `clean_df`."""
    clone_scale: dict[str, Any] | None = None
    if clean_df is not None and target_column is not None:
        clone_scale = compute_clone_scale_divergence(
            clean_df,
            target_column=target_column,
            scale_column=scale_column,
            clone_column=clone_column,
        )

    if not ladder_result.rungs:
        out_empty: dict[str, Any] = {
            "computed": False,
            "reason": "no backtest rung could be formed, so there is no smaller-scale prediction to compare against",
            "rule": DIVERGENCE_RULE,
        }
        if clone_scale is not None:
            out_empty["clone_scale"] = clone_scale
            out_empty["clone_scale_diverges"] = bool(clone_scale["diverges"])
        return out_empty

    by_scale: dict[float, list[dict[str, float]]] = {}
    for row in ladder_result.oof_rows:
        by_scale.setdefault(_scale_key(row["scale_L"]), []).append(row)

    clone_codes_by_large_scale: dict[float, list[str]] = {}
    if clone_scale is not None and clone_scale.get("diverges"):
        for pair in clone_scale.get("scale_pairs", []):
            if pair.get("diverges"):
                lkey = _scale_key(float(pair["large_scale_L"]))
                bucket = clone_codes_by_large_scale.setdefault(lkey, [])
                for c in pair.get("codes", []):
                    if c not in bucket:
                        bucket.append(c)

    per_scale: list[dict[str, Any]] = []
    flags: list[dict[str, Any]] = []
    for rung in sorted(ladder_result.rungs, key=lambda r: r.scale_L):
        key = _scale_key(rung.scale_L)
        rows = by_scale.get(key, [])
        measured_mean = float(np.mean([x["actual"] for x in rows])) if rows else None
        pred_mean = float(np.mean([x["pred"] for x in rows])) if rows else None
        prior = [abs(x["actual"] - x["pred"]) for s, xs in by_scale.items() if s < key for x in xs]
        half_width: float | None = None
        outside: bool | None = None
        unavailable: str | None = None
        if len(prior) < MIN_RESIDUALS:
            unavailable = (
                f"only {len(prior)} backtest residual(s) from smaller held-out scales; "
                f"need at least {MIN_RESIDUALS} for a band"
            )
        elif measured_mean is not None and pred_mean is not None:
            half_width = q_from_residuals(np.asarray(prior, dtype=float), alpha=ALPHA)
            outside = bool(abs(measured_mean - pred_mean) > half_width)
        codes: list[str] = []
        if outside:
            codes.append("outside_backtest_band")
        if not rung.beats_both and not rung.too_few_to_judge:
            codes.append("did_not_beat_baselines")
        for c in clone_codes_by_large_scale.get(key, []):
            if c not in codes:
                codes.append(c)
        entry = {
            "scale_L": rung.scale_L,
            "n": rung.n,
            "measured_mean": measured_mean,
            "backtest_pred_mean": pred_mean,
            "band_half_width": half_width,
            "band_basis": "derived" if half_width is not None else None,
            "n_prior_residuals": len(prior),
            "outside_band": outside,
            "band_unavailable_reason": unavailable,
            "beats_both": rung.beats_both,
            "too_few_to_judge": rung.too_few_to_judge,
            "diverges": bool(codes),
            "codes": codes,
        }
        per_scale.append(entry)
        if codes:
            flags.append({"scale_L": rung.scale_L, "codes": codes})

    out: dict[str, Any] = {
        "computed": True,
        "rule": DIVERGENCE_RULE,
        "flags": flags,
        "per_scale": per_scale,
    }
    if clone_scale is not None:
        out["clone_scale"] = clone_scale
        out["clone_scale_diverges"] = bool(clone_scale["diverges"])
    return out


# --- physics assumption provenance ------------------------------------------- #

_GEOMETRY_FIELDS = {f.name for f in fields(GeometryAssumptions)}
_POWER_FIELDS = {f.name for f in fields(PowerNumberAssumption)}
_KLA_FIELDS = {f.name for f in fields(VantRietParams)}
_OTHER_FIELDS = {"reference_scale_L"}
_ALL_PHYSICS_FIELDS = _GEOMETRY_FIELDS | _POWER_FIELDS | _KLA_FIELDS | _OTHER_FIELDS

# The assumptions actually used by the scale_only feature set
# (`log_volume_ratio`, `hydrostatic_pressure_mmHg` - see
# `SCALE_ONLY_FEATURE_COLUMNS`): `reference_scale_L` (log_volume_ratio's
# zero point) plus the geometry fields hydrostatic pressure's liquid-height
# calculation needs (`aspect_ratio_h_over_t` via `tank_geometry_proxy`,
# `liquid_density_kg_per_m3` for `rho * g * h`). NOT
# `impeller_to_tank_diameter_ratio` (only feeds impeller diameter, which
# only `specific_power_w_per_m3` uses) and NOT the power-number/van't Riet
# constants (those feed `specific_power_w_per_m3`/`kla_proxy_per_s`, both
# excluded from `SCALE_ONLY_FEATURE_COLUMNS`).
_SCALE_ONLY_USED_FIELDS = {"aspect_ratio_h_over_t", "liquid_density_kg_per_m3", "reference_scale_L"}
_NOT_USED_SCALE_ONLY = "not used (scale-only)"


def _build_physics_config(
    physics_overrides: dict[str, float] | None,
    *,
    feature_set: Literal["physics", "scale_only"] = "physics",
) -> tuple[ScaleFeatureConfig, dict[str, dict[str, Any]]]:
    """Build a `ScaleFeatureConfig` from `physics_overrides` (a flat dict
    keyed by the dataclass field names in `GeometryAssumptions` /
    `PowerNumberAssumption` / `VantRietParams`, plus `reference_scale_L`),
    and the per-field provenance (`value`, `source`: `"default"`,
    `"user-supplied"`, or - only in `"scale_only"` mode, for a field that
    mode's features do not read - `"not used (scale-only)"`) every
    assumption is printed with.

    `feature_set` (default `"physics"`): set on the returned
    `ScaleFeatureConfig.feature_set` (so every downstream consumer -
    `gate`, `ladder`, `build_feature_matrix` - agrees on which physics
    columns to build), and used here only to tag `_SCALE_ONLY_USED_FIELDS`
    (the assumptions `log_volume_ratio`/`hydrostatic_pressure_mmHg`
    actually read) as `"default"`/`"user-supplied"` same as always, while
    every OTHER assumption is tagged `"not used (scale-only)"` - the
    physics assumptions section should only claim to use what the
    selected feature set actually computes.

    Raises `ValueError` naming any override key that is not one of those
    fields.
    """
    overrides = dict(physics_overrides or {})
    unknown = set(overrides) - _ALL_PHYSICS_FIELDS
    if unknown:
        raise ValueError(f"unknown physics_overrides key(s): {sorted(unknown)}")

    geometry = GeometryAssumptions(**{k: overrides[k] for k in _GEOMETRY_FIELDS if k in overrides})
    power = PowerNumberAssumption(**{k: overrides[k] for k in _POWER_FIELDS if k in overrides})
    kla = VantRietParams(**{k: overrides[k] for k in _KLA_FIELDS if k in overrides})
    reference_scale_L = overrides.get("reference_scale_L", DEFAULT_SCALE_FEATURE_CONFIG.reference_scale_L)

    config = ScaleFeatureConfig(
        scale_column=DEFAULT_SCALE_FEATURE_CONFIG.scale_column,
        agitation_column=DEFAULT_SCALE_FEATURE_CONFIG.agitation_column,
        airflow_column=DEFAULT_SCALE_FEATURE_CONFIG.airflow_column,
        reference_scale_L=reference_scale_L,
        geometry=geometry,
        power=power,
        kla_params=kla,
        feature_set=feature_set,
    )

    assumptions: dict[str, dict[str, Any]] = {}
    for name in sorted(_ALL_PHYSICS_FIELDS):
        value = getattr(geometry, name, None)
        if value is None:
            value = getattr(power, name, None)
        if value is None:
            value = getattr(kla, name, None)
        if name == "reference_scale_L":
            value = reference_scale_L
        if feature_set == "scale_only" and name not in _SCALE_ONLY_USED_FIELDS:
            source = _NOT_USED_SCALE_ONLY
        else:
            source = "user-supplied" if name in overrides else "default"
        assumptions[name] = {"value": value, "source": source}
    return config, assumptions


# --- normalize plan provenance ----------------------------------------------- #


def _normalize_provenance(
    df: pd.DataFrame,
    target_column: str,
    *,
    categorical_columns: Sequence[str] = (),
) -> tuple[pd.DataFrame, NormalizationPlan, str, str]:
    """Run `kalos.normalize`'s offline plan/apply flow over the raw upload
    for provenance and unit resolution, and return a working frame with the
    ORIGINAL column names restored.

    Categorical columns (such as `clone`, which `offline_plan` may tag as
    `freetext` or `group` and drop/hash) are restored from `df` untouched
    onto `working` so downstream modeling and Clone x Scale divergence keep
    their exact string labels.
    """
    plan = offline_plan(df, target_column=target_column)
    result = apply_plan(df, plan)
    rename_back = {
        p.canonical_name: p.raw_name
        for p in result.provenance
        if p.canonical_name is not None and p.canonical_name in result.frame.columns
    }
    working = result.frame.rename(columns=rename_back)
    preserve = set(categorical_columns)
    for col in df.columns:
        if str(col).lower() in _CLONE_COL_CANDIDATES and not pd.api.types.is_numeric_dtype(df[col]):
            preserve.add(str(col))
    for col in preserve:
        if col in df.columns:
            working[col] = df[col].values
    normalized_csv = result.frame.to_csv(index=False)
    return working, plan, normalized_csv, plan.to_json()


def _resolved_unit_for(plan: NormalizationPlan, raw_name: str) -> str:
    """The unit the normalize plan resolved for `raw_name` - a human label
    (e.g. `"rpm"`) if a unit conversion happened, else `"no unit conversion
    applied"`."""
    for col in plan.columns:
        if col.raw_name == raw_name:
            if col.to_base and col.unit_token:
                suffix = canonical_suffix(col.unit_token)
                return base_unit_label(suffix) if suffix else str(col.unit_token)
            return "no unit conversion applied"
    return "column not in plan"


def _unit_label_or_none(plan: NormalizationPlan, raw_name: str) -> str | None:
    """The plain unit label the normalize plan resolved for `raw_name`
    (e.g. `"g/L"`), or `None` if no unit conversion happened for that
    column - used to name the prediction/interval rows with the target
    column's unit when one is actually resolvable, and just the column
    name otherwise."""
    for col in plan.columns:
        if col.raw_name == raw_name and col.to_base and col.unit_token:
            suffix = canonical_suffix(col.unit_token)
            return base_unit_label(suffix) if suffix else str(col.unit_token)
    return None


# --- orchestration ------------------------------------------------------------ #


def _utc_now_iso() -> str:
    """Current UTC time, ISO 8601, seconds precision (no microseconds - a
    render timestamp does not need sub-second precision, and dropping it
    keeps every rendered number on the page decimal-free)."""
    from datetime import datetime

    return datetime.now(UTC).replace(microsecond=0).isoformat()


def _git_sha() -> str:
    """kalos build/commit SHA for provenance.

    Fallback order: env `KALOS_BUILD_SHA` (what `deploy/engine/Containerfile`
    sets at image build time, and the same var `portal.run_record.build_sha`
    reads - so a deployed readout and a run record agree); then the legacy
    `KALOS_GIT_SHA`; else `git rev-parse --short HEAD` in this package's repo
    directory (2 second timeout, every error swallowed - a missing `git`
    binary, no `.git` in a deploy image, or a slow filesystem must never fail
    a readout); else the literal `"unknown"` - never fabricated.
    """
    import os

    env_sha = os.environ.get("KALOS_BUILD_SHA", "").strip() or os.environ.get("KALOS_GIT_SHA", "").strip()
    if env_sha:
        return env_sha

    import subprocess
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[2]
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607 - fixed argv, executable resolved from PATH (ps/git)
            cwd=repo_root,
            capture_output=True,
            text=True,
            timeout=2,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    sha = result.stdout.strip()
    return sha if result.returncode == 0 and sha else "unknown"


def build_readout(
    df: pd.DataFrame,
    target_column: str,
    process_columns: Sequence[str],
    target: TargetSpec,
    *,
    candidate: str = CANDIDATE,
    physics_overrides: dict[str, float] | None = None,
    raw_bytes: bytes | None = None,
    seed: int = 0,
) -> dict[str, Any]:
    """Orchestrate gate -> ladder -> decide -> final fit -> predict ->
    interval, and return a JSON-serializable dict with every section the
    readout needs (see the module docstring's PIPELINE section).

    `physics_overrides` (optional): a flat dict of `GeometryAssumptions` /
    `PowerNumberAssumption` / `VantRietParams` field names (plus
    `reference_scale_L`) to override; any value not supplied falls back to
    the literature default, and every assumption is printed tagged
    `"default"`, `"user-supplied"`, or (scale_only mode, for an assumption
    that mode's features do not read) `"not used (scale-only)"` (see
    `_build_physics_config`). Column names (`scale_L`, `agitation_rpm`,
    `airflow_L_per_min`) always use `DEFAULT_SCALE_FEATURE_CONFIG`'s - the
    input contract fixes them.

    FEATURE SET SELECTION (the scale-only fallback). Real run sheets often
    do not record `agitation_rpm`/`airflow_L_per_min`. This function reads
    the normalized upload's own columns to choose: `"physics"` when BOTH
    are present (unchanged behavior - `target.agitation_rpm` and
    `target.airflow_L_per_min` must then both be supplied, or `gate` raises
    `ValueError` naming whichever is missing); `"scale_only"` when EITHER
    is absent, using only the physics features computable from `scale_L`
    alone (`kalos.scale.features.SCALE_ONLY_FEATURE_COLUMNS`) - never a
    silently all-NaN physics feature, which the no-imputation `fit`
    contract would otherwise turn into "every row dropped". The chosen
    `feature_set` and the list of absent columns (`missing_physics_inputs`)
    are returned at the top level and in `provenance`.

    `raw_bytes` (optional): the raw upload bytes, hashed (SHA-256) into
    provenance. `seed` is recorded in provenance for reproducibility, even
    though nothing in this pipeline currently draws randomness (the GP fit
    and the ladder's leave-one-scale-out splits are both deterministic).
    """
    effective_process_columns = list(process_columns)
    effective_target = target
    if (
        target.clone is not None
        and "clone" in df.columns
        and "clone" not in effective_process_columns
    ):
        effective_process_columns.append("clone")
        effective_target = TargetSpec(
            scale_L=target.scale_L,
            process_params={**target.process_params, "clone": target.clone},
            agitation_rpm=target.agitation_rpm,
            airflow_L_per_min=target.airflow_L_per_min,
            clone=target.clone,
        )

    cat_hint_cols = [
        col
        for col in effective_process_columns
        if isinstance(effective_target.process_params.get(col), str)
        or (col in df.columns and not pd.api.types.is_numeric_dtype(df[col]))
    ]
    working_df, plan, normalized_csv, plan_json = _normalize_provenance(
        df, target_column, categorical_columns=cat_hint_cols
    )

    missing_physics_inputs = [
        name
        for name, col in (
            ("agitation_rpm", DEFAULT_SCALE_FEATURE_CONFIG.agitation_column),
            ("airflow_L_per_min", DEFAULT_SCALE_FEATURE_CONFIG.airflow_column),
        )
        if col not in working_df.columns
    ]
    feature_set: Literal["physics", "scale_only"] = "scale_only" if missing_physics_inputs else "physics"

    working_config, physics_assumptions = _build_physics_config(physics_overrides, feature_set=feature_set)

    gate_result = gate(
        working_df, target_column, effective_process_columns, effective_target, config=working_config
    )

    provenance: dict[str, Any] = {
        "engine_version": ENGINE_VERSION,
        "library_versions": library_versions(),
        "kalos_git_sha": _git_sha(),
        "candidate": candidate,
        "raw_upload_sha256": hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else None,
        "normalized_frame_sha256": hashlib.sha256(normalized_csv.encode("utf-8")).hexdigest(),
        "alpha": ALPHA,
        "seed": seed,
        "normalize_plan_json": plan_json,
        "normalize_plan_sha256": hashlib.sha256(plan_json.encode("utf-8")).hexdigest(),
        "normalize_plan_n_columns": len(plan.columns),
        "resolved_scale_unit": _resolved_unit_for(plan, working_config.scale_column),
        "target_column_unit": _unit_label_or_none(plan, target_column),
        "feature_set": feature_set,
        "missing_physics_inputs": missing_physics_inputs,
        "constants": dict(CONSTANTS),
    }

    base: dict[str, Any] = {
        "generated_at_utc": _utc_now_iso(),
        "target_column": target_column,
        "decision": None,
        "reasons": [],
        "prediction": None,
        "interval": None,
        "interval_label": "approximate coverage",
        "rungs": [],
        "skipped_rungs": [],
        "reference_ratio": None,
        "requested_ratio": gate_result.target_ratio,
        "out_of_range_params": [],
        "baseline_comparison": None,
        "data_plan": [],
        "feature_set": feature_set,
        "missing_physics_inputs": missing_physics_inputs,
        "target_inputs": {
            "scale_L": effective_target.scale_L,
            "agitation_rpm": effective_target.agitation_rpm,
            "airflow_L_per_min": effective_target.airflow_L_per_min,
            "process_params": dict(effective_target.process_params),
            **({"clone": effective_target.clone} if effective_target.clone is not None else {}),
        },
        "physics_assumptions": physics_assumptions,
        "provenance": provenance,
        # additive chart evidence (JSON readout); the HTML page ignores these
        "scale_points": [],
        "max_trained_scale_L": None,
        "backtest": None,
        "divergence": None,
        "interval_half_width": None,
        # F10: how far the target is beyond the measured scales, and the target's
        # mixing/aeration against the measured runs (set once the gate passes).
        "extrapolation": None,
        "physics_range": None,
        "gate": {
            "passed": gate_result.passed,
            "failed_check": gate_result.failed_check,
            "detail": gate_result.detail,
            "n_rows_dropped": gate_result.n_rows_dropped,
            "dropped_fraction": gate_result.dropped_fraction,
        },
    }

    if not gate_result.passed:
        base["decision"] = REFUSAL
        base["reasons"] = [gate_result.detail]
        return base

    assert gate_result.clean_df is not None
    assert gate_result.target_ratio is not None  # always set when gate passes
    clean_df = gate_result.clean_df
    target_ratio = gate_result.target_ratio

    # explicit bounds spanning training AND target - the SAME box for the
    # ladder backtest and the final fit (R2-9 in the design's decision
    # ledger), so the backtested model and the deployed model agree.
    cat_cols = infer_categorical_columns(clean_df, effective_process_columns, working_config)
    cat_maps = build_category_maps(clean_df, cat_cols) if cat_cols else {}
    X_train, _, _, _ = encode_feature_matrix(
        clean_df, effective_process_columns, working_config, category_maps=cat_maps
    )
    X_target, _, _, _ = encode_feature_matrix(
        effective_target.to_frame(working_config),
        effective_process_columns,
        working_config,
        category_maps=cat_maps,
    )
    bounds = np.vstack(
        [np.minimum(X_train.min(axis=0), X_target.min(axis=0)), np.maximum(X_train.max(axis=0), X_target.max(axis=0))]
    )

    ladder_result = ladder(
        clean_df,
        target_column,
        effective_process_columns,
        bounds,
        config=working_config,
        candidate=candidate,
    )

    cat_col_set = set(cat_cols)
    trained_param_ranges = {
        col: (float(clean_df[col].min()), float(clean_df[col].max()))
        for col in effective_process_columns
        if col not in cat_col_set
    }
    trained_categorical_levels = {
        col: set(cat_maps[col]) for col in cat_cols if col in cat_maps
    }
    decision_result = decide(
        ladder_result,
        target_ratio,
        effective_target.process_params,
        trained_param_ranges,
        trained_categorical_levels=trained_categorical_levels,
    )
    # F10: the target's mixing and aeration (P/V, tip speed, gas velocity, vvm,
    # kLa) against the measured runs' range. Outside -> a warning; far outside
    # on P/V, vvm or kLa -> a refusal (kalos/scale/physics_range.py). Applied on
    # top of the ladder decision: it can only make the answer more cautious.
    physics = check_physics_range(clean_df, effective_target, working_config)
    base["physics_range"] = physics
    if physics["decision"] == "refuse" and decision_result.decision != REFUSAL:
        decision_result = DecisionResult(
            decision=REFUSAL, reasons=[*decision_result.reasons, *physics["reasons"]],
            reference_ratio=decision_result.reference_ratio,
            requested_ratio=decision_result.requested_ratio, out_of_range_params=[],
        )
    elif physics["reasons"] and decision_result.decision in (NUMBER, NUMBER_WITH_WARNING):
        decision_result = DecisionResult(
            decision=NUMBER_WITH_WARNING, reasons=[*decision_result.reasons, *physics["reasons"]],
            reference_ratio=decision_result.reference_ratio,
            requested_ratio=decision_result.requested_ratio,
            out_of_range_params=decision_result.out_of_range_params,
        )
    elif physics["reasons"]:
        decision_result = DecisionResult(
            decision=decision_result.decision, reasons=[*decision_result.reasons, *physics["reasons"]],
            reference_ratio=decision_result.reference_ratio,
            requested_ratio=decision_result.requested_ratio,
            out_of_range_params=decision_result.out_of_range_params,
        )

    divergence = build_divergence(
        ladder_result,
        clean_df=clean_df,
        target_column=target_column,
        scale_column=working_config.scale_column,
    )
    clone_scale_div = divergence.get("clone_scale") or {}
    if clone_scale_div.get("diverges") and clone_scale_div.get("summary"):
        div_msg = str(clone_scale_div["summary"])
        if decision_result.decision in (NUMBER, NUMBER_WITH_WARNING):
            decision_result = DecisionResult(
                decision=NUMBER_WITH_WARNING,
                reasons=[*decision_result.reasons, div_msg],
                reference_ratio=decision_result.reference_ratio,
                requested_ratio=decision_result.requested_ratio,
                out_of_range_params=decision_result.out_of_range_params,
            )
        else:
            decision_result = DecisionResult(
                decision=decision_result.decision,
                reasons=[*decision_result.reasons, div_msg],
                reference_ratio=decision_result.reference_ratio,
                requested_ratio=decision_result.requested_ratio,
                out_of_range_params=decision_result.out_of_range_params,
            )

    base["decision"] = decision_result.decision
    base["reasons"] = decision_result.reasons
    base["rungs"] = [r.__dict__ for r in ladder_result.rungs]
    base["skipped_rungs"] = [s.__dict__ for s in ladder_result.skipped]
    base["reference_ratio"] = decision_result.reference_ratio
    base["requested_ratio"] = decision_result.requested_ratio
    base["out_of_range_params"] = decision_result.out_of_range_params
    base["baseline_comparison"] = {
        "pooled_mae": ladder_result.pooled_mae,
        "pooled_naive_mean_mae": ladder_result.pooled_naive_mean_mae,
        "pooled_naive_nn_mae": ladder_result.pooled_naive_nn_mae,
        "pooled_beats_both": ladder_result.pooled_beats_both,
        "n_residuals": len(ladder_result.residuals),
    }
    base["scale_points"] = build_scale_points(clean_df, target_column, ladder_result, working_config)
    base["max_trained_scale_L"] = float(np.round(clean_df[working_config.scale_column].to_numpy(dtype=float), 6).max())
    base["extrapolation"] = extrapolation_statement(effective_target.scale_L, base["max_trained_scale_L"])
    base["backtest"] = build_backtest(ladder_result)
    base["divergence"] = divergence

    if decision_result.decision in (REFUSAL, NUMBER_WITH_WARNING):
        base["data_plan"] = _build_data_plan(
            ladder_result, decision_result, effective_target.scale_L, clean_df, working_config
        )

    if decision_result.decision == REFUSAL:
        return base

    model = ScaleUpTransferModel(
        effective_process_columns, target_column, working_config, candidate=candidate
    )
    model.fit(clean_df, bounds=bounds)
    mean, _std = model.predict(effective_target.to_frame(working_config))
    q = q_from_residuals(ladder_result.residuals, alpha=ALPHA)

    prediction = float(mean[0])
    lower, upper = conformal_interval(mean, q)[0]
    base["prediction"] = prediction
    base["interval"] = [float(lower), float(upper)]
    base["interval_half_width"] = float(q)
    return base


__all__ = [
    "ALPHA",
    "BACKTEST_METHOD",
    "CANDIDATE",
    "CONSTANTS",
    "DIVERGENCE_RULE",
    "HARD_CAP_RATIO",
    "MAX_DROPPED_FRACTION",
    "MIN_RESIDUALS",
    "MIN_RUNG_N_FOR_LICENSE",
    "MIN_RUNG_TRAIN_ROWS",
    "MIN_RUNG_TRAIN_SCALES",
    "MIN_SCALES",
    "NUMBER",
    "NUMBER_WITH_WARNING",
    "REFUSAL",
    "REFUSE_RATIO_MULT",
    "WARN_RATIO_MULT",
    "DecisionResult",
    "GateResult",
    "LadderResult",
    "RungResult",
    "SkippedRung",
    "TargetSpec",
    "build_backtest",
    "build_divergence",
    "build_readout",
    "build_scale_points",
    "compute_clone_scale_divergence",
    "decide",
    "format_liters_plain",
    "gate",
    "ladder",
]
