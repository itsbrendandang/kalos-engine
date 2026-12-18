"""Operating ranges: a model-based region where the campaign's target is likely
to meet a threshold, computed ONLY when it is defensible.

Used by `POST|GET /api/campaigns/{id}/operating-ranges` (kalos/portal/exports_api.py).

What is computed, stated so nobody over-reads it:

1. The campaign's published analysis must be current (`campaign_generation`
   equals the campaign's live generation) and its reliability must clear the
   engine's own floor (`reliability.clears_floor` AND
   `reliability.ci_excludes_zero`). Anything else is `not_computed` with a
   reason; nothing is estimated from a model the engine itself does not trust.
2. The GP is refit on the campaign's folded rows (`base_rows`), with the
   analysis's own feature list, categorical features and design box
   (`feature_ranges`). The rows are selected with the analysis's cell rules
   (`kalos.ingest.cells`); if the refit does not see exactly the analysis's `n`
   rows and `best` (the max for a maximize goal, the min for minimize), the
   refit is refused (`refit_data_mismatch`) rather than describing a different
   dataset.
2b. The goal is the one the ANALYSIS was computed for (`analysis.goal`,
   maximize when absent). The campaign's stored setup must still be the one the
   analysis applied: a different stored goal is refused (`setup_goal_mismatch`),
   any other change (bounds, constraints, target unit; compared by setup hash,
   as `settings_in_sync`) is refused (`setup_out_of_sync`), and a setup the
   analysis could not apply is refused (`setup_not_applied`).
3. A scrambled Sobol sample of the SETUP REGION - the continuous design box
   narrowed by the setup bounds the analysis applied (`setup.bounds_applied`),
   minus every point breaking a linear constraint it applied
   (`setup.constraints_applied`) - with categorical inputs held at the best
   measured recipe's levels, is scored with the LATENT GP posterior:
   P(f(x) >= threshold) for a maximize goal, P(f(x) <= threshold) for minimize.
   A point "meets the rule" when it is in the setup region and that probability
   is at least `probability`. The anchor is the best measured recipe INSIDE the
   setup region.
4. `method = "gp_posterior_box"`: starting from the anchor, the largest
   normalized cube (equal relative half-width per feature) that holds no
   failing sample (a constraint violator counts as failing) is grown face by
   face (features in analysis order, lower face then upper) until each face
   touches a failing sample or the setup bound. The result is MAXIMAL (no face
   can move out without taking in a failing sample), not necessarily the
   maximum-volume box. It is then tightened to the extremes of the passing
   samples inside it, so every reported endpoint is a sampled coordinate. Every
   sample inside meets the rule. It is a model-based statement that must be
   verified experimentally.

Torch-free at import time: torch/botorch load inside `fit_and_score`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kalos.util.trust_vocabulary import NOT_COMPUTED

# CPU bound: the posterior is evaluated on exactly this many quasi-random points
# (a power of two, so the scrambled Sobol sequence stays balanced).
N_SAMPLES = 4096
SOBOL_SEED = 20240611
# A box supported by fewer sampled points than this is not reported: the claim
# "every sampled point inside meets the rule" would rest on almost nothing.
MIN_BOX_SAMPLES = 32
PROBABILITY_MIN = 0.5
PROBABILITY_MAX = 0.99
METHOD = "gp_posterior_box"
JOINT_METHOD = "product_of_independent_marginals"
_INDEPENDENCE_CAVEAT = (
    "Joint multi-CQA probability is computed as the product of independent marginal GP posterior "
    "probabilities (target and each CQA surrogate fitted separately); residual correlation "
    "between target and CQAs is not modeled."
)


@dataclass
class NotComputed(Exception):
    """A refusal: the route answers 200 `{status: "not_computed", ...}`."""

    reason_code: str
    reason: str
    what_would_fix_it: str
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def body(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "status": NOT_COMPUTED,
            "reason_code": self.reason_code,
            "reason": self.reason,
            "what_would_fix_it": self.what_would_fix_it,
        }
        if self.diagnostics:
            out["diagnostics"] = self.diagnostics
        return out


@dataclass
class FitPlan:
    """Everything the slot-bound fit needs, prepared without torch."""

    X: np.ndarray
    y: np.ndarray
    lower: np.ndarray            # continuous dims only, analysis order: the SAMPLING box
    upper: np.ndarray            # (design box narrowed by the setup bounds)
    design_lower: np.ndarray     # the analysis design box (feature_ranges)
    design_upper: np.ndarray
    cont_names: list[str]        # names as the analysis shows them
    cat_names: list[str]
    cat_levels: list[list[str]]  # per categorical, sorted labels (code = index)
    cat_display: list[list[str]]  # the labels as the analysis shows them
    direction: str               # "at_least" | "at_most"
    goal: str
    goal_source: str
    threshold: float
    probability: float
    target: str
    best_index: int
    context: dict[str, Any]
    # `sum(coef * x[idx]) >= rhs` over the continuous dims (setup constraints in
    # ">=" form); `setup` is the report block (what was applied, from where).
    constraints: list[tuple[list[int], list[float], float]] = field(default_factory=list)
    setup: dict[str, Any] = field(default_factory=dict)
    replicate_aware: bool = False
    assay_noise_var: float | None = None
    nor_probability: float | None = None
    calibration_z_std: float | None = None
    calibrate_uncertainty: bool = False
    cqa_specs: list[dict[str, Any]] = field(default_factory=list)
    scale_info: dict[str, Any] = field(default_factory=dict)

    def feasible(self, x_cont: np.ndarray) -> np.ndarray:
        """Row mask over continuous points: inside the sampling box and every
        setup constraint holds (the analysis's own tolerances)."""
        from kalos.analysis.setup_settings import BOX_TOL, LIN_TOL

        x = np.asarray(x_cont, float)
        tol = BOX_TOL * np.maximum(1.0, np.maximum(np.abs(self.lower), np.abs(self.upper)))
        ok = np.all((x >= self.lower - tol) & (x <= self.upper + tol), axis=1)
        for idx, coef, rhs in self.constraints:
            ok &= x[:, idx] @ np.asarray(coef, float) >= rhs - LIN_TOL * max(1.0, abs(rhs))
        return ok & np.isfinite(x).all(axis=1)


def _finite(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


_GOALS = ("maximize", "minimize")
_REANALYZE = "re-analyze the campaign (POST /api/campaigns/{id}/reanalyze) so it uses the current setup"


def resolve_goal(
    setup: dict[str, Any] | None, analysis: dict[str, Any] | None = None,
) -> tuple[str, str]:
    """`(goal, source)`: the goal the published ANALYSIS was computed for, after
    checking the campaign's stored `setup` settings row still matches it.

    The analysis's `best`, its incumbent and its proposals all follow
    `analysis.goal` (maximize when the analysis carries none), so the refit must
    too. A stored goal that differs is refused (`setup_goal_mismatch`) rather
    than silently describing the other direction; any other setup change since
    the analysis is `setup_out_of_sync`; a setup the analysis refused to apply is
    `setup_not_applied`. `source` is "setup" when the analysis applied a
    campaign setup, else "default"."""
    from kalos.analysis.setup_settings import (
        DEFAULT_SETUP_HASH,
        SetupInvalid,
        normalize_setup,
        setup_hash,
    )

    value = (setup or {}).get("value") if isinstance(setup, dict) else None
    stored = value.get("goal") if isinstance(value, dict) else None
    if stored is not None and stored not in _GOALS:
        raise NotComputed(
            "goal_unrecognized",
            "the campaign setup names a goal this engine does not recognize",
            "set the campaign setup goal to 'maximize' or 'minimize'",
        )
    analysis = analysis or {}
    goal = analysis.get("goal", "maximize")
    if goal not in _GOALS:
        raise NotComputed(
            "goal_unrecognized", "the published analysis records a goal this engine does not recognize",
            _REANALYZE,
        )
    stored_goal = stored or "maximize"
    if stored_goal != goal:
        raise NotComputed(
            "setup_goal_mismatch",
            f"the campaign setup goal is {stored_goal} but the published analysis was computed "
            f"for {goal}; its best run, incumbent and model direction describe the other goal",
            _REANALYZE,
            diagnostics={"setup_goal": stored_goal, "analysis_goal": goal},
        )
    block = analysis.get("setup")
    block = block if isinstance(block, dict) else None
    if value is None:
        current = DEFAULT_SETUP_HASH
    else:
        try:
            current = setup_hash(normalize_setup(value))
        except SetupInvalid as exc:
            raise NotComputed(
                "setup_unreadable", "the campaign's stored setup could not be read",
                "save the setup again (PUT /api/campaigns/{id}/setup)",
            ) from exc
    recorded = block.get("hash") if block is not None else None
    if current != (recorded if isinstance(recorded, str) else DEFAULT_SETUP_HASH):
        raise NotComputed(
            "setup_out_of_sync",
            "the campaign setup (bounds, linear constraints or target unit) changed after the "
            "published analysis was computed, so its region and threshold units may not match",
            _REANALYZE,
        )
    if block is not None and block.get("status") != "applied":
        raise NotComputed(
            "setup_not_applied",
            "the published analysis could not apply the campaign setup (see its setup.refusal), "
            "so no region honoring the setup can be described",
            "fix the campaign setup and re-analyze the campaign",
        )
    return str(goal), "setup" if block is not None else "default"


def check_preconditions(
    state: dict[str, Any] | None, analysis: dict[str, Any] | None,
    threshold: float | None,
) -> dict[str, Any]:
    """The cheap refusals, in order. Returns the analysis's reliability block."""
    if threshold is None:
        raise NotComputed(
            "threshold_missing",
            "no threshold was given; an operating range is the region meeting a threshold on the target",
            "pass 'threshold' (target units) and optionally 'probability' (0.5 to 0.99)",
        )
    if state is None:
        raise NotComputed(
            "no_data", "the campaign has no data yet", "upload a run sheet to this campaign",
        )
    if not analysis:
        raise NotComputed(
            "no_analysis", "the campaign has no published analysis",
            "re-upload the run sheet or re-analyze the campaign",
        )
    if analysis.get("campaign_generation") is None or (
        analysis.get("campaign_generation") != state.get("generation")
    ):
        raise NotComputed(
            "analysis_stale",
            "the published analysis does not describe the campaign's current data "
            "(results were recorded or the campaign changed since it was computed)",
            "re-analyze the campaign (POST /api/campaigns/{id}/reanalyze)",
        )
    rel = analysis.get("reliability")
    if not isinstance(rel, dict) or "clears_floor" not in rel or "ci_excludes_zero" not in rel:
        raise NotComputed(
            "reliability_unknown",
            "the analysis carries no reliability verdict (it predates it)",
            "re-analyze the campaign so its reliability is measured",
        )
    if rel.get("clears_floor") is not True or rel.get("ci_excludes_zero") is not True:
        failed = [
            name for name in ("clears_floor", "ci_excludes_zero") if rel.get(name) is not True
        ]
        raise NotComputed(
            "model_not_reliable",
            "the model has not shown it can rank held-out runs (grouped cross-validation): "
            + ", ".join(f"{n}=false" for n in failed),
            "add more measured runs (ideally spread over the design space) and re-analyze "
            "until reliability clears the floor",
            diagnostics={
                "spearman": rel.get("spearman"), "ci95": rel.get("ci95"),
                "spearman_floor": rel.get("spearman_floor"),
                "clears_floor": rel.get("clears_floor"),
                "ci_excludes_zero": rel.get("ci_excludes_zero"),
            },
        )
    return rel


def _parse_cqa_specs(
    raw_constraints: Any,
    df: Any,
    ok_mask: np.ndarray,
    idx: np.ndarray,
    cont_cols: list[np.ndarray],
    cat_codes: list[np.ndarray],
    column_for: dict[str, str],
    default_prob: float,
) -> list[dict[str, Any]]:
    """Validate optional multi-CQA constraints and align their training rows."""
    import pandas as pd

    from kalos.ingest.cells import NUMERIC, classify_cells

    if not raw_constraints:
        return []
    if not isinstance(raw_constraints, (list, tuple)):
        raise NotComputed(
            "invalid_cqa_constraints",
            "cqa_constraints must be a list of CQA specification objects",
            "pass a list of {column, op, threshold} (or low/high for between)",
        )
    specs: list[dict[str, Any]] = []
    for item in raw_constraints:
        if not isinstance(item, dict):
            raise NotComputed(
                "invalid_cqa_constraints",
                "each CQA constraint must be a JSON object",
                "pass {column, op, threshold}",
            )
        col = item.get("column")
        if not isinstance(col, str) or not col.strip():
            raise NotComputed(
                "invalid_cqa_constraints",
                "each CQA constraint requires a non-empty column name",
                "specify 'column' for every CQA constraint",
            )
        op_raw = str(item.get("op", "at_least")).strip().lower()
        op_map = {
            ">=": "at_least",
            "at_least": "at_least",
            "min": "at_least",
            "<=": "at_most",
            "at_most": "at_most",
            "max": "at_most",
            "between": "between",
            "range": "between",
        }
        op = op_map.get(op_raw)
        if op is None:
            raise NotComputed(
                "invalid_cqa_constraints",
                f"unsupported CQA operator {op_raw!r}",
                "use '>=', '<=', 'at_least', 'at_most', or 'between'",
            )
        thr = _finite(item.get("threshold"))
        lo = _finite(item.get("low"))
        hi = _finite(item.get("high"))
        if op == "between":
            if lo is None or hi is None or lo > hi:
                raise NotComputed(
                    "invalid_cqa_constraints",
                    f"CQA {col!r} with op='between' requires finite low <= high",
                    "provide finite 'low' and 'high' bounds",
                )
        elif thr is None:
            raise NotComputed(
                "invalid_cqa_constraints",
                f"CQA {col!r} requires a finite numeric threshold",
                "provide a finite 'threshold'",
            )
        prob_raw = item.get("probability")
        cqa_prob = default_prob if prob_raw is None else _finite(prob_raw)
        if cqa_prob is None or not (PROBABILITY_MIN <= cqa_prob <= PROBABILITY_MAX):
            raise NotComputed(
                "invalid_cqa_constraints",
                f"CQA {col!r} probability must be in [{PROBABILITY_MIN}, {PROBABILITY_MAX}]",
                "provide a CQA probability between 0.5 and 0.99",
            )
        raw_col = column_for.get(col, col)
        if raw_col not in df.columns:
            raise NotComputed(
                "cqa_data_unavailable",
                f"CQA column {col!r} is not present in the campaign rows",
                "upload/harmonize data containing that CQA column or remove it from cqa_constraints",
            )
        kinds = classify_cells(df[raw_col]).to_numpy(object)
        vals = pd.to_numeric(df[raw_col], errors="coerce").to_numpy(float)
        feat_ok = np.ones(len(df), dtype=bool)
        for c in cont_cols:
            feat_ok &= np.isfinite(c)
        for c in cat_codes:
            feat_ok &= c >= 0
        cqa_mask = feat_ok & (kinds == NUMERIC) & np.isfinite(vals)
        cqa_idx = np.flatnonzero(cqa_mask)
        if len(cqa_idx) < 4:
            raise NotComputed(
                "cqa_data_unavailable",
                f"CQA column {col!r} has only {len(cqa_idx)} usable numeric rows (at least 4 needed)",
                "record more numeric measurements for the CQA column",
            )
        X_cqa = np.column_stack([*(c[cqa_idx] for c in cont_cols), *(c[cqa_idx] for c in cat_codes)])
        y_cqa = vals[cqa_idx]
        # Map anchor value if the anchor row has a measurement for this CQA.
        anchor_map = {int(r): float(vals[r]) for r in cqa_idx}
        specs.append({
            "column": col,
            "raw_column": raw_col,
            "op": op,
            "threshold": thr,
            "low": lo,
            "high": hi,
            "probability": float(cqa_prob),
            "X": X_cqa,
            "y": y_cqa,
            "row_map": anchor_map,
            "orig_idx": idx,
        })
    return specs


def _detect_scale_info(
    df: Any,
    idx: np.ndarray,
    y: np.ndarray,
    cont: list[str],
    cats: list[str],
    cat_levels: list[list[str]],
    column_for: dict[str, str],
    scale_column: str | None,
) -> dict[str, Any]:
    """Identify the campaign's scale column (if any) and observed scale levels."""
    import pandas as pd

    from kalos.analysis.parts.strain_roles import SCALE_NAME_HINT

    chosen: str | None = None
    if (
        isinstance(scale_column, str)
        and scale_column.strip()
        and (scale_column in cont or scale_column in cats or scale_column in df.columns)
    ):
        chosen = scale_column
    if chosen is None:
        for candidate in ("scale_L", "scale", "volume_L"):
            if candidate in cont or candidate in cats or candidate in df.columns:
                chosen = candidate
                break
    if chosen is None:
        for col in [*cont, *cats, *[str(c) for c in df.columns]]:
            if SCALE_NAME_HINT.search(col):
                chosen = col
                break
    if chosen is None:
        return {"column": None, "kind": None, "levels": []}

    raw_col = column_for.get(chosen, chosen)
    if chosen in cont:
        dim = cont.index(chosen)
        vals = pd.to_numeric(df[raw_col], errors="coerce").to_numpy(float)[idx]
        levels = sorted({float(v) for v in vals if math.isfinite(float(v))})
        return {"column": chosen, "kind": "continuous", "dim": dim, "levels": levels, "values": vals}
    if chosen in cats:
        dim = len(cont) + cats.index(chosen)
        labels = df[raw_col].map(lambda v: "" if v is None else str(v).strip()).to_numpy(object)[idx]
        levels_str = list(cat_levels[cats.index(chosen)])
        return {
            "column": chosen,
            "kind": "categorical",
            "dim": dim,
            "levels": levels_str,
            "values": labels,
        }
    if raw_col in df.columns:
        raw_vals = df[raw_col].iloc[idx].tolist()
        numeric_vals = pd.to_numeric(df[raw_col].iloc[idx], errors="coerce").to_numpy(float)
        if np.isfinite(numeric_vals).all():
            levels = sorted({float(v) for v in numeric_vals})
            return {
                "column": chosen,
                "kind": "observed_only",
                "levels": levels,
                "values": numeric_vals,
                "y": y,
            }
        str_vals = [None if v is None else str(v).strip() for v in raw_vals]
        levels_s = sorted({v for v in str_vals if v})
        return {
            "column": chosen,
            "kind": "observed_only",
            "levels": levels_s,
            "values": np.array(str_vals, dtype=object),
            "y": y,
        }
    return {"column": None, "kind": None, "levels": []}


def build_plan(
    state: dict[str, Any], analysis: dict[str, Any], *, threshold: float, probability: float,
    goal: str, goal_source: str, column_for: dict[str, str], display_level: Any,
    cqa_constraints: list[dict[str, Any]] | None = None,
    nor_probability: float | None = None,
    scale_column: str | None = None,
    calibrate_uncertainty: bool = False,
) -> FitPlan:
    """Rebuild the analysis's design matrix from the campaign's rows.

    `column_for` maps each name the analysis shows to the raw `base_rows` key
    (identity unless anonymized). `display_level(raw_column, label)` returns the
    label as the analysis would show it."""
    import pandas as pd

    from kalos.ingest.cells import BLANK, NUMERIC, classify_cells, is_null_label

    if nor_probability is not None:
        np_val = _finite(nor_probability)
        if np_val is None or not (PROBABILITY_MIN <= np_val <= PROBABILITY_MAX):
            raise NotComputed(
                "invalid_probability",
                f"nor_probability must be in [{PROBABILITY_MIN}, {PROBABILITY_MAX}]",
                "pass a nor_probability between 0.5 and 0.99",
            )
        nor_prob_clean: float | None = float(np_val)
    else:
        nor_prob_clean = None

    features = analysis.get("features")
    cats = analysis.get("categorical_features") or []
    ranges = analysis.get("feature_ranges")
    target = analysis.get("target")
    n_expected = analysis.get("n")
    if (
        not isinstance(features, list) or not isinstance(cats, list)
        or not isinstance(ranges, dict) or not isinstance(target, str)
        or not isinstance(n_expected, int)
    ):
        raise NotComputed(
            "analysis_incomplete",
            "the analysis lacks the feature list, design box or row count needed to refit",
            "re-analyze the campaign",
        )
    cont = [str(f) for f in features if f not in cats]
    if not cont:
        raise NotComputed(
            "categorical_only_design",
            "every model input is categorical; a per-feature numeric range is not defined",
            "an operating range needs at least one continuous process input",
        )
    missing = [f for f in [*cont, *cats, target] if f not in column_for]
    if missing or any(f not in ranges for f in cont):
        raise NotComputed(
            "refit_data_mismatch",
            "the analysis names columns that cannot be matched to the campaign's rows",
            "re-analyze the campaign",
        )
    df = pd.DataFrame(state.get("base_rows") or [])
    if df.empty:
        raise NotComputed("no_data", "the campaign has no rows", "upload a run sheet")
    for col in [*cont, *cats, target]:
        if column_for[col] not in df.columns:
            df[column_for[col]] = None
    drops = analysis.get("data_drops") if isinstance(analysis.get("data_drops"), dict) else {}
    absent_zero = set((drops or {}).get("blank_cells_as_absent") or {})

    tkind = classify_cells(df[column_for[target]]).to_numpy(object)
    y_all = pd.to_numeric(df[column_for[target]], errors="coerce").to_numpy(float)
    keep = tkind == NUMERIC
    ok = keep.copy()
    cont_cols: list[np.ndarray] = []
    for name in cont:
        raw = df[column_for[name]]
        kinds = classify_cells(raw).to_numpy(object)
        vals = pd.to_numeric(raw, errors="coerce").to_numpy(float)
        if name in absent_zero:
            vals = np.where(kinds == BLANK, 0.0, vals)
            ok &= (kinds == NUMERIC) | (kinds == BLANK)
        else:
            ok &= kinds == NUMERIC
        cont_cols.append(vals)
    cat_levels: list[list[str]] = []
    cat_codes: list[np.ndarray] = []
    for name in cats:
        labels = df[column_for[name]].map(lambda v: "" if v is None else str(v).strip())
        levels = sorted({v for v in labels[keep].tolist() if not is_null_label(v)})
        code = {lvl: i for i, lvl in enumerate(levels)}
        codes = labels.map(lambda v, code=code: code.get(v, -1)).to_numpy(float)
        ok &= codes >= 0
        cat_levels.append(levels)
        cat_codes.append(codes)
    idx = np.flatnonzero(ok)
    y = y_all[idx]
    expected_best = _finite(analysis.get("best"))
    # `analysis.best` follows the analysis goal: the min for minimize, else the max.
    extreme = (y.min() if goal == "minimize" else y.max()) if len(y) else None
    if len(idx) != n_expected or (
        expected_best is not None and extreme is not None
        and round(float(extreme), 4) != round(expected_best, 4)
    ):
        raise NotComputed(
            "refit_data_mismatch",
            "the rows rebuilt from the campaign do not match the rows the analysis was fit on",
            "re-analyze the campaign, then retry",
            diagnostics={"rows_rebuilt": int(len(idx)), "rows_in_analysis": n_expected},
        )
    X = np.column_stack([*(c[idx] for c in cont_cols), *(c[idx] for c in cat_codes)])
    lower = np.array([float(ranges[n][0]) for n in cont], float)
    upper = np.array([float(ranges[n][1]) for n in cont], float)
    if not (np.isfinite(lower).all() and np.isfinite(upper).all()) or (upper <= lower).any():
        raise NotComputed(
            "design_box_degenerate",
            "a continuous input has a zero-width or invalid design range",
            "measure runs that vary every process input",
        )
    direction = "at_least" if goal == "maximize" else "at_most"
    s_lower, s_upper, constraints, setup_report = _setup_region(
        analysis.get("setup"), cont, lower, upper)
    noise_block = analysis.get("noise")
    replicate_aware = bool(isinstance(noise_block, dict) and noise_block.get("replicate_aware"))
    assay_noise_var: float | None = None
    if replicate_aware and isinstance(noise_block, dict):
        for key in ("assay_noise_var", "noise_var"):
            val = _finite(noise_block.get(key))
            if val is not None and val > 0:
                assay_noise_var = val
                break
        if assay_noise_var is None:
            from kalos.core.replicates import noise_report
            from kalos.core.splits import row_hash_groups

            nr_var = noise_report(X, y, groups=row_hash_groups(pd.DataFrame(X)))["noise_var"]
            if math.isfinite(nr_var) and nr_var > 0:
                assay_noise_var = float(nr_var)
            else:
                sd_val = _finite(noise_block.get("noise_sd"))
                if sd_val is not None and sd_val > 0:
                    assay_noise_var = sd_val * sd_val
    rel_raw = analysis.get("reliability")
    rel: dict[str, Any] = rel_raw if isinstance(rel_raw, dict) else {}
    cal_raw = rel.get("calibration")
    cal: dict[str, Any] = cal_raw if isinstance(cal_raw, dict) else {}
    z_std = _finite(cal.get("z_std"))

    effective_cqa = cqa_constraints if cqa_constraints is not None else analysis.get("cqa_constraints")
    cqa_specs = _parse_cqa_specs(
        effective_cqa, df, ok, idx, cont_cols, cat_codes, column_for, float(probability)
    )
    scale_info = _detect_scale_info(df, idx, y, cont, [str(c) for c in cats], cat_levels, column_for, scale_column)

    plan = FitPlan(
        X=X, y=y, lower=s_lower, upper=s_upper, design_lower=lower, design_upper=upper,
        cont_names=cont, cat_names=[str(c) for c in cats],
        cat_levels=cat_levels,
        cat_display=[
            [display_level(column_for[c], lvl) for lvl in levels]
            for c, levels in zip(cats, cat_levels)
        ],
        direction=direction, goal=goal, goal_source=goal_source,
        threshold=float(threshold), probability=float(probability), target=target,
        best_index=-1, context={}, constraints=constraints, setup=setup_report,
        replicate_aware=replicate_aware, assay_noise_var=assay_noise_var,
        nor_probability=nor_prob_clean,
        calibration_z_std=z_std,
        calibrate_uncertainty=bool(calibrate_uncertainty),
        cqa_specs=cqa_specs,
        scale_info=scale_info,
    )
    # The anchor is the best measured recipe INSIDE the setup region.
    inside = plan.feasible(X[:, : len(cont)])
    if not inside.any():
        raise NotComputed(
            "no_measured_run_in_setup_region",
            "no measured run lies inside the campaign setup's bounds and linear constraints, so "
            "there is no measured anchor to grow a region from",
            "measure runs inside the setup region, or widen the setup bounds/constraints",
        )
    pool = np.flatnonzero(inside)
    plan.best_index = int(pool[np.argmax(y[pool]) if goal == "maximize" else np.argmin(y[pool])])
    setup_report["anchor_is_overall_best"] = bool(
        y[plan.best_index] == (y.max() if goal == "maximize" else y.min()))
    return plan


def _setup_region(
    block: Any, cont: list[str], lower: np.ndarray, upper: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[tuple[list[int], list[float], float]], dict[str, Any]]:
    """The sampling box and constraints from the setup the ANALYSIS applied
    (`setup.bounds_applied` / `setup.constraints_applied`, names as the analysis
    shows them). `resolve_goal` has already checked it is the stored setup and
    that it was applied."""
    lo, hi = lower.copy(), upper.copy()
    report: dict[str, Any] = {
        "source": "campaign_setup" if isinstance(block, dict) else "none",
        "hash": block.get("hash") if isinstance(block, dict) else None,
        "bounds": {}, "linear_constraints": [],
    }
    if not isinstance(block, dict):
        return lo, hi, [], report
    pos = {n: i for i, n in enumerate(cont)}
    mismatch = NotComputed(
        "refit_data_mismatch",
        "the analysis's applied setup names inputs that are not continuous features of the refit",
        "re-analyze the campaign",
    )
    bounds = block.get("bounds_applied") or {}
    if not isinstance(bounds, dict):
        raise mismatch
    for name, spec in bounds.items():
        applied = spec.get("applied") if isinstance(spec, dict) else None
        if name not in pos or not isinstance(applied, list) or len(applied) != 2:
            raise mismatch
        j = pos[name]
        a, b = _finite(applied[0]), _finite(applied[1])
        if a is None or b is None:
            raise mismatch
        lo[j], hi[j] = max(a, lower[j]), min(b, upper[j])
        if not hi[j] > lo[j]:
            raise NotComputed(
                "design_box_degenerate", "a setup bound leaves a zero-width range for an input",
                "widen the setup bound and re-analyze",
            )
        report["bounds"][name] = [float(lo[j]), float(hi[j])]
    constraints: list[tuple[list[int], list[float], float]] = []
    cons = block.get("constraints_applied") or []
    if not isinstance(cons, list):
        raise mismatch
    for c in cons:
        terms = c.get("coefficients") if isinstance(c, dict) else None
        rhs = _finite(c.get("rhs")) if isinstance(c, dict) else None
        if not isinstance(terms, dict) or not terms or rhs is None or c.get("op") not in ("<=", ">="):
            raise mismatch
        if any(n not in pos or _finite(v) is None for n, v in terms.items()):
            raise mismatch
        sign = 1.0 if c["op"] == ">=" else -1.0
        items = sorted((pos[n], sign * float(v)) for n, v in terms.items())
        constraints.append(([i for i, _ in items], [v for _, v in items], sign * rhs))
        report["linear_constraints"].append(
            {"coefficients": {n: float(v) for n, v in terms.items()}, "op": c["op"], "rhs": rhs})
    return lo, hi, constraints, report


def maximal_box(u: np.ndarray, meets: np.ndarray, anchor: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The `gp_posterior_box` construction in the unit cube (see the module
    docstring). `u` (m x d) sampled points, `meets` (m,) bool, `anchor` (d,)
    the best measured recipe. Returns `(lo, hi)` tight to the passing samples
    inside, or None when no passing sample lies in the open box."""
    d = u.shape[1]
    fail = u[~meets]
    lo = np.zeros(d)
    hi = np.ones(d)
    if len(fail):
        r = float(np.min(np.max(np.abs(fail - anchor), axis=1)))
        lo = np.maximum(anchor - r, 0.0)
        hi = np.minimum(anchor + r, 1.0)
        for i in range(d):
            for side in (0, 1):
                others = np.ones(len(fail), bool)
                for j in range(d):
                    if j != i:
                        others &= (fail[:, j] > lo[j]) & (fail[:, j] < hi[j])
                col = fail[others, i]
                if side == 0:
                    below = col[col <= lo[i]]
                    lo[i] = float(below.max()) if len(below) else 0.0
                else:
                    above = col[col >= hi[i]]
                    hi[i] = float(above.min()) if len(above) else 1.0
    # Open on faces that touch a failing sample, closed on the design bound.
    inside = np.ones(len(u), bool)
    for i in range(d):
        left = u[:, i] >= lo[i] if lo[i] <= 0.0 else u[:, i] > lo[i]
        right = u[:, i] <= hi[i] if hi[i] >= 1.0 else u[:, i] < hi[i]
        inside &= left & right
    if (inside & ~meets).any():  # cannot happen by construction; never report it
        return None
    pts = u[inside & meets]
    if not len(pts):
        return None
    return pts.min(axis=0), pts.max(axis=0)


def _box_within_constraints(
    box: tuple[np.ndarray, np.ndarray], anchor_u: np.ndarray, u: np.ndarray, meets: np.ndarray,
    plan: FitPlan,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, float]:
    """`box` (unit coordinates) scaled toward the anchor by the largest factor
    `t` in [0, 1] for which every corner satisfies every setup constraint, then
    tightened to the passing samples inside. For a linear constraint the worst
    corner value is linear in `t`, so `t` is exact. Returns `(box | None, t)`."""
    lo_u, hi_u = box
    w = plan.upper - plan.lower
    t = 1.0
    for idx, coef, rhs in plan.constraints:
        a = np.zeros(len(w))
        a[idx] = coef
        au = a * w  # the constraint in unit coordinates: au . u >= rhs - a . lower
        r = rhs - float(a @ plan.lower)
        va = float(au @ anchor_u)
        worst = float(np.minimum(au * lo_u, au * hi_u).sum())
        if worst < r and va > worst:
            t = min(t, max(0.0, (va - r) / (va - worst)))
    if t >= 1.0:
        return box, 1.0
    lo2 = anchor_u - t * (anchor_u - lo_u)
    hi2 = anchor_u + t * (hi_u - anchor_u)
    pts = u[np.all((u >= lo2) & (u <= hi2), axis=1) & meets]
    if not len(pts):
        return None, t
    return (pts.min(axis=0), pts.max(axis=0)), t


def _probability(mean: np.ndarray, sd: np.ndarray, threshold: float, direction: str) -> np.ndarray:
    from scipy.stats import norm

    z = (np.asarray(mean, float) - threshold) / np.maximum(np.asarray(sd, float), 1e-12)
    return norm.cdf(z) if direction == "at_least" else norm.cdf(-z)


def _cqa_probability(
    mean: np.ndarray,
    sd: np.ndarray,
    *,
    op: str,
    threshold: float | None,
    low: float | None,
    high: float | None,
) -> np.ndarray:
    from scipy.stats import norm

    mu = np.asarray(mean, float)
    s = np.maximum(np.asarray(sd, float), 1e-12)
    if op == "at_least":
        assert threshold is not None
        return np.asarray(norm.cdf((mu - threshold) / s), float)
    if op == "at_most":
        assert threshold is not None
        return np.asarray(norm.cdf((threshold - mu) / s), float)
    assert low is not None and high is not None
    p = norm.cdf((high - mu) / s) - norm.cdf((low - mu) / s)
    return np.clip(np.asarray(p, float), 0.0, 1.0)


def _calibrated_predictive_sd(
    model: Any,
    pts: np.ndarray,
    lat_sd: np.ndarray,
    *,
    replicate_aware: bool,
    assay_noise_var: float | None,
    z_std: float | None,
    calibrate_uncertainty: bool = False,
) -> tuple[np.ndarray, np.ndarray, str, float]:
    """Return `(obs_sd, calibrated_sd, sigma_source, calibration_factor)`. Without the
    `calibrate_uncertainty` opt-in this is the latent posterior sd, unchanged."""
    if not calibrate_uncertainty:
        return lat_sd, lat_sd, "latent_posterior", 1.0
    if replicate_aware and assay_noise_var is not None and math.isfinite(assay_noise_var) and assay_noise_var > 0:
        obs_sd = np.sqrt(np.asarray(lat_sd, float) ** 2 + float(assay_noise_var))
        sigma_source = "latent_plus_assay_noise_floor"
    else:
        _, raw_obs_sd = model.posterior(pts, observation_noise=True)
        obs_sd = np.asarray(raw_obs_sd, float)
        sigma_source = "surrogate_fitted_noise"
    cal_factor = (
        max(1.0, float(z_std))
        if (z_std is not None and math.isfinite(z_std) and z_std > 0)
        else 1.0
    )
    return obs_sd, obs_sd * cal_factor, sigma_source, cal_factor


def _round_box_ranges(
    lo_u: np.ndarray,
    hi_u: np.ndarray,
    plan: FitPlan,
    *,
    dims: list[int] | None = None,
    nor_lo_u: np.ndarray | None = None,
    nor_hi_u: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    idxs = dims if dims is not None else list(range(len(plan.cont_names)))
    out: list[dict[str, Any]] = []
    for pos, i in enumerate(idxs):
        span = float(plan.upper[i] - plan.lower[i])
        lo_val = float(plan.lower[i] + lo_u[pos] * span)
        hi_val = float(plan.lower[i] + hi_u[pos] * span)
        lo_r = min(math.ceil(lo_val * 1e6) / 1e6, hi_val)
        hi_r = max(math.floor(hi_val * 1e6) / 1e6, lo_val)
        entry: dict[str, Any] = {
            "feature": plan.cont_names[i],
            # Rounded INWARD, so a reported endpoint never leaves the box.
            "low": lo_r,
            "high": hi_r,
            "design_low": float(plan.design_lower[i]),
            "design_high": float(plan.design_upper[i]),
            "setup_low": float(plan.lower[i]),
            "setup_high": float(plan.upper[i]),
            "basis": "predicted",
        }
        if nor_lo_u is not None and nor_hi_u is not None:
            n_lo_val = float(plan.lower[i] + nor_lo_u[pos] * span)
            n_hi_val = float(plan.lower[i] + nor_hi_u[pos] * span)
            n_lo_r = max(lo_r, min(math.ceil(n_lo_val * 1e6) / 1e6, n_hi_val))
            n_hi_r = min(hi_r, max(math.floor(n_hi_val * 1e6) / 1e6, n_lo_val))
            if n_lo_r > n_hi_r:
                mid = 0.5 * (n_lo_r + n_hi_r)
                n_lo_r = n_hi_r = min(max(mid, lo_r), hi_r)
            entry["par_low"] = lo_r
            entry["par_high"] = hi_r
            entry["nor_low"] = n_lo_r
            entry["nor_high"] = n_hi_r
        out.append(entry)
    return out


def _build_nor_box(
    par_box: tuple[np.ndarray, np.ndarray],
    u: np.ndarray,
    meets_par: np.ndarray,
    meets_nor: np.ndarray,
    anchor_u: np.ndarray,
    plan: FitPlan,
    *,
    apply_constraints: bool = True,
) -> tuple[tuple[np.ndarray, np.ndarray], float, int, str]:
    """Compute the Normal Operating Range (NOR) strictly nested inside `par_box`."""
    par_lo, par_hi = par_box
    cand = maximal_box(u, meets_nor, anchor_u) if meets_nor.any() else None
    shrink = 1.0
    if cand is not None and apply_constraints and plan.constraints:
        cand, shrink = _box_within_constraints(cand, anchor_u, u, meets_nor, plan)
    if cand is not None:
        lo_c = np.maximum(cand[0], par_lo)
        hi_c = np.minimum(cand[1], par_hi)
        if np.all(lo_c <= hi_c):
            pts = u[np.all((u >= lo_c) & (u <= hi_c), axis=1) & meets_nor]
            if len(pts) >= MIN_BOX_SAMPLES:
                return (pts.min(axis=0), pts.max(axis=0)), shrink, int(len(pts)), "gp_posterior_box"

    # Fallback: tighten PAR symmetrically around the anchor (0.5x half-width) so
    # NOR remains a valid operational control band nested strictly inside PAR.
    lo_fb = anchor_u - 0.5 * (anchor_u - par_lo)
    hi_fb = anchor_u + 0.5 * (par_hi - anchor_u)
    pts_fb = u[np.all((u >= lo_fb) & (u <= hi_fb), axis=1) & meets_par]
    if len(pts_fb):
        return (pts_fb.min(axis=0), pts_fb.max(axis=0)), 1.0, int(len(pts_fb)), "tightened_par_margin"
    return (anchor_u.copy(), anchor_u.copy()), 1.0, 0, "anchor_margin"


def _fit_cqa_models(
    plan: FitPlan,
    bounds: np.ndarray,
    cat_dims: list[int] | None,
    seed: int,
) -> list[dict[str, Any]]:
    from kalos.core.surrogate import FitError, Surrogate

    fitted: list[dict[str, Any]] = []
    for spec in plan.cqa_specs:
        try:
            cqa_model = Surrogate().fit(
                spec["X"],
                spec["y"],
                bounds=bounds,
                cat_dims=cat_dims,
                check_conditioning=False,
                restarts=1,
                restart_seed=seed,
            )
        except (FitError, ValueError) as exc:
            raise NotComputed(
                "cqa_model_fit_failed",
                f"the CQA surrogate for {spec['column']!r} could not be fit",
                "check that the CQA column has well-conditioned numeric measurements",
            ) from exc
        fitted.append({**spec, "model": cqa_model})
    return fitted


def _score_cqa_models(
    cqa_models: list[dict[str, Any]],
    pts: np.ndarray,
    feasible: np.ndarray,
    z_std: float | None,
    anchor_row_idx: int | None,
    *,
    calibrate_uncertainty: bool = False,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    """Return `(cqa_joint_prob_all, cqa_all_meet_mask_samples, cqa_summaries)`."""
    n_pts = len(pts)
    joint_cqa = np.ones(n_pts, dtype=float)
    all_meet = np.ones(n_pts - 1, dtype=bool)
    summaries: list[dict[str, Any]] = []
    cal_factor = (
        max(1.0, float(z_std))
        if (calibrate_uncertainty and z_std is not None and math.isfinite(z_std) and z_std > 0)
        else 1.0
    )
    for item in cqa_models:
        cqa_model = item["model"]
        mu, lat_sd = cqa_model.posterior(pts, observation_noise=False)
        if calibrate_uncertainty:
            _, obs_sd = cqa_model.posterior(pts, observation_noise=True)
            cal_sd = np.asarray(obs_sd, float) * cal_factor
        else:
            cal_sd = np.asarray(lat_sd, float)
        probs = _cqa_probability(
            mu,
            cal_sd,
            op=item["op"],
            threshold=item["threshold"],
            low=item["low"],
            high=item["high"],
        )
        joint_cqa *= probs
        cqa_meets = probs[:-1] >= item["probability"]
        all_meet &= cqa_meets
        anchor_measured = item["row_map"].get(anchor_row_idx) if anchor_row_idx is not None else None
        summaries.append({
            "column": item["column"],
            "op": item["op"],
            "threshold": item["threshold"],
            "low": item["low"],
            "high": item["high"],
            "probability": item["probability"],
            "n_fit_rows": int(len(item["y"])),
            "anchor_measured_value": anchor_measured,
            "anchor_predicted_mean": float(mu[-1]),
            "anchor_predicted_sd": float(cal_sd[-1]),
            "anchor_probability_meets_rule": round(float(probs[-1]), 4),
            "fraction_meeting_rule": round(float(np.mean(cqa_meets[feasible])), 4) if feasible.any() else 0.0,
        })
    return joint_cqa, all_meet, summaries


def _compute_by_scale(
    plan: FitPlan,
    model: Any,
    cqa_models: list[dict[str, Any]],
    u: np.ndarray,
    x_cont: np.ndarray,
    feasible: np.ndarray,
    anchor_x: np.ndarray,
    z_std: float | None,
    nor_prob: float,
) -> list[dict[str, Any]]:
    info = plan.scale_info or {}
    kind = info.get("kind")
    col = info.get("column")
    levels = info.get("levels") or []
    if not col or not levels:
        return []

    n_cont = len(plan.cont_names)
    d = plan.X.shape[1]
    if kind == "observed_only":
        vals = info["values"]
        ys = info["y"]
        entries: list[dict[str, Any]] = []
        for lv in levels:
            if isinstance(lv, float):
                mask = np.isfinite(vals) & (np.abs(vals - lv) < 1e-9)
            else:
                mask = np.array([v == lv for v in vals], dtype=bool)
            y_lv = ys[mask]
            meets_cnt = int((y_lv >= plan.threshold).sum()) if plan.direction == "at_least" else int((y_lv <= plan.threshold).sum())
            entries.append({
                "scale_L": lv,
                "status": "observed_only",
                "model_scope": "scale_not_in_model_features",
                "n_measured_runs": int(len(y_lv)),
                "measured_mean": round(float(np.mean(y_lv)), 6) if len(y_lv) else None,
                "measured_best": round(float(np.min(y_lv) if plan.goal == "minimize" else np.max(y_lv)), 6) if len(y_lv) else None,
                "meets_threshold_count": meets_cnt,
            })
        return entries

    dim = int(info["dim"])
    vals_arr = info["values"]
    results: list[dict[str, Any]] = []
    for lv in levels:
        if kind == "continuous":
            scale_val = float(lv)
            mask = np.isfinite(vals_arr) & (np.abs(vals_arr - scale_val) < 1e-9)
            x_c = x_cont.copy()
            x_c[:, dim] = scale_val
            feas_s = plan.feasible(x_c)
            x_s = np.column_stack([x_c, np.tile(anchor_x[n_cont:], (len(u), 1))]) if d > n_cont else x_c
            sub_dims = [i for i in range(n_cont) if i != dim]
            u_sub = u[:, sub_dims]
        else:
            cat_idx = dim - n_cont
            code = float(plan.cat_levels[cat_idx].index(str(lv)))
            mask = np.array([v == lv for v in vals_arr], dtype=bool)
            x_c = x_cont
            feas_s = feasible
            cats_s = np.tile(anchor_x[n_cont:], (len(u), 1))
            cats_s[:, cat_idx] = code
            x_s = np.column_stack([x_c, cats_s])
            sub_dims = list(range(n_cont))
            u_sub = u

        in_setup = mask & plan.feasible(plan.X[:, :n_cont])
        n_runs = int(mask.sum())
        if in_setup.any():
            pool = np.flatnonzero(in_setup)
            a_idx = int(pool[np.argmax(plan.y[pool]) if plan.goal == "maximize" else np.argmin(plan.y[pool])])
            s_anchor_x = plan.X[a_idx].copy()
            anchor_measured_val: float | None = float(plan.y[a_idx])
        else:
            s_anchor_x = anchor_x.copy()
            if kind == "continuous":
                s_anchor_x[dim] = float(lv)
            else:
                s_anchor_x[dim] = float(plan.cat_levels[dim - n_cont].index(str(lv)))
            anchor_measured_val = None

        if not feas_s.any():
            results.append({
                "scale_L": lv,
                "status": NOT_COMPUTED,
                "reason_code": "setup_region_too_small",
                "n_measured_runs": n_runs,
            })
            continue

        pts = np.vstack([x_s, s_anchor_x[None, :]])
        mean_s, lat_sd_s = model.posterior(pts, observation_noise=False)
        _, cal_sd_s, _, _ = _calibrated_predictive_sd(
            model,
            pts,
            lat_sd_s,
            replicate_aware=plan.replicate_aware,
            assay_noise_var=plan.assay_noise_var,
            z_std=z_std,
            calibrate_uncertainty=plan.calibrate_uncertainty,
        )
        prob_t = _probability(mean_s, cal_sd_s, plan.threshold, plan.direction)
        cqa_joint_s, cqa_meet_s, _ = _score_cqa_models(
            cqa_models,
            pts,
            feas_s,
            z_std,
            None,
            calibrate_uncertainty=plan.calibrate_uncertainty,
        )
        joint_s = prob_t * cqa_joint_s
        anchor_prob_s = float(joint_s[-1])
        meets_par_s = (joint_s[:-1] >= plan.probability) & cqa_meet_s & feas_s
        meets_nor_s = (joint_s[:-1] >= nor_prob) & cqa_meet_s & feas_s
        frac_par = float(np.mean(meets_par_s[feas_s]))
        frac_nor = float(np.mean(meets_nor_s[feas_s]))

        if anchor_prob_s < plan.probability:
            results.append({
                "scale_L": lv,
                "status": NOT_COMPUTED,
                "reason_code": "no_region_found",
                "n_measured_runs": n_runs,
                "anchor_measured_value": anchor_measured_val,
                "anchor_probability_meets_rule": round(anchor_prob_s, 4),
                "fraction_meeting_par": round(frac_par, 4),
                "fraction_meeting_nor": round(frac_nor, 4),
            })
            continue

        if not sub_dims:
            results.append({
                "scale_L": lv,
                "status": "computed",
                "n_measured_runs": n_runs,
                "anchor_measured_value": anchor_measured_val,
                "anchor_predicted_mean": float(mean_s[-1]),
                "anchor_predicted_sd": float(cal_sd_s[-1]),
                "anchor_probability_meets_rule": round(anchor_prob_s, 4),
                "fraction_meeting_par": round(frac_par, 4),
                "fraction_meeting_nor": round(frac_nor, 4),
                "ranges": [],
                "par": {"probability": plan.probability, "ranges": [], "fraction_meeting_rule": round(frac_par, 4)},
                "nor": {"probability": nor_prob, "ranges": [], "fraction_meeting_rule": round(frac_nor, 4)},
            })
            continue

        anchor_u_sub = (s_anchor_x[sub_dims] - plan.lower[sub_dims]) / (plan.upper[sub_dims] - plan.lower[sub_dims])
        anchor_u_sub = np.clip(anchor_u_sub, 0.0, 1.0)
        par_box_s = maximal_box(u_sub, meets_par_s, anchor_u_sub)
        if par_box_s is None:
            results.append({
                "scale_L": lv,
                "status": NOT_COMPUTED,
                "reason_code": "region_too_small",
                "n_measured_runs": n_runs,
                "anchor_measured_value": anchor_measured_val,
                "anchor_probability_meets_rule": round(anchor_prob_s, 4),
            })
            continue
        par_inside_s = int(np.all((u_sub >= par_box_s[0]) & (u_sub <= par_box_s[1]), axis=1).sum())
        if par_inside_s < MIN_BOX_SAMPLES:
            results.append({
                "scale_L": lv,
                "status": NOT_COMPUTED,
                "reason_code": "region_too_small",
                "n_measured_runs": n_runs,
                "n_samples_in_box": par_inside_s,
            })
            continue

        nor_box_s, _, nor_inside_s, nor_method_s = _build_nor_box(
            par_box_s, u_sub, meets_par_s, meets_nor_s, anchor_u_sub, plan, apply_constraints=False
        )
        ranges_s = _round_box_ranges(
            par_box_s[0], par_box_s[1], plan, dims=sub_dims, nor_lo_u=nor_box_s[0], nor_hi_u=nor_box_s[1]
        )
        nor_ranges_s = _round_box_ranges(nor_box_s[0], nor_box_s[1], plan, dims=sub_dims)
        results.append({
            "scale_L": lv,
            "status": "computed",
            "n_measured_runs": n_runs,
            "anchor_measured_value": anchor_measured_val,
            "anchor_predicted_mean": float(mean_s[-1]),
            "anchor_predicted_sd": float(cal_sd_s[-1]),
            "anchor_probability_meets_rule": round(anchor_prob_s, 4),
            "fraction_meeting_par": round(frac_par, 4),
            "fraction_meeting_nor": round(frac_nor, 4),
            "ranges": ranges_s,
            "par": {
                "probability": plan.probability,
                "n_samples_inside": par_inside_s,
                "ranges": ranges_s,
                "fraction_meeting_rule": round(frac_par, 4),
            },
            "nor": {
                "probability": nor_prob,
                "method": nor_method_s,
                "n_samples_inside": nor_inside_s,
                "ranges": nor_ranges_s,
                "fraction_meeting_rule": round(frac_nor, 4),
                "nested_in_par": True,
            },
        })
    return results


def fit_and_score(
    plan: FitPlan,
    cache_dir: Path | None = None,
    *,
    blob_store: Any | None = None,
    tenant: str = "default",
) -> dict[str, Any]:
    """The slot-bound part: refit the GP (plus any CQA GPs), score the Sobol
    sample with calibrated predictive uncertainty, build joint NOR & PAR boxes
    (plus per-scale breakdown). Raises `NotComputed` for a failed fit or no
    defensible region."""
    from scipy.stats import qmc

    from kalos.analysis.pipeline import ensure_torch_threads
    from kalos.analysis.run import (
        ANALYZE_SEED,
        PROPOSAL_FIT_RESTARTS,
    )
    from kalos.core.surrogate import FitError, Surrogate, proposal_restarts

    ensure_torch_threads()
    n_cont = len(plan.cont_names)
    d = plan.X.shape[1]
    bounds = np.vstack([
        np.concatenate([plan.lower, np.zeros(d - n_cont)]),
        np.concatenate([plan.upper, np.array([max(len(lv) - 1, 1) for lv in plan.cat_levels], float)]),
    ])
    cat_dims = list(range(n_cont, d)) or None

    X_fit, y_fit = plan.X, plan.y
    noise_arg: np.ndarray | None = None
    noise_mode = "inferred"
    if plan.replicate_aware:
        import pandas as pd

        from kalos.core.replicates import aggregate_replicates, noise_report
        from kalos.core.splits import row_hash_groups

        groups = row_hash_groups(pd.DataFrame(plan.X))
        sigma2 = plan.assay_noise_var
        if sigma2 is None or not math.isfinite(sigma2) or sigma2 <= 0:
            nr_var = noise_report(plan.X, plan.y, groups=groups)["noise_var"]
            if math.isfinite(nr_var) and nr_var > 0:
                sigma2 = float(nr_var)
        if sigma2 is not None and math.isfinite(sigma2) and sigma2 > 0:
            Xf, yf, _yvar_g, n_reps_g = aggregate_replicates(plan.X, plan.y, groups=groups)
            X_fit, y_fit = Xf, yf
            noise_arg = float(sigma2) / np.maximum(n_reps_g, 1).astype(float)
            noise_mode = "fixed_assay_noise_floor"

    restarts = proposal_restarts(len(y_fit), d, PROPOSAL_FIT_RESTARTS)
    model: Surrogate | None = None
    cache = None
    from kalos.config.settings import gp_kernel_setting

    # The cache rebuilds the default-kernel model; with another kernel it is not used.
    if (cache_dir is not None or blob_store is not None) and gp_kernel_setting() == "default":
        from kalos.core.model_cache import SurrogateCache

        cache = SurrogateCache(
            Path(cache_dir) if cache_dir is not None else Path("."),
            blob_store=blob_store,
            tenant=tenant,
        )
        model = cache.get(
            X_fit, y_fit, bounds=bounds, cat_dims=cat_dims, noise=noise_arg,
            restarts=restarts, restart_seed=ANALYZE_SEED, check_conditioning=True,
        )
    if model is None:
        try:
            model = Surrogate().fit(
                X_fit, y_fit, bounds=bounds, noise=noise_arg, cat_dims=cat_dims,
                check_conditioning=True,
                restarts=restarts, restart_seed=ANALYZE_SEED,
            )
        except (FitError, ValueError) as exc:
            raise NotComputed(
                "model_fit_failed", "the model could not be refit on the campaign's rows",
                "re-analyze the campaign; if that also fails, the data are ill-conditioned",
            ) from exc
        if cache is not None:
            cache.put(
                model, X_fit, y_fit, bounds=bounds, cat_dims=cat_dims, noise=noise_arg,
                restarts=restarts, restart_seed=ANALYZE_SEED, check_conditioning=True,
            )

    cqa_models = _fit_cqa_models(plan, bounds, cat_dims, ANALYZE_SEED)

    anchor_x = plan.X[plan.best_index]
    anchor_u = (anchor_x[:n_cont] - plan.lower) / (plan.upper - plan.lower)
    anchor_u = np.clip(anchor_u, 0.0, 1.0)
    # Sampled in the setup box; constraint violators are kept as FAILING samples
    # so the box can never grow across a constraint.
    u = qmc.Sobol(d=n_cont, scramble=True, seed=SOBOL_SEED).random(N_SAMPLES)
    x_cont = plan.lower + u * (plan.upper - plan.lower)
    feasible = plan.feasible(x_cont)
    n_feasible = int(feasible.sum())
    n_rejected = int(len(u) - n_feasible)
    if n_feasible < MIN_BOX_SAMPLES:
        raise NotComputed(
            "setup_region_too_small",
            f"only {n_feasible} of {len(u)} sampled points satisfy the setup's linear constraints "
            f"(at least {MIN_BOX_SAMPLES} are needed)",
            "loosen the setup's linear constraints or widen its bounds",
            diagnostics={"n_samples": int(len(u)), "n_samples_rejected_by_constraints": n_rejected},
        )
    x = np.column_stack([x_cont, np.tile(anchor_x[n_cont:], (len(u), 1))]) if d > n_cont else x_cont
    pts = np.vstack([x, anchor_x[None, :]])
    mean, lat_sd = model.posterior(pts, observation_noise=False)
    obs_sd, cal_sd, sigma_source, cal_factor = _calibrated_predictive_sd(
        model,
        pts,
        lat_sd,
        replicate_aware=plan.replicate_aware,
        assay_noise_var=plan.assay_noise_var,
        z_std=plan.calibration_z_std,
        calibrate_uncertainty=plan.calibrate_uncertainty,
    )
    prob_target = _probability(mean, cal_sd, plan.threshold, plan.direction)

    anchor_orig_idx = int(plan.cqa_specs[0]["orig_idx"][plan.best_index]) if plan.cqa_specs else None
    cqa_joint_prob, cqa_all_meet, cqa_summaries = _score_cqa_models(
        cqa_models,
        pts,
        feasible,
        plan.calibration_z_std,
        anchor_orig_idx,
        calibrate_uncertainty=plan.calibrate_uncertainty,
    )
    joint_prob = prob_target * cqa_joint_prob

    nor_prob = (
        plan.nor_probability
        if plan.nor_probability is not None
        else min(PROBABILITY_MAX, max(plan.probability + 0.05, 0.95))
    )
    nor_prob = max(nor_prob, plan.probability)

    meets = (joint_prob[:-1] >= plan.probability) & cqa_all_meet & feasible
    meets_nor = (joint_prob[:-1] >= nor_prob) & cqa_all_meet & feasible
    anchor_prob = float(joint_prob[-1])
    anchor_target_prob = float(prob_target[-1])
    fraction = float(np.mean(meets[feasible]))
    fraction_nor = float(np.mean(meets_nor[feasible]))
    setup_report = {**plan.setup, "n_samples_rejected_by_constraints": n_rejected}

    anchor = {
        "recipe": {
            **{n: float(anchor_x[i]) for i, n in enumerate(plan.cont_names)},
            **{
                n: plan.cat_display[k][int(anchor_x[n_cont + k])]
                for k, n in enumerate(plan.cat_names)
            },
        },
        "measured_value": float(plan.y[plan.best_index]),
        "measured_basis": "measured",
        "predicted_mean": float(mean[-1]),
        "predicted_sd": float(cal_sd[-1]),
        "latent_sd": float(lat_sd[-1]),
        "predictive_sd": float(obs_sd[-1]),
        "calibrated_sd": float(cal_sd[-1]),
        "probability_meets_rule": round(anchor_prob, 4),
        "target_probability_meets_rule": round(anchor_target_prob, 4),
        "predicted_basis": "predicted",
    }
    held = {
        n: plan.cat_display[k][int(anchor_x[n_cont + k])] for k, n in enumerate(plan.cat_names)
    }
    diagnostics = {
        "fraction_of_design_space_meeting_rule": round(fraction, 4),
        "n_samples": n_feasible,
        "anchor": anchor,
        "setup": setup_report,
        "cqa_constraints": cqa_summaries,
    }
    if anchor_prob < plan.probability:
        raise NotComputed(
            "no_region_found",
            "the model does not give the best measured recipe the required probability of meeting "
            "the target and CQA constraints, so no region around it can be claimed",
            "lower the threshold or the probability, relax CQA constraints, or measure more runs near the best recipe",
            diagnostics=diagnostics,
        )
    box = maximal_box(u, meets, anchor_u)
    shrink = 1.0
    if box is not None and plan.constraints:
        # No failing SAMPLE is inside, but an axis-aligned box can still poke a
        # corner across a diagonal constraint between samples: shrink it toward
        # the anchor until every corner is feasible, then re-tighten.
        box, shrink = _box_within_constraints(box, anchor_u, u, meets, plan)
    n_inside = 0
    if box is not None:
        lo_u, hi_u = box
        inside = np.all((u >= lo_u) & (u <= hi_u), axis=1)
        n_inside = int(inside.sum())
    if box is None or n_inside < MIN_BOX_SAMPLES:
        raise NotComputed(
            "region_too_small",
            f"the box around the best recipe holds {n_inside} sampled points "
            f"(at least {MIN_BOX_SAMPLES} are needed to report it)",
            "lower the threshold or the probability, or measure more runs near the best recipe",
            diagnostics={**diagnostics, "n_samples_in_box": n_inside},
        )
    par_lo_u, par_hi_u = box
    nor_box, nor_shrink, nor_inside, nor_method = _build_nor_box(
        box, u, meets, meets_nor, anchor_u, plan, apply_constraints=True
    )
    nor_lo_u, nor_hi_u = nor_box

    ranges = _round_box_ranges(par_lo_u, par_hi_u, plan, nor_lo_u=nor_lo_u, nor_hi_u=nor_hi_u)
    nor_ranges = _round_box_ranges(nor_lo_u, nor_hi_u, plan)
    par_box_meta = {
        "construction": (
            "largest normalized cube around the anchor free of failing samples, each face then "
            "pushed out (features in analysis order, lower then upper) to the nearest failing "
            "sample (constraint violators count as failing) or the setup bound, then tightened to the passing samples inside; maximal, "
            "not necessarily maximum-volume"
        ),
        "n_samples_inside": n_inside,
        "all_samples_inside_meet_rule": True,
        "corners_satisfy_setup_constraints": True,
        "constraint_shrink_factor": round(float(shrink), 6),
        "min_samples_required": MIN_BOX_SAMPLES,
    }
    nor_box_meta = {
        "construction": (
            "Normal Operating Range nested strictly inside PAR around the anchor"
        ),
        "n_samples_inside": nor_inside,
        "all_samples_inside_meet_par": True,
        "all_samples_inside_meet_nor": nor_method == "gp_posterior_box",
        "corners_satisfy_setup_constraints": True,
        "constraint_shrink_factor": round(float(nor_shrink), 6),
        "min_samples_required": MIN_BOX_SAMPLES,
    }

    by_scale = _compute_by_scale(
        plan, model, cqa_models, u, x_cont, feasible, anchor_x, plan.calibration_z_std, nor_prob
    )
    assay_noise_sd = (
        round(math.sqrt(float(plan.assay_noise_var)), 6)
        if plan.assay_noise_var is not None and math.isfinite(plan.assay_noise_var) and plan.assay_noise_var > 0
        else None
    )

    return {
        "status": "computed",
        "method": METHOD,
        "basis": "predicted",
        "model_based": True,
        "must_verify_experimentally": True,
        "statement": (
            "Model-based estimate, not a measurement: the largest axis-aligned box around the "
            "best measured recipe in the campaign setup region (grown face by face, then "
            "tightened to the sampled points) in which EVERY sampled point satisfies the setup "
            "bounds and linear constraints and has "
            + (
                ("calibrated " if cal_factor > 1.0 else "") + "predictive probability"
                if plan.calibrate_uncertainty
                else "GP posterior probability"
            )
            + f" >= {plan.probability} of meeting the target "
            f"({'at least' if plan.direction == 'at_least' else 'at most'} {plan.threshold})"
            + (
                f" jointly with {len(cqa_summaries)} CQA constraint(s) "
                "(assuming independent marginal posteriors)"
                if cqa_summaries
                else ""
            )
            + ". Verify it experimentally before relying on it."
        ),
        "rule": {
            "target": plan.target,
            "threshold": plan.threshold,
            "probability": plan.probability,
            "nor_probability": nor_prob,
            "direction": plan.direction,
            "goal": plan.goal,
            "goal_source": plan.goal_source,
            "basis": "target",
        },
        "model": {
            "kind": "gp_posterior",
            "posterior": (
                "latent (excludes assay noise)"
                if not plan.calibrate_uncertainty
                else "calibrated_predictive (latent + assay/fitted noise, z_std-scaled)"
                if cal_factor > 1.0
                else "predictive (latent + assay/fitted noise)"
            ),
            "sigma_source": sigma_source,
            "noise": noise_mode,
            "assay_noise_sd": assay_noise_sd,
            "calibration_opt_in": bool(plan.calibrate_uncertainty),
            "calibration_applied": bool(plan.calibrate_uncertainty and cal_factor > 1.0),
            "calibration_z_std": plan.calibration_z_std,
            "calibration_scale_factor": round(float(cal_factor), 4),
            "refit_rows": int(len(y_fit)),
            "fit_restarts": int(restarts),
            "seed": ANALYZE_SEED,
            "note": (
                "refit on the campaign's rows with the analysis's features and design box; "
                "probabilities use GP predictive sd (latent + assay/fitted noise) scaled by "
                "max(1.0, held-out calibration z_std) via explicit opt-in"
                if (plan.calibrate_uncertainty and cal_factor > 1.0)
                else "refit on the campaign's rows with the analysis's features and design box; "
                "probabilities use GP predictive sd (latent + assay/fitted noise); z_std scaling disabled"
                if plan.calibrate_uncertainty
                else "refit on the campaign's rows with the analysis's features and design box; "
                "probabilities come from the GP's Gaussian posterior (not conformal / not held-out calibrated)"
            ),
        },
        "setup_applied": True,
        "setup": setup_report,
        "sampling": {
            "method": "sobol_scrambled",
            "seed": SOBOL_SEED,
            "n_samples": n_feasible,
            "n_drawn": int(len(u)),
            "n_samples_rejected_by_constraints": n_rejected,
            "space": ("the continuous design box (analysis feature_ranges) narrowed by the setup "
                      "bounds the analysis applied, minus points breaking its linear constraints"),
            "categoricals_held_at": held,
        },
        "anchor": anchor,
        "ranges": ranges,
        "box": par_box_meta,
        "par": {
            "probability": plan.probability,
            "ranges": ranges,
            "box": par_box_meta,
            "fraction_of_design_space_meeting_rule": round(fraction, 4),
        },
        "nor": {
            "probability": nor_prob,
            "method": nor_method,
            "ranges": nor_ranges,
            "box": nor_box_meta,
            "fraction_of_design_space_meeting_rule": round(fraction_nor, 4),
            "nested_in_par": True,
        },
        "cqa_constraints": cqa_summaries,
        "joint_feasibility": {
            "n_objectives": 1 + len(cqa_summaries),
            "joint_method": JOINT_METHOD,
            "independence_caveat": _INDEPENDENCE_CAVEAT,
            "anchor_joint_probability": round(anchor_prob, 4),
            "fraction_meeting_par": round(fraction, 4),
            "fraction_meeting_nor": round(fraction_nor, 4),
        },
        "scale_column": (plan.scale_info or {}).get("column"),
        "by_scale": by_scale,
        "fraction_of_design_space_meeting_rule": round(fraction, 4),
        "fraction_scope": (
            "share of the Sobol sample of the setup region (design box narrowed by the setup "
            "bounds, constraint violators excluded) that meets the rule"
            + (", with categorical inputs held at the anchor's levels" if plan.cat_names else "")
        ),
    }
