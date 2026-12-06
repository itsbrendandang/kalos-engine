"""Stage 2 (trust): constraint surrogate, leak-free grouped CV, conformal calibration, gates, verdict.

Torch-free at import time: all `kalos.core.*` ML imports are deferred inside
`evaluate_trust`. Preserves the exact RNG consumption order of `_analyze_body`.
"""
from __future__ import annotations

import os
import tempfile
import threading
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kalos.analysis.parts.cv_grouping import (
    MIN_GROUPS_FOR_CV,
    leak_free_cv,
    replicate_clusters,
    round_index_from_attrs,
    same_partition,
    structure_candidates,
    union_groups,
)
from kalos.analysis.parts.intervals import (
    calibrate_normalized,
    calibrate_selection_aware,
    calibration_mode_setting,
)
from kalos.analysis.parts.policy import (
    ANALYZE_SEED,
    CONFORMAL_ALPHA,
    CONSTRAINT_MIN_ROWS,
    CV_N_REPEATS,
    CV_TOPK_K,
    GATE_MIN_N_INFEASIBLE,
    GROUP_MEAN_BASELINE_MIN_GROUPS,
    INTERVAL_LEVELS,
    LOGO_MAX_GROUPS,
    RELIABILITY_SPEARMAN_FLOOR,
)
from kalos.analysis.parts.trust_gate import clears_floor as trust_clears_floor
from kalos.analysis.stages.prepare import PreparedAnalysis
from kalos.analysis.verdict import model_verdict, refusal_for
from kalos.config.settings import (
    cv_workers_setting,
    feas_onehot_cat_setting,
    frontier_engine_setting,
    hierarchical_batch_gp_setting,
)
from kalos.core.conformal import q_from_residuals
from kalos.core.splits import row_hash_groups
from kalos.domains import ColumnRoles
from kalos.ingest.cells import cell_labels, to_numbers

_CACHE_LOCK = threading.Lock()
_CACHE_OFF = frozenset({"0", "false", "no", "off"})


def get_surrogate_cache(cache_dir: Path | str | None = None) -> Any | None:
    """Return a configured `SurrogateCache`, or `None` when disabled."""
    raw_flag = os.environ.get("KALOS_SURROGATE_CACHE", "").strip().lower()
    if raw_flag in _CACHE_OFF:
        return None
    env_dir = os.environ.get("KALOS_SURROGATE_CACHE_DIR", "").strip()
    if not raw_flag and cache_dir is None and not env_dir:
        return None
    from kalos.core.model_cache import SurrogateCache

    if cache_dir is not None:
        resolved = Path(cache_dir)
    elif env_dir:
        resolved = Path(env_dir)
    elif os.environ.get("KALOS_STATE_DIR", "").strip():
        resolved = Path(os.environ["KALOS_STATE_DIR"].strip()) / "models"
    else:
        resolved = Path(tempfile.gettempdir()) / f"kalos_surrogate_cache_{os.getuid()}"
    return SurrogateCache(resolved, max_entries=128)


def fit_surrogate_cached(
    X_fit: np.ndarray,
    y_fit: np.ndarray,
    *,
    bounds: np.ndarray,
    cat_dims: list[int] | None = None,
    noise: Any = None,
    restarts: int = 1,
    restart_seed: int = 0,
    check_conditioning: bool = False,
    cache: Any | None = None,
    stats: dict[str, int] | None = None,
) -> tuple[Any, bool]:
    """Return `(fitted_surrogate, cache_hit)` using `SurrogateCache` safely under locks."""
    from kalos.core.surrogate import Surrogate

    Xa = np.ascontiguousarray(X_fit, dtype=np.float64)
    ya = np.ascontiguousarray(y_fit, dtype=np.float64).reshape(-1)
    ba = np.ascontiguousarray(bounds, dtype=np.float64)
    noise_arg = (
        None
        if noise is None
        else (
            float(noise)
            if np.ndim(noise) == 0
            else np.ascontiguousarray(noise, dtype=np.float64)
        )
    )

    if cache is not None:
        with _CACHE_LOCK:
            cached = cache.get(
                Xa,
                ya,
                ba,
                cat_dims=cat_dims,
                noise=noise_arg,
                restarts=restarts,
                restart_seed=restart_seed,
                check_conditioning=check_conditioning,
            )
        if cached is not None:
            model_c = getattr(cached, "model", None)
            ot = getattr(model_c, "outcome_transform", None) if model_c is not None else None
            if model_c is not None and ot is not None:
                import torch

                yt_sync = torch.as_tensor(
                    ya, dtype=model_c.train_targets.dtype, device=model_c.train_targets.device
                ).reshape(-1, 1)
                with torch.no_grad():
                    y_std, _ = ot(yt_sync)
                model_c.set_train_data(targets=y_std.squeeze(-1), strict=False)
                model_c.eval()
            if stats is not None:
                with _CACHE_LOCK:
                    stats["hits"] = stats.get("hits", 0) + 1
            return cached, True

    model = Surrogate().fit(
        Xa,
        ya,
        bounds=ba,
        cat_dims=cat_dims,
        noise=noise_arg,
        restarts=restarts,
        restart_seed=restart_seed,
        check_conditioning=check_conditioning,
    )
    if stats is not None:
        with _CACHE_LOCK:
            stats["misses"] = stats.get("misses", 0) + 1
    if cache is not None:
        with _CACHE_LOCK:
            cache.put(
                model,
                Xa,
                ya,
                ba,
                cat_dims=cat_dims,
                noise=noise_arg,
                restarts=restarts,
                restart_seed=restart_seed,
                check_conditioning=check_conditioning,
            )
    return model, False


class _CachedSurrogateAdapter:
    """Thread-safe `Surrogate.fit`/`posterior` adapter backed by `SurrogateCache`."""

    def __init__(self, cache: Any | None, stats: dict[str, int] | None = None) -> None:
        self._cache = cache
        self._stats = stats
        self._model: Any = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        bounds: np.ndarray | None = None,
        cat_dims: Any = None,
    ) -> _CachedSurrogateAdapter:
        b = bounds if bounds is not None else np.vstack([np.min(X, axis=0), np.max(X, axis=0)])
        self._model, _ = fit_surrogate_cached(
            X,
            y,
            bounds=b,
            cat_dims=cat_dims,
            restarts=1,
            restart_seed=0,
            check_conditioning=False,
            cache=self._cache,
            stats=self._stats,
        )
        return self

    def posterior(
        self, X: np.ndarray, *, observation_noise: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._model is not None
        mean, std = self._model.posterior(X, observation_noise=observation_noise)
        return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)


class _BatchCVSurrogate:
    """Adapter running `HierarchicalBatchGP` on CV training folds and `group=None` on held-out folds."""

    def __init__(
        self,
        X_full: np.ndarray,
        y_full: np.ndarray,
        batches_full: np.ndarray,
        seed: int = ANALYZE_SEED,
    ) -> None:
        self._seed = int(seed)
        self._model: Any = None
        self._row_map: dict[bytes, list[tuple[float, str]]] = defaultdict(list)
        Xa = np.ascontiguousarray(X_full, dtype=np.float64)
        for i in range(Xa.shape[0]):
            self._row_map[Xa[i].tobytes()].append((float(y_full[i]), str(batches_full[i])))

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        bounds: np.ndarray | None = None,
        cat_dims: Any = None,
    ) -> _BatchCVSurrogate:
        from kalos.core.frontier.hierarchical_gp import HierarchicalBatchGP

        _ = cat_dims
        Xa = np.ascontiguousarray(X, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64).reshape(-1)
        pools = {k: list(v) for k, v in self._row_map.items()}
        groups_tr: list[str] = []
        for i in range(Xa.shape[0]):
            cands = pools.get(Xa[i].tobytes(), [])
            if cands:
                best_idx = min(range(len(cands)), key=lambda idx: abs(cands[idx][0] - float(ya[i])))
                groups_tr.append(cands.pop(best_idx)[1])
            else:
                groups_tr.append("B0")
        b = bounds if bounds is not None else np.vstack([np.min(Xa, axis=0), np.max(Xa, axis=0)])
        self._model = HierarchicalBatchGP().fit(
            Xa, ya, groups_tr, b, seed=self._seed, n_restarts=3
        )
        return self

    def posterior(
        self, X: np.ndarray, *, observation_noise: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._model is not None
        mean, std = self._model.posterior(X, group=None, observation_noise=observation_noise)
        return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)


class _FrontierCVSurrogate:
    """Thin adapter exposing `Surrogate.fit`/`posterior` over `WarpedSparseGP` for CV."""

    def __init__(self, seed: int = ANALYZE_SEED) -> None:
        self._seed = int(seed)
        self._model: Any = None

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        bounds: np.ndarray | None = None,
        cat_dims: Any = None,
    ) -> _FrontierCVSurrogate:
        from kalos.core.frontier import WarpedSparseGP

        _ = cat_dims
        b = bounds if bounds is not None else np.vstack([np.min(X, axis=0), np.max(X, axis=0)])
        self._model = WarpedSparseGP(
            use_input_warp=True, use_output_warp=True, robust=True
        ).fit(X, y, b, seed=self._seed)
        return self

    def posterior(
        self, X: np.ndarray, *, observation_noise: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        assert self._model is not None
        mean, std = self._model.posterior(X, observation_noise=observation_noise)
        return np.asarray(mean, dtype=float), np.asarray(std, dtype=float)


@dataclass
class TrustEvaluation:
    """Outputs of stage 2 (`evaluate_trust`), consumed by propose, explain, and assemble."""

    constraint_surrogate: Any
    constraint_col: str | None
    constraint_floor_val: float | None
    constraint_applied: bool
    constraint_report: dict[str, Any]
    recipe_key: Any
    rep_clusters: np.ndarray
    groups: Any
    binding_basis: str
    cv_grouping: dict[str, Any]
    rep: dict[str, Any]
    rho: float
    oof_a: Any
    oof_p: Any
    oof_s: Any
    conformal_q: float | None
    interval_cal: dict[str, Any]
    selection_cal: dict[str, Any]
    ci95: list[float] | None
    calibration: dict[str, Any]
    reliability: dict[str, Any]
    feas: dict[str, Any]
    feas_clf: Any
    n_infeasible: int
    feas_auc: float
    gated: bool
    gate_reason: str
    gm_margin: dict[str, Any]
    promotion: dict[str, Any]
    verdict: dict[str, Any]
    refusal: dict[str, Any] | None
    cv_logo: dict[str, Any]
    cv_topk: dict[str, Any]
    cv_group_mean_baseline: dict[str, Any]
    calibration_mode: str = "selection_aware"
    oof_X_cal: np.ndarray | None = None
    cqa_surrogates: list[dict[str, Any]] = field(default_factory=list)
    batch_gp_applicable: bool = False
    batch_gp_info: dict[str, Any] | None = None
    cache_stats: dict[str, int] = field(default_factory=dict)


def _normalize_constraint_specs(
    constraint: Mapping[str, Any] | None,
    cqa_constraints: Sequence[Mapping[str, Any]] | None,
    setup: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Combine `constraint` and `cqa_constraints` into normalized `{column, lower, upper, hard}` specs."""
    specs: list[dict[str, Any]] = []
    seen: set[str] = set()
    if constraint is not None:
        col = str(constraint["column"])
        lo = constraint.get("lower", constraint.get("floor"))
        hi = constraint.get("upper")
        specs.append({
            "column": col,
            "lower": float(lo) if lo is not None else None,
            "upper": float(hi) if hi is not None else None,
            "hard": bool(constraint.get("hard", True)),
            "_legacy": "floor" in constraint and "upper" not in constraint and "lower" not in constraint,
        })
        seen.add(col)
    raw_cqa: list[Mapping[str, Any]] = []
    if cqa_constraints:
        raw_cqa.extend(cqa_constraints)
    if setup is not None and isinstance(setup.get("cqa_constraints"), Sequence):
        raw_cqa.extend(setup.get("cqa_constraints") or ())
    for item in raw_cqa:
        if not isinstance(item, Mapping) or not item.get("column"):
            continue
        col = str(item["column"])
        if col in seen:
            continue
        lo = item.get("lower")
        hi = item.get("upper")
        if lo is None and hi is None:
            continue
        specs.append({
            "column": col,
            "lower": float(lo) if lo is not None else None,
            "upper": float(hi) if hi is not None else None,
            "hard": bool(item.get("hard", True)),
            "_legacy": False,
        })
        seen.add(col)
    return specs


def evaluate_trust(
    prep: PreparedAnalysis,
    *,
    roles: ColumnRoles | None,
    constraint: Mapping[str, Any] | None,
    progress: Callable[[str, float], None],
    gate_min_n_infeasible: int = GATE_MIN_N_INFEASIBLE,
    cqa_constraints: Sequence[Mapping[str, Any]] | None = None,
    calibration_mode: str | None = None,
    cache_dir: Path | str | None = None,
    setup: Mapping[str, Any] | None = None,
) -> TrustEvaluation:
    """Fit optional constraint surrogate, run leak-free CV, calibration, gates, and verdict."""
    from kalos.core.evaluation import (
        cv_partitions,
        group_mean_baseline_spearman,
        group_mean_margin,
        grouped_cv_report,
        interval_calibration,
        logo_report,
        producer_only_spearman,
        top_k_overlap,
    )
    from kalos.core.feasibility import (
        FeasibilityClassifier,
        feasibility_cv_report,
        feasible_labels,
    )
    from kalos.core.gates import (
        NOT_APPLICABLE_FEW_NON_PRODUCERS,
        NOT_APPLICABLE_WHEN_MINIMIZING,
        GatesConfig,
        check_gates,
    )
    from kalos.core.surrogate import FitError, Surrogate

    df = prep.df
    keep_index = prep.keep_index
    X = prep.X
    y = prep.y
    bounds = prep.bounds
    cat_dims = prep.cat_dims
    cont_feats = prep.cont_feats
    kept_cats = prep.kept_cats
    gcol = prep.gcol
    _minimize = prep.minimize

    cal_mode = calibration_mode_setting(calibration_mode)
    cache = get_surrogate_cache(cache_dir)
    cache_stats: dict[str, int] = {"hits": 0, "misses": 0}
    cqa_specs = _normalize_constraint_specs(constraint, cqa_constraints, setup)

    constraint_surrogate: Surrogate | None = None
    constraint_col: str | None = None
    constraint_floor_val: float | None = None
    constraint_applied = False
    if constraint is None:
        constraint_report: dict[str, Any] = {
            "column": None, "floor": None, "n_rows_with_value": 0,
            "applied": False, "reason": "no constraint requested",
        }
    else:
        constraint_col = str(constraint["column"])
        raw_floor = constraint.get("floor", constraint.get("lower"))
        constraint_floor_val = float(raw_floor) if raw_floor is not None else None
        if constraint_col not in df.columns:
            constraint_report = {
                "column": constraint_col, "floor": constraint_floor_val,
                "n_rows_with_value": 0, "applied": False,
                "reason": f"constraint column {constraint_col!r} not found in the uploaded sheet",
            }
        else:
            cy_all = to_numbers(df.loc[keep_index, constraint_col])
            c_mask = cy_all.notna().to_numpy()
            n_rows_with_value = int(c_mask.sum())
            if n_rows_with_value < CONSTRAINT_MIN_ROWS:
                constraint_report = {
                    "column": constraint_col, "floor": constraint_floor_val,
                    "n_rows_with_value": n_rows_with_value, "applied": False,
                    "reason": (
                        f"only {n_rows_with_value} rows have a numeric "
                        f"{constraint_col!r} value; need at least {CONSTRAINT_MIN_ROWS} "
                        "to fit a constraint model"
                    ),
                }
            else:
                Xc = X[c_mask]
                yc = cy_all.to_numpy(float)[c_mask]
                try:
                    constraint_surrogate, _ = fit_surrogate_cached(
                        Xc, yc, bounds=bounds, cat_dims=cat_dims,
                        cache=cache, stats=cache_stats,
                    )
                    constraint_applied = True
                    constraint_report = {
                        "column": constraint_col, "floor": constraint_floor_val,
                        "n_rows_with_value": n_rows_with_value, "applied": True, "reason": None,
                    }
                except FitError as exc:
                    constraint_report = {
                        "column": constraint_col, "floor": constraint_floor_val,
                        "n_rows_with_value": n_rows_with_value, "applied": False,
                        "reason": f"constraint model could not be fit: {exc}",
                    }

    cqa_surrogates: list[dict[str, Any]] = []
    for spec in cqa_specs:
        col_cqa = str(spec["column"])
        lo_cqa = spec["lower"]
        hi_cqa = spec["upper"]
        hard_cqa = bool(spec["hard"])
        is_legacy = bool(spec.get("_legacy", False))
        if col_cqa == constraint_col and constraint_applied and constraint_surrogate is not None:
            cqa_surrogates.append({
                "column": col_cqa,
                "lower": lo_cqa,
                "upper": hi_cqa,
                "hard": hard_cqa,
                "surrogate": constraint_surrogate,
                "n_rows_with_value": int(constraint_report["n_rows_with_value"]),
                "applied": True,
                "reason": None,
                "_legacy": is_legacy,
            })
            continue
        if col_cqa not in df.columns:
            cqa_surrogates.append({
                "column": col_cqa,
                "lower": lo_cqa,
                "upper": hi_cqa,
                "hard": hard_cqa,
                "surrogate": None,
                "n_rows_with_value": 0,
                "applied": False,
                "reason": f"CQA column {col_cqa!r} not found in the uploaded sheet",
                "_legacy": is_legacy,
            })
            continue
        cy_cqa = to_numbers(df.loc[keep_index, col_cqa])
        m_cqa = cy_cqa.notna().to_numpy()
        n_cqa = int(m_cqa.sum())
        if n_cqa < CONSTRAINT_MIN_ROWS:
            cqa_surrogates.append({
                "column": col_cqa,
                "lower": lo_cqa,
                "upper": hi_cqa,
                "hard": hard_cqa,
                "surrogate": None,
                "n_rows_with_value": n_cqa,
                "applied": False,
                "reason": (
                    f"only {n_cqa} rows have a numeric {col_cqa!r} value; "
                    f"need at least {CONSTRAINT_MIN_ROWS} to fit a CQA surrogate"
                ),
                "_legacy": is_legacy,
            })
            continue
        try:
            cqa_surr, _ = fit_surrogate_cached(
                X[m_cqa],
                cy_cqa.to_numpy(float)[m_cqa],
                bounds=bounds,
                cat_dims=cat_dims,
                cache=cache,
                stats=cache_stats,
            )
            cqa_surrogates.append({
                "column": col_cqa,
                "lower": lo_cqa,
                "upper": hi_cqa,
                "hard": hard_cqa,
                "surrogate": cqa_surr,
                "n_rows_with_value": n_cqa,
                "applied": True,
                "reason": None,
                "_legacy": is_legacy,
            })
        except FitError as exc:
            cqa_surrogates.append({
                "column": col_cqa,
                "lower": lo_cqa,
                "upper": hi_cqa,
                "hard": hard_cqa,
                "surrogate": None,
                "n_rows_with_value": n_cqa,
                "applied": False,
                "reason": f"CQA surrogate could not be fit: {exc}",
                "_legacy": is_legacy,
            })

    recipe_gf = prep.Xc_raw.copy()
    for c in kept_cats:
        recipe_gf[c] = cell_labels(df.loc[keep_index, c])
    recipe_key = row_hash_groups(recipe_gf)

    cont_widths = (bounds[1] - bounds[0])[: len(cont_feats)]
    rep_clusters = replicate_clusters(
        prep.Xc_raw.to_numpy(float), cont_widths,
        recipe_gf[[c for c in kept_cats]] if kept_cats else None,
    )
    if gcol:
        groups: Any = df.loc[keep_index, gcol].fillna("").astype(str).tolist()
    else:
        groups = recipe_key
    if not gcol and not same_partition(rep_clusters, recipe_key):
        groups = rep_clusters
    elif gcol and not same_partition(union_groups(groups, rep_clusters), groups):
        merged_gcol = union_groups(groups, rep_clusters)
        if len(set(merged_gcol.tolist())) >= MIN_GROUPS_FOR_CV:
            groups = merged_gcol.tolist()

    _feas_cat_kw: dict[str, Any] = (
        {"cat_dims": cat_dims, "cat_cardinalities": prep.cat_cardinalities}
        if feas_onehot_cat_setting() and cat_dims and prep.cat_cardinalities
        else {}
    )
    _any_cqa_applied = any(bool(c.get("applied")) for c in cqa_surrogates)
    _use_frontier_cv = False
    if frontier_engine_setting() and not cat_dims and not constraint_applied and not _any_cqa_applied:
        _n_inf_pre = int((feasible_labels(y) == 0).sum())
        if _minimize or _n_inf_pre < gate_min_n_infeasible:
            _use_frontier_cv = True
        else:
            _feas_pre = feasibility_cv_report(X, y, groups=groups, **_feas_cat_kw)
            _feas_clf_pre = FeasibilityClassifier(**_feas_cat_kw).fit(X, feasible_labels(y))
            _auc_pre = _feas_pre["auc"]
            _gated_pre = (
                _feas_clf_pre.fitted
                and _n_inf_pre >= gate_min_n_infeasible
                and _auc_pre == _auc_pre
                and _auc_pre >= GatesConfig().min_feasibility_auc
            )
            _use_frontier_cv = not _gated_pre
    cv_workers = cv_workers_setting()
    cv_surrogate_factory: Callable[[], Any] | None = None
    if _use_frontier_cv:
        def _frontier_cv_factory() -> Any:
            return _FrontierCVSurrogate(seed=ANALYZE_SEED)
        cv_surrogate_factory = _frontier_cv_factory
    elif cache is not None or cv_workers > 1:
        def _cached_cv_factory() -> Any:
            return _CachedSurrogateAdapter(cache, cache_stats)
        cv_surrogate_factory = _cached_cv_factory

    progress("fitting", 0.15)
    rep = grouped_cv_report(
        X, y, groups=groups, n_splits=5, bounds=bounds, cat_dims=cat_dims,
        n_repeats=CV_N_REPEATS, n_workers=cv_workers,
        surrogate_factory=cv_surrogate_factory,
    )
    primary_basis = (
        ("declared_column" if roles is not None and roles.groups else "group_column") if gcol
        else "replicate_clusters"
    )
    _exclude_cols = [
        str(prep.target),
        *([str(gcol)] if gcol else []),
        *([str(constraint["column"])] if constraint is not None else []),
        *[str(spec["column"]) for spec in cqa_specs],
    ]
    cv_grouping, rep, groups, binding_basis = leak_free_cv(
        rep, groups, primary_basis, gcol,
        structure_candidates(
            df.loc[keep_index],
            exclude=_exclude_cols,
            round_index=round_index_from_attrs(prep.round_attr, prep.frame_index, keep_index),
            clusters=rep_clusters,
        ),
        lambda g: grouped_cv_report(
            X, y, groups=g, n_splits=5, bounds=bounds, cat_dims=cat_dims,
            n_repeats=CV_N_REPEATS, n_workers=cv_workers,
            surrogate_factory=cv_surrogate_factory,
        ),
        n_exact_recipes=len(set(np.asarray(recipe_key).tolist())),
        n_clusters=len(set(rep_clusters.tolist())),
        folds=lambda g: cv_partitions(X, y, g, n_splits=5, n_repeats=CV_N_REPEATS),
    )
    rho = rep["spearman"]
    oof_a, oof_p, oof_s = rep["oof_actual"], rep["oof_pred"], rep["oof_std"]

    # HierarchicalBatchGP opt-in applicability check (`KALOS_HIERARCHICAL_BATCH_GP`, default off).
    batch_gp_applicable = False
    batch_gp_info: dict[str, Any] | None = None
    _batch_col = prep.batch_col_primary
    if (
        hierarchical_batch_gp_setting()
        and _batch_col is not None
        and _batch_col in prep.batch_labels
        and not cat_dims
        and not constraint_applied
        and not _any_cqa_applied
        and prep.n_censored_left == 0
    ):
        batch_arr = prep.batch_labels[_batch_col]
        try:
            from kalos.core.frontier.hierarchical_gp import HierarchicalBatchGP

            hgp_probe = HierarchicalBatchGP().fit(
                X, y, batch_arr, bounds, seed=ANALYZE_SEED, n_restarts=3
            )
            vd = hgp_probe.variance_decomposition()
            y_var = max(float(np.var(y)), 1e-12)
            b_var = float(vd.get("batch_var", 0.0))
            a_var = float(vd.get("assay_var", 0.0))
            p_var = float(vd.get("process_var", 0.0))
            batch_vs_assay = b_var / max(b_var + a_var, 1e-12)
            if b_var >= 0.02 * y_var and batch_vs_assay >= 0.15 and p_var >= 0.05 * y_var:
                def _batch_cv_factory() -> Any:
                    return _BatchCVSurrogate(X, y, batch_arr, seed=ANALYZE_SEED)

                hgp_rep = grouped_cv_report(
                    X, y, groups=groups, n_splits=5, bounds=bounds, cat_dims=None,
                    n_repeats=CV_N_REPEATS, n_workers=cv_workers,
                    surrogate_factory=_batch_cv_factory,
                )
                hgp_rho = hgp_rep["spearman"]
                same_batch_split = same_partition(groups, batch_arr)
                if same_batch_split:
                    from scipy.stats import spearmanr

                    def _within_batch_rho(cv_rep: Mapping[str, Any]) -> float:
                        idx_arr = np.asarray(cv_rep.get("oof_index") or [], dtype=int)
                        if idx_arr.size == 0:
                            return float("nan")
                        p_arr = np.asarray(cv_rep["oof_pred"], dtype=float)
                        a_arr = np.asarray(cv_rep["oof_actual"], dtype=float)
                        b_sub = np.asarray(batch_arr)[idx_arr]
                        per_b: list[float] = []
                        for ub in np.unique(b_sub):
                            mask_b = b_sub == ub
                            if int(mask_b.sum()) >= 3:
                                stat = spearmanr(p_arr[mask_b], a_arr[mask_b]).statistic
                                if stat == stat:
                                    per_b.append(float(stat))
                        return float(np.mean(per_b)) if per_b else float("nan")

                    eff_hgp_rho = _within_batch_rho(hgp_rep)
                    eff_std_rho = _within_batch_rho(rep)
                else:
                    eff_hgp_rho = float(hgp_rho) if hgp_rho == hgp_rho else float("nan")
                    eff_std_rho = float(rho) if rho == rho else float("nan")

                if (
                    eff_hgp_rho == eff_hgp_rho
                    and float(eff_hgp_rho) >= RELIABILITY_SPEARMAN_FLOOR
                    and (
                        eff_std_rho != eff_std_rho
                        or float(eff_hgp_rho) >= float(eff_std_rho) - 0.02
                    )
                ):
                    batch_gp_applicable = True
                    rep = hgp_rep
                    rho = float(eff_hgp_rho)
                    oof_a, oof_p, oof_s = rep["oof_actual"], rep["oof_pred"], rep["oof_std"]
                    metric_basis = (
                        "within_batch_spearman" if same_batch_split else "grouped_cv_spearman"
                    )
                    batch_gp_info = {
                        "applied": True,
                        "batch_column": _batch_col,
                        "n_batches": int(hgp_probe.fit_diagnostics.get("n_batches", 0)),
                        "variance_decomposition": vd,
                        "batch_vs_assay_share": round(float(batch_vs_assay), 4),
                        "batch_effects": hgp_probe.batch_effects(),
                        "cv_metric_basis": metric_basis,
                        "within_batch_spearman": round(float(eff_hgp_rho), 3),
                        "cv_spearman_batch_gp": round(float(eff_hgp_rho), 3),
                    }
        except (RuntimeError, ValueError):
            batch_gp_applicable = False
            batch_gp_info = None

    oof_idx = rep.get("oof_index") or []
    oof_X_cal = (
        X[np.asarray(oof_idx, dtype=int)]
        if len(oof_idx) == len(oof_a) and len(oof_a) > 0
        else None
    )

    resid = np.asarray(oof_a, float) - np.asarray(oof_p, float)
    conformal_q = round(q_from_residuals(resid, alpha=CONFORMAL_ALPHA), 4) if len(resid) else None
    interval_cal = calibrate_normalized(oof_a, oof_p, oof_s, INTERVAL_LEVELS)
    selection_cal = calibrate_selection_aware(
        rep.get("oof_repeats", []), INTERVAL_LEVELS, maximize=not _minimize
    )

    _ci_lo, _ci_hi = rep["ci95"]
    ci95 = (
        None if (rho != rho or _ci_lo != _ci_lo or _ci_hi != _ci_hi)
        else [round(_ci_lo, 3), round(_ci_hi, 3)]
    )

    progress("calibrating", 0.55)
    calibration = interval_calibration(oof_a, oof_p, oof_s)
    prod = producer_only_spearman(oof_a, oof_p)
    floor_check = trust_clears_floor(
        rho=rho, ci95=ci95, floor=RELIABILITY_SPEARMAN_FLOOR,
        n_runs=len(y), n_groups=int(rep["n_groups"]),
    )
    reliability: dict[str, Any] = {
        "spearman": None if rho != rho else round(rho, 3),
        "ci95": ci95,
        "spearman_floor": RELIABILITY_SPEARMAN_FLOOR,
        "clears_floor": floor_check["clears_floor"],
        "clears_floor_rule": floor_check["rule"],
        "judged": floor_check["judged"],
        "verdict": floor_check["verdict"],
        "not_judged_reason": floor_check["not_judged_reason"],
        "producer_spearman": (
            None if prod["spearman"] != prod["spearman"] else round(float(prod["spearman"]), 3)
        ),
        "producer_clears_floor": bool(
            prod["evaluable"] and float(prod["spearman"]) >= RELIABILITY_SPEARMAN_FLOOR
        ),
        "n_producers": int(prod["n_producers"]),
        "producer_threshold": float(prod["threshold"]),
        "ci_excludes_zero": bool(ci95 is not None and ci95[0] > 0),
        "calibration": calibration,
        "unmodeled": [
            "feasibility probability",
            *(
                []
                if calibration["available"]
                else ["calibration (ECE): " + str(calibration["reason"])]
            ),
            "scale-up transfer",
            *(
                []
                if prod["evaluable"]
                else ["producer ranking (too few producing runs to score it separately)"]
            ),
        ],
    }
    if batch_gp_applicable and batch_gp_info is not None:
        reliability["cv_metric_basis"] = batch_gp_info["cv_metric_basis"]
        reliability["within_batch_spearman"] = batch_gp_info["within_batch_spearman"]

    reliability["space_filling_advice"] = (
        None
        if reliability["clears_floor"]
        else (
            "The model has not yet shown it can rank unseen runs (CV Spearman "
            f"below the {RELIABILITY_SPEARMAN_FLOOR} floor, its 95% interval reaching 0, "
            "or too few runs to judge), so this batch explores "
            "rather than exploits. On data like this a space-filling design (e.g. "
            "Latin hypercube) is expected to do about as well; the model's "
            "advantage appears once it clears the floor."
        )
    )

    feas = feasibility_cv_report(X, y, groups=groups, **_feas_cat_kw)
    feas_clf = FeasibilityClassifier(**_feas_cat_kw).fit(X, feasible_labels(y))
    n_infeasible = int((feasible_labels(y) == 0).sum())
    feas_auc = feas["auc"]
    _gate_auc_floor = GatesConfig().min_feasibility_auc
    _gate_fail_reasons: list[str] = []
    if not feas_clf.fitted:
        _gate_fail_reasons.append(
            "feasibility classifier did not fit (cold-start fallback: too few "
            "non-producer examples to train on)"
        )
    if n_infeasible < gate_min_n_infeasible:
        _gate_fail_reasons.append(
            f"not zero-inflated enough: n_infeasible={n_infeasible} < {gate_min_n_infeasible}"
        )
    _auc_ok = feas_auc == feas_auc and feas_auc >= _gate_auc_floor
    if not _auc_ok:
        _gate_fail_reasons.append(
            "feasibility CV AUC not measurable on this sheet"
            if feas_auc != feas_auc
            else f"feasibility CV AUC too low to trust: auc={feas_auc:.3f} < {_gate_auc_floor}"
        )
    gated = feas_clf.fitted and n_infeasible >= gate_min_n_infeasible and _auc_ok
    if _minimize:
        _gate_fail_reasons.append("not applied: goal is minimize (the gate favors non-zero targets)")
        gated = False
    gate_reason = (
        "; ".join(_gate_fail_reasons)
        if _gate_fail_reasons
        else (
            f"zero-inflated (n_infeasible={n_infeasible}) with a trustworthy "
            f"feasibility classifier (auc={feas_auc:.3f} >= {_gate_auc_floor}); "
            "gating acquisition by P(feasible)"
        )
    )

    _n_rep_groups = int((pd.Series(recipe_key).value_counts() >= 2).sum())
    if _n_rep_groups < GROUP_MEAN_BASELINE_MIN_GROUPS:
        gm_margin: dict[str, Any] = {
            "evaluable": False, "passed": None,
            "reason": (
                f"only {_n_rep_groups} recipes have 2+ rows; need at least "
                f"{GROUP_MEAN_BASELINE_MIN_GROUPS} to form a group-mean floor"
            ),
        }
    else:
        gm_margin = group_mean_margin(y, recipe_key, rep["oof_index"], oof_p)
    gate_stats: dict[str, Any] = {
        "surrogate_spearman": rho,
        "group_mean_margin": gm_margin,
        "feasibility_auc": feas["auc"],
        "ece": feas["ece"],
        "ece_n": feas["n"] if feas.get("evaluable") else None,
        "brier": feas["brier"],
    }
    if _minimize:
        gate_stats["feasibility_not_applicable"] = NOT_APPLICABLE_WHEN_MINIMIZING
    elif n_infeasible < gate_min_n_infeasible:
        gate_stats["feasibility_not_applicable"] = (
            f"{NOT_APPLICABLE_FEW_NON_PRODUCERS} ({n_infeasible} non-producing runs, "
            f"need {gate_min_n_infeasible})"
        )
    promotion_result = check_gates(gate_stats)
    promotion: dict[str, Any] = {
        "passed": promotion_result.passed,
        "failures": promotion_result.failures,
        "metrics": promotion_result.metrics,
        "summary": promotion_result.summary,
        "not_judged": promotion_result.not_judged,
        "status": promotion_result.status,
        "unmeasured": list(promotion_result.unmeasured),
        "meaning": (
            'passed=false means "not yet shown fit to promote", which '
            "includes the case where a required metric is unmeasurable on "
            "this data (e.g. an all-producer sheet with no non-producers to "
            "score feasibility against). It is not a rejection of the analysis."
        ),
    }

    verdict = model_verdict(
        n_runs=len(y), n_groups=int(rep["n_groups"]), spearman=None if rho != rho else float(rho),
        ci95=ci95, floor=RELIABILITY_SPEARMAN_FLOOR, calibration=calibration,
    )
    refusal = refusal_for(verdict)

    cv_logo: dict[str, Any]
    if gcol is None and binding_basis == "replicate_clusters":
        cv_logo = {
            "spearman": None,
            "n_groups": None,
            "n_oof": None,
            "reason": (
                "no declared/detected group column; leave-one-group-out over "
                "the recipe-hash fallback would just be a costlier copy of "
                "the grouped CV already reported as cv_spearman"
            ),
        }
    else:
        n_logo_groups = len(np.unique(np.asarray(pd.Series(groups).astype(str).values)))
        if n_logo_groups > LOGO_MAX_GROUPS:
            cv_logo = {
                "spearman": None,
                "n_groups": n_logo_groups,
                "n_oof": None,
                "reason": (
                    f"{n_logo_groups} groups exceeds the leave-one-group-out cap "
                    f"of {LOGO_MAX_GROUPS} groups (one GP fit per held-out group)"
                ),
            }
        else:
            logo_factory: Callable[[], Any] | None = None
            if batch_gp_applicable and _batch_col is not None:
                _batch_arr_logo = prep.batch_labels[_batch_col]
                def _batch_logo_factory() -> Any:
                    return _BatchCVSurrogate(X, y, _batch_arr_logo, seed=ANALYZE_SEED)
                logo_factory = _batch_logo_factory
            elif frontier_engine_setting() and not cat_dims and not gated and not constraint_applied and not _any_cqa_applied:
                def _frontier_logo_factory() -> Any:
                    return _FrontierCVSurrogate(seed=ANALYZE_SEED)
                logo_factory = _frontier_logo_factory
            elif cache is not None:
                def _cached_logo_factory() -> Any:
                    return _CachedSurrogateAdapter(cache, cache_stats)
                logo_factory = _cached_logo_factory
            logo = logo_report(
                X, y, groups, bounds=bounds, cat_dims=cat_dims,
                surrogate_factory=logo_factory,
            )
            logo_rho = logo["spearman"]
            cv_logo = {
                "spearman": None if logo_rho != logo_rho else round(float(logo_rho), 3),
                "n_groups": logo["n_groups"],
                "n_oof": logo["n_oof"],
                "reason": None,
            }

    _topk_sign = -1.0 if _minimize else 1.0
    topk = top_k_overlap(
        _topk_sign * np.asarray(oof_a, float), _topk_sign * np.asarray(oof_p, float), CV_TOPK_K
    )
    cv_topk: dict[str, Any] = {
        "overlap": None if not topk["evaluable"] else round(float(topk["overlap"]), 3),
        "k": topk["k"],
        "n": topk["n"],
        "direction": "lowest" if _minimize else "highest",
        "evaluable": bool(topk["evaluable"]),
        "reason": topk["reason"],
    }

    n_groups_with_reps = int((pd.Series(recipe_key).value_counts() >= 2).sum())
    cv_group_mean_baseline: dict[str, Any]
    if n_groups_with_reps < GROUP_MEAN_BASELINE_MIN_GROUPS:
        cv_group_mean_baseline = {
            "spearman": None,
            "n_evaluable": 0,
            "n_groups_used": 0,
            "interpretation": None,
            "reason": (
                f"only {n_groups_with_reps} recipes have 2+ rows; need at "
                f"least {GROUP_MEAN_BASELINE_MIN_GROUPS} to compute a "
                "group-mean floor"
            ),
        }
    else:
        gmb = group_mean_baseline_spearman(y, recipe_key)
        if gmb["evaluable"]:
            cv_group_mean_baseline = {
                "spearman": round(float(gmb["spearman"]), 3),
                "n_evaluable": gmb["n_evaluable"],
                "n_groups_used": gmb["n_groups_used"],
                "interpretation": (
                    "A model whose CV Spearman does not clearly beat this "
                    "floor may be recognizing recipes, not modeling the "
                    "process."
                ),
                "reason": None,
            }
        else:
            cv_group_mean_baseline = {
                "spearman": None,
                "n_evaluable": gmb["n_evaluable"],
                "n_groups_used": gmb["n_groups_used"],
                "interpretation": None,
                "reason": gmb["reason"],
            }

    return TrustEvaluation(
        constraint_surrogate=constraint_surrogate,
        constraint_col=constraint_col,
        constraint_floor_val=constraint_floor_val,
        constraint_applied=constraint_applied,
        constraint_report=constraint_report,
        recipe_key=recipe_key,
        rep_clusters=rep_clusters,
        groups=groups,
        binding_basis=binding_basis,
        cv_grouping=cv_grouping,
        rep=rep,
        rho=rho,
        oof_a=oof_a,
        oof_p=oof_p,
        oof_s=oof_s,
        conformal_q=conformal_q,
        interval_cal=interval_cal,
        selection_cal=selection_cal,
        ci95=ci95,
        calibration=calibration,
        reliability=reliability,
        feas=feas,
        feas_clf=feas_clf,
        n_infeasible=n_infeasible,
        feas_auc=feas_auc,
        gated=gated,
        gate_reason=gate_reason,
        gm_margin=gm_margin,
        promotion=promotion,
        verdict=verdict,
        refusal=refusal,
        cv_logo=cv_logo,
        cv_topk=cv_topk,
        cv_group_mean_baseline=cv_group_mean_baseline,
        calibration_mode=cal_mode,
        oof_X_cal=oof_X_cal,
        cqa_surrogates=cqa_surrogates,
        batch_gp_applicable=batch_gp_applicable,
        batch_gp_info=batch_gp_info,
        cache_stats=cache_stats,
    )
