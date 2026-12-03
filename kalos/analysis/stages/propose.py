"""Stage 3 (propose): fit proposal surrogate (replicate-aware when applicable) and acquire batch.

Torch-free at import time: `Surrogate` and `propose_batch` are imported inside
`run_proposals`.
"""
from __future__ import annotations

import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import ndtr

from kalos.analysis.parts.intervals import proposal_predictive_std
from kalos.analysis.parts.policy import ANALYZE_SEED, CONSTRAINT_MIN_ROWS
from kalos.analysis.parts.proposals import _encode_pending
from kalos.analysis.parts.setup_apply import _propose_with_setup, withheld_batch
from kalos.analysis.stages.explain import DriversResult
from kalos.analysis.stages.prepare import PreparedAnalysis
from kalos.analysis.stages.trust import (
    TrustEvaluation,
    fit_surrogate_cached,
    get_surrogate_cache,
)
from kalos.config.settings import (
    frontier_engine_setting,
    hierarchical_batch_gp_setting,
    space_filling_small_n_setting,
    tobit_censored_setting,
)
from kalos.core.replicates import (
    aggregate_replicates,
    heteroscedasticity_report,
    noise_report,
)
from kalos.ingest.cells import to_numbers
from kalos.ingest.uploads import MIN_FIT_ROWS

DEFAULT_CQA_MIN_PROB = 0.50


def _resolve_cqa_min_prob(setup: Mapping[str, Any] | None) -> float:
    """Resolve configurable hard-CQA feasibility probability threshold (default 0.50)."""
    raw: Any = setup.get("cqa_min_prob") if isinstance(setup, Mapping) else None
    if raw is None:
        env_raw = os.environ.get("KALOS_CQA_MIN_PROB", "").strip()
        if not env_raw:
            return DEFAULT_CQA_MIN_PROB
        raw = float(env_raw)
    val = float(raw)
    if not (0.0 < val <= 1.0):
        raise ValueError(f"cqa_min_prob must be in (0, 1]; got {val!r}")
    return val


@dataclass
class ProposalResult:
    """Outputs of stage 3 (`run_proposals`), including the live proposal surrogate."""

    nr: dict[str, Any]
    het: dict[str, Any]
    best_single: float
    best_reproducible: float | None
    replicate_aware: bool
    incumbent: float
    X_fit: np.ndarray
    y_fit: np.ndarray
    surrogate: Any
    X_pending: np.ndarray | None
    n_pending: int
    n_pending_dropped: int
    proposal: Any
    batch: np.ndarray
    show: list[str]
    show_idx: list[int]
    p_mean: np.ndarray
    p_std: np.ndarray
    p_std_obs: np.ndarray
    sigma_source: str
    p_feasible_arr: np.ndarray
    constraint_pred: tuple[str, np.ndarray, np.ndarray] | None
    censored_modeled: int = 0
    batch_gp_used: bool = False
    cqa_predictions: list[dict[str, Any]] = field(default_factory=list)
    multiobjective_info: dict[str, Any] | None = None
    cache_stats: dict[str, int] = field(default_factory=dict)
    cqa_sobol_fill_ins: int = 0


def _propose_multi_cqa_batch(
    surrogate: Any,
    hard_cqas: Sequence[Mapping[str, Any]],
    bounds: np.ndarray,
    *,
    q: int,
    cat_dims: list[int] | None,
    cat_cardinalities: list[int] | None,
    pending: np.ndarray | None,
    fixed_features: dict[int, float] | None,
    linear_constraints: Sequence[tuple[Sequence[int], Sequence[float], float]] | None,
    feasibility_classifier: Any | None,
    maximize: bool,
    seed: int,
    min_prob: float = DEFAULT_CQA_MIN_PROB,
) -> tuple[Any, int]:
    """Acquire a batch under multiple upper and/or lower output CQA constraints."""
    import torch
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.models import ModelListGP
    from botorch.optim import optimize_acqf
    from botorch.sampling.normal import SobolQMCNormalSampler

    from kalos.core.optimize import (
        MAX_MIXED_COMBOS,
        NEAR_DUPLICATE_TOL,
        ProposalBatch,
        _FeasibilityGate,
        _FeasibilityGatedLogNEI,
        _fewer_notice,
        _is_distinct,
        _linear_ok,
        _optimize_mixed,
        _resolve_cardinalities,
        _sanitize_pending,
        _validate_linear_constraints,
    )
    from kalos.core.surrogate import DEVICE, DTYPE, sanitize_bounds

    assert surrogate.model is not None and surrogate._X is not None
    lower, upper = sanitize_bounds(bounds)
    raw_lower, raw_upper = lower.copy(), upper.copy()
    fixed = {int(k): float(v) for k, v in (fixed_features or {}).items()}
    for j, v in fixed.items():
        if cat_dims and j in set(cat_dims):
            v = float(np.rint(v))
            fixed[j] = v
        lower[j] = upper[j] = v

    free_cats = [j for j in (cat_dims or []) if j not in fixed]
    if linear_constraints and free_cats:
        if cat_cardinalities is None or len(cat_cardinalities) != len(cat_dims or []):
            raise ValueError("linear_constraints are not supported together with categorical dimensions")
        free_cards = [int(k) for j, k in zip(cat_dims or [], cat_cardinalities) if j not in fixed]
        if int(np.prod(free_cards)) > MAX_MIXED_COMBOS:
            raise ValueError("linear_constraints are not supported together with categorical dimensions")

    lin = _validate_linear_constraints(linear_constraints, lower, upper)
    ineq = [
        (torch.as_tensor(idx, dtype=torch.long), torch.as_tensor(coef, dtype=DTYPE), rhs)
        for idx, coef, rhs in lin
    ] or None
    b = torch.stack(
        [
            torch.as_tensor(lower, dtype=DTYPE, device=DEVICE),
            torch.as_tensor(upper, dtype=DTYPE, device=DEVICE),
        ]
    )
    X_pending = _sanitize_pending(pending, raw_lower, raw_upper, cat_dims)
    if cat_dims:
        cat_cardinalities = _resolve_cardinalities(list(cat_dims), cat_cardinalities, lower, upper)
    pending_rows = (
        [] if X_pending is None else list(X_pending.detach().cpu().numpy().reshape(-1, len(lower)))
    )

    sub_models = [surrogate.model] + [c["surrogate"].model for c in hard_cqas]
    model = ModelListGP(*sub_models)
    objective = (
        GenericMCObjective(lambda Y, X=None: Y[..., 0])
        if maximize
        else GenericMCObjective(lambda Y, X=None: -Y[..., 0])
    )
    def _make_lower_constraint(col_idx: int, lo_bound: float) -> Callable[[torch.Tensor], torch.Tensor]:
        def _fn(Y: torch.Tensor) -> torch.Tensor:
            return lo_bound - Y[..., col_idx]
        return _fn

    def _make_upper_constraint(col_idx: int, hi_bound: float) -> Callable[[torch.Tensor], torch.Tensor]:
        def _fn(Y: torch.Tensor) -> torch.Tensor:
            return Y[..., col_idx] - hi_bound
        return _fn

    c_callables: list[Callable[[torch.Tensor], torch.Tensor]] = []
    for idx, c in enumerate(hard_cqas, start=1):
        if c.get("lower") is not None:
            c_callables.append(_make_lower_constraint(idx, float(c["lower"])))
        if c.get("upper") is not None:
            c_callables.append(_make_upper_constraint(idx, float(c["upper"])))

    def _finish(candidates: torch.Tensor) -> np.ndarray:
        out = np.clip(candidates.detach().cpu().numpy().reshape(-1, len(lower)), lower, upper)
        for j in cat_dims or []:
            out[:, j] = np.rint(out[:, j])
        return out

    def _build_acq(X_pend_t: torch.Tensor | None, local_seed: int) -> Any:
        acq: Any = qLogNoisyExpectedImprovement(
            model,
            X_baseline=surrogate._X,
            prune_baseline=False,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([256]), seed=local_seed),
            X_pending=X_pend_t,
            objective=objective,
            constraints=c_callables,
        )
        if feasibility_classifier is not None and feasibility_classifier.fitted:
            if getattr(feasibility_classifier, "cat_dims", ()):
                gate = _FeasibilityGate.from_spec(feasibility_classifier.torch_gate_spec())
            else:
                mean_f, scale_f, coef_f, intercept_f = feasibility_classifier.torch_gate_params()
                gate = _FeasibilityGate(mean_f, scale_f, coef_f, intercept_f)
            acq = _FeasibilityGatedLogNEI(acq, gate)
        return acq

    acq = _build_acq(X_pending, int(seed))
    if free_cats:
        cards = [int(k) for j, k in zip(cat_dims or [], cat_cardinalities or []) if j not in fixed]
        raw_cand = _optimize_mixed(
            acq, b, q, 6, 128, free_cats, cards, fixed=fixed or None, ineq=ineq, seed=int(seed)
        )
    else:
        opt_kw: dict[str, Any] = {"options": {"seed": int(seed), "topn": True}}
        if fixed:
            opt_kw["fixed_features"] = fixed
        if ineq:
            opt_kw["inequality_constraints"] = ineq
        raw_cand, _ = optimize_acqf(
            acq_function=acq, bounds=b, q=q, num_restarts=6, raw_samples=128, **opt_kw
        )
    def _cqa_feasible_mask(pts: np.ndarray, threshold: float = min_prob) -> np.ndarray:
        if len(pts) == 0:
            return np.zeros(0, dtype=bool)
        ok_arr = np.ones(len(pts), dtype=bool)
        for c_item in hard_cqas:
            c_surr = c_item["surrogate"]
            c_mean, c_std = c_surr.posterior(pts, observation_noise=False)
            cm = np.asarray(c_mean, dtype=float).ravel()
            cs = np.maximum(np.asarray(c_std, dtype=float).ravel(), 1e-12)
            lo_b = c_item.get("lower")
            hi_b = c_item.get("upper")
            if lo_b is not None and hi_b is not None:
                prob = np.clip(
                    ndtr((float(hi_b) - cm) / cs) - ndtr((float(lo_b) - cm) / cs),
                    0.0,
                    1.0,
                )
            elif lo_b is not None:
                prob = np.clip(1.0 - ndtr((float(lo_b) - cm) / cs), 0.0, 1.0)
            elif hi_b is not None:
                prob = np.clip(ndtr((float(hi_b) - cm) / cs), 0.0, 1.0)
            else:
                prob = np.ones_like(cm)
            ok_arr &= prob >= threshold
        return ok_arr

    out = _finish(raw_cand)
    accepted: list[np.ndarray] = []
    for row, ok_lin, ok_cqa in zip(out, _linear_ok(out, lin), _cqa_feasible_mask(out)):
        if ok_lin and ok_cqa and _is_distinct(
            row, accepted + pending_rows, lower, upper, cat_dims, NEAR_DUPLICATE_TOL
        ):
            accepted.append(row)
    n_replaced = 0
    if len(accepted) < q:
        # Sequential refill using q=1 acquisition evaluations so each slot enforces P(feasible)
        for step in range(q - len(accepted)):
            pend_step = (
                torch.cat(
                    ([X_pending] if X_pending is not None else [])
                    + [torch.as_tensor(np.vstack(accepted), dtype=DTYPE, device=DEVICE)],
                    dim=0,
                )
                if accepted
                else X_pending
            )
            step_acq = _build_acq(pend_step, int(seed) + 100 + step)
            if free_cats:
                cards = [int(k) for j, k in zip(cat_dims or [], cat_cardinalities or []) if j not in fixed]
                cand_1 = _optimize_mixed(
                    step_acq, b, 1, 4, 64, free_cats, cards, fixed=fixed or None, ineq=ineq,
                    seed=int(seed) + 100 + step,
                )
            else:
                opt_kw_1: dict[str, Any] = {"options": {"seed": int(seed) + 100 + step, "topn": True}}
                if fixed:
                    opt_kw_1["fixed_features"] = fixed
                if ineq:
                    opt_kw_1["inequality_constraints"] = ineq
                cand_1, _ = optimize_acqf(
                    acq_function=step_acq, bounds=b, q=1, num_restarts=4, raw_samples=64, **opt_kw_1
                )
            pt = _finish(cand_1)[0]
            if (
                _linear_ok(pt.reshape(1, -1), lin)[0]
                and _cqa_feasible_mask(pt.reshape(1, -1))[0]
                and _is_distinct(
                    pt, accepted + pending_rows, lower, upper, cat_dims, NEAR_DUPLICATE_TOL
                )
            ):
                accepted.append(pt)
                n_replaced += 1
    cqa_sobol_fill_ins = 0
    if len(accepted) < q:
        sobol_gen = torch.quasirandom.SobolEngine(
            dimension=len(lower), scramble=True, seed=int(seed) + 500
        )
        u_pool = sobol_gen.draw(256, dtype=DTYPE).cpu().numpy()
        pool = lower + u_pool * (upper - lower)
        for j in cat_dims or []:
            pool[:, j] = np.rint(pool[:, j])
        pool = np.clip(pool, lower, upper)
        pool_mask = _linear_ok(pool, lin) & _cqa_feasible_mask(pool)
        cand_pool = pool[pool_mask]
        if len(cand_pool) > 0:
            y_pool, _ = surrogate.posterior(cand_pool, observation_noise=False)
            order = np.argsort(-y_pool if maximize else y_pool)
            for row in cand_pool[order]:
                if len(accepted) >= q:
                    break
                if _is_distinct(
                    row, accepted + pending_rows, lower, upper, cat_dims, NEAR_DUPLICATE_TOL
                ):
                    accepted.append(row)
                    cqa_sobol_fill_ins += 1
    X_out = np.vstack(accepted) if accepted else np.empty((0, len(lower)))
    notice = None if X_out.shape[0] >= q else _fewer_notice(q, X_out.shape[0], NEAR_DUPLICATE_TOL)
    return ProposalBatch(X_out, q, n_replaced, float(NEAR_DUPLICATE_TOL), notice), cqa_sobol_fill_ins


def run_proposals(
    prep: PreparedAnalysis,
    trust: TrustEvaluation,
    drivers: DriversResult,
    *,
    pending: pd.DataFrame | Sequence[Mapping[str, Any]] | None,
    progress: Callable[[str, float], None],
    proposal_fit_restarts: int,
    cache_dir: Path | str | None = None,
    setup: Mapping[str, Any] | None = None,
) -> ProposalResult:
    """Fit the proposal surrogate, acquire the next batch, and score batch posteriors."""
    X = prep.X
    y = prep.y
    bounds = prep.bounds
    cat_dims = prep.cat_dims
    cat_cardinalities = prep.cat_cardinalities
    _minimize = prep.minimize
    cache = get_surrogate_cache(cache_dir)
    cache_stats: dict[str, int] = dict(trust.cache_stats or {"hits": 0, "misses": 0})

    active_cqas = [
        c for c in trust.cqa_surrogates if c.get("applied") and c.get("surrogate") is not None
    ]
    hard_cqas = [c for c in active_cqas if c.get("hard", True)]
    soft_cqas = [c for c in active_cqas if not c.get("hard", True)]
    is_legacy_single_floor = (
        trust.constraint_applied
        and len(active_cqas) == 1
        and len(hard_cqas) == 1
        and hard_cqas[0]["column"] == trust.constraint_col
        and hard_cqas[0].get("upper") is None
        and hard_cqas[0].get("lower") is not None
        and not (setup or {}).get("multi_objective")
    )
    has_cqa_bo = bool(active_cqas) and not is_legacy_single_floor
    has_explicit_mo = bool((setup or {}).get("multi_objective")) and bool(active_cqas)

    tobit_enabled = frontier_engine_setting() or tobit_censored_setting()
    has_tobit_censored = bool(
        tobit_enabled
        and prep.n_censored_left > 0
        and prep.X_with_censored is not None
        and prep.y_with_censored is not None
        and prep.censored_mask is not None
        and prep.lod is not None
        and not cat_dims
        and not trust.gated
        and not trust.constraint_applied
        and not active_cqas
    )
    use_batch_gp = bool(
        hierarchical_batch_gp_setting()
        and trust.batch_gp_applicable
        and prep.batch_col_primary is not None
        and prep.batch_col_primary in prep.batch_labels
        and not cat_dims
        and not trust.gated
        and not trust.constraint_applied
        and not active_cqas
        and not has_tobit_censored
    )
    use_frontier = (
        (frontier_engine_setting() or has_tobit_censored)
        and not cat_dims
        and not trust.gated
        and not trust.constraint_applied
        and not active_cqas
        and not use_batch_gp
    )

    from kalos.core.optimize import propose_batch
    from kalos.core.space_filling import (
        NEAR_DUPLICATE_TOL,
        ProposalBatch,
        _fewer_notice,
    )
    from kalos.core.surrogate import proposal_restarts

    nr = noise_report(X, y, groups=trust.recipe_key)
    het = heteroscedasticity_report(X, y, groups=trust.recipe_key)
    best_single = float(y.min() if _minimize else y.max())
    best_reproducible: float | None = None
    replicate_aware = False
    incumbent = best_single
    X_fit, y_fit = X, y
    s: Any = None
    censored_modeled = 0
    batch_gp_used = False

    if use_batch_gp and prep.batch_col_primary is not None:
        try:
            from kalos.core.frontier.hierarchical_gp import HierarchicalBatchGP

            s = HierarchicalBatchGP().fit(
                X,
                y,
                prep.batch_labels[prep.batch_col_primary],
                bounds,
                seed=ANALYZE_SEED,
                n_restarts=5,
            )
            batch_gp_used = True
        except (RuntimeError, ValueError):
            batch_gp_used = False
            use_batch_gp = False
            s = None

    if s is None and has_tobit_censored:
        try:
            from kalos.core.frontier import WarpedSparseGP

            b_tobit = (
                prep.bounds_with_censored
                if prep.bounds_with_censored is not None
                else bounds
            )
            assert prep.X_with_censored is not None and prep.y_with_censored is not None
            s = WarpedSparseGP(
                use_input_warp=True, use_output_warp=True, robust=True
            ).fit(
                prep.X_with_censored,
                prep.y_with_censored,
                b_tobit,
                censored_mask=prep.censored_mask,
                lod=prep.lod,
                seed=ANALYZE_SEED,
            )
            X_fit, y_fit = prep.X_with_censored, prep.y_with_censored
            censored_modeled = int(prep.n_censored_left)
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            if len(y) < MIN_FIT_ROWS:
                from kalos.core.surrogate import FitError

                raise FitError("Tobit model could not be fit with fewer than MIN_FIT_ROWS uncensored rows") from exc
            s = None
            censored_modeled = 0
            use_frontier = (
                frontier_engine_setting()
                and not cat_dims
                and not trust.gated
                and not trust.constraint_applied
                and not active_cqas
            )

    if s is None and nr["n_replicated"] >= 1:
        Xf, yf, _yvar_g, n_reps_g = aggregate_replicates(X, y, groups=trust.recipe_key)
        best_reproducible = float(yf.min() if _minimize else yf.max())
        sigma2 = nr["noise_var"]
        if nr["n_recipes"] >= 6 and np.isfinite(sigma2) and sigma2 > 0:
            replicate_aware = True
            per_point_var = float(sigma2) / np.maximum(n_reps_g, 1).astype(float)
            if use_frontier:
                from kalos.core.frontier import WarpedSparseGP

                s = WarpedSparseGP(
                    use_input_warp=True, use_output_warp=True, robust=True
                ).fit(Xf, yf, bounds, noise=per_point_var, seed=ANALYZE_SEED)
            else:
                s, _ = fit_surrogate_cached(
                    Xf,
                    yf,
                    bounds=bounds,
                    noise=per_point_var,
                    cat_dims=cat_dims,
                    check_conditioning=True,
                    restarts=proposal_restarts(len(yf), Xf.shape[1], proposal_fit_restarts),
                    restart_seed=ANALYZE_SEED,
                    cache=cache,
                    stats=cache_stats,
                )
            incumbent = best_reproducible
            X_fit, y_fit = Xf, yf

    progress("proposing", 0.8)
    if s is None and not replicate_aware:
        if use_frontier:
            from kalos.core.frontier import WarpedSparseGP

            s = WarpedSparseGP(
                use_input_warp=True, use_output_warp=True, robust=True
            ).fit(X, y, bounds, seed=ANALYZE_SEED)
        else:
            s, _ = fit_surrogate_cached(
                X,
                y,
                bounds=bounds,
                cat_dims=cat_dims,
                check_conditioning=True,
                restarts=proposal_restarts(len(y), X.shape[1], proposal_fit_restarts),
                restart_seed=ANALYZE_SEED,
                cache=cache,
                stats=cache_stats,
            )

    X_pending, n_pending_dropped = _encode_pending(
        prep.strain.pending(pending) if prep.strain.active else pending,
        prep.cont_feats, prep.kept_cats, prep.code_maps, X.shape[1],
        absent_zero=prep.absent_zero & set(map(str, prep.cont_feats)),
    )
    n_pending = 0 if X_pending is None else int(X_pending.shape[0])
    n_distinct_recipes = len(set(np.asarray(trust.recipe_key).tolist()))
    use_space_filling = (
        space_filling_small_n_setting()
        and trust.verdict.get("state") != "reliable"
        and n_distinct_recipes < 2 * X.shape[1]
    )
    cqa_sobol_fill_ins = 0
    multiobjective_info: dict[str, Any] | None = None
    if prep.setup_plan is not None and prep.setup_plan.refused:
        proposal = withheld_batch(prep.setup_plan, q=5, d=X.shape[1])
    elif prep.strain.refusal is not None:
        proposal = prep.strain.withheld_batch(q=5, d=X.shape[1])
    elif use_space_filling:
        from kalos.core.space_filling import propose_space_filling

        sf_bounds = prep.setup_plan.bounds if prep.setup_plan is not None else bounds
        sf_constraints = (
            prep.setup_plan.linear_constraints
            if prep.setup_plan is not None and prep.setup_plan.linear_constraints
            else None
        )
        try:
            proposal = propose_space_filling(
                sf_bounds,
                q=5,
                X_train=X,
                cat_dims=cat_dims,
                cat_cardinalities=cat_cardinalities,
                fixed_features=prep.strain.propose_kwargs().get("fixed_features"),
                inequality_constraints=sf_constraints,
                pending=X_pending,
                seed=ANALYZE_SEED,
            )
        except (RuntimeError, ValueError):
            if prep.setup_plan is not None and sf_constraints:
                prep.setup_plan._refuse(
                    "constraints_unsatisfiable",
                    "the optimizer could not find recipes that satisfy every linear constraint "
                    "inside the search range; proposals are withheld rather than dropping a constraint",
                    "loosen the linear constraints or widen the bounds",
                )
                prep.setup_plan.linear_constraints = []
                proposal = withheld_batch(prep.setup_plan, q=5, d=X.shape[1])
            else:
                raise
    elif use_frontier or batch_gp_used:
        from kalos.core.frontier import JointQLogNEI

        default_b = (
            prep.bounds_with_censored
            if censored_modeled > 0 and prep.bounds_with_censored is not None
            else bounds
        )
        f_bounds = prep.setup_plan.bounds if prep.setup_plan is not None else default_b
        f_constraints = (
            prep.setup_plan.linear_constraints
            if prep.setup_plan is not None and prep.setup_plan.linear_constraints
            else None
        )
        f_maximize = not (prep.setup_plan.minimize if prep.setup_plan is not None else _minimize)
        try:
            pts = JointQLogNEI(min_separation=NEAR_DUPLICATE_TOL).propose(
                s,
                f_bounds,
                q=5,
                X_train=X_fit,
                y_train=y_fit,
                pending=X_pending,
                fixed_features=prep.strain.propose_kwargs().get("fixed_features"),
                inequality_constraints=f_constraints,
                maximize=f_maximize,
                seed=ANALYZE_SEED,
            )
            if prep.setup_plan is not None and f_constraints and len(pts) == 0:
                raise ValueError("frontier optimizer found no feasible points under constraints")
            notice = (
                _fewer_notice(5, len(pts), NEAR_DUPLICATE_TOL)
                if len(pts) < 5
                else None
            )
            proposal = ProposalBatch(
                X=pts,
                requested=5,
                near_duplicates_replaced=0,
                min_separation=float(NEAR_DUPLICATE_TOL),
                notice=notice,
            )
        except (RuntimeError, ValueError):
            if prep.setup_plan is not None and f_constraints:
                prep.setup_plan._refuse(
                    "constraints_unsatisfiable",
                    "the optimizer could not find recipes that satisfy every linear constraint "
                    "inside the search range; proposals are withheld rather than dropping a constraint",
                    "loosen the linear constraints or widen the bounds",
                )
                prep.setup_plan.linear_constraints = []
                proposal = withheld_batch(prep.setup_plan, q=5, d=X.shape[1])
            else:
                raise
    elif (has_cqa_bo and soft_cqas and not hard_cqas) or (has_explicit_mo and not hard_cqas):
        from kalos.core.multiobjective import (
            MultiObjectiveSurrogate,
            propose_multiobjective,
        )

        mo_cols = [str(prep.target), *[str(c["column"]) for c in (soft_cqas or active_cqas)]]
        mo_max = [not _minimize] + [
            not (c.get("upper") is not None and c.get("lower") is None)
            for c in (soft_cqas or active_cqas)
        ]
        mo_series = [to_numbers(prep.df.loc[prep.keep_index, col]) for col in mo_cols[1:]]
        m_ok = np.ones(len(X), dtype=bool)
        for ser in mo_series:
            m_ok &= ser.notna().to_numpy()
        eff_bounds = prep.setup_plan.bounds if prep.setup_plan is not None else bounds
        eff_constraints = (
            prep.setup_plan.linear_constraints
            if prep.setup_plan is not None and prep.setup_plan.linear_constraints
            else None
        )
        eff_fixed = prep.strain.propose_kwargs().get("fixed_features")
        if int(m_ok.sum()) >= CONSTRAINT_MIN_ROWS:
            Y_mo = np.column_stack(
                [y[m_ok], *[ser.to_numpy(float)[m_ok] for ser in mo_series]]
            )
            mo_surr = MultiObjectiveSurrogate().fit(
                X[m_ok],
                Y_mo,
                bounds=bounds,
                cat_dims=cat_dims,
                maximize=mo_max,
                restarts=1,
                restart_seed=ANALYZE_SEED,
            )
            pts_mo = propose_multiobjective(
                mo_surr,
                eff_bounds,
                q=5,
                seed=ANALYZE_SEED,
                pending=X_pending,
                inequality_constraints=eff_constraints,
                fixed_features=eff_fixed,
                cat_dims=cat_dims,
                cat_cardinalities=cat_cardinalities,
            )
            notice_mo = (
                _fewer_notice(5, len(pts_mo), NEAR_DUPLICATE_TOL)
                if len(pts_mo) < 5
                else None
            )
            proposal = ProposalBatch(
                X=pts_mo,
                requested=5,
                near_duplicates_replaced=0,
                min_separation=float(NEAR_DUPLICATE_TOL),
                notice=notice_mo,
            )
            multiobjective_info = {
                "enabled": True,
                "objectives": mo_cols,
                "maximize": mo_max,
                "pareto_count": int(len(mo_surr.pareto()[0])),
                "fit_diagnostics": mo_surr.fit_diagnostics,
            }
        else:
            multiobjective_info = None
            proposal = _propose_with_setup(propose_batch, prep.setup_plan, dict(
                **prep.strain.propose_kwargs(),
                surrogate=s,
                bounds=bounds,
                q=5,
                cat_dims=cat_dims,
                cat_cardinalities=cat_cardinalities,
                pending=X_pending,
                seed=ANALYZE_SEED,
                feasibility_classifier=trust.feas_clf if trust.gated else None,
            ), d=X.shape[1])
    elif has_cqa_bo and hard_cqas:
        eff_bounds = prep.setup_plan.bounds if prep.setup_plan is not None else bounds
        eff_constraints = (
            prep.setup_plan.linear_constraints
            if prep.setup_plan is not None and prep.setup_plan.linear_constraints
            else None
        )
        eff_fixed = prep.strain.propose_kwargs().get("fixed_features")
        eff_maximize = not (prep.setup_plan.minimize if prep.setup_plan is not None else _minimize)
        eff_min_prob = _resolve_cqa_min_prob(setup)
        try:
            proposal, cqa_sobol_fill_ins = _propose_multi_cqa_batch(
                s,
                hard_cqas,
                eff_bounds,
                q=5,
                cat_dims=cat_dims,
                cat_cardinalities=cat_cardinalities,
                pending=X_pending,
                fixed_features=eff_fixed,
                linear_constraints=eff_constraints,
                feasibility_classifier=trust.feas_clf if trust.gated else None,
                maximize=eff_maximize,
                seed=ANALYZE_SEED,
                min_prob=eff_min_prob,
            )
        except (RuntimeError, ValueError):
            if prep.setup_plan is not None and eff_constraints:
                prep.setup_plan._refuse(
                    "constraints_unsatisfiable",
                    "the optimizer could not find recipes that satisfy every linear constraint "
                    "inside the search range; proposals are withheld rather than dropping a constraint",
                    "loosen the linear constraints or widen the bounds",
                )
                prep.setup_plan.linear_constraints = []
                proposal = withheld_batch(prep.setup_plan, q=5, d=X.shape[1])
            else:
                raise
        multiobjective_info = None
    else:
        multiobjective_info = None
        proposal = _propose_with_setup(propose_batch, prep.setup_plan, dict(
            **prep.strain.propose_kwargs(),
            surrogate=s,
            bounds=bounds,
            q=5,
            cat_dims=cat_dims,
            cat_cardinalities=cat_cardinalities,
            pending=X_pending,
            seed=ANALYZE_SEED,
            feasibility_classifier=trust.feas_clf if trust.gated else None,
            constraint_surrogate=trust.constraint_surrogate if trust.constraint_applied else None,
            constraint_floor=trust.constraint_floor_val if trust.constraint_applied else None,
        ), d=X.shape[1])
    if use_space_filling or (prep.setup_plan is not None and prep.setup_plan.refused) or (prep.strain.refusal is not None):
        multiobjective_info = None

    batch = proposal.X if prep.setup_plan is None else prep.setup_plan.post_check(proposal.X)
    _shown = [d for d in drivers.drivers if d["name"] not in prep.strain.held_covariates][:4]
    show = [d["name"] for d in _shown]
    show_idx = [d["_idx"] for d in _shown]
    for d in drivers.drivers:
        d.pop("_idx", None)
    p_mean, p_std = s.posterior(batch) if len(batch) else (np.empty(0), np.empty(0))
    if len(batch):
        p_std_obs, sigma_source = proposal_predictive_std(
            s, batch, p_std, float(nr["noise_var"]) if replicate_aware else None
        )
    else:
        p_std_obs = np.empty(0)
        sigma_source = (
            "latent_plus_assay_noise_floor" if replicate_aware else "surrogate_fitted_noise"
        )

    p_feasible_arr = (
        trust.feas_clf.predict_proba(batch)
        if trust.gated and len(batch)
        else np.full(len(batch), np.nan)
    )
    constraint_pred: tuple[str, np.ndarray, np.ndarray] | None = None
    if trust.constraint_applied and trust.constraint_surrogate is not None:
        c_mean, c_std = (
            trust.constraint_surrogate.posterior(batch)
            if len(batch)
            else (np.empty(0), np.empty(0))
        )
        assert trust.constraint_col is not None
        constraint_pred = (trust.constraint_col, c_mean, c_std)

    cqa_predictions: list[dict[str, Any]] = []
    for c_info in active_cqas:
        c_surr = c_info["surrogate"]
        c_col = str(c_info["column"])
        lo_c = c_info.get("lower")
        hi_c = c_info.get("upper")
        if len(batch):
            cm, cs = c_surr.posterior(batch)
            cm_arr = np.asarray(cm, dtype=float).reshape(-1)
            cs_arr = np.maximum(np.asarray(cs, dtype=float).reshape(-1), 1e-12)
            p_hi = ndtr((float(hi_c) - cm_arr) / cs_arr) if hi_c is not None else np.ones_like(cm_arr)
            p_lo = 1.0 - ndtr((float(lo_c) - cm_arr) / cs_arr) if lo_c is not None else np.ones_like(cm_arr)
            p_ok = np.clip(p_hi + p_lo - 1.0 if (lo_c is not None and hi_c is not None) else (p_hi if hi_c is not None else p_lo), 0.0, 1.0)
        else:
            cm_arr = np.empty(0, dtype=float)
            cs_arr = np.empty(0, dtype=float)
            p_ok = np.empty(0, dtype=float)
        cqa_predictions.append({
            "column": c_col,
            "lower": lo_c,
            "upper": hi_c,
            "hard": bool(c_info.get("hard", True)),
            "mean": cm_arr,
            "std": cs_arr,
            "p_feasible": p_ok,
        })

    return ProposalResult(
        nr=nr,
        het=het,
        best_single=best_single,
        best_reproducible=best_reproducible,
        replicate_aware=replicate_aware,
        incumbent=incumbent,
        X_fit=X_fit,
        y_fit=y_fit,
        surrogate=s,
        X_pending=X_pending,
        n_pending=n_pending,
        n_pending_dropped=n_pending_dropped,
        proposal=proposal,
        batch=batch,
        show=show,
        show_idx=show_idx,
        p_mean=p_mean,
        p_std=p_std,
        p_std_obs=p_std_obs,
        sigma_source=sigma_source,
        p_feasible_arr=p_feasible_arr,
        constraint_pred=constraint_pred,
        censored_modeled=censored_modeled,
        batch_gp_used=batch_gp_used,
        cqa_predictions=cqa_predictions,
        multiobjective_info=multiobjective_info,
        cache_stats=cache_stats,
        cqa_sobol_fill_ins=cqa_sobol_fill_ins,
    )
