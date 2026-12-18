"""`Campaign`: the public ask/tell loop.

    campaign = Campaign(search_space=space, objective=Objective.minimize("err"), seed=42)
    campaign.add_observations(data)
    recommendations = campaign.recommend(batch_size=4)
    report = campaign.evaluate()

Guarantees of `recommend`:
- every returned row is decoded, in bounds, and violates ZERO hard constraints
  (re-validated after rounding; an internal breach raises instead of returning);
- no row repeats an observed, failed or pending point;
- rows lost to rounding / constraints are replaced from a seeded feasible pool
  ranked by the strategy's own acquisition; if that is impossible the batch is
  SHORT and `last_recommendation_info["short_batch_reason"]` says why;
- a failed surrogate fit raises `RecommendationError` - never a random fallback.

Failed evaluations (objective NaN / None, or `failed=True`) are stored apart
from the objective data: they never enter the objective model as a value. They
are excluded from re-proposal, and once there are at least
`MIN_FAILURES_FOR_FEASIBILITY` of them (and as many successes) the qLogNEI /
TuRBO acquisitions are gated by a `kalos.core.feasibility` classifier.

Determinism: each call derives its seed from `(seed, number of stored rows,
number of pending rows)`, so the same campaign state gives the same
recommendation, and a saved-then-loaded campaign reproduces it.
"""
from __future__ import annotations

import json
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kalos.util.trust_vocabulary import (
    EXPLORATORY,
    INSUFFICIENT_EVIDENCE,
    REFUSED,
    RELIABLE,
)

from .objective import MultiObjective, Objective
from .pareto import default_reference_point, hypervolume, is_pareto_efficient
from .space import SearchSpace
from .strategies import (
    REPAIR_POOL,
    STRATEGIES,
    CampaignState,
    RecommendationError,
    Strategy,
    auto_initial_design_size,
    get_strategy,
    resolve_auto,
    turbo_initial_state,
    turbo_update,
)

SCHEMA_VERSION = 1
CV_MIN_GROUPS = 4
CV_LOO_MAX_GROUPS = 30
CV_FOLDS = 10
COVERAGE_LEVEL = 0.9
_Z90 = 1.6448536269514722

# Thresholds of the INTERNAL fallback reliability rule, used only when
# `kalos.reliability.assess_predictions` is not importable. Unvalidated defaults.
_FALLBACK_MIN_GROUPS = 8
_FALLBACK_MIN_COVERAGE = 0.8
_FALLBACK_MIN_SPEARMAN = 0.5


class _QLogNEHVI(Strategy):
    name = "qlognehvi"
    acquisition = "qLogNoisyExpectedHypervolumeImprovement (kalos.core.multiobjective)"
    surrogate_name = "kalos.core.multiobjective.MultiObjectiveSurrogate (one GP per objective)"
    _sur: Any = None  # the fitted multi-objective surrogate of this recommendation
    _ref: Any = None  # the caller's reference point in model units, or None for the core rule

    def score(self, state: CampaignState, X: np.ndarray, pending: np.ndarray) -> np.ndarray | None:
        """qLogNEHVI of each row as its own q = 1 candidate, given `pending`. Used only to
        rank the seeded feasible pool when an optimized candidate had to be dropped."""
        sur = self._sur
        if sur is None or sur.model is None:
            return None
        import torch
        from botorch.acquisition.multi_objective.logei import (
            qLogNoisyExpectedHypervolumeImprovement,
        )
        from botorch.sampling.normal import SobolQMCNormalSampler

        from .strategies import _eval_acq, _pending_t

        rp = np.asarray(sur.default_ref_point() if self._ref is None else self._ref, float).reshape(-1)
        signs = sur._signs if sur._signs is not None else np.ones(len(rp))
        acq = qLogNoisyExpectedHypervolumeImprovement(
            model=sur.model, ref_point=torch.as_tensor(rp * signs, dtype=torch.float64),
            X_baseline=sur._X, prune_baseline=True, X_pending=_pending_t(pending),
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=state.seed))
        return _eval_acq(acq, X)


@dataclass
class CampaignReport:
    """`Campaign.evaluate()` output. `metrics` are cross-validated predictive
    metrics of the surrogate on the campaign's own data, in MODEL units (after the
    objective transform); `reliability` is a decision dict
    `{state, reasons: [{code, message, metric, value, threshold}], metrics}`.
    The 90 % interval is a Gaussian predictive interval whose measured coverage is
    reported as `coverage_90` - it is not claimed to be calibrated."""

    metrics: dict[str, Any]
    reliability: dict[str, Any]
    n_observations: int
    n_failed: int
    best: Any
    objectives: list[str]
    strategy: str
    cv: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        if isinstance(self.best, pd.DataFrame):
            d["best"] = self.best.to_dict("records")
        return d


def _reason(code: str, message: str, metric: str | None = None, value: Any = None, threshold: Any = None) -> dict[str, Any]:
    return {"code": code, "message": message, "metric": metric, "value": value, "threshold": threshold}


def _fit_details(sur: Any, state: CampaignState) -> dict[str, Any]:
    """Read the effective kernel after fitting, including the mixed GP override."""
    model = sur.model
    # The Pareto model list uses the same covariance family for each objective.
    gp = model.models[0] if hasattr(model, "models") else model
    covariance = type(gp.covar_module).__name__
    kernel = getattr(sur, "kernel", covariance)
    return {
        "surrogate": f"{type(sur).__module__}.{type(sur).__name__} ({type(gp).__name__}, kernel={kernel!r})",
        "kernel": kernel, "kernel_class": covariance,
        "restarts": sur.fit_diagnostics.get("restarts", state.fit_restarts),
    }


class Campaign:
    """An optimisation campaign over a `SearchSpace`.

    `objective`: an `Objective` or a `MultiObjective`.
    `strategy`: `"auto"` or a registered strategy name (`kalos.optimization.STRATEGIES`).
    `seed`: integer for reproducible recommendations (None = fresh entropy).
    `noise`: observation-noise VARIANCE in model units; None = unknown (inferred,
    data treated as noisy), 0.0 = declared noiseless.
    `strategy_options`: keyword options for the strategy (e.g. `{"beta": 4.0}` for `ucb`).
    """

    def __init__(
        self,
        search_space: SearchSpace,
        objective: Objective | MultiObjective,
        strategy: str = "auto",
        seed: int | None = None,
        noise: float | None = None,
        strategy_options: Mapping[str, Any] | None = None,
    ) -> None:
        if not isinstance(search_space, SearchSpace):
            raise ValueError("search_space must be a kalos.optimization.SearchSpace")
        if not isinstance(objective, (Objective, MultiObjective)):
            raise ValueError("objective must be an Objective or a MultiObjective")
        allowed = ["auto", *sorted(STRATEGIES)] + (["qlognehvi"] if self._is_pareto(objective) else [])
        if strategy not in allowed:
            raise ValueError(f"unknown strategy {strategy!r}; available: {allowed}")
        if noise is not None and (not math.isfinite(float(noise)) or float(noise) < 0):
            raise ValueError(f"noise must be None or a finite non-negative variance, got {noise!r}")
        clash = sorted(set(self._objective_names(objective)) & set(search_space.all_names))
        if clash:
            raise ValueError(f"objective name(s) {clash} are also parameter names; rename one of them")
        self.search_space = search_space
        self.objective = objective
        self.strategy = strategy
        self.strategy_options = dict(strategy_options or {})
        self.seed = None if seed is None else int(seed)
        self._base_seed = (
            int(np.random.SeedSequence().generate_state(1)[0]) if seed is None else int(seed)
        )
        self.noise = None if noise is None else float(noise)
        d, m = search_space.dim, len(self.objective_names)
        self._X = np.empty((0, d))
        self._Y = np.empty((0, m))
        self._failed = np.empty(0, dtype=bool)
        self._turbo: dict[str, Any] = turbo_initial_state()
        self._n_rounds = 0
        self.last_recommendation_info: dict[str, Any] = {}
        self._last_fit: tuple[str, int] | None = None

    # ------------------------------------------------------------------ basics
    @staticmethod
    def _is_pareto(objective: Any) -> bool:
        return isinstance(objective, MultiObjective) and objective.weights is None

    @staticmethod
    def _objective_names(objective: Objective | MultiObjective) -> list[str]:
        return objective.names if isinstance(objective, MultiObjective) else [objective.name]

    @property
    def objective_names(self) -> list[str]:
        return self._objective_names(self.objective)

    @property
    def n_observations(self) -> int:
        """Successful (measured) evaluations."""
        return int((~self._failed).sum())

    @property
    def n_failed(self) -> int:
        return int(self._failed.sum())

    @property
    def observations(self) -> pd.DataFrame:
        """All stored rows: parameters, objective column(s) (NaN when failed), `failed`."""
        df = self.search_space.decode(self._X)
        for i, n in enumerate(self.objective_names):
            df[n] = self._Y[:, i]
        df["failed"] = self._failed
        return df

    def _model_target(self) -> tuple[np.ndarray, bool]:
        """(y_model, maximize) of the successful rows for the single-surrogate path."""
        Y = self._Y[~self._failed]
        if isinstance(self.objective, MultiObjective):
            if self.objective.weights is None or len(Y) == 0:
                return np.zeros(len(Y)), True
            return self.objective.scalarize(Y), True
        return self.objective.model_values(Y[:, 0]), self.objective.maximize_model

    # ------------------------------------------------------------ observations
    def add_observations(self, data: Any) -> dict[str, int]:
        """Add measured rows. `data`: DataFrame or list of dicts with one column
        per parameter plus the objective column(s), and optionally `failed`.

        - a row whose objective is NaN / None or whose `failed` is truthy is
          stored as a FAILED evaluation (never as an objective value);
        - duplicated inputs are kept as replicates;
        - an infinite objective, an out-of-bounds value or an unknown level raises
          `ValueError` naming the row, the parameter and the value;
        - an inactive conditional parameter is stored at its canonical value.

        Returns `{"added": n_success, "failed": n_failed}`."""
        space = self.search_space
        frame = space._frame(data)
        if len(frame) == 0:
            return {"added": 0, "failed": 0}
        missing = [n for n in self.objective_names if n not in frame.columns]
        if missing:
            raise ValueError(
                f"missing objective column(s) {missing}; the data must contain {self.objective_names} "
                "(use NaN or failed=True for a failed evaluation)"
            )
        X = space.snap(space.encode(frame))
        Y = np.empty((len(frame), len(self.objective_names)))
        for i, n in enumerate(self.objective_names):
            col = pd.to_numeric(frame[n], errors="coerce").to_numpy(dtype=float)
            raw = frame[n].tolist()
            for r, (v, c) in enumerate(zip(raw, col)):
                if math.isnan(c) and v is not None and not (isinstance(v, float) and math.isnan(v)) and not pd.isna(v):
                    raise ValueError(
                        f"row {r}: objective {n!r} is {v!r}, which is not a number; use NaN or "
                        "failed=True for a failed evaluation"
                    )
                if math.isinf(c):
                    raise ValueError(
                        f"row {r}: objective {n!r} is {v!r}; infinite values are rejected. Record a "
                        "crashed or unmeasurable run as failed=True (or NaN), not as inf."
                    )
            Y[:, i] = col
        failed = np.isnan(Y).any(axis=1)
        if "failed" in frame.columns:
            failed |= frame["failed"].fillna(False).astype(bool).to_numpy()
        Y[failed] = np.nan
        ok = ~failed
        if ok.any():  # surface transform errors (e.g. log of a non-positive value) now
            if isinstance(self.objective, MultiObjective):
                self.objective.internal(Y[ok])
            else:
                self.objective.model_values(Y[ok, 0])
        prev = self._best_internal()
        self._X = np.vstack([self._X, X])
        self._Y = np.vstack([self._Y, Y])
        self._failed = np.r_[self._failed, failed]
        self._n_rounds += 1
        self._last_fit = None
        new = self._best_internal()
        if prev is not None and new is not None:
            improved = new > prev + 1e-3 * abs(prev)
            self._turbo = turbo_update(self._turbo, bool(improved), space.dim)
        return {"added": int(ok.sum()), "failed": int(failed.sum())}

    def _best_internal(self) -> float | None:
        if self.n_observations == 0 or self._is_pareto(self.objective):
            return None
        y, mx = self._model_target()
        return float((y if mx else -y).max())

    def best(self) -> Any:
        """Single objective (or scalarised): dict of the best observed row
        (parameters + objective value(s)). Pareto multi-objective: DataFrame of
        the non-dominated observed rows. None before any successful observation."""
        if self.n_observations == 0:
            return None
        obs = self.observations[~self._failed].drop(columns="failed").reset_index(drop=True)
        if self._is_pareto(self.objective):
            assert isinstance(self.objective, MultiObjective)
            Z = self.objective.internal(self._Y[~self._failed])
            return obs[is_pareto_efficient(Z, ["maximize"] * Z.shape[1])].reset_index(drop=True)
        y, mx = self._model_target()
        return obs.iloc[int(np.argmax(y if mx else -y))].to_dict()

    # --------------------------------------------------------------- recommend
    def _local_seed(self, n_pending: int) -> int:
        ss = np.random.SeedSequence([self._base_seed, len(self._X), int(n_pending)])
        return int(ss.generate_state(1)[0] % (2**31 - 1))

    def _state(self, pending: np.ndarray) -> CampaignState:
        y, mx = self._model_target()
        return CampaignState(
            space=self.search_space, X=self._X[~self._failed], y_model=y, maximize=mx,
            noise=self.noise, X_failed=self._X[self._failed], pending=pending,
            seed=self._local_seed(len(pending)), turbo=dict(self._turbo),
        )

    def _strategy(self, state: CampaignState) -> Strategy:
        """Resolve auto on the full campaign, never on individual CV splits."""
        name, why = self.strategy, "chosen explicitly by the caller"
        if self._is_pareto(self.objective):
            if name == "auto":
                n0 = auto_initial_design_size(state.space.dim)
                name = "sobol" if state.n < n0 else "qlognehvi"
                why = (f"auto: {state.n} successful observations {'<' if state.n < n0 else '>='} "
                       f"min(max(2*d, 5), 20) = {n0} (default rule; no multi-objective benchmark was run for it)")
            if name not in ("sobol", "lhs", "random", "qlognehvi"):
                raise RecommendationError(
                    f"strategy {name!r} is single-objective; a Pareto MultiObjective campaign supports "
                    "'auto', 'qlognehvi', 'sobol', 'lhs', 'random'. Pass MultiObjective(weights=[...]) to "
                    "scalarise and use single-objective strategies.", "incompatible_strategy")
            strat = _QLogNEHVI() if name == "qlognehvi" else get_strategy(name)
        else:
            if name == "auto":
                name, why = resolve_auto(state)
            strat = get_strategy(name, **self.strategy_options)
        strat.why = why
        strat.configure_fit(state)
        return strat

    def recommend(self, batch_size: int = 1, pending: Any = None) -> pd.DataFrame:
        """Up to `batch_size` new experiments as a decoded DataFrame (parameter
        columns, fixed parameters included). `pending`: rows already running but
        not measured (DataFrame / list of dicts); they are never re-proposed and
        the noise-aware acquisitions integrate over their unknown outcomes.

        Details of the call are in `last_recommendation_info` (strategy
        `describe()`, seed, timings, repairs, `short_batch_reason`)."""
        q = int(batch_size)
        if q < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size!r}")
        space = self.search_space
        pend = np.empty((0, space.dim))
        if pending is not None and len(pending):
            pend = space.snap(space.encode(pending))
        t0 = time.perf_counter()
        state = self._state(pend)
        strat = self._strategy(state)
        if isinstance(strat, _QLogNEHVI):
            X_raw = self._propose_pareto(state, strat, q)
        else:
            if strat.model_based:
                strat.check(state, q)
            X_raw = strat.propose(state, q, pend)
        t1 = time.perf_counter()
        X, counts, reason = self._finalize(state, strat, X_raw, q)
        out = space.decode(X)
        if len(out) and not bool(space.is_feasible(out).mask.all()):  # invariant, never expected
            raise RecommendationError(
                "internal error: a recommendation failed constraint re-validation; nothing is returned",
                "validation_failed")
        description = strat.describe()
        sur = strat._sur if isinstance(strat, _QLogNEHVI) else state._surrogate
        if sur is not None:
            description.update(_fit_details(sur, state))
        self._last_fit = (strat.name, state.seed) if sur is not None else None
        self.last_recommendation_info = {
            "strategy": description,
            "seed": state.seed,
            "requested": q,
            "returned": int(len(out)),
            **counts,
            "short_batch_reason": reason,
            "notes": list(state.notes),
            "timings": {"fit_s": state.timings.get("fit_s", 0.0), "propose_s": t1 - t0,
                        "finalize_s": time.perf_counter() - t1, "total_s": time.perf_counter() - t0},
        }
        return out

    def _finalize(
        self, state: CampaignState, strat: Strategy, X_raw: np.ndarray, q: int
    ) -> tuple[np.ndarray, dict[str, int], str | None]:
        """Snap, validate, de-duplicate, repair. See the module docstring."""
        space = state.space
        X = space.snap(X_raw) if len(X_raw) else np.empty((0, space.dim))
        feas = space.feasible_encoded(X)
        accepted = np.empty((0, space.dim))
        n_infeasible = n_duplicate = n_repaired = 0
        for i in range(len(X)):
            if len(accepted) >= q:
                break
            row = X[i:i + 1]
            if not feas[i]:
                n_infeasible += 1
            elif not space.distinct_from(row, np.vstack([state.exclude, accepted]))[0]:
                n_duplicate += 1
            else:
                accepted = np.vstack([accepted, row])
        pool_size: int | None = None
        unrankable = False
        if len(accepted) < q and strat.model_based:
            lo, hi = strat.pool_box(state)
            pool = space.sample_encoded(REPAIR_POOL, "sobol", state.seed + 1, lower=lo, upper=hi,
                                        exclude=np.vstack([state.exclude, accepted]))
            pool_size = int(len(pool))
            while len(accepted) < q and len(pool):
                scores = strat.score(state, pool, np.vstack([state.pending, accepted]))
                if scores is None:
                    unrankable = True
                    break
                scores = np.where(np.isfinite(scores), scores, -np.inf)
                if not np.isfinite(scores).any():
                    # no finite score: argmax would return the first pool point, an arbitrary pick
                    unrankable = True
                    break
                k = int(np.argmax(scores))
                accepted = np.vstack([accepted, pool[k:k + 1]])
                pool = pool[space.distinct_from(pool, pool[k:k + 1])]
                n_repaired += 1
        counts = {"dropped_infeasible_after_rounding": n_infeasible, "dropped_duplicates": n_duplicate,
                  "repaired_from_feasible_pool": n_repaired}
        reason: str | None = None
        if len(accepted) < q:
            parts = [f"only {len(accepted)} of {q} requested points could be returned"]
            if n_infeasible:
                parts.append(f"{n_infeasible} candidate(s) violated a hard constraint after rounding")
            if n_duplicate:
                parts.append(f"{n_duplicate} candidate(s) repeated an observed, pending or already-selected point")
            if pool_size is not None:
                parts.append(f"the seeded feasible repair pool held {pool_size} distinct candidate(s)"
                             + (f", which strategy {strat.name!r} does not rank" if unrankable else ""))
            else:
                parts.append("the design could not find more distinct feasible points (the feasible "
                             "region or the discrete space is exhausted or very small)")
            reason = "; ".join(parts) + ". No infeasible or random point was added."
        return accepted, counts, reason

    def _pareto_targets(self) -> tuple[np.ndarray, list[bool]]:
        assert isinstance(self.objective, MultiObjective)
        objectives = self.objective.objectives
        Y = self._Y[~self._failed]
        return (np.column_stack([o.model_values(Y[:, i]) for i, o in enumerate(objectives)]),
                [o.maximize_model for o in objectives])

    def _propose_pareto(self, state: CampaignState, strat: _QLogNEHVI, q: int) -> np.ndarray:
        assert isinstance(self.objective, MultiObjective)
        space, mo = self.search_space, self.objective
        if state.n < 2:
            raise RecommendationError(
                f"qlognehvi needs at least 2 successful observations, the campaign has {state.n}; "
                "use strategy='sobol' (or 'auto') first", "insufficient_data")
        from kalos.core.multiobjective import propose_multiobjective

        Ym, maximize = self._pareto_targets()
        ref = None
        if mo.reference_point is not None:
            ref = np.array([float(o.model_values([r])[0]) for o, r in zip(mo.objectives, mo.reference_point)])
        lin, _ = space.linear_inequalities_for_optimizer()
        t0 = time.perf_counter()
        try:
            sur = state.fit_model(state.X, Ym, maximize=maximize)
            state.timings["fit_s"] = time.perf_counter() - t0
            strat._sur, strat._ref = sur, ref
            X = propose_multiobjective(
                sur, space.bounds, ref, q, seed=state.seed,
                pending=state.pending if len(state.pending) else None,
                inequality_constraints=lin or None, cat_dims=space.cat_dims or None,
                cat_cardinalities=space.cat_cardinalities or None)
        except Exception as exc:
            raise RecommendationError(
                f"the multi-objective surrogate / qLogNEHVI step failed ({type(exc).__name__}: {exc}); "
                "no recommendation is returned and nothing falls back to random search",
                "surrogate_fit_failed") from exc
        return np.asarray(X, float)

    # ---------------------------------------------------------------- evaluate
    def _cv(
        self, state: CampaignState, strat: Strategy, y: np.ndarray, maximize: list[bool] | None = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray] | None, dict[str, Any], dict[str, Any] | None]:
        """Held-out means and predictive SDs for a new measurement. Replicates share a fold."""
        X = state.X
        _, groups = np.unique(np.round(X, 12), axis=0, return_inverse=True)
        groups = np.asarray(groups).reshape(-1)
        g = int(groups.max()) + 1 if len(groups) else 0
        info: dict[str, Any] = {"n": int(len(y)), "n_groups": g, "coverage_level": COVERAGE_LEVEL,
                                "units": "model units (after the objective transform)"}
        info["strategy"] = strat.name
        if g < CV_MIN_GROUPS:
            info["method"] = "not run"
            return None, info, None
        if g <= CV_LOO_MAX_GROUPS:
            fold_of = np.arange(g)
            info["method"] = "leave-one-group-out (replicates grouped)"
        else:
            fold_of = np.random.default_rng(self._base_seed).permutation(g) % CV_FOLDS
            info["method"] = f"{CV_FOLDS}-fold grouped (replicates grouped, seeded)"
        mean = np.full(y.shape, np.nan)
        std = np.full(y.shape, np.nan)
        for f in np.unique(fold_of):
            te = np.isin(groups, np.where(fold_of == f)[0])
            try:
                sur = state.fit_model(X[~te], y[~te], maximize=maximize)
                info.update(_fit_details(sur, state))
                mean[te], std[te] = sur.posterior(X[te], observation_noise=True)
            except Exception as exc:
                return None, info, _reason(
                    "surrogate_fit_failed",
                    f"the surrogate could not be fit in a CV fold ({type(exc).__name__}: {exc})")
        return (mean, std), info, None

    def _score_cv(
        self, y: np.ndarray, predictions: tuple[np.ndarray, np.ndarray] | None,
        info: dict[str, Any], refusal: dict[str, Any] | None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        if predictions is None:
            return {}, self._reliability({}, info, refusal)
        mean, std = predictions
        from scipy.stats import spearmanr

        resid = y - mean
        rho = float("nan")
        if np.ptp(y) > 0 and np.ptp(mean) > 0:
            rho = float(spearmanr(mean, y).statistic)
        metrics = {
            "rmse": float(np.sqrt(np.mean(resid**2))),
            "spearman": None if math.isnan(rho) else rho,
            "coverage_90": float(np.mean(np.abs(resid) <= _Z90 * std)),
            "mean_interval_width_90": float(np.mean(2 * _Z90 * std)),
            "nlpd": float(np.mean(0.5 * np.log(2 * np.pi * std**2) + resid**2 / (2 * std**2))),
            "n": int(len(y)),
            "n_groups": info["n_groups"],
        }
        return metrics, self._reliability(metrics, info, None, (y, mean, std))

    def _reliability(
        self, metrics: dict[str, Any], info: dict[str, Any], refusal: dict[str, Any] | None,
        arrays: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None,
    ) -> dict[str, Any]:
        if refusal is not None:
            return {"state": REFUSED, "reasons": [refusal], "metrics": metrics, "source": "kalos.optimization"}
        if not metrics:
            return {"state": INSUFFICIENT_EVIDENCE, "metrics": metrics, "source": "kalos.optimization",
                    "reasons": [_reason("too_few_observations",
                                        f"cross-validation needs at least {CV_MIN_GROUPS} distinct observed "
                                        "points; add observations", "n_groups", info["n_groups"], CV_MIN_GROUPS)]}
        assess_predictions: Any = None
        try:
            from kalos.reliability import assess_predictions as _assess

            assess_predictions = _assess
        except ImportError:
            pass
        if assess_predictions is not None and arrays is not None:
            y, mean, std = arrays
            dec = assess_predictions(y, mean, std, coverage=COVERAGE_LEVEL, n_groups=info["n_groups"]).to_dict()
            dec.setdefault("state", EXPLORATORY)
            dec.setdefault("reasons", [])
            dec.setdefault("metrics", metrics)
            dec["source"] = "kalos.reliability.assess_predictions"
            return dec
        # ---- INTERNAL FALLBACK RULE (kalos.reliability not available) -----------
        # Unvalidated default thresholds; superseded by kalos.reliability when present.
        reasons: list[dict[str, Any]] = []
        state = RELIABLE
        if metrics["n_groups"] < _FALLBACK_MIN_GROUPS:
            state = INSUFFICIENT_EVIDENCE
            reasons.append(_reason("too_few_groups", "too few distinct observed points to judge the surrogate",
                                   "n_groups", metrics["n_groups"], _FALLBACK_MIN_GROUPS))
        elif metrics["spearman"] is None:
            state = INSUFFICIENT_EVIDENCE
            reasons.append(_reason("constant_objective", "the objective (or the prediction) is constant, so "
                                   "ranking skill cannot be measured", "spearman", None, _FALLBACK_MIN_SPEARMAN))
        else:
            if metrics["coverage_90"] < _FALLBACK_MIN_COVERAGE:
                state = EXPLORATORY
                reasons.append(_reason("under_coverage", "the 90 % predictive interval covers too few held-out "
                                       "observations", "coverage_90", metrics["coverage_90"], _FALLBACK_MIN_COVERAGE))
            if metrics["spearman"] < _FALLBACK_MIN_SPEARMAN:
                state = EXPLORATORY
                reasons.append(_reason("weak_ranking", "held-out rank correlation is weak", "spearman",
                                       metrics["spearman"], _FALLBACK_MIN_SPEARMAN))
        return {"state": state, "reasons": reasons, "metrics": metrics,
                "source": "kalos.optimization internal fallback rule (unvalidated default thresholds)"}

    def evaluate(self) -> CampaignReport:
        """Cross-validate the surrogate on the campaign's successful observations
        and return a `CampaignReport`. Every metric is computed from the stored
        data; with too little data the report says `insufficient_evidence`
        instead of printing numbers. Pareto campaigns report per-objective
        metrics keyed by objective name plus the observed hypervolume (default
        reference point unless one was given)."""
        ok = ~self._failed
        state = self._state(np.empty((0, self.search_space.dim)))
        # A pending batch changes the restart seed. Reuse it until observations change.
        strat = self._strategy(state)
        if self._last_fit is not None and self._last_fit[0] == strat.name:
            state.seed = self._last_fit[1]
        if self._is_pareto(self.objective):
            assert isinstance(self.objective, MultiObjective)
            mo = self.objective
            metrics: dict[str, Any] = {}
            rels: dict[str, Any] = {}
            Y, maximize = self._pareto_targets()
            predictions, cv, refusal = self._cv(state, strat, Y, maximize)
            for i, o in enumerate(mo.objectives):
                column = None if predictions is None else (predictions[0][:, i], predictions[1][:, i])
                metrics[o.name], rels[o.name] = self._score_cv(Y[:, i], column, cv, refusal)
            order = [REFUSED, INSUFFICIENT_EVIDENCE, EXPLORATORY, RELIABLE]
            worst = min((r["state"] for r in rels.values()), key=order.index)
            reliability = {"state": worst, "metrics": metrics, "per_objective": rels,
                           "reasons": [dict(r, objective=n) for n, rel in rels.items() for r in rel["reasons"]]}
            if state.n:
                Z = mo.internal(self._Y[ok])
                dirs = ["maximize"] * Z.shape[1]
                if mo.reference_point is not None:
                    ref = np.array([float(o.internal([r])[0]) for o, r in zip(mo.objectives, mo.reference_point)])
                    rule = "user reference point"
                else:
                    ref = default_reference_point(Z, dirs)
                    rule = "default: worst observed - 10% of observed span (data-dependent)"
                try:
                    metrics["hypervolume"] = {"value": hypervolume(Z, [float(v) for v in ref], dirs), "reference_rule": rule,
                                              "space": "larger-is-better model units"}
                except ValueError as exc:
                    metrics["hypervolume"] = {"value": None, "reason": str(exc)}
        else:
            predictions, cv, refusal = self._cv(state, strat, state.y_model)
            metrics, reliability = self._score_cv(state.y_model, predictions, cv, refusal)
        return CampaignReport(
            metrics=metrics, reliability=reliability, n_observations=self.n_observations,
            n_failed=self.n_failed, best=self.best(), objectives=self.objective_names,
            strategy=self.strategy, cv=cv,
        )

    # ------------------------------------------------------------ serialisation
    def to_dict(self) -> dict[str, Any]:
        obj = self.objective
        return {
            "schema_version": SCHEMA_VERSION,
            "kind": "kalos.optimization.Campaign",
            "search_space": self.search_space.to_dict(),
            "objective": ({"type": "multi", **obj.to_dict()} if isinstance(obj, MultiObjective)
                          else {"type": "single", **obj.to_dict()}),
            "strategy": self.strategy,
            "strategy_options": dict(self.strategy_options),
            "seed": self.seed,
            "base_seed": self._base_seed,
            "noise": self.noise,
            "observations": {
                "X": self._X.tolist(),
                "Y": [[None if math.isnan(v) else v for v in row] for row in self._Y.tolist()],
                "failed": [bool(v) for v in self._failed],
            },
            "turbo": dict(self._turbo),
            "n_rounds": self._n_rounds,
        }

    @classmethod
    def from_dict(cls, d: Mapping[str, Any], callables: Mapping[str, Callable[..., Any]] | None = None) -> Campaign:
        """Rebuild a campaign. `callables={constraint_name: fn}` re-supplies
        callable-backed constraints, which JSON cannot store."""
        version = d.get("schema_version")
        if version != SCHEMA_VERSION:
            raise ValueError(
                f"unsupported campaign schema_version {version!r}; this build reads version {SCHEMA_VERSION}")
        o = dict(d["objective"])
        kind = o.pop("type", "single")
        objective: Objective | MultiObjective = (
            MultiObjective.from_dict(o) if kind == "multi" else Objective.from_dict(o))
        c = cls(SearchSpace.from_dict(d["search_space"], callables), objective, d.get("strategy", "auto"),
                d.get("seed"), d.get("noise"), d.get("strategy_options"))
        c._base_seed = int(d.get("base_seed", c._base_seed))
        obs = d.get("observations", {})
        dim, m = c.search_space.dim, len(c.objective_names)
        c._X = np.asarray(obs.get("X", []), dtype=float).reshape(-1, dim)
        c._Y = np.array([[np.nan if v is None else float(v) for v in row] for row in obs.get("Y", [])],
                        dtype=float).reshape(-1, m)
        c._failed = np.asarray(obs.get("failed", []), dtype=bool).reshape(-1)
        if not (len(c._X) == len(c._Y) == len(c._failed)):
            raise ValueError("corrupt campaign file: observations X / Y / failed have different lengths")
        c._turbo = dict(turbo_initial_state(), **d.get("turbo", {}))
        c._n_rounds = int(d.get("n_rounds", 0))
        return c

    def save(self, path: str | Path) -> None:
        """Write the campaign as JSON (schema_version, space, objective, data, TuRBO state)."""
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path, callables: Mapping[str, Callable[..., Any]] | None = None) -> Campaign:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")), callables)

    def __repr__(self) -> str:
        return (f"Campaign(objectives={self.objective_names}, strategy={self.strategy!r}, "
                f"n_observations={self.n_observations}, n_failed={self.n_failed})")
