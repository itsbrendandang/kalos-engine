"""One ask/tell interface over every optimiser in the comparison.

Contract (asserted in `tests/bench_suite/test_bench_suite_fairness.py`):

- an adapter is built from a `SearchSpace` (bounds + categorical structure + a-priori
  linear constraints), a seed and the evaluation budget. It never sees the objective
  or `f_star`;
- `tell(X, y)` receives observed values to MINIMISE; each adapter handles its own sign;
- `ask(q, pending)` returns exactly q rows inside the box, categorical dims as codes;
- the runner tells every adapter the same initial design before the first `ask`.

A method that cannot run raises `AdapterUnavailable` (missing package) or
`AdapterUnsupported` (the problem class is outside what the adapter implements).
Neither is ever replaced by another method: the runner records the status.

Failed evaluations are withheld from objective fitting. Adapters with a
`discard(X)` hook receive the locations of failed proposals.
"""
from __future__ import annotations

import importlib
import time
from typing import Any

import numpy as np
from scipy.stats import qmc

from .problems import Array, SearchSpace


class AdapterUnavailable(RuntimeError):
    """The package behind a method is not importable in this environment."""


class AdapterUnsupported(RuntimeError):
    """The method is installed but does not implement this problem class."""


class Optimizer:
    """Base ask/tell optimiser. Subclasses minimise."""

    name = "base"
    model_based = False
    supports_moo = False

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        if space.n_obj > 1 and not self.supports_moo:
            raise AdapterUnsupported(f"{self.name} has no multi-objective acquisition in this suite")
        self.space = space
        self.seed = int(seed)
        self.budget = int(budget)
        self.round = 0
        # Filled by adapters that can separate model fitting from acquisition optimisation.
        self.last_fit_s: float | None = None
        self.last_acq_s: float | None = None

    def tell(self, X: Array, y: Array) -> None:
        raise NotImplementedError

    def ask(self, q: int, pending: Array) -> Array:
        raise NotImplementedError

    # helpers -----------------------------------------------------------------
    def _snap(self, X: Array) -> Array:
        X = np.atleast_2d(np.asarray(X, float)).copy()
        X = np.clip(X, self.space.bounds[0], self.space.bounds[1])
        for j in self.space.cat_dims:
            X[:, j] = np.rint(X[:, j])
        return X


# ------------------------------------------------------------------ model-free designs
class _DesignOptimizer(Optimizer):
    """Model-free: ignores observations. Infeasible (a-priori constraint) draws are skipped."""

    supports_moo = True

    def tell(self, X: Array, y: Array) -> None:
        return None

    def _draw_unit(self, n: int) -> Array:
        raise NotImplementedError

    def ask(self, q: int, pending: Array) -> Array:
        self.round += 1
        rows: list[Array] = []
        for _ in range(1000):
            X = self.space.from_unit(self._draw_unit(q))
            rows.extend(X[self.space.feasible(X)])
            if len(rows) >= q:
                return np.asarray(rows[:q], float)
        raise RuntimeError(f"{self.name}: no feasible point after 1000 draws")


class RandomOptimizer(_DesignOptimizer):
    name = "random"

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        self.rng = np.random.default_rng([self.seed, 557])

    def _draw_unit(self, n: int) -> Array:
        return self.rng.random((n, self.space.dim))


class SobolOptimizer(_DesignOptimizer):
    """A scrambled Sobol sequence continued across asks (independent of the initial design)."""

    name = "sobol"

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        self.engine = qmc.Sobol(d=space.dim, scramble=True, seed=np.random.default_rng([self.seed, 558]))

    def _draw_unit(self, n: int) -> Array:
        return np.asarray(self.engine.random(n))


class LHSOptimizer(_DesignOptimizer):
    """One Latin hypercube of `budget` points, issued in order.

    With a-priori constraints the infeasible rows are skipped and a fresh hypercube is
    drawn when the first is exhausted, so stratification is then only approximate.
    """

    name = "lhs"

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        self.rng = np.random.default_rng([self.seed, 556])
        self.pool = np.empty((0, space.dim))

    def _draw_unit(self, n: int) -> Array:
        if len(self.pool) < n:
            fresh = qmc.LatinHypercube(d=self.space.dim, seed=self.rng).random(max(self.budget, n))
            self.pool = np.vstack([self.pool, fresh])
        out, self.pool = self.pool[:n], self.pool[n:]
        return out


# ------------------------------------------------------------------ data-holding base
class _DataOptimizer(Optimizer):
    model_based = True

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        self.X: list[Array] = []
        self.y: list[float] = []

    def tell(self, X: Array, y: Array) -> None:
        X = np.atleast_2d(np.asarray(X, float))
        # one value per row, or one row of `n_obj` values per row for multi-objective problems
        y = np.asarray(y, float).reshape(-1) if self.space.n_obj == 1 else np.asarray(y, float).reshape(len(X), -1)
        if len(X) != len(y) or not np.all(np.isfinite(y)):
            raise ValueError("tell() needs one finite y per row; the runner withholds failed evaluations")
        self.X.extend(list(X))
        self.y.extend(list(y))

    def _targets(self) -> list[str]:
        """Outcome column names: `y`, or `y0..` for multi-objective problems."""
        return ["y"] if self.space.n_obj == 1 else [f"y{j}" for j in range(self.space.n_obj)]

    def _target_columns(self, y: Array) -> dict[str, Array]:
        Y = np.asarray(y, float).reshape(-1, self.space.n_obj)
        return {t: Y[:, j] for j, t in enumerate(self._targets())}

    def _botorch_constraints(self) -> list[tuple[list[int], list[float], float]] | None:
        """a.x <= b rewritten as (-a).x >= -b, the BoTorch / kalos.core convention."""
        if not self.space.constraints:
            return None
        return [(list(c.indices), [-v for v in c.coefficients], -c.rhs) for c in self.space.constraints]


class _PendingOptimizer(_DataOptimizer):
    """Keep failed proposals pending for acquisition only, never as observations.

    These optimisers have no failure label. Pending points discourage revisits
    without assigning a penalty or learning a feasibility boundary.
    """

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        self._discarded = np.empty((0, space.dim))

    def discard(self, X: Array) -> None:
        self._discarded = np.vstack((self._discarded, X))

    def _with_discarded(self, pending: Array) -> Array:
        return np.vstack((pending, self._discarded)) if self._discarded.size else pending


class KalosBaselineOptimizer(_PendingOptimizer):
    """The existing production path, driven as `kalos/bench/vs_baselines.py::_KalosArm` drives it.

    Every ask refits `kalos.core.surrogate.Surrogate` on all data and calls
    `kalos.core.optimize.propose` (qLogNEI, defaults num_restarts=10, raw_samples=256).
    kalos.core maximises, so y is negated on the way in.
    """

    name = "kalos_baseline"

    def ask(self, q: int, pending: Array) -> Array:
        from kalos.core.optimize import propose
        from kalos.core.surrogate import Surrogate

        self.round += 1
        cat_dims = list(self.space.cat_dims) or None
        cards = list(self.space.cardinalities) or None
        t0 = time.perf_counter()
        s = Surrogate().fit(np.vstack(self.X), -np.asarray(self.y), bounds=self.space.bounds,
                            cat_dims=cat_dims)
        t1 = time.perf_counter()
        pending = self._with_discarded(pending)
        P = propose(s, self.space.bounds, q=q, cat_dims=cat_dims, cat_cardinalities=cards,
                    pending=pending if pending.size else None, seed=self.seed * 100 + self.round,
                    linear_constraints=self._botorch_constraints())
        self.last_fit_s, self.last_acq_s = t1 - t0, time.perf_counter() - t1
        P = np.asarray(P, float).reshape(-1, self.space.dim)
        if len(P) != q:
            raise RuntimeError(f"kalos.core.optimize.propose returned {len(P)} of {q} requested points")
        return self._snap(P)


class KalosCampaignOptimizer(_DataOptimizer):
    """The new public API `kalos.optimization.Campaign(strategy=...)`.

    Imported lazily. If the package (or `Campaign`) is missing the adapter raises
    `AdapterUnavailable` and the runner records the unit as "unavailable" - nothing is
    substituted. The campaign is built with `Objective.minimize("y")`, `seed=seed`,
    `noise=None` (unknown, inferred) and no strategy options: library defaults only.
    Continuous dims become `continuous=`, categorical dims `categorical=` with string
    levels, a-priori linear constraints `LinearConstraint(..., "<=")`. Failed
    evaluations are reported to the campaign as `failed=True` rows (the API supports it).
    A short batch (fewer rows than requested) is recorded as a failure of the unit.
    """

    strategy = "auto"

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        try:
            mod = importlib.import_module("kalos.optimization")
            campaign_cls, space_cls = mod.Campaign, mod.SearchSpace
            linear_cls = mod.LinearConstraint
        except Exception as e:
            raise AdapterUnavailable(f"kalos.optimization is not importable: {type(e).__name__}: {e}") from e
        self._names = [f"x{i}" for i in range(space.dim)]
        cont = {self._names[i]: (float(space.bounds[0, i]), float(space.bounds[1, i])) for i in space.cont_dims}
        cat = {self._names[i]: [f"L{k}" for k in range(card)]
               for i, card in zip(space.cat_dims, space.cardinalities, strict=True)}
        cons = [linear_cls({self._names[i]: float(v) for i, v in zip(c.indices, c.coefficients, strict=True)},
                           float(c.rhs), "<=") for c in space.constraints]
        self._campaign = campaign_cls(
            search_space=space_cls(continuous=cont or None, categorical=cat or None, constraints=cons or None),
            objective=self._objective(mod), strategy=self.strategy, seed=self.seed)

    def _objective(self, mod: Any) -> Any:
        return mod.Objective.minimize("y")

    def _rows(self, X: Array) -> list[dict[str, Any]]:
        return [{nm: (f"L{int(round(x[i]))}" if i in self.space.cat_dims else float(x[i]))
                 for i, nm in enumerate(self._names)} for x in np.atleast_2d(np.asarray(X, float))]

    def tell(self, X: Array, y: Array) -> None:
        super().tell(X, y)
        rows = self._rows(X)
        for t, col in self._target_columns(y).items():
            for r, v in zip(rows, col, strict=True):
                r[t] = float(v)
        self._campaign.add_observations(rows)

    def discard(self, X: Array) -> None:
        rows = self._rows(X)
        for r in rows:
            for t in self._targets():
                r[t] = float("nan")
            r["failed"] = True
        self._campaign.add_observations(rows)

    def ask(self, q: int, pending: Array) -> Array:
        self.round += 1
        rec = self._campaign.recommend(batch_size=q, pending=self._rows(pending) if pending.size else None)
        info = getattr(self._campaign, "last_recommendation_info", {}) or {}
        timings = info.get("timings") or {}
        self.last_fit_s = timings.get("fit_s")
        self.last_acq_s = None if "total_s" not in timings else timings["total_s"] - timings.get("fit_s", 0.0)
        self.last_strategy = (info.get("strategy") or {}).get("name") if isinstance(info.get("strategy"), dict) else None
        if len(rec) != q:
            raise RuntimeError(f"kalos.optimization Campaign returned {len(rec)} of {q} requested points: "
                               f"{info.get('short_batch_reason')}")
        out = np.empty((q, self.space.dim))
        for i, nm in enumerate(self._names):
            col = rec[nm]
            out[:, i] = [float(str(v)[1:]) for v in col] if i in self.space.cat_dims else col.to_numpy(float)
        return self._snap(out)


class KalosAutoOptimizer(KalosCampaignOptimizer):
    name, strategy = "kalos_auto", "auto"


class KalosTurboOptimizer(KalosCampaignOptimizer):
    name, strategy = "kalos_turbo", "turbo"


class KalosThompsonOptimizer(KalosCampaignOptimizer):
    name, strategy = "kalos_thompson", "thompson"


class KalosMaternOptimizer(KalosCampaignOptimizer):
    name, strategy = "kalos_matern", "qlognei_matern"


class KalosTurboMaternOptimizer(KalosCampaignOptimizer):
    name, strategy = "kalos_turbo_matern", "turbo_matern"


class KalosParetoOptimizer(KalosCampaignOptimizer):
    """`Campaign` with `MultiObjective([minimize y0, minimize y1, ...])`, no weights and no
    reference point given (the library's default reference-point rule), `strategy="auto"`:
    Sobol, then qLogNEHVI. Multi-objective problems only."""

    name, strategy = "kalos_pareto", "auto"
    supports_moo = True

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        if space.n_obj == 1:
            raise AdapterUnsupported(f"{self.name} is the multi-objective adapter")
        super().__init__(space, seed, budget)

    def _objective(self, mod: Any) -> Any:
        return mod.MultiObjective([mod.Objective.minimize(t) for t in self._targets()])


class KalosTurboMaternFit1Optimizer(KalosCampaignOptimizer):
    name, strategy = "kalos_turbo_matern_fit1", "turbo_matern_fit1"


class BotorchReferenceOptimizer(_PendingOptimizer):
    """Plain BoTorch: SingleTaskGP (Normalize + Standardize, library-default priors) +
    qLogNoisyExpectedImprovement, `optimize_acqf(num_restarts=10, raw_samples=512)` and no
    other options. With categorical dims: MixedSingleTaskGP + `optimize_acqf_mixed` over
    every level combination. The model is refit from scratch on every ask.
    """

    name = "botorch_reference"
    num_restarts, raw_samples = 10, 512

    def ask(self, q: int, pending: Array) -> Array:
        import itertools

        import torch
        from botorch.acquisition.logei import qLogNoisyExpectedImprovement
        from botorch.fit import fit_gpytorch_mll
        from botorch.models import MixedSingleTaskGP, SingleTaskGP
        from botorch.models.transforms import Normalize, Standardize
        from botorch.optim import optimize_acqf, optimize_acqf_mixed
        from gpytorch.mlls import ExactMarginalLogLikelihood

        self.round += 1
        torch.manual_seed(self.seed * 100 + self.round)
        d = self.space.dim
        X = torch.as_tensor(np.vstack(self.X), dtype=torch.double)
        Y = -torch.as_tensor(np.asarray(self.y), dtype=torch.double).unsqueeze(-1)
        bounds = torch.as_tensor(self.space.bounds, dtype=torch.double)
        cats = list(self.space.cat_dims)
        t0 = time.perf_counter()
        if cats:
            cont = list(self.space.cont_dims)
            model = MixedSingleTaskGP(X, Y, cat_dims=cats,
                                      input_transform=Normalize(d, indices=cont, bounds=bounds),
                                      outcome_transform=Standardize(1))
        else:
            model = SingleTaskGP(X, Y, input_transform=Normalize(d, bounds=bounds),
                                 outcome_transform=Standardize(1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(model.likelihood, model))
        t1 = time.perf_counter()
        pending = self._with_discarded(pending)
        Xp = torch.as_tensor(pending, dtype=torch.double) if pending.size else None
        acq = qLogNoisyExpectedImprovement(model, X_baseline=X, X_pending=Xp)
        ineq = None
        if self.space.constraints:
            ineq = [(torch.tensor(i), torch.tensor(c, dtype=torch.double), float(r))
                    for i, c, r in self._botorch_constraints() or []]
        if cats:
            combos = itertools.product(*[range(c) for c in self.space.cardinalities])
            ffl = [dict(zip(cats, map(float, combo), strict=True)) for combo in combos]
            cand, _ = optimize_acqf_mixed(acq, bounds=bounds, q=q, num_restarts=self.num_restarts,
                                          raw_samples=self.raw_samples, fixed_features_list=ffl,
                                          inequality_constraints=ineq)
        else:
            cand, _ = optimize_acqf(acq, bounds=bounds, q=q, num_restarts=self.num_restarts,
                                    raw_samples=self.raw_samples, inequality_constraints=ineq)
        self.last_fit_s, self.last_acq_s = t1 - t0, time.perf_counter() - t1
        return self._snap(cand.detach().numpy())


class _BaybeOptimizer(_PendingOptimizer):
    """BayBE `Campaign`; continuous dims as NumericalContinuousParameter, categorical
    dims as CategoricalParameter (BayBE's default encoding)."""

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        try:
            import baybe  # noqa: F401
        except Exception as e:
            raise AdapterUnavailable(f"baybe is not importable: {type(e).__name__}: {e}") from e
        from baybe import Campaign
        from baybe.constraints import ContinuousLinearConstraint
        from baybe.parameters import CategoricalParameter, NumericalContinuousParameter
        from baybe.searchspace import SearchSpace as BSpace
        from baybe.targets import NumericalTarget

        self._names = [f"x{i}" for i in range(space.dim)]
        params: list[Any] = []
        for i, nm in enumerate(self._names):
            if i in space.cat_dims:
                card = space.cardinalities[space.cat_dims.index(i)]
                params.append(CategoricalParameter(nm, values=[f"L{k}" for k in range(card)]))
            else:
                params.append(NumericalContinuousParameter(nm, bounds=(float(space.bounds[0, i]),
                                                                       float(space.bounds[1, i]))))
        cons = [ContinuousLinearConstraint(parameters=[self._names[i] for i in c.indices], operator="<=",
                                           coefficients=list(c.coefficients), rhs=c.rhs)
                for c in space.constraints]
        self._set_seed()
        self._campaign = Campaign(
            searchspace=BSpace.from_product(parameters=params, constraints=cons or None),
            objective=self._objective(NumericalTarget),
            **self._campaign_kwargs(),
        )

    def _campaign_kwargs(self) -> dict[str, Any]:
        return {}

    def _objective(self, target_cls: Any) -> Any:
        return target_cls("y", minimize=True).to_objective()

    def _set_seed(self) -> None:
        import torch
        from baybe.settings import active_settings

        active_settings.random_seed = self.seed * 100 + self.round
        torch.manual_seed(self.seed * 100 + self.round)

    def _frame(self, X: Array) -> Any:
        import pandas as pd

        cols: dict[str, Any] = {}
        for i, nm in enumerate(self._names):
            cols[nm] = [f"L{int(round(v))}" for v in X[:, i]] if i in self.space.cat_dims else X[:, i]
        return pd.DataFrame(cols)

    def tell(self, X: Array, y: Array) -> None:
        super().tell(X, y)
        df = self._frame(np.atleast_2d(np.asarray(X, float)))
        for t, col in self._target_columns(y).items():
            df[t] = col
        self._campaign.add_measurements(df, numerical_measurements_must_be_within_tolerance=False)

    def ask(self, q: int, pending: Array) -> Array:
        self.round += 1
        self._set_seed()
        pending = self._with_discarded(pending)
        rec = self._campaign.recommend(batch_size=q,
                                       pending_experiments=self._frame(pending) if pending.size else None)
        out = np.empty((len(rec), self.space.dim))
        for i, nm in enumerate(self._names):
            col = rec[nm]
            out[:, i] = [float(str(v)[1:]) for v in col] if i in self.space.cat_dims else col.to_numpy(float)
        if len(out) != q:
            raise RuntimeError(f"BayBE returned {len(out)} of {q} requested points")
        return self._snap(out)


class BaybeDefaultOptimizer(_BaybeOptimizer):
    """`baybe.Campaign` with no recommender argument: TwoPhaseMetaRecommender ->
    BotorchRecommender with BayBE's default surrogate and acquisition. Because the shared
    initial design is told before the first ask, the Bayesian phase is active from ask 1."""

    name = "baybe_default"


class BaybeParetoOptimizer(_BaybeOptimizer):
    """`baybe.Campaign` with `ParetoObjective` over the minimised targets and no recommender
    argument (BayBE's defaults). Multi-objective problems only."""

    name = "baybe_pareto"
    supports_moo = True

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        if space.n_obj == 1:
            raise AdapterUnsupported(f"{self.name} is the multi-objective adapter")
        super().__init__(space, seed, budget)

    def _objective(self, target_cls: Any) -> Any:
        from baybe.objectives import ParetoObjective

        return ParetoObjective(targets=[target_cls(t, minimize=True) for t in self._targets()])


class BaybeTunedOptimizer(_BaybeOptimizer):
    """A fixed, documented non-default BayBE configuration (NOT searched on any problem):
    qLogNoisyExpectedImprovement, BotorchRecommender(n_restarts=20, n_raw_samples=256,
    sequential_continuous=True), FPS initial recommender (unused here: the shared design
    is told first). See docs/benchmark_methodology.md, section "Tuning vs final evaluation"."""

    name = "baybe_tuned"

    def _campaign_kwargs(self) -> dict[str, Any]:
        from baybe.acquisition import qLogNEI
        from baybe.recommenders import (
            BotorchRecommender,
            FPSRecommender,
            RandomRecommender,
            TwoPhaseMetaRecommender,
        )

        # FPS needs a discrete candidate set; a purely continuous space falls back to random.
        hybrid = bool(self.space.cat_dims) and not self.space.cont_dims
        initial = FPSRecommender() if hybrid else RandomRecommender()
        rec = BotorchRecommender(acquisition_function=qLogNEI(), n_restarts=20, n_raw_samples=256,
                                 sequential_continuous=True)
        return {"recommender": TwoPhaseMetaRecommender(initial_recommender=initial, recommender=rec)}


class OptunaTPEOptimizer(_DataOptimizer):
    """Optuna `TPESampler(seed=seed)` with library defaults, direction=minimize.

    Told points that Optuna did not ask for (the shared initial design) enter as
    completed trials via `study.add_trial`. Pending points are Optuna's own running
    trials; the `pending` argument is ignored. A-priori linear constraints are NOT
    enforced (TPE has no hard-constraint support): violations are counted by the runner.
    """

    name = "optuna_tpe"

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        try:
            import optuna
        except Exception as e:
            raise AdapterUnavailable(f"optuna is not importable: {type(e).__name__}: {e}") from e
        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self._optuna = optuna
        self._study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=self.seed))
        self._dists: dict[str, Any] = {}
        for i in range(space.dim):
            if i in space.cat_dims:
                card = space.cardinalities[space.cat_dims.index(i)]
                self._dists[f"x{i}"] = optuna.distributions.CategoricalDistribution(list(range(card)))
            else:
                self._dists[f"x{i}"] = optuna.distributions.FloatDistribution(
                    float(space.bounds[0, i]), float(space.bounds[1, i]))
        self._open: list[tuple[Array, Any]] = []

    def _params(self, x: Array) -> dict[str, Any]:
        return {f"x{i}": (int(round(x[i])) if i in self.space.cat_dims else float(x[i]))
                for i in range(self.space.dim)}

    def tell(self, X: Array, y: Array) -> None:
        super().tell(X, y)
        X = np.atleast_2d(np.asarray(X, float))
        for x, v in zip(X, np.asarray(y, float).reshape(-1), strict=True):
            hit = next((k for k, (xo, _) in enumerate(self._open) if np.allclose(xo, x, atol=1e-12)), None)
            if hit is not None:
                _, trial = self._open.pop(hit)
                self._study.tell(trial, float(v))
            else:
                self._study.add_trial(self._optuna.trial.create_trial(
                    params=self._params(x), distributions=self._dists, value=float(v)))

    def ask(self, q: int, pending: Array) -> Array:
        self.round += 1
        out = np.empty((q, self.space.dim))
        for k in range(q):
            trial = self._study.ask(self._dists)
            out[k] = [float(trial.params[f"x{i}"]) for i in range(self.space.dim)]
            self._open.append((out[k].copy(), trial))
        return out

    def discard(self, X: Array) -> None:
        """Mark asked points whose evaluation failed as FAIL trials (TPE ignores them)."""
        for x in np.atleast_2d(np.asarray(X, float)):
            hit = next((k for k, (xo, _) in enumerate(self._open) if np.allclose(xo, x, atol=1e-12)), None)
            if hit is not None:
                _, trial = self._open.pop(hit)
                self._study.tell(trial, state=self._optuna.trial.TrialState.FAIL)


METHODS: dict[str, type[Optimizer]] = {c.name: c for c in (
    KalosBaselineOptimizer, KalosAutoOptimizer, KalosTurboOptimizer, KalosThompsonOptimizer,
    KalosMaternOptimizer, KalosTurboMaternOptimizer, KalosTurboMaternFit1Optimizer,
    KalosParetoOptimizer, BaybeParetoOptimizer,
    BaybeDefaultOptimizer, BaybeTunedOptimizer, BotorchReferenceOptimizer, OptunaTPEOptimizer,
    RandomOptimizer, SobolOptimizer, LHSOptimizer)}

MAIN_METHODS = ("kalos_baseline", "baybe_default", "botorch_reference", "optuna_tpe", "random", "sobol", "lhs")
KALOS2_METHODS = ("kalos_auto", "kalos_turbo", "kalos_thompson")
KALOS_MATERN_METHODS = ("kalos_matern", "kalos_turbo_matern")


def make_optimizer(method: str, space: SearchSpace, seed: int, budget: int) -> Optimizer:
    """Build an adapter. Raises KeyError for an unknown name, AdapterUnavailable /
    AdapterUnsupported when the method cannot run here; never substitutes another method."""
    try:
        cls = METHODS[method]
    except KeyError:
        raise KeyError(f"unknown method {method!r}; choose from {sorted(METHODS)}") from None
    return cls(space, seed, budget)
