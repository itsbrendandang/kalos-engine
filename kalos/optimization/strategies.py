"""Recommendation strategies and their registry.

A strategy turns a `CampaignState` into raw encoded candidates
(`propose(state, batch_size, pending) -> X`) and describes itself
(`describe() -> dict`). The `Campaign` snaps, validates and de-duplicates what a
strategy returns, and repairs dropped rows from a seeded FEASIBLE pool ranked by
the strategy's own acquisition (`score`); a strategy with no `score` and no
design semantics yields a short batch with a reason instead - there is no random
fill anywhere.

Strategies:
- `sobol`, `lhs`, `random`: model-free designs (rejection-sampled under constraints).
- `qlognei`: the BASELINE - `kalos.core.surrogate.Surrogate` + `kalos.core.optimize.propose_batch`
  (q-batch Log Noisy EI), called with the core defaults so it reproduces core output.
- `turbo`: TuRBO-1 style trust region around the incumbent; qLogNEI inside the box.
- `thompson`: joint posterior samples over a seeded Sobol candidate set.
- `ucb`: qUCB with a stated `beta`.
- `logei`: analytic LogEI, q = 1, noiseless observations only.
- `auto`: a transparent default rule (`resolve_auto`). Its thresholds are
  defaults TO BE VALIDATED by the benchmark suite, not a claim that the chosen
  strategy is superior.

A surrogate that cannot be fit raises `RecommendationError`; nothing here falls
back to random search.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .space import SearchSpace

MIN_FAILURES_FOR_FEASIBILITY = 5
"""Failed evaluations (and as many successes) needed before a feasibility
classifier is fit and used to gate qLogNEI. Below it failures are only excluded
from re-proposal. A default, not a validated threshold."""

MIN_OBSERVATIONS_FOR_MODEL = 2
THOMPSON_POOL = 1024
REPAIR_POOL = 1024

TURBO_LENGTH_INIT = 0.8
TURBO_LENGTH_MIN = 0.5**7
TURBO_LENGTH_MAX = 1.6
TURBO_SUCCESS_TOL = 3


class RecommendationError(RuntimeError):
    """A recommendation could not be produced honestly. `code` is machine-readable
    (`surrogate_fit_failed`, `insufficient_data`, `incompatible_strategy`,
    `infeasible_region`, ...), `reason` is the human explanation with the fix."""

    def __init__(self, reason: str, code: str = "recommendation_failed") -> None:
        super().__init__(reason)
        self.reason = reason
        self.code = code


@dataclass
class CampaignState:
    """What a strategy may read. `y_model` is the surrogate's target
    (`Objective.model_values`); `maximize` says whether larger is better.
    `noise`: None = unknown (inferred by the GP, data treated as noisy), 0.0 =
    declared noiseless, > 0 = known observation-noise variance in `y_model` units."""

    space: SearchSpace
    X: np.ndarray
    y_model: np.ndarray
    maximize: bool
    noise: float | None
    X_failed: np.ndarray
    pending: np.ndarray
    seed: int
    turbo: dict[str, Any] = field(default_factory=dict)
    kernel: str | None = "default"
    # Hyperparameter starts for the fit; None = `kalos.core.surrogate.proposal_restarts`.
    fit_restarts: int | None = None
    timings: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    _surrogate: Any = None
    _feas: Any = None
    _feas_done: bool = False
    _fit_strategy: Strategy | None = field(default=None, init=False, repr=False)

    @property
    def n(self) -> int:
        return int(len(self.X))

    @property
    def sign(self) -> float:
        return 1.0 if self.maximize else -1.0

    @property
    def y_internal(self) -> np.ndarray:
        return self.sign * self.y_model

    @property
    def exclude(self) -> np.ndarray:
        """Rows a recommendation must not repeat: observed, failed, pending."""
        return np.vstack([self.X, self.X_failed, self.pending])

    def fit_model(self, X: np.ndarray, y: np.ndarray, *, maximize: list[bool] | None = None) -> Any:
        """Use the full campaign's fit settings even when X is a CV training split."""
        from kalos.core.surrogate import Surrogate, proposal_restarts

        if self.fit_restarts is None:
            self.fit_restarts = proposal_restarts(self.n, self.space.dim)
        options: dict[str, Any] = {
            "noise": self.noise, "cat_dims": self.space.cat_dims or None,
            "restarts": self.fit_restarts, "restart_seed": self.seed,
        }
        if maximize is not None:
            from kalos.core.multiobjective import MultiObjectiveSurrogate

            return MultiObjectiveSurrogate().fit(X, y, self.space.bounds, maximize=maximize, **options)
        return Surrogate().fit(X, y, self.space.bounds, kernel=self.kernel, **options)

    def surrogate(self) -> Any:
        """Fit (once) and return the core `Surrogate`. Hyperparameter restarts
        follow `kalos.core.surrogate.proposal_restarts`. Raises
        `RecommendationError` when the fit fails."""
        if self._surrogate is not None:
            return self._surrogate
        if self.n < MIN_OBSERVATIONS_FOR_MODEL:
            raise RecommendationError(
                f"a model-based strategy needs at least {MIN_OBSERVATIONS_FOR_MODEL} successful "
                f"observations, the campaign has {self.n}; use strategy='sobol' (or 'auto') first",
                "insufficient_data",
            )
        t0 = time.perf_counter()
        try:
            sur = self.fit_model(self.X, self.y_model)
        except Exception as exc:  # FitError, linear-algebra and shape errors alike
            raise RecommendationError(
                f"the surrogate could not be fit on {self.n} observations "
                f"({type(exc).__name__}: {exc}). No recommendation is returned; nothing falls back "
                "to random search. Check for duplicated inputs with conflicting noise=0 values, or "
                "use a model-free strategy ('sobol').",
                "surrogate_fit_failed",
            ) from exc
        self.timings["fit_s"] = time.perf_counter() - t0
        self._surrogate = sur
        return sur

    def feasibility_classifier(self) -> Any:
        """A fitted core `FeasibilityClassifier` when there are at least
        `MIN_FAILURES_FOR_FEASIBILITY` failures and as many successes, else None."""
        if self._feas_done:
            return self._feas
        self._feas_done = True
        k = len(self.X_failed)
        if k >= MIN_FAILURES_FOR_FEASIBILITY and self.n >= MIN_FAILURES_FOR_FEASIBILITY:
            from kalos.core.feasibility import FeasibilityClassifier

            clf = FeasibilityClassifier(self.space.cat_dims or None, self.space.cat_cardinalities or None)
            clf.fit(np.vstack([self.X, self.X_failed]), np.r_[np.ones(self.n), np.zeros(k)])
            if clf.fitted:
                self._feas = clf
                self.notes.append(f"feasibility classifier fit on {k} failed + {self.n} successful evaluations")
        return self._feas


# --------------------------------------------------------------------- helpers
def _torch() -> Any:
    import torch

    return torch


def _post_transform(state: CampaignState) -> Any:
    """Posterior transform making the acquisition larger-is-better."""
    if state.maximize:
        return None
    from botorch.acquisition.objective import ScalarizedPosteriorTransform

    torch = _torch()
    return ScalarizedPosteriorTransform(weights=torch.tensor([-1.0], dtype=torch.float64))


def _eval_acq(acq: Any, X: np.ndarray) -> np.ndarray:
    """Acquisition value of each row of `X` as its own q=1 candidate."""
    torch = _torch()
    out = []
    Xt = torch.as_tensor(np.asarray(X, float), dtype=torch.float64)
    with torch.no_grad():
        for s in range(0, len(Xt), 256):
            out.append(acq(Xt[s:s + 256].unsqueeze(1)).reshape(-1).cpu().numpy())
    return np.concatenate(out) if out else np.empty(0)


def _pending_t(pending: np.ndarray | None) -> Any:
    if pending is None or len(pending) == 0:
        return None
    torch = _torch()
    return torch.as_tensor(np.asarray(pending, float), dtype=torch.float64)


def _optimize_continuous(acq: Any, state: CampaignState, q: int) -> np.ndarray | None:
    """Gradient optimisation of `acq` over the box (+ expressible linear
    inequalities). Returns None when the space has categorical dimensions or
    linear equalities - the caller then selects from the feasible pool instead."""
    space = state.space
    from .constraints import LinearConstraint

    if space.cat_dims or any(isinstance(c, LinearConstraint) and c.sense == "==" for c in space.constraints):
        return None
    torch = _torch()
    from botorch.optim import optimize_acqf

    lin, _ = space.linear_inequalities_for_optimizer()
    ineq = [
        (torch.as_tensor(i, dtype=torch.long), torch.as_tensor(c, dtype=torch.float64), float(r))
        for i, c, r in lin
    ] or None
    cand, _ = optimize_acqf(
        acq, bounds=torch.as_tensor(space.bounds, dtype=torch.float64), q=q, num_restarts=10,
        raw_samples=256, inequality_constraints=ineq, options={"seed": state.seed},
    )
    return cand.detach().cpu().numpy()


class Strategy:
    """Base class. `model_based` strategies need a fitted surrogate; `design`
    strategies fill a batch in their own sequence order."""

    name = "base"
    acquisition = "none"
    surrogate_name = "none"
    model_based = True
    why = "chosen explicitly by the caller"

    def __init__(self, **options: Any) -> None:
        self.options = dict(options)
        self.extra: dict[str, Any] = {}

    kernel: str | None = "default"
    fit_restarts: int | None = None

    def configure_fit(self, state: CampaignState) -> None:
        """Choose the GP recipe before the first fit, including for standalone CV."""
        state._fit_strategy = self
        state.kernel = self.kernel
        state.fit_restarts = self.fit_restarts

    def check(self, state: CampaignState, batch_size: int) -> None:
        """Refuse an incompatible surrogate / acquisition / data combination."""

    def propose(self, state: CampaignState, batch_size: int, pending: np.ndarray | None = None) -> np.ndarray:
        raise NotImplementedError

    def score(self, state: CampaignState, X: np.ndarray, pending: np.ndarray) -> np.ndarray | None:
        """Acquisition value of each pool row given `pending` (in-flight +
        already-accepted rows), used to repair a batch. None = no repair ranking."""
        return None

    def pool_box(self, state: CampaignState) -> tuple[np.ndarray | None, np.ndarray | None]:
        return None, None

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "acquisition": self.acquisition, "surrogate": self.surrogate_name,
                "why": self.why, "options": dict(self.options), **self.extra}


class _Design(Strategy):
    model_based = False
    # No acquisition model. Keep the standalone core diagnostic for evaluate().
    kernel = None
    fit_restarts = 1
    method = "sobol"

    def propose(self, state: CampaignState, batch_size: int, pending: np.ndarray | None = None) -> np.ndarray:
        return state.space.sample_encoded(batch_size, self.method, state.seed, exclude=state.exclude)


class SobolStrategy(_Design):
    name = "sobol"
    acquisition = "scrambled Sobol design (rejection-sampled under constraints)"
    method = "sobol"


class LHSStrategy(_Design):
    name = "lhs"
    acquisition = "Latin hypercube design (rejection-sampled under constraints)"
    method = "lhs"


class RandomStrategy(_Design):
    name = "random"
    acquisition = "uniform random design (rejection-sampled under constraints)"
    method = "random"


def _qlognei_acq(state: CampaignState, pending: np.ndarray | None) -> Any:
    torch = _torch()
    from botorch.acquisition.logei import qLogNoisyExpectedImprovement
    from botorch.acquisition.objective import GenericMCObjective
    from botorch.sampling.normal import SobolQMCNormalSampler

    sur = state.surrogate()
    objective = None if state.maximize else GenericMCObjective(lambda samples, X=None: -samples[..., 0])
    return qLogNoisyExpectedImprovement(
        model=sur.model, X_baseline=sur._X,
        sampler=SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=state.seed),
        objective=objective, X_pending=_pending_t(pending), prune_baseline=False,
    )


class QLogNEIStrategy(Strategy):
    """The core path: `propose_batch(surrogate, bounds, q, seed=..., ...)` with the
    core's default restarts / raw samples. For a purely continuous, unconstrained
    space the returned rows ARE the core output (backward-compatibility guard in
    the tests)."""

    name = "qlognei"
    acquisition = "qLogNoisyExpectedImprovement (noise-aware, joint q-batch)"
    surrogate_name = "kalos.core.surrogate.Surrogate (SingleTaskGP / MixedSingleTaskGP)"

    def _core_kwargs(self, state: CampaignState) -> dict[str, Any]:
        from kalos.core.optimize import MAX_MIXED_COMBOS

        space = state.space
        lin, _ = space.linear_inequalities_for_optimizer()
        combos = int(np.prod(space.cat_cardinalities)) if space.cat_dims else 1
        if lin and combos > MAX_MIXED_COMBOS:
            state.notes.append(
                "linear constraints were not given to the optimizer (more than "
                f"{MAX_MIXED_COMBOS} categorical combinations); they are enforced by validation and repair"
            )
            lin = []
        return {
            "cat_dims": space.cat_dims or None,
            "cat_cardinalities": space.cat_cardinalities or None,
            "linear_constraints": lin or None,
            "maximize": state.maximize,
            "feasibility_classifier": state.feasibility_classifier(),
        }

    def _bounds(self, state: CampaignState) -> np.ndarray:
        return state.space.bounds

    def propose(self, state: CampaignState, batch_size: int, pending: np.ndarray | None = None) -> np.ndarray:
        from kalos.core.optimize import propose_batch

        if state._fit_strategy is None:  # direct strategy use outside Campaign
            self.configure_fit(state)
        sur = state.surrogate()
        pend = pending if pending is not None and len(pending) else None
        try:
            batch = propose_batch(sur, self._bounds(state), batch_size, pending=pend, seed=state.seed,
                                  **self._core_kwargs(state))
        except ValueError as exc:
            raise RecommendationError(
                f"the acquisition optimizer refused this problem: {exc}", "infeasible_region"
            ) from exc
        if batch.notice:
            state.notes.append(f"core optimizer notice: {batch.notice}")
        return np.asarray(batch.X, float)

    def score(self, state: CampaignState, X: np.ndarray, pending: np.ndarray) -> np.ndarray | None:
        if state._fit_strategy is None:
            self.configure_fit(state)
        return _eval_acq(_qlognei_acq(state, pending), X)


class QLogNEIMaternStrategy(QLogNEIStrategy):
    """`qlognei` with the opt-in `matern_dimscaled` kernel of
    `kalos.core.surrogate` on continuous spaces. On a space with categorical
    variables the mixed kernel is used and this is the same as `qlognei`."""

    name = "qlognei_matern"
    kernel = "matern_dimscaled"
    surrogate_name = "kalos.core.surrogate.Surrogate(kernel='matern_dimscaled')"


def turbo_initial_state() -> dict[str, Any]:
    return {"length": TURBO_LENGTH_INIT, "n_success": 0, "n_failure": 0, "n_restarts": 0}


def turbo_failure_tolerance(dim: int) -> int:
    return max(4, int(dim))


def turbo_update(turbo: dict[str, Any], improved: bool, dim: int) -> dict[str, Any]:
    """One TuRBO-1 counter update per observation ROUND (one `add_observations`
    call): `TURBO_SUCCESS_TOL` consecutive improving rounds double the side
    length (capped at `TURBO_LENGTH_MAX`), `max(4, d)` consecutive non-improving
    rounds halve it; below `TURBO_LENGTH_MIN` the region restarts at
    `TURBO_LENGTH_INIT` around the incumbent (data are kept, unlike the original
    TuRBO restart, which discards them)."""
    t = dict(turbo_initial_state(), **turbo)
    if improved:
        t["n_success"] += 1
        t["n_failure"] = 0
    else:
        t["n_failure"] += 1
        t["n_success"] = 0
    if t["n_success"] >= TURBO_SUCCESS_TOL:
        t["length"] = min(2.0 * t["length"], TURBO_LENGTH_MAX)
        t["n_success"] = 0
    elif t["n_failure"] >= turbo_failure_tolerance(dim):
        t["length"] = t["length"] / 2.0
        t["n_failure"] = 0
    if t["length"] < TURBO_LENGTH_MIN:
        t.update(length=TURBO_LENGTH_INIT, n_success=0, n_failure=0, n_restarts=t["n_restarts"] + 1)
    return t


class TurboStrategy(QLogNEIStrategy):
    """TuRBO-1 style local BO. The trust region is a box centred on the incumbent
    (best observation) with per-dimension side `L * w_j * range_j`, where
    `w_j = ls_j / geomean(ls)` are the fitted ARD lengthscales (isotropic when the
    kernel exposes none, e.g. the mixed GP); categorical dimensions keep their
    full range. qLogNEI is optimised inside the box by the core `propose_batch`.
    `L` lives in the campaign state and is updated by `turbo_update`."""

    name = "turbo"
    acquisition = "qLogNoisyExpectedImprovement inside a TuRBO-1 trust region"

    def _box(self, state: CampaignState) -> tuple[np.ndarray, np.ndarray]:
        space = state.space
        sur = state.surrogate()
        lower, upper = space.bounds
        d = space.dim
        w = np.ones(d)
        ls = getattr(getattr(sur.model, "covar_module", None), "lengthscale", None)
        if ls is not None and not space.cat_dims and ls.numel() == d:
            v = ls.detach().cpu().numpy().reshape(-1)
            w = v / np.exp(np.mean(np.log(v)))
        length = float(dict(turbo_initial_state(), **state.turbo)["length"])
        center = state.X[int(np.argmax(state.y_internal))]
        half = np.clip(w * length, 0.0, 1.0) * (upper - lower) / 2.0
        lo, hi = np.maximum(lower, center - half), np.minimum(upper, center + half)
        for j in space.cat_dims:
            lo[j], hi[j] = lower[j], upper[j]
        self.extra = {"trust_region": {"length": length, "center": [float(v) for v in center],
                                       "lower": [float(v) for v in lo], "upper": [float(v) for v in hi],
                                       **{k: v for k, v in state.turbo.items() if k != "length"}}}
        return lo, hi

    def _bounds(self, state: CampaignState) -> np.ndarray:
        return np.vstack(self._box(state))

    def pool_box(self, state: CampaignState) -> tuple[np.ndarray | None, np.ndarray | None]:
        lo, hi = self._box(state)
        return lo, hi


class TurboMaternStrategy(TurboStrategy):
    """`turbo` with the opt-in `matern_dimscaled` kernel (continuous spaces)."""

    name = "turbo_matern"
    kernel = "matern_dimscaled"
    surrogate_name = QLogNEIMaternStrategy.surrogate_name


class TurboMaternFit1Strategy(TurboMaternStrategy):
    """Experimental: `turbo_matern` with a single hyperparameter start instead of the
    core rule's three. Exists to measure what the extra starts cost and buy
    (docs/benchmark_results.md); not selected by `auto`."""

    name = "turbo_matern_fit1"
    fit_restarts = 1


class ThompsonStrategy(Strategy):
    """Thompson sampling on a discrete candidate set: draw `batch_size` joint
    samples of the latent GP posterior over a seeded, feasible Sobol pool
    (`THOMPSON_POOL` points) and take each sample's argmax, skipping points
    already taken. Limitation: the optimum is only found to the pool's
    resolution, which is coarse in high dimension."""

    name = "thompson"
    acquisition = f"Thompson sampling over a {THOMPSON_POOL}-point feasible Sobol candidate set"
    surrogate_name = QLogNEIStrategy.surrogate_name

    def propose(self, state: CampaignState, batch_size: int, pending: np.ndarray | None = None) -> np.ndarray:
        torch = _torch()
        sur = state.surrogate()
        pool = state.space.sample_encoded(int(self.options.get("pool", THOMPSON_POOL)), "sobol", state.seed,
                                          exclude=state.exclude)
        if len(pool) == 0:
            return pool
        with torch.no_grad():
            post = sur.model.posterior(torch.as_tensor(pool, dtype=torch.float64))
            mean = post.mean.reshape(-1).cpu().numpy()
            cov = post.distribution.covariance_matrix.cpu().numpy()
        cov = (cov + cov.T) / 2.0
        jitter = 1e-10 * max(float(np.trace(cov)) / len(cov), 1e-12)
        for _ in range(8):
            try:
                chol = np.linalg.cholesky(cov + jitter * np.eye(len(cov)))
                break
            except np.linalg.LinAlgError:
                jitter *= 100.0
        else:
            raise RecommendationError(
                "the posterior covariance over the Thompson candidate set is not positive definite "
                "even with jitter; use strategy='qlognei'", "surrogate_fit_failed")
        rng = np.random.default_rng(state.seed)
        chosen: list[int] = []
        for _ in range(batch_size):
            draw = state.sign * (mean + chol @ rng.standard_normal(len(mean)))
            draw[chosen] = -np.inf
            if not np.isfinite(draw).any():
                break
            chosen.append(int(np.argmax(draw)))
        return pool[chosen]


class UCBStrategy(Strategy):
    """qUCB: `mean + sqrt(beta) * std` (MC form for q > 1). `beta` (default 2.0)
    is a stated exploration weight, not a tuned or validated value."""

    name = "ucb"
    surrogate_name = QLogNEIStrategy.surrogate_name

    def __init__(self, **options: Any) -> None:
        super().__init__(**options)
        self.beta = float(self.options.setdefault("beta", 2.0))
        if not self.beta > 0 or not math.isfinite(self.beta):
            raise ValueError(f"ucb: beta must be a positive finite number, got {self.beta!r}")
        self.acquisition = f"qUpperConfidenceBound (beta={self.beta:g})"

    def _acq(self, state: CampaignState, pending: np.ndarray | None) -> Any:
        torch = _torch()
        from botorch.acquisition.monte_carlo import qUpperConfidenceBound
        from botorch.sampling.normal import SobolQMCNormalSampler

        return qUpperConfidenceBound(
            model=state.surrogate().model, beta=self.beta,
            sampler=SobolQMCNormalSampler(sample_shape=torch.Size([128]), seed=state.seed),
            posterior_transform=_post_transform(state), X_pending=_pending_t(pending),
        )

    def propose(self, state: CampaignState, batch_size: int, pending: np.ndarray | None = None) -> np.ndarray:
        X = _optimize_continuous(self._acq(state, pending), state, batch_size)
        return np.empty((0, state.space.dim)) if X is None else X

    def score(self, state: CampaignState, X: np.ndarray, pending: np.ndarray) -> np.ndarray | None:
        return _eval_acq(self._acq(state, pending), X)


class LogEIStrategy(Strategy):
    """Analytic LogExpectedImprovement over the best OBSERVED value. Valid only
    for q = 1 and noiseless observations (`Campaign(noise=0.0)`): with noisy data
    the observed best is not the true incumbent and plain EI over-exploits it."""

    name = "logei"
    acquisition = "analytic LogExpectedImprovement (q=1, noiseless incumbent)"
    surrogate_name = QLogNEIStrategy.surrogate_name

    def check(self, state: CampaignState, batch_size: int) -> None:
        if batch_size != 1:
            raise RecommendationError(
                f"strategy 'logei' is analytic and supports batch_size=1 only (got {batch_size}); "
                "use 'qlognei' for batches", "incompatible_strategy")
        if state.noise is None or state.noise > 0:
            raise RecommendationError(
                "strategy 'logei' assumes noiseless observations, but this campaign's noise is "
                f"{'unknown (inferred)' if state.noise is None else state.noise}. Noisy data needs a "
                "noise-aware acquisition: use 'qlognei', or declare Campaign(noise=0.0) if the "
                "objective really is deterministic.", "incompatible_strategy")
        if state.n:
            _, inv = np.unique(np.round(state.X, 12), axis=0, return_inverse=True)
            inv = np.asarray(inv).reshape(-1)
            for g in np.unique(inv):
                ys = state.y_model[inv == g]
                if len(ys) > 1 and float(np.ptp(ys)) > 1e-9 * max(1.0, float(np.abs(ys).max())):
                    raise RecommendationError(
                        "the campaign declares noise=0.0 but replicated inputs have different "
                        "objective values, so the data are noisy; use 'qlognei' with noise=None",
                        "incompatible_strategy")

    def _acq(self, state: CampaignState) -> Any:
        from botorch.acquisition.analytic import LogExpectedImprovement

        return LogExpectedImprovement(model=state.surrogate().model, best_f=float(state.y_internal.max()),
                                      posterior_transform=_post_transform(state))

    def propose(self, state: CampaignState, batch_size: int, pending: np.ndarray | None = None) -> np.ndarray:
        X = _optimize_continuous(self._acq(state), state, 1)
        return np.empty((0, state.space.dim)) if X is None else X

    def score(self, state: CampaignState, X: np.ndarray, pending: np.ndarray) -> np.ndarray | None:
        return _eval_acq(self._acq(state), X)


STRATEGIES: dict[str, type[Strategy]] = {
    "sobol": SobolStrategy, "lhs": LHSStrategy, "random": RandomStrategy,
    "qlognei": QLogNEIStrategy, "turbo": TurboStrategy, "thompson": ThompsonStrategy,
    "ucb": UCBStrategy, "logei": LogEIStrategy,
    "qlognei_matern": QLogNEIMaternStrategy, "turbo_matern": TurboMaternStrategy,
    "turbo_matern_fit1": TurboMaternFit1Strategy,
}

AUTO_MAX_INITIAL_DESIGN = 20


def auto_initial_design_size(dim: int) -> int:
    """`min(max(2 * d, 5), 20)` successful observations before any model is used.
    The cap matters in high dimension: without it a 20-D campaign with a 35-run
    budget never left the space-filling design (measured, docs/benchmark_results.md)."""
    return min(max(2 * int(dim), 5), AUTO_MAX_INITIAL_DESIGN)


def resolve_auto(state: CampaignState) -> tuple[str, str]:
    """The `auto` rule:

    1. fewer than `min(max(2d, 5), 20)` successful observations -> `sobol`;
    2. otherwise -> `turbo_matern` (trust-region qLogNEI; Matern-5/2 kernel with
       dimension-scaled priors on continuous spaces, the mixed kernel otherwise).

    `turbo_matern` was chosen on five development problems that are not in the
    main benchmark and then run once on the main benchmark; the measured result,
    including where it does not win, is in docs/benchmark_results.md.
    """
    d, n = state.space.dim, state.n
    n0 = auto_initial_design_size(d)
    if n < n0:
        return "sobol", (f"auto: {n} successful observations < min(max(2*d, 5), {AUTO_MAX_INITIAL_DESIGN}) "
                         f"= {n0}, so space-filling design")
    kernel = "mixed" if state.space.cat_dims else "Matern"
    return "turbo_matern", (f"auto: n = {n} >= {n0}, so trust-region qLogNEI with the {kernel} kernel "
                            "(the default measured in docs/benchmark_results.md; not a guarantee on your problem)")


def get_strategy(name: str, **options: Any) -> Strategy:
    """Instantiate a registered strategy by name (`auto` is resolved by the campaign)."""
    if name not in STRATEGIES:
        raise ValueError(f"unknown strategy {name!r}; available: {['auto', *sorted(STRATEGIES)]}")
    return STRATEGIES[name](**options)


def register_strategy(name: str, cls: type[Strategy]) -> None:
    """Add a custom strategy class to the registry."""
    if not (isinstance(cls, type) and issubclass(cls, Strategy)):
        raise ValueError("register_strategy needs a Strategy subclass")
    STRATEGIES[str(name)] = cls
