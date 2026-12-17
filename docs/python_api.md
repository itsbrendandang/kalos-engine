# Kalos Python API (`kalos.optimization`)

A domain-agnostic ask/tell API on top of the existing Kalos core
(`kalos.core.surrogate.Surrogate`, `kalos.core.optimize.propose_batch`,
`kalos.core.multiobjective`, `kalos.core.feasibility`). Nothing in it is
bioprocess-specific: parameters, objectives and constraints are named by you.

```python
from kalos.optimization import Campaign, SearchSpace, Objective

space = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})
campaign = Campaign(search_space=space, objective=Objective.minimize("trajectory_error"),
                    strategy="auto", seed=42)
campaign.add_observations(data)                     # DataFrame or list[dict]
recommendations = campaign.recommend(batch_size=4)  # DataFrame of valid, decoded rows
report = campaign.evaluate()
print(report.metrics); print(report.reliability)
```

`import kalos.optimization` does not import torch; torch / botorch load on the
first model-based `recommend()` or `evaluate()`.

## What `recommend()` guarantees

- Every returned row is decoded (integers are integers, categories are labels),
  inside the bounds, and violates **zero** hard constraints. Rows are re-validated
  after rounding; if that check ever failed the call would raise instead of return.
- No row repeats an observed, failed or pending point.
- Rows lost to rounding or constraints are replaced from a seeded **feasible**
  pool ranked by the strategy's own acquisition. If that is not possible the
  batch is short and `campaign.last_recommendation_info["short_batch_reason"]`
  says why. There is no random fill.
- A surrogate that cannot be fit raises `RecommendationError` (`.code`,
  `.reason`). Nothing falls back to random search.
- Same campaign state + same `seed` -> the same recommendation, including after
  `save()` / `load()`.

## Search space

```python
SearchSpace(continuous=None, integer=None, discrete=None, categorical=None,
            ordinal=None, fixed=None, constraints=None)
```

| argument | form | encoding (one model column each) |
|---|---|---|
| `continuous` | `{name: (lower, upper)}` | the value |
| `integer` | `{name: (lower, upper)}` | relaxed to a float, rounded by `snap` |
| `discrete` | `{name: [numeric values]}` | the value, moved to the nearest allowed value |
| `ordinal` | `{name: [ordered levels]}` | level position `0..k-1`, rounded |
| `categorical` | `{name: [levels]}` | integer level code, listed in `cat_dims` / `cat_cardinalities` (core `MixedSingleTaskGP`) |
| `fixed` | `{name: value}` | not a model input; added back by `decode` |

Methods and properties:

- `encode(df) -> np.ndarray` — rows to the `(n, d)` model array; raises `ValueError` naming the row, parameter and value.
- `decode(X) -> pd.DataFrame` — snaps, then returns valid rows (fixed columns included).
- `snap(X) -> np.ndarray` — clip, round, canonicalise inactive conditional parameters.
- `bounds` (`(2, d)` array), `cat_dims`, `cat_cardinalities`, `names`, `all_names`, `dim`.
- `sample(n, method="sobol"|"lhs"|"random", seed=None) -> pd.DataFrame` — `n` feasible distinct points (rejection sampling), or `ValueError` saying how many exist.
- `is_feasible(df) -> Feasibility(mask, violations)` — per-row mask plus one boolean array per constraint (`"bounds"` for box / level errors). Unpacks as a 2-tuple.
- `contains(row) -> bool`.
- `to_dict()` / `SearchSpace.from_dict(d, callables=None)`.

Limitation: integer / discrete / ordinal parameters are optimised on a continuous
relaxation and then snapped. The snapped optimum of the relaxation is not
guaranteed to be the optimum of the discrete problem.

## Constraints (all hard)

```python
LinearConstraint(coeffs: dict[str, float], rhs: float, sense="<=", name=None)   # "<=", ">=", "=="
NonlinearConstraint(fn(row_dict) -> float, sense="<=", rhs=0.0, name=None)
Forbidden(combination: dict | predicate, name=None)        # dict: all listed names must match
ConditionalConstraint(parameter, depends_on, active_when, inactive_value=None, name=None)
```

- A linear **inequality** over continuous (and fixed) parameters is passed to the
  core optimizer (`linear_constraints`), so qLogNEI is optimised inside the
  polytope. With more than 64 categorical combinations the core cannot take it;
  it is then enforced by validation and repair only (a note is recorded).
- Linear equalities, constraints touching integer / discrete parameters,
  nonlinear constraints and forbidden combinations are enforced by validation
  and repair. For an equality, candidates come from a projected feasible pool
  rather than gradient optimisation.
- An inactive conditional parameter is stored and returned at its canonical value
  (default: lower bound / first level).
- Contradictory linear constraints raise `ValueError` when the space is built
  (LP check). Contradictions involving nonlinear or forbidden constraints cannot
  be detected up front; they surface as a short or empty batch with a reason.
- Callables are not serialisable: `to_dict()` stores the constraint name and
  `from_dict(..., callables={name: fn})` needs the function again.

## Objectives

```python
Objective.minimize(name, transform="identity")     # transform: "identity" | "log"
Objective.maximize(name, transform="identity")
Objective.match(name, target, transform="identity")   # minimise |T(y) - T(target)|
MultiObjective(objectives, reference_point=None, weights=None, scalarization=None)
```

- `MultiObjective` without `weights`: Pareto optimisation with qLogNEHVI
  (`kalos.core.multiobjective`). `reference_point` is in the objectives' own
  units and sign; the default is the core rule (worst observed value minus 10 %
  of the observed span, per objective), which depends on the data.
- `MultiObjective(weights=[...])`: scalarised single-objective optimisation,
  `scalarization="chebyshev"` (augmented Chebyshev, default) or `"weighted_sum"`.
  Objectives are min-max normalised over the observed data first, so the scalar
  changes as data arrives.
- Helpers: `weighted_sum(Y_internal, weights)`, `augmented_chebyshev(Y_internal, weights, rho=0.05)`.

## Pareto utilities

```python
is_pareto_efficient(Y, directions) -> np.ndarray      # directions: "maximize" | "minimize" per column
pareto_front(Y, directions) -> np.ndarray
hypervolume(Y, reference_point, directions) -> float  # exact (BoTorch box decomposition)
default_reference_point(Y, directions, margin=0.1) -> np.ndarray
```

`hypervolume` raises `ValueError` when no point dominates the reference point.

## Campaign

```python
Campaign(search_space, objective, strategy="auto", seed=None, noise=None, strategy_options=None)
```

- `noise`: observation-noise **variance** in model units. `None` = unknown
  (inferred by the GP; the data are treated as noisy). `0.0` = declared noiseless.
- `add_observations(data) -> {"added": int, "failed": int}`. A row whose objective
  is NaN / None, or whose `failed` column is true, is stored as a **failed
  evaluation**: it never enters the objective model as a value. Failed points are
  never re-proposed, and from 5 failures (and 5 successes;
  `MIN_FAILURES_FOR_FEASIBILITY`, an unvalidated default) the `qlognei` / `turbo`
  acquisitions are gated by a `kalos.core.feasibility` classifier. Duplicated
  inputs are kept as replicates. `inf`, out-of-bounds values and unknown levels
  raise `ValueError`.
- `recommend(batch_size=1, pending=None) -> pd.DataFrame`; details in
  `campaign.last_recommendation_info` (`strategy` = `describe()`, `seed`,
  `requested`, `returned`, `dropped_infeasible_after_rounding`,
  `dropped_duplicates`, `repaired_from_feasible_pool`, `short_batch_reason`,
  `notes`, `timings`). For a fitted GP, `strategy` includes the fitted
  `surrogate`, `kernel`, `kernel_class` and `restarts` (total hyperparameter
  starts, including the initial fit). A Matérn strategy with categorical inputs
  reports the mixed GP and its actual covariance class.
- `evaluate() -> CampaignReport(metrics, reliability, n_observations, n_failed, best, objectives, strategy, cv)`.
  `metrics` are from grouped cross-validation of the core surrogate on the
  campaign data (replicates share a group; leave-one-group-out up to 30 groups,
  else 10 seeded folds), for a new measurement: `rmse`, `spearman`,
  `coverage_90`, `mean_interval_width_90`, `nlpd`, in model units (after the
  objective transform). `coverage_90` is the measured coverage of the Gaussian
  90 % predictive interval; the interval is not claimed to be calibrated. With
  fewer than 4 distinct points no metric is printed.
  `cv["strategy"]` names the strategy resolved on all successful observations.
  Each fold refits that strategy's GP on its training rows with the same noise,
  kernel, start count and restart seed. After a recommendation with pending
  points, evaluation reuses its seed until observations change. Without a
  recommendation in memory, evaluation derives the seed for no pending points.
  Pareto folds fit the same list of GPs together and score each objective
  separately. After a fit, `cv` includes the same surrogate details as above.
  For model-free designs, CV is a separate single-start GP diagnostic. The
  design itself uses no GP.
  `reliability` is `{state, reasons: [{code, message, metric, value, threshold, ...}], metrics}`
  with `state` in `reliable | exploratory | insufficient_evidence | refused`. It
  comes from `kalos.reliability.assess_predictions` when that package is
  importable (it was when this page was generated), otherwise from a small
  internal fallback rule with unvalidated thresholds (marked in `source`).
- `best()` — dict of the best observed row; for a Pareto campaign, a DataFrame of
  the non-dominated observed rows.
- `to_dict()` / `Campaign.from_dict(d, callables=None)`, `save(path)` /
  `Campaign.load(path, callables=None)` — JSON with `schema_version` (currently 1).

## Strategies

| name | acquisition | notes |
|---|---|---|
| `sobol`, `lhs`, `random` | model-free designs | rejection-sampled under constraints, so the space-filling property holds only approximately when constraints remove points |
| `qlognei` | qLogNoisyExpectedImprovement via the core `propose_batch` | the baseline. On a continuous unconstrained space the result is bit-identical to calling the core directly with the same seed (test `test_qlognei_equals_direct_core_propose_batch`) |
| `turbo` | qLogNEI inside a TuRBO-1 style trust region | box centred on the incumbent, side `L x lengthscale weight x range`; `L` doubles after 3 improving rounds, halves after `max(4, d)` non-improving rounds, restarts at 0.8 below `0.5**7`. A round is one `add_observations` call. Data are kept on restart, unlike original TuRBO |
| `thompson` | joint posterior samples over a 1024-point feasible Sobol set | resolution limited by the candidate set |
| `ucb` | qUCB, `beta=2.0` unless `strategy_options={"beta": ...}` | `beta` is a stated default, not tuned |
| `logei` | analytic LogEI | `batch_size=1` and `noise=0.0` only; refused otherwise |
| `qlognehvi` | Pareto campaigns only | a dropped candidate is replaced by the best-scoring row of the seeded feasible pool |
| `qlognei_matern`, `turbo_matern` | as `qlognei` / `turbo` | with the opt-in `matern_dimscaled` kernel of `kalos.core.surrogate` (ARD Matern-5/2, dimension-scaled Gamma lengthscale prior, Gamma noise prior) on continuous spaces; identical to `qlognei` / `turbo` when the space has categorical parameters |
| `turbo_matern_fit1` | as `turbo_matern` | experimental: one hyperparameter start for the fit instead of three; faster on mixed spaces, not shown to be as good (`docs/benchmark_results.md`, third round); never chosen by `auto` |
| `auto` | see below | |

`auto` rule: fewer than `min(max(2*d, 5), 20)` successful observations ->
`sobol`; otherwise `turbo_matern`. For Pareto campaigns: `sobol` below the same
threshold, then `qlognehvi`. `turbo_matern` was selected on five development
problems outside the main benchmark and then run once on the main benchmark
(`docs/benchmark_results.md`): significantly better than `qlognei` on 5 of 10
problems and worse on none, statistically tied with BayBE's default on 9 and
worse on 1. That is a result on synthetic functions, not a guarantee on your
problem. The earlier rule (Sobol until `2d`, then `qlognei` or `turbo`) is the
`kalos_auto` column of that document.

Compatibility checks: noisy or unknown-noise data are only given noise-aware
acquisitions; `logei` with `noise=None`, `noise > 0`, `batch_size > 1`, or
`noise=0.0` with disagreeing replicates raises `RecommendationError`
(`code="incompatible_strategy"`). Custom strategies: subclass `Strategy` and call
`register_strategy(name, cls)`.

## Examples (synthetic data, real output)

These synthetic examples were rerun on 2026-12-17 with `KALOS_NO_PAID_CALLS=1`
and `KALOS_TORCH_THREADS=1`. Each shows one seeded run. Wall-clock times vary
with machine load.

### `examples/quickstart_campaign.py`

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python -W ignore examples/quickstart_campaign.py`
(wall-clock: 10.1 s)

```text
round 1: strategy=sobol    n= 4 best=0.3133 (0.0 s)
round 2: strategy=sobol    n= 8 best=0.1436 (0.0 s)
round 3: strategy=turbo_matern n=12 best=0.0399 (1.5 s)
round 4: strategy=turbo_matern n=16 best=0.0299 (5.0 s)

why this strategy: auto: n = 12 >= 5, so trust-region qLogNEI with the Matern kernel (the default measured in docs/benchmark_results.md; not a guarantee on your problem)

next batch:
 damping  stiffness
   0.345     17.559
   0.810     11.281
   0.706     12.117
   1.509     13.353

cross-validated surrogate metrics (leave-one-group-out (replicates grouped)):
  rmse: 0.1760
  spearman: 0.9824
  coverage_90: 0.9375
  mean_interval_width_90: 0.2644
  nlpd: -1.6360
  n: 16
  n_groups: 16
reliability state: insufficient_evidence (source: kalos.reliability.assess_predictions)
  not passed: min_points - 16 held-out prediction(s); at least 20 are needed to judge.
best observed: {'damping': 0.7191, 'stiffness': 12.5312, 'trajectory_error': 0.0299}
synthetic optimum (for reference only): {'damping': 0.7, 'stiffness': 12.0}
```

### `examples/constrained_mixed_campaign.py`

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python -W ignore examples/constrained_mixed_campaign.py`
(wall-clock: 62.1 s; the script sets `KALOS_FAST_ACQ=1`, the core's small acquisition budget. The
full-budget timing was not re-measured after the `auto` change.)

```text
SearchSpace(7 free parameters ['temperature', 'additive', 'co_additive', 'stages', 'flow', 'purity_grade', 'solvent'], 4 constraints)
auto rule needs min(max(2*d, 5), 20) = 14 observations before modelling

round 1: strategy=sobol    returned=8 violations=0 failed_runs=1 repaired=0 best_yield=75.75 (0.0 s)
round 2: strategy=sobol    returned=8 violations=0 failed_runs=1 repaired=0 best_yield=75.75 (0.0 s)

model-based batch (turbo_matern; rounding dropped 0 infeasible, repaired 0):
 temperature  additive  co_additive  stages  flow purity_grade solvent reactor
      46.928       1.0          5.0       3   0.5        ultra ethanol      R1
      51.810       1.0          5.0       3   0.5         tech ethanol      R1
      45.447       0.0          5.0       3   0.5        ultra ethanol      R1
hard-constraint violations in it: 0
rows equal to a pending run: 0
reloaded campaign reproduces the same batch: True

observations=14 failed=2
metrics: {'rmse': 4.533, 'spearman': 0.842, 'coverage_90': 0.5, 'mean_interval_width_90': 9.503, 'nlpd': 3.299, 'n': 14, 'n_groups': 14}
reliability state: insufficient_evidence
best observed: {'temperature': 45.419137589633465, 'additive': 0.4219765914604068, 'co_additive': 4.666785029694438, 'stages': 2, 'flow': 1.0, 'purity_grade': 'lab', 'solvent': 'ethanol', 'reactor': 'R1', 'yield': 75.7520257782757}
```

The reloaded campaign reproduces the batch with no constraint violations.
The nominal 90 % interval covered half of the 14 held-out observations.
The reliability state is `insufficient_evidence`.

### `examples/multiobjective_campaign.py`

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python -W ignore examples/multiobjective_campaign.py`
(wall-clock: 18.8 s)

```text
round 1: strategy=sobol     n= 4 pareto_points= 3 hypervolume=2.5119 (0.0 s)
round 2: strategy=sobol     n= 8 pareto_points= 6 hypervolume=2.6765 (0.0 s)
round 3: strategy=qlognehvi n=12 pareto_points= 9 hypervolume=2.8340 (3.4 s)
round 4: strategy=qlognehvi n=16 pareto_points=13 hypervolume=2.9539 (7.1 s)

observed Pareto front (non-dominated rows):
 filler  cure_time  strength  cost
  0.000      0.091     0.037 0.015
  0.000      0.338     0.244 0.108
  0.000      0.521     0.293 0.183
  0.169      0.329     0.612 0.460
  0.300      0.205     0.677 0.628
  0.113      0.716     0.754 0.640
  0.253      0.615     0.887 0.778
  0.345      0.619     0.948 1.019
  0.236      0.978     1.067 1.235
  0.407      0.779     1.072 1.301
  0.432      0.905     1.211 1.536
  0.758      0.647     1.247 1.834
  0.598      0.902     1.317 1.854
strength: rmse=0.0716 spearman=0.971 coverage_90=0.75
cost: rmse=0.0645 spearman=0.968 coverage_90=0.88
hypervolume: 2.9539 | reference: user reference point
reliability state: insufficient_evidence

scalarised (augmented Chebyshev, equal weights) best compromise: {'filler': 0.393, 'cure_time': 0.579, 'strength': 1.022, 'cost': 1.068}
strategy used last: turbo_matern
```

## Tests

Command (2026-12-15, same loaded machine):

    KALOS_NO_PAID_CALLS=1 KALOS_STATE_DIR=$(mktemp -d) KALOS_TORCH_THREADS=1 .venv/bin/python -m pytest tests/optimization tests/contract/test_import_layers.py -q -p no:cacheprovider

Result: `103 passed, 36 warnings in 86.36s`. With `-m "not slow"` the
`tests/optimization` directory alone gave `74 passed, 6 deselected in 21.62s`.
The GP tests set `KALOS_FAST_ACQ=1` (the core's small acquisition budget) to stay
fast; the constraint guarantee is checked over 20 seeds per strategy on a space
with linear, nonlinear, forbidden, integer-rounding and conditional constraints.

## Not implemented

- `python -m kalos.optimization` CLI.
- Feasibility gating from failed evaluations in `thompson`, `ucb`, `logei` and
  `qlognehvi` (they only avoid re-proposing failed points).
- Repair ranking for `qlognehvi` (a row lost to rounding gives a short batch).
- Gradient optimisation under linear equalities and for `ucb` / `logei` on spaces
  with categorical parameters (both select from the feasible Sobol pool instead).
- Lengthscale-weighted trust regions for spaces with categorical parameters
  (`turbo` uses an isotropic box there).
- Benchmark evidence for `qlognei`, `turbo`, `thompson`, `qlognei_matern` and
  `turbo_matern` is in `docs/benchmark_results.md`. `ucb`, `logei` and
  `qlognehvi` were not benchmarked.
