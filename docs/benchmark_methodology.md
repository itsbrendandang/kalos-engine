# Kalos 2.0 benchmark methodology

This document fixes how the `kalos.bench.suite` comparison is run. It was written
before the main tier finished and the metric definitions in section 5 were coded
(`kalos/bench/suite/stats.py`, `runner.TARGET_FRACTION`) before the main tier was
launched. Results are in [benchmark_results.md](benchmark_results.md); raw per-unit
records are in `benchmarks/results/kalos2/*.jsonl`.

Everything here is **synthetic**: test functions with known optima, simulated noise.
Nothing in this suite is a wet-lab or customer result, and nothing here says how any
method performs on a real bioprocess campaign. The older, separately pre-registered
head-to-head in `docs/BENCHMARK.md` is unchanged by this work.

## 1. What is compared

| method | what it is | configuration |
|---|---|---|
| `kalos_baseline` | the existing production path | `kalos.core.surrogate.Surrogate().fit` + `kalos.core.optimize.propose` (qLogNEI, `num_restarts=10`, `raw_samples=256`), driven exactly as `kalos/bench/vs_baselines.py::_KalosArm` drives it; refit on every ask |
| `kalos_auto`, `kalos_turbo`, `kalos_thompson` | the new public API `kalos.optimization.Campaign(strategy=...)` | `Objective.minimize`, `seed=seed`, `noise=None`, no strategy options |
| `baybe_default` | BayBE 0.15.2 `Campaign` with no recommender argument | `TwoPhaseMetaRecommender` -> `BotorchRecommender`, BayBE's default surrogate and acquisition |
| `baybe_tuned` | a fixed non-default BayBE config | `qLogNEI`, `BotorchRecommender(n_restarts=20, n_raw_samples=256, sequential_continuous=True)` |
| `botorch_reference` | plain BoTorch 0.18.1 | `SingleTaskGP` (`Normalize`, `Standardize`, library-default priors) + `qLogNoisyExpectedImprovement`, `optimize_acqf(num_restarts=10, raw_samples=512)`; `MixedSingleTaskGP` + `optimize_acqf_mixed` when there is a categorical |
| `optuna_tpe` | Optuna 5.1.0 `TPESampler(seed)` | library defaults |
| `random`, `sobol`, `lhs` | model-free designs | uniform; scrambled Sobol continued across asks; one Latin hypercube of the budget size |

All adapters implement one interface, `ask(q, pending) -> X` / `tell(X, y)`
(`kalos/bench/suite/adapters.py`). A method whose package is missing is recorded as
`unavailable`; a method that does not implement a problem class is recorded as
`unsupported`. Neither is ever replaced by another method.

## 2. Fairness contract (enforced in code, asserted in tests)

| rule | where enforced | test |
|---|---|---|
| identical initial design per (problem, seed), told to every method before its first ask | `problems.initial_design`, `runner.run_unit` | `test_same_init_noise_bounds_and_budget_for_every_method` |
| identical bounds and categorical structure | adapters are built from one `SearchSpace` | same test |
| identical evaluation budget and batch size | `runner.run_unit` loop; ask shape is checked every round | same test |
| identical noise realisation per (problem, seed, evaluation index) | `problems.noise_draw` keys the generator on exactly those three | `test_noise_depends_only_on_problem_seed_and_index` |
| no method sees `f_star`, `x_star` or the objective | adapters receive a `SearchSpace`, which has no such fields | `test_optimisers_never_receive_the_objective_or_f_star` |
| minimisation everywhere; adapters own the sign | `tell` receives values to minimise | `test_minimisation_everywhere_sign_handled_by_adapter` |
| a crash is a recorded failure, not a dropped seed | `runner.run_unit` catches, records exception text and the partial curve | `test_crash_is_a_recorded_failure_with_partial_curve` |
| model-free designs are deterministic per seed | seeded generators | `test_design_adapters_deterministic_per_seed` |

Things that are NOT equalised, on purpose, because they are part of each method:
kernel and priors, hyperparameter fitting, acquisition function, acquisition
optimiser settings (restarts / raw samples differ: Kalos 10/256, BoTorch reference
10/512, BayBE default 10/64), and how categorical inputs are encoded. The model-free
designs ignore the shared initial design when choosing points but their best-so-far
includes it, like everyone else's.

Seeding: every adapter is seeded from the unit seed. BoTorch-based methods are not
bit-reproducible across machines (L-BFGS on float64 with different BLAS), so re-running
a unit can give a slightly different curve. The initial design, the noise and the
model-free designs are exactly reproducible.

## 3. Problems

All boxes and optima are in `kalos/bench/suite/problems.py`. `f_star` of every
single-objective problem is checked numerically in
`tests/bench_suite/test_bench_suite_problems.py` (value at `x_star`; 20,000 Sobol
points plus L-BFGS-B polish never beat it; a local polish from `x_star` returns it).

| problem | d | box | f* | notes |
|---|---|---|---|---|
| `branin` | 2 | [-5,10] x [0,15] | 0.397887 | |
| `hartmann3` | 3 | [0,1]^3 | -3.86278 | |
| `hartmann6` | 6 | [0,1]^6 | -3.32237 | |
| `ackley2/5/10` | 2/5/10 | [-16.384, 32.768]^d | 0 | asymmetric box so the optimum is not the centre |
| `rosenbrock2/4` | 2/4 | [-2.048, 2.048]^d | 0 | |
| `rastrigin4` | 4 | [-3.12, 5.12]^4 | 0 | asymmetric box |
| `levy4` | 4 | [-5, 10]^4 | 0 | asymmetric box |
| `styblinski_tang4` | 4 | [-5, 5]^4 | -39.16617 x 4 | |
| `beale` | 2 | [-4.5, 4.5]^2 | 0 | |
| `hartmann6_noisy_homoscedastic` | 6 | [0,1]^6 | -3.32237 | y = f + 0.2 z |
| `hartmann6_noisy_heteroscedastic` | 6 | [0,1]^6 | -3.32237 | noise sd 0.2 x (0.25 + 1.5 x1): 7x across the box |
| `hartmann6_noisy_outliers` | 6 | [0,1]^6 | -3.32237 | sd 0.2 plus, with probability 5%, a +-2.0 shift |
| `mixed_branin_cat4` | 2 + 1 categorical (4 levels) | Branin box | 0.397887 | suite construction: level 0 is Branin; levels 1-3 are mirrored / scaled Branin plus offsets 2, 5, 1 |
| `constrained_branin` | 2 | Branin box | 0.397887 | declared linear constraint x2 - x1 <= 10 (removes one optimum); an UNDECLARED failure disc of radius 2 around (9.42478, 2.475) returns failed evaluations (removes another) |
| `hartmann6_embedded20` | 20 | [0,1]^20 | -3.32237 | Hartmann6 on coordinates (1,4,7,10,13,17); 14 irrelevant dims |
| `branin_currin` | 2, 2 objectives | [0,1]^2 | n/a | reference point (18, 6); max hypervolume 59.36012 is BoTorch's published constant, not derived here |
| `zdt1_5` | 5, 2 objectives | [0,1]^5 | n/a | reference point (11, 11); max hypervolume 120 + 2/3 is exact for the continuous front |

Regret is always computed on the TRUE (noiseless) value of the best evaluated point,
so on noisy problems a method is scored on what it actually found, not on a lucky draw.
Points that violate a declared constraint or whose evaluation failed cannot become the
incumbent. Failed evaluations consume budget and never receive an objective value.
Every method sees only successful initial observations. Failure counts include the
initial design. For subsequent proposals the runner calls `discard(X)` on each
adapter that supports it.

- `kalos.optimization` campaigns (here `kalos_matern` and `kalos_turbo_matern`) receive
  `failed=True` rows. Campaigns exclude them from objective fitting and future
  proposals. With at least five failures and five successes the strategies also
  attempt to fit a feasibility classifier to guide acquisition.
- In the constrained rerun, `baybe_default`, `botorch_reference` and `kalos_baseline`
  retain failed coordinates alongside pending experiments for every later ask.
  BayBE 0.15.2's `Campaign.recommend(pending_experiments=...)` clears its cache
  and passes the coordinates to BoTorch. The reference uses `X_pending` directly
  and the baseline uses `propose(pending=...)`. This discourages repeats in a
  continuous space without guaranteeing exclusion or fitting a feasibility model.
  These three adapters received no failure locations in the original `extra` run.
- `optuna_tpe` records failed proposals as `FAIL` trials, which TPE ignores.
  The model-free `random`, `sobol` and `lhs` designs are not informed of failures.

Problem roles. `ackley2`, `rosenbrock2` and `beale` are designated TUNING problems;
every problem in the main tier is a FINAL-evaluation problem
(`test_main_tier_problems_are_final_evaluation_only`).

## 4. Budgets and tiers

| tier | problems | methods | seeds | n_init | BO rounds | q |
|---|---|---|---|---|---|---|
| `smoke` | branin, mixed_branin_cat4 | all 11 | 2 | 2(d+1), cap 20 | 5 | 1 |
| `main` | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | kalos_baseline, baybe_default, botorch_reference, optuna_tpe, random, sobol, lhs (+ the three `kalos.optimization` strategies on the same seeds) | 30 planned | 2(d+1), cap 20 | 25 (15 for the 20-D problem) | 1 |
| `batch` | hartmann6 | main methods | 10 | 14 | 8 | 4 |
| `extra` | constrained_branin, branin_currin, zdt1_5 | main methods | 10 | 2(d+1) | 20 | 1 |
| `full` | every problem | all 11 | 30 | 2(d+1), cap 20 | 30 (20 for 20-D) | 1 |

Units are planned seed-major, so an interrupted run leaves complete seeds. The seed
count that actually completed is printed at the top of every generated table; if it is
below 30 the table says so.

## 5. Pre-registered metrics

Fixed before the main tier was launched:

1. **Final simple regret** r_T = (best true value found) - f*.
2. **Normalised AUC of the log-regret curve**: trapezoid area under
   log10(max(r_t, 1e-8)) over the BO rounds divided by the horizon, i.e. the
   time-averaged log10 regret.
3. **Evaluations to target** and **success probability**. Target:
   r_t <= 0.1 x (regret of the shared initial design). It depends on (problem, seed)
   only, so it is the same number for every method.
4. **Cumulative regret** of the asked points (recorded per unit; not tabulated).
5. **Hypervolume** against the fixed reference point for the 2-objective problems.
6. Ask latency, fit time where the adapter exposes it, tell time, peak RSS.

Statistics per (problem, method): median, mean, sample sd, IQR. Paired comparisons on
shared seeds against `kalos_baseline` and against `baybe_default`: percentile bootstrap
95% CI of the median paired difference (10,000 resamples of pairs, seed 17), two-sided
Wilcoxon signed-rank p, Holm correction across problems within each method pair,
matched-pairs rank-biserial correlation, Cliff's delta, win/tie/loss (tie = |diff| <= 1e-9).

A crashed unit keeps the regret it had reached at the crash and is counted as crashed
in the failure table. Seeds enter a table only if every method in that table has a
record for that (problem, seed).

## 6. Tuning versus final evaluation

No configuration in this suite was tuned on any problem. `baybe_tuned` is a fixed,
hand-written non-default configuration; it was NOT searched, on tuning problems or
otherwise, and it is not part of the main tier. The three tuning problems exist so that
any future configuration search has somewhere to happen that is not a final-evaluation
problem. Kalos methods use library defaults.

## 7. Latency baseline

`python -m kalos.bench.suite latency`: for n in {20, 50, 100, 200} Sobol points of
Hartmann6 (6-D), 5 repeats each, one process, one torch thread: tell n points, time one
ask. Every method refits its model inside that ask. Output:
`benchmarks/results/kalos2/latency.json` and a cProfile of one `kalos_baseline` ask at
n = 100 (`kalos_baseline_ask_n100_cprofile.txt`).

## 8. Threats to validity

- **Synthetic only.** Smooth analytic functions with stationary structure favour
  stationary GPs. No claim transfers to real campaigns.
- **Small budgets.** 25 sequential evaluations after 2(d+1) initial points. Rankings
  can change at larger budgets, in batch mode, or with other initial designs.
- **Seed count.** See the first line of the results tables. Below ~10 seeds the Holm-
  adjusted Wilcoxon test has almost no power; "no significant difference" is then not
  evidence of equivalence.
- **Regret is on evaluated points**, not on a model's recommendation; on noisy problems
  a method cannot know which of its points is best. This is the same for every method.
- **Defaults are not optima.** Each library runs its defaults; a different restart
  count or prior could move any of the model-based methods.
- **Timing under load.** Up to 6 benchmark processes plus other agents' jobs shared a
  14-core machine. Latencies are indicative; the latency JSON records the load average.
- **Peak RSS** includes interpreter and library imports of a fresh worker process.
- **`kalos.optimization` was under concurrent development** while these runs were made;
  the git SHA recorded in each unit is the committed HEAD at launch, and uncommitted
  edits by other agents may have been in the working tree.
- **Suite-built problems** (mixed, constrained, embedded) are not literature standards.
- **One author** wrote the adapters, including the competitors'. Each adapter is short
  and uses the library's documented entry point, but a competitor's maintainers might
  configure it differently.

## 9. Exact commands

```bash
export KALOS_NO_PAID_CALLS=1 KALOS_TORCH_THREADS=1 KALOS_STATE_DIR=$(mktemp -d)
.venv/bin/python -m kalos.bench.suite run --tier smoke --workers 6
.venv/bin/python -m kalos.bench.suite run --tier main --seeds 30 --workers 5
.venv/bin/python -m kalos.bench.suite run --tier main --seeds 30 --workers 6 \
    --methods kalos_auto,kalos_turbo,kalos_thompson
.venv/bin/python -m kalos.bench.suite run --tier batch --workers 1
.venv/bin/python -m kalos.bench.suite run --tier extra --workers 1
.venv/bin/python -m kalos.bench.suite latency
.venv/bin/python -m kalos.bench.suite report --tier main    # also: batch, extra
```

The constrained rerun used `plan_units` and `run_pool` directly so its records
stay separate from the original `extra` tier. All 90 units used the same frozen
source tree at `32f0eb6aadc71bfbbca60342e975d9f601303c92` with only the uncommitted
`kalos/bench/suite/adapters.py` fix (Git blob `b068f2a16ddb9c0be59bbc7cafe6b6834ea25abb`).
The [rerun summary](../benchmarks/results/kalos2/constrained_rerun_summary.json)
records the command, all methods, seeds and package versions. The suite's
`report.analyse` and `report._tables` produced the statistics and tables.

Runs are resumable: a unit already recorded as ok / failed / unsupported is skipped;
an `unavailable` unit is re-attempted and its earlier line stays in the raw file.

Tests: `.venv/bin/python -m pytest tests/bench_suite -q -p no:cacheprovider`.
