# Architecture

How the engine is layered and where code lives.
The modules once in `kalos/portal/` now live in their layer packages (`util/`,
`config/`, `runtime/`, `ingest/`, `storage/`, `analysis/`, `campaigns/`,
`jobs/`, `api/`) behind two-line `kalos._moved` aliases at their old paths.

## Request path

```
kalos-web (Next.js, server-side proxy)
  └─ per-request EdDSA engine token (docs/ENGINE_TOKEN.md) or a static service token
       └─ api      verify token, resolve tenant + scopes (route scopes: docs/route-scopes.json)
            ├─ campaigns  campaign rules, runs, results, gates      ─┐
            ├─ jobs       long fits in a local worker process        ├─ analysis ─ core (GP, CV, conformal)
            └─ assist     grounded assistant (no numbers of its own) ─┘     │
                                                                      ingest (upload parsing)
       storage: <KALOS_STATE_DIR>/portal.db (SQLite, schema v9; migrations: docs/MIGRATIONS.md)
```

## Layers (lowest first)

A layer may import only itself and the layers above it in this list. `api`
is the only exception: it may import every layer below it. Nothing imports
`api` or `bench`.

| Layer | Owns | Package | Compatibility shims |
|---|---|---|---|
| util | ids, JSON helpers, small numeric helpers, the trust vocabulary (`trust_vocabulary.py`, docs/TRUST_VOCABULARY.md) | `kalos/util/` | `portal/{tenancy,serialization}.py` |
| data | anonymizer | `kalos/data/` | — |
| config | every `KALOS_*` read, deploy posture, the state directory (`state_dir.py` reads `KALOS_STATE_DIR`; `api/app.py` too until docs/owner-patches/state_dir.patch is applied) | `kalos/config/` (+ `envconfig.py`, `paid.py`) | `portal/config.py` |
| core | **the ML layer**: surrogate, optimizer, CV, conformal, gates, strain statistics | `kalos/core/` (+ `features/`, `versions.py`) | — (**not moved or renamed**) |
| libs | domain libraries | `normalize/`, `domains/`, `validation/`, `scale/`, `providers/` | — |
| runtime | heavy-work admission, body caps, the state-dir lock | `kalos/runtime/` | `portal/{busy,limits,engine_lock}.py` |
| ingest | upload parsing and its guards, cell typing | `kalos/ingest/` | `portal/{uploads,cells}.py` |
| storage | SQLite connection, migrations, SQL repositories | `kalos/storage/` | `portal/migrate.py` |
| analysis | one analysis of one sheet, no HTTP and no SQL | `kalos/analysis/` (`run.py`, `stages/`, `parts/`, `pipeline.py`, `setup_settings.py`, ...) | `portal/analysis.py`, `portal/analysis_parts/`, ... |
| campaigns | campaign rules: start, record, correct, fold, reanalyze, stages and gates, clones, history | `kalos/campaigns/` (`campaign.py`, `stages.py`, `clone_registry.py`, `records/`, ...) | `portal/campaign*.py`, `stages.py`, `clone_registry.py`, ... |
| jobs | background job queue, runner, reanalysis job | `kalos/jobs/` (`queue.py`, `runner.py`, `reanalyze.py`) | `portal/{jobs,job_runner,reanalyze_job}.py`; `portal/job_worker.py` stays real |
| assist (optional) | the grounded assistant, SOP drafts, retrieval, shared `embeddings.sqlite` cache | `packages/kalos-assist/kalos_assist/` (its FastAPI routers, `kalos_assist/routers/`, are in the `api` layer) | mounted via `kalos/api/optional_assist.py` |
| api | app factory, middleware, error envelope, routers, auth, response schemas | `kalos/api/` (`app.py`, `routers/`, `auth.py`, `jwt_auth.py`, `route_scopes.py`) | `portal/{app,auth*,*_api,*_routes}.py` |
| bench | benchmarks, planted-fault suite | `kalos/bench/` | — |
| kit | torch-free public facade | `kalos/kit/` | — |

`kalos/portal/` is a minimal CLI entrypoint delegator (`python -m kalos.portal` → `kalos.api.__main__`). Legacy `kalos._moved` shims have been removed.

## Where new code goes

- **A new statistic or model behaviour:** `kalos/core/`. It has no HTTP, no SQL and no campaign concepts. It is a flagged change with a golden diff.
- **A new block in the analysis response:** `kalos/analysis/parts/`, as a function called by `kalos/analysis/stages/`.
  - Keep every random-number consumer in its existing call order.
- **New campaign behaviour or a new per-campaign record:** `kalos/campaigns/`.
  - Its SQL goes in `kalos/storage/` (a repository function).
  - A schema change goes in `kalos/storage/migrations/vN.py`, plus `docs/MIGRATIONS.md`.
- **A new route:** a router module under `kalos/api/routers/<resource>.py`.
  - The router parses, authorizes (`require_scope`), calls one service function and returns its result. It holds no domain logic.
  - Regenerate the contract files in the same commit: `scripts/export_scope_manifest.py`, `scripts/export_openapi.py`, `scripts/export_routes.py`.
- **A new `KALOS_*` setting:** read it through `kalos/config` (`kalos/envconfig.py` and `kalos/config/settings.py`), never with a bare `os.environ` lookup in domain code. Document it in `docs/HARDENING.md` or the relevant page.
- **Tests:** at the root of `tests/` (testing backwards-compatible `kalos.portal.*` imports through `kalos._moved`). Contract tests live in `tests/contract/`.

## Guards (tests/contract/)

| Guard | Fails when |
|---|---|
| `test_openapi_drift.py` (`docs/openapi.json`) | a route, parameter or schema changed without regenerating the file |
| `test_route_inventory.py` (`docs/routes.json`) | a route changed, disagrees with `docs/route-scopes.json`, or lives outside a router module |
| `test_import_layers.py` (`scripts/import_layers.py`) | **enforced (`ENFORCE = True`)**: a module under `kalos/` or `packages/kalos-assist/kalos_assist/` is unplaced, or an import breaks the layer rules above; or a file imports an `_`-prefixed name from another package (`kalos.<sub>` or `kalos_assist`) that is not in `PRIVATE_IMPORT_BASELINE`, or a listed one is gone. `importlib.import_module` calls are not read. |
| `test_refusals_carry_a_fix.py` | a refused or not-judged reason built in `kalos/analysis` (the model verdict's `reasons`, `reliability.not_judged_fix`, strain, setup and operating-range refusals) has no fix, or a count-based fix does not say how many more runs or groups |
| `test_module_aliases.py` (`kalos/_moved.py`) | a moved module's old path is not the very same module object |
| golden oracle (`scripts/golden.py`, `scripts/trust_golden.py`) | any analysis output differs from the golden baseline |

## Moving code

Every move is behaviour-preserving:
- `git mv`, with only import and asset-path adjustments in the moved file;
- an entry in `kalos._moved.MOVED`;
- a two-line shim left at the old path (`from kalos._moved import alias` / `alias(__name__)`). This makes the old path the same module object, so `monkeypatch.setattr(old_module, ...)` keeps working.

## Kalos 2.0 numerical packages

Kalos 2.0 adds four packages beside `kalos/core/`, plus a benchmark suite. They are numerical
libraries: arrays and plain Python objects in, arrays and dictionaries out. They do not know about
HTTP, SQL, tenants, campaigns stored in the database, or the LLM layer.

This section describes the modules present in the working tree when it was written (after commit
`116a7a7`). The packages are under active development; the import edges below were read from the
source with an AST scan, not from a design document. Items marked **not present** were absent at
that time. The claims in module docstrings are repeated here as stated; this section did not test them.

### Placement and import rules

All four packages are in the `core` import layer (`scripts/import_layers.py`, enforced by
`tests/contract/test_import_layers.py`):

| Package | Layer | May import |
|---|---|---|
| `kalos.surrogates` | core | `kalos.core`, `kalos.features`, `kalos.util`, `kalos.data`, `kalos.config`, `kalos.versions`, and the other three 2.0 packages |
| `kalos.optimization` | core | same |
| `kalos.reliability` | core | same |
| `kalos.twins` | core | same |
| `kalos.bench.suite` | bench | everything below `api`; nothing imports it |

None of them may import `api`, `storage`, `campaigns`, `analysis`, `jobs`, `assist` or `bench`.
Heavy libraries (torch, BoTorch, GPyTorch, scikit-learn) are imported inside functions, so
importing a package does not load them. The existing `kalos/core/` modules are unchanged: the new
packages call them, they do not replace them.

### Dependencies

Solid arrows are imports that exist in the source. The dashed arrow is a run-time lookup by name.

```mermaid
flowchart TD
    subgraph bench_layer["bench layer"]
        suite["kalos.bench.suite<br/>problems, adapters, runner, stats"]
    end
    subgraph core_layer["core layer"]
        opt["kalos.optimization<br/>SearchSpace, Objective, Campaign, strategies"]
        sur["kalos.surrogates<br/>protocol, zoo, selection"]
        rel["kalos.reliability<br/>metrics, validation, decision"]
        twins["kalos.twins<br/>systems, calibration, hybrid"]
        core["kalos.core<br/>surrogate, optimize, feasibility,<br/>conformal, gates, splits, replicates"]
    end
    ext["api / storage / campaigns / analysis / assist (LLM)"]

    opt --> core
    opt --> rel
    sur --> core
    rel --> core
    twins --> core
    suite --> core
    suite -.->|"importlib, optional"| opt
    ext --> core
    ext -. "must never be imported by the 2.0 packages" .- core_layer
```

Edges found (module level unless marked lazy):

| From | To |
|---|---|
| `kalos.surrogates` | `kalos.core.surrogate` (lazy), `kalos.core.splits` (lazy) |
| `kalos.optimization` | `kalos.core.optimize` (lazy), `kalos.core.multiobjective` (lazy), `kalos.core.surrogate` (lazy), `kalos.core.feasibility` (lazy), `kalos.reliability` (lazy) |
| `kalos.reliability` | `kalos.core.conformal`, `kalos.core.gates`, `kalos.core.splits`, `kalos.core.replicates` |
| `kalos.twins` | `kalos.core.optimize` (lazy), `kalos.core.surrogate` (lazy) |
| `kalos.bench.suite` | `kalos.core.optimize` (lazy), `kalos.core.surrogate` (lazy); `kalos.optimization` by `importlib` in `adapters.py` |

Two consequences worth knowing:

- The only edge between the 2.0 packages is `kalos.optimization` to `kalos.reliability`.
  `kalos.optimization` fits `kalos.core.surrogate.Surrogate` directly rather than going through
  the `kalos.surrogates` registry, and `kalos.twins` uses neither `kalos.surrogates` nor
  `kalos.reliability`. Connecting the surrogate zoo to the strategies is integration work, not
  something already in place.
- `kalos.reliability` is free of torch: it uses numpy and scipy, and scikit-learn lazily.

### `kalos.surrogates`: surrogate protocol, zoo, model selection

| Module | Contents |
|---|---|
| `base.py` | The interface every model implements (`SurrogateModel`), the `Prediction` result, input validation helpers, typed errors (`InvalidInputError`, `CapabilityError`, `SurrogateFitError`, `SerializationError`), regression metrics. No Kalos imports. |
| `gp.py` | `GPSurrogate` (wraps `kalos.core.surrogate.Surrogate`, the production GP), `KernelGP` (selectable kernel), `HeteroscedasticGP`. |
| `classical.py` | `RandomForestSurrogate`, `ExtraTreesSurrogate`, `GradientBoostingSurrogate`, `BayesianLinearSurrogate`. Tree ensembles declare their uncertainty as ensemble spread, not a posterior. |
| `registry.py` | Name to factory lookup: `available_surrogates`, `get_surrogate`, `surrogate_class`, `load_surrogate`. Classes are imported on first use. |
| `selection.py` | `select_surrogate`: grouped K-fold comparison of candidates with a deterministic ranking rule; `SelectionReport`. Replicate rows stay in one fold. |
| `compare.py` | `python -m kalos.surrogates.compare`: comparison of the candidates on synthetic functions. |

### `kalos.optimization`: search space, objectives, strategies

| Module | Contents |
|---|---|
| `space.py` | Typed parameters (`ContinuousParameter`, `IntegerParameter`, `DiscreteParameter`, `OrdinalParameter`, `CategoricalParameter`, `FixedParameter`) and `SearchSpace`, which encodes them into the numeric matrix the core GP takes and validates decoded rows. |
| `constraints.py` | Hard constraints evaluated on decoded rows: `LinearConstraint`, `NonlinearConstraint`, `Forbidden`, `ConditionalConstraint`. |
| `objective.py` | `Objective` (direction, optional transform, optional target), `MultiObjective`, and the scalarizations `weighted_sum` and `augmented_chebyshev`. |
| `pareto.py` | `is_pareto_efficient`, `pareto_front`, `default_reference_point`, `hypervolume`. |
| `strategies.py` | `Strategy` interface and registry (`get_strategy`, `register_strategy`), with `SobolStrategy`, `LHSStrategy`, `RandomStrategy`, `QLogNEIStrategy`, `TurboStrategy`, `ThompsonStrategy`, `UCBStrategy`, `LogEIStrategy`, and the `auto` resolution helpers. |
| `campaign.py` | `Campaign`, the public ask/tell loop: `add_observations`, `recommend`, `best`, `evaluate` (returns a `CampaignReport`), and `to_dict` / `from_dict` / `save` / `load`. It snaps, validates and de-duplicates what a strategy returns; its docstring states that every recommended row is in bounds and violates no hard constraint, and that an internal breach raises. |

The package entry point is `from kalos.optimization import Campaign, SearchSpace, Objective`.

`campaign.py` calls `kalos.reliability.assess_predictions` when it is importable and otherwise applies
an internal rule whose thresholds its own comments describe as unvalidated defaults.

### `kalos.reliability`: decision states, calibration metrics, risk and coverage

| Module | Contents |
|---|---|
| `metrics.py` | Uncertainty metrics on plain arrays: empirical coverage with Wilson intervals, interval width and interval score, Gaussian negative log likelihood, PIT values, calibration curve, expected calibration error and its null quantile, sharpness, conditional coverage. |
| `validation.py` | Leakage-checked splitters (`grouped_kfold`, `leave_one_group_out`, `forward_chaining`), `detect_leakage`, and a surrogate-agnostic `cross_validate`. Reuses `kalos.core.splits.assert_no_group_leakage`. |
| `conformal.py` | Split, normalized, CV+ and jackknife+ intervals, each returning a `ConformalResult` that states the guarantee. Reuses the order statistic from `kalos.core.conformal`. |
| `decision.py` | `assess` and `assess_predictions` turn validation evidence into a `ReliabilityDecision` with listed `Reason`s; the most severe state is `refused`. `from_promotion_result` converts a `kalos.core.gates.PromotionResult`. |
| `diagnostics.py` | Explanatory reports: outliers, residual analysis, replicate summary, distribution shift, extrapolation score, model disagreement. They report and never drop data. |
| `risk_coverage.py` | Selective-prediction accounting: `risk_coverage_curve`, `aurc`, `aurc_reference`, `abstention_report`, so that refusing hard cases cannot make a model look better unnoticed. |
| `experiments.py` | `python -m kalos.reliability.experiments`: experiments on synthetic data that write raw JSON and tables for the reliability layer. |

### `kalos.twins`: dynamic systems, calibration, hybrid residuals

| Module | Contents |
|---|---|
| `systems.py` | `DynamicSystem` (continuous-time state space) and `DiscreteStateSpace`, with the worked systems `DampedOscillator`, `NonlinearOscillator`, `Pendulum`, `ThermalRC`; typed errors; `PhysicalCheck`. No Kalos imports. |
| `simulate.py` | `Trajectory`, whose `kind` field is mandatory provenance (measured, simulated, predicted, synthetic reference); `simulate`, `add_measurement_noise`, `synthetic_reference`. |
| `calibrate.py` | `CalibrationProblem` and `calibrate`, with a counted evaluation budget and six calibrators behind one interface: least squares, L-BFGS, random search, differential evolution, Kalos BO, and BayBE BO. |
| `identifiability.py` | Parameter uncertainty at the calibrated point: residual Jacobian, Fisher information (`analyze_identifiability`), `profile_likelihood`, `parametric_bootstrap`, `propagate_uncertainty`. |
| `evaluate.py` | Twin evaluation against reference trajectories: rollout and one-step error, error against horizon, stability and physical-consistency checks. |
| `hybrid.py` | `HybridResidualModel`: mechanistic right-hand side plus a learned residual, and `compare_hybrid_to_physics`. |
| `design.py` | Choice of the next experiment from a finite candidate set by expected Fisher information: `score_candidates`, `run_design_loop`. |

One dependency to review: `calibrate.py` imports `baybe` inside `calibrate_baybe_bo`. The import
is lazy, so the layer rules hold and the package imports without BayBE installed, but it places a
comparator framework inside a core-layer package. The benchmark suite is the more natural home.

### `kalos.bench.suite`: shared benchmark adapters

| Module | Contents |
|---|---|
| `problems.py` | Synthetic problems with known optima (Branin, Hartmann 3 and 6, Ackley, Rosenbrock, Rastrigin, Levy, Styblinski-Tang, Beale, Currin, Branin-Currin, ZDT1), noise models, and a shared `initial_design`. An optimizer receives only the problem's search space, never the objective's internals. |
| `adapters.py` | One ask/tell `Optimizer` interface over every method: random, Sobol, Latin hypercube, the current Kalos baseline, the new Kalos strategies, a BoTorch reference, BayBE default and tuned, and Optuna TPE. Missing optional frameworks raise `AdapterUnavailable`. |
| `runner.py` | Runs one (problem, method, seed) unit or a resumable process pool; records the environment. |
| `stats.py` | Regret metrics and paired statistics: bootstrap median difference, Wilcoxon, effect sizes, Holm correction, win/tie/loss. |
| `latency.py` | Recommendation latency at several training-set sizes. |
| `__main__.py` | `python -m kalos.bench.suite {run,report,latency}`. |

**Not present:** `report.py`, which `__main__.py` imports for the `report` command.

Naming note: `kalos/bench/suite/problems.py` and `kalos/optimization/space.py` each define a class
called `SearchSpace`. They are different classes. The benchmark one is a minimal box description
shared by all adapters, so that no adapter depends on the Kalos public API.
