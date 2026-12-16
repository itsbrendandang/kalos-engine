# Competitive audit: Kalos core vs BayBE

Source-level comparison of the Kalos numerical core with BayBE, plus shorter notes on other
frameworks. This document contains no benchmark numbers: head-to-head performance is the job of
`kalos.bench.suite`, and nothing here claims Kalos is faster or better at optimization.

## Scope and evidence rules

| Item | Value |
| --- | --- |
| Kalos | branch `feat/kalos-2.0`, base commit `d13aec7`; files under `kalos/core/` and `kalos/bench/` |
| BayBE (source read) | clone at commit `ec067f5` (2026-12-14), the unreleased development head after 0.15.2 |
| BayBE (installed, used by benchmarks) | 0.15.2 in `.venv` |
| BoTorch / GPyTorch / linear_operator | 0.18.1 / 1.15.2 / 0.6.1 in `.venv` |

Every claim carries one of two marks:

- **[V] VERIFIED**: I read the cited code, or ran it. Paths are relative to each repository root.
- **[A] ASSUMED**: from general knowledge or inference; not checked against source in this audit.

**The clone is ahead of the installed BayBE.** These modules exist in the clone but not in the
installed 0.15.2 package (compared by directory listing) **[V]**: `surrogates/gaussian_process/_rgpe.py`,
`_override/`, `_symmetry/`, `symmetries/`, `recommenders/pure/llm/`, `_llm/`. Benchmarks that run
the installed package do not exercise RGPE transfer learning, kernel overrides, invariant kernels
or the LLM recommender. Whether the 0.15.2 default GP preset matches the clone's is **[A]**.

One finding about Kalos itself is worth stating before the table, because several docstrings say
otherwise: **the continuous Kalos GP uses an RBF kernel with no output scale, not a Matern kernel**
**[V]**. `kalos/core/surrogate.py::Surrogate.fit` passes no `covar_module`, so it inherits the
BoTorch 0.18.1 default. Reproduce:

```bash
KALOS_NO_PAID_CALLS=1 .venv/bin/python -W ignore -c "
import numpy as np, torch
torch.set_num_threads(1)
from kalos.core.surrogate import Surrogate
rng = np.random.default_rng(0)
X = rng.uniform(size=(12, 3)); y = np.sin(3 * X[:, 0]) + X[:, 1]
m = Surrogate().fit(X, y, np.array([[0, 0, 0], [1, 1, 1.0]])).model
print(type(m.covar_module).__name__, type(m.mean_module).__name__, type(m.likelihood).__name__)
for name, _, prior, *_ in m.named_priors():
    print(name, type(prior).__name__, round(float(prior.loc.flatten()[0]), 4), round(float(prior.scale.flatten()[0]), 4))
for name, c in m.named_constraints():
    print(name, float(c.lower_bound))
print('has outputscale:', hasattr(m.covar_module, 'outputscale'))
"
```

Output on this machine (synthetic data, d = 3):

```
RBFKernel ConstantMean GaussianLikelihood
likelihood.noise_covar.noise_prior LogNormalPrior -4.0 1.0
covar_module.lengthscale_prior LogNormalPrior 1.9635 1.7321
likelihood.noise_covar.raw_noise_constraint 9.999999747378752e-05
covar_module.raw_lengthscale_constraint 0.02500000037252903
has outputscale: False
```

## Capability table

Complexity is S (days, one module), M (one to two weeks, several modules), L (multi-week, new
subsystem). "Expected benefit" is a hypothesis to test, not a result.

| Capability | Current Kalos implementation | Competitor (BayBE) implementation | Identified weakness | Proposed improvement | Relevant source files | Expected benefit | Implementation complexity | Validation strategy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| GP implementation | **[V]** One class, `Surrogate`, wrapping BoTorch `SingleTaskGP` or `MixedSingleTaskGP`, exact marginal likelihood via `fit_gpytorch_mll`, float64 on CPU. Multi-objective uses one GP per objective in a `ModelListGP`. | **[V]** `GaussianProcessSurrogate._fit` builds a `SingleTaskGP` from four factories (kernel, mean, likelihood, fit criterion), with named presets (`baybe`, `botorch`, `chen`, `edbo`, `edbo_smoothed`, `hvarfner`). A `SurrogateProtocol` also admits random forest, NGBoost, Bayesian linear, mean-prediction, ONNX and bandit surrogates. | **[V]** Kalos has no surrogate interface: the model class is hard-coded and every caller imports `Surrogate` directly. `evaluation._oof` accepts a `surrogate_factory`, but nothing defines what a factory must return. | Define a surrogate protocol (`fit`, `posterior`, diagnostics, capability flags) in `kalos.surrogates`; wrap the existing `Surrogate` unchanged as the default member. | Kalos: `kalos/core/surrogate.py`, `kalos/core/evaluation.py::_oof`. BayBE: `baybe/surrogates/base.py`, `baybe/surrogates/gaussian_process/core.py`, `presets/`. | Model choice becomes testable per dataset; non-GP baselines share the trust gates. | M | Protocol conformance tests; wrapped default reproduces current `Surrogate` posteriors exactly on fixed seeds. |
| Kernel selection | **[V]** BoTorch default: ARD RBF with no output scale (continuous). Mixed: sum plus product of RBF and `CategoricalKernel`, each scaled (printed from a fitted model). No kernel argument. Docstrings in `surrogate.py` and `gp_shape.py` say "Matern", which is wrong. | **[V]** Default numerical kernel is ARD Matern (`nu` default 2.5 in `baybe/kernels/basic.py`), switching to the Chen preset when a `SubstanceParameter` is present (`presets/baybe.py::_dispatch`). User kernels: Linear, Matern, Periodic, PiecewisePolynomial, Polynomial, RBF, RFF, RQ, Index, PositiveIndex, with Scale/Additive/Product composites. Clone only: per-parameter `override_kernel`, symmetry-invariant kernels. | **[V]** One kernel, not selectable, and documented incorrectly. RBF assumes an infinitely smooth response; no evidence in the repository that this was chosen over Matern by measurement. | Expose kernel choice in `kalos.surrogates`; select by grouped-CV predictive log score, not by default. Correct the docstrings (shared-file change, reported to the lead). | Kalos: `kalos/core/surrogate.py::Surrogate.fit`, `_build_mixed_gp`, `kalos/core/gp_shape.py`. BayBE: `baybe/kernels/`, `presets/baybe.py`, `presets/chen.py`. | Better fit on rough responses, if the benchmark shows one. | M | Matern-5/2 vs RBF on the shared suite with identical seeds; report held-out NLL and regret, including cases where RBF wins. |
| Hyperparameter priors | **[V]** Lengthscale prior LogNormal(√2 + ½·ln d, √3), floor 0.025 (measured: loc 1.9635 at d = 3). Opt-in multi-start (`restarts`) draws lengthscales log-uniform in [0.05, 2] and keeps the highest marginal likelihood. No user-set priors. | **[V]** Gamma(3, rate = 2 / (e^(√2−3)·√d)) on lengthscales, same 0.025 floor, initialized at the prior mode; documented as matching the LogNormal mode with lighter tails. Prior classes: Gamma, HalfCauchy, Normal, HalfNormal, LogNormal, SmoothedBox, Beta. | **[V]** Kalos priors are whatever the pinned BoTorch version ships; a BoTorch upgrade can change model behaviour without a Kalos code change. `_randomize_hyperparameters` ignores the prior when drawing restarts. | Pin the priors explicitly in Kalos code; add a test that fails if the fitted model's prior parameters change. | Kalos: `kalos/core/surrogate.py::_randomize_hyperparameters`, `_multi_start_fit`. BayBE: `presets/baybe.py::_CustomScaledNumericalKernelFactory`, `baybe/priors/basic.py`. | Behaviour stable across dependency upgrades. | S | Snapshot test on prior loc/scale and bounds; before/after `scripts/trust_golden.py` scoreboard. |
| Noise estimation | **[V]** Inferred homoscedastic Gaussian noise with LogNormal(−4, 1) prior and floor 1e-4 in standardized units; or fixed noise (`noise=` scalar or per-row, passed as `train_Yvar`) estimated from replicates (`replicates.estimate_noise_floor`). `heteroscedasticity_report` diagnoses variance-vs-mean trends. | **[V]** Gamma(2, rate = e^5) noise prior with BoTorch's `MIN_INFERRED_NOISE_LEVEL` floor (`_CustomScaledLikelihoodFactory`). No fixed-noise path: `grep -rnE "train_Yvar\|FixedNoise\|Yvar" baybe/` returns nothing. | **[V]** Kalos diagnoses heteroscedasticity but cannot model it unless the caller supplies per-row variances. No outlier-robust likelihood. | Add a heteroscedastic option (noise GP or replicate-variance smoothing) and a robust option as surrogate-zoo members, each gated on measured coverage. | Kalos: `kalos/core/surrogate.py::Surrogate.fit`, `kalos/core/replicates.py`. BayBE: `presets/baybe.py`. | Honest intervals where assay noise scales with the signal. | M | Synthetic heteroscedastic and outlier tasks; empirical coverage at 50/80/90/95% vs nominal. |
| Input normalization | **[V]** `Normalize(d, bounds=box)` tied to the caller's design box; categorical codes excluded; `sanitize_bounds` repairs non-finite and zero-width bounds. | **[V]** `Normalize(n_cols, bounds=searchspace.scaling_bounds, indices=numerical_indices)`, task column excluded (`core.py::_make_input_transform`). | **[V]** `evaluation._oof` falls back to the data envelope when `bounds is None`, so a careless caller evaluates a different transform than it deploys. No log or warped inputs for parameters spanning decades. | Make bounds mandatory in the 2.0 `SearchSpace`; add optional log-scaled parameters. | Kalos: `kalos/core/surrogate.py::sanitize_bounds`, `kalos/core/evaluation.py::_oof`. BayBE: `baybe/surrogates/gaussian_process/core.py`. | Removes one silent mismatch; better lengthscales on log-scale factors. | S | Unit test: CV and deployed model share the same transform; synthetic log-scaled task. |
| Outcome standardization | **[V]** `Standardize(m=1)` per objective; minimization handled by sign flips in the acquisition objective (`optimize.py`) or on `Y` (`multiobjective.py`). | **[V]** `Standardize` fitted in `_make_outcome_transform`; targets support composable transforms (`NumericalTarget.match_*`, `normalized_ramp`, `normalized_sigmoid`, `log`, `exp`, `power`, `clamp`). | **[V]** No outcome transforms in Kalos core. Skewed or zero-inflated outcomes are handled only by the separate feasibility classifier. | Declarative objective transforms in `kalos.optimization` (log, match-target), applied in code and reported back in original units. | Kalos: `kalos/core/surrogate.py`, `kalos/core/multiobjective.py`. BayBE: `baybe/targets/numerical.py`. | "Hit a target value" objectives; better fit on skewed outcomes. | M | Round-trip tests in original units; match-target synthetic task. |
| Acquisition functions | **[V]** Single-objective: qLogNEI only, optionally outcome-constrained (`constraints=`) and feasibility-gated (`_FeasibilityGatedLogNEI`). Multi-objective: qLogNEHVI only. No UCB, Thompson sampling, knowledge gradient, or pure exploration. | **[V]** 20+ wrappers in `baybe/acquisition/acqfs.py`: EI/LogEI/qEI/qLogEI/qNEI/qLogNEI, PI/qPI, UCB/qUCB, qTS, qKG, qSR, PM, PSTD/qPSTD, qNIPV, qLogNParEGO, four hypervolume variants. Default is qLogEI single-objective and qLogNEHVI multi-objective (`base.py::_get_acquisition_function`). | **[V]** Kalos cannot run an active-learning (variance-reduction) or pure-exploitation round, and cannot compare acquisition strategies. BayBE's single-objective default (qLogEI) is the noiseless variant; Kalos's noisy default is the better match for noisy assays **[A]**, untested here. | Strategy registry in `kalos.optimization` (qLogNEI default, plus UCB, Thompson, posterior-variance, max-value entropy where BoTorch supports them). | Kalos: `kalos/core/optimize.py::propose_batch`. BayBE: `baybe/acquisition/acqfs.py`, `_builder.py`. | Matching strategy to task; ablations become possible. | M | Regret curves per strategy on the shared suite, 30 seeds, paired statistics. |
| Acquisition optimization | **[V]** `optimize_acqf` with 10 restarts and 256 raw samples, joint over q; seeded initial conditions; every coordinate clamped into the box. `KALOS_FAST_ACQ` cuts restarts, samples and iterations. | **[V]** `optimize_acqf` with `n_restarts=10`, `n_raw_samples=64`, `sequential_continuous=True` by default (`botorch/core.py`, `continuous.py`). Discrete spaces use `optimize_acqf_discrete` over the candidate table; hybrid spaces use `optimize_acqf_mixed` over (optionally subsampled) discrete candidates. | **[V]** Above 64 categorical combinations Kalos uses `optimize_acqf_mixed_alternating`, which is unseeded in BoTorch 0.18 (documented in `propose_batch`). No discrete candidate-table path for finite designs. | Add a seeded discrete/candidate-set optimizer for finite or large categorical spaces. | Kalos: `kalos/core/optimize.py::_optimize_mixed`. BayBE: `baybe/recommenders/pure/bayesian/botorch/`. | Determinism on large categorical spaces; exact optimization on finite designs. | M | Same seed gives identical proposals on a >64-combination design; acquisition value vs exhaustive enumeration on small spaces. |
| Batch recommendations | **[V]** Joint q-batch, then a deterministic near-duplicate repair: rows closer than `NEAR_DUPLICATE_TOL` (0.05 of range, Chebyshev) are dropped and refilled sequentially with accepted rows as pending; a short batch is returned with a notice rather than padded (`ProposalBatch`). | **[V]** Sequential greedy by default in continuous spaces. Discrete spaces exclude already-measured or already-recommended candidates through campaign flags. `DiscreteBatchConstraint` forces a batch to share a parameter value. | **[V]** The repair exists only on the single-objective path; `propose_multiobjective` returns whatever the optimizer produced, duplicates included. No batch-level constraints (shared plate temperature and the like). | Apply the same distinctness contract to multi-objective batches; add batch-shared-value constraints. | Kalos: `kalos/core/optimize.py::propose_batch`, `kalos/core/space_filling.py::proposal_separation`, `kalos/core/multiobjective.py`. BayBE: `baybe/constraints/discrete.py::DiscreteBatchConstraint`. | No wasted runs in multi-objective rounds. | S | Property test: every returned batch satisfies the separation rule, on both paths. |
| Mixed-variable search spaces | **[V]** A numeric matrix plus `cat_dims` (integer level codes) and `cat_cardinalities`. No search-space object in core; parameter meaning lives in the callers. | **[V]** `SearchSpace` = `SubspaceDiscrete` × `SubspaceContinuous`, built from typed parameters: `NumericalDiscreteParameter`, `NumericalContinuousParameter`, `CategoricalParameter`, `TaskParameter`, `SubstanceParameter`, `CustomDiscreteParameter`. | **[V]** No discrete-numeric type (a factor available only at 25, 30, 37 must be modelled as continuous or as unordered categories). Index-based APIs are easy to misuse. | `SearchSpace` with typed parameters in `kalos.optimization`, compiled down to the existing matrix + `cat_dims` form. | Kalos: `kalos/core/optimize.py`, `kalos/core/space_filling.py`. BayBE: `baybe/searchspace/`, `baybe/parameters/`. | Fewer encoding bugs; ordered discrete factors. | M | Round-trip encode/decode property tests; proposals always decode to valid levels. |
| Categorical representations | **[V]** Integer codes with a Hamming-style `CategoricalKernel` (`MixedSingleTaskGP`). The feasibility gate uses one-hot weights (`_FeasibilityGate`). No descriptors or embeddings in core. | **[V]** One-hot or integer encoding (`CategoricalEncoding.OHE`/`INT`); chemical fingerprints for substances (`SubstanceEncoding`, 40+ options); user descriptor tables (`CustomDiscreteParameter`). Encoded columns feed a continuous kernel. | **[V]** Kalos treats all levels of a factor as equally dissimilar; it cannot use known similarity between levels. This is a trade-off, not a pure deficit: the categorical kernel needs no descriptors and adds only one lengthscale per factor. | Optional descriptor-encoded categorical parameter; keep the categorical kernel as default. | Kalos: `kalos/core/surrogate.py::_build_mixed_gp`. BayBE: `baybe/parameters/enum.py`, `categorical.py`, `substance.py`, `custom.py`. | Sample efficiency when levels have meaningful descriptors. | M | Synthetic mixed task with a known level-similarity structure; both encodings, same seeds. |
| Constraint handling | **[V]** Hard linear inequalities on continuous dims (validated up front, enforced in the optimizer, the candidate pool and the final batch); fixed features; one black-box outcome constraint through a second GP; probabilistic feasibility gating from a logistic classifier. Linear constraints with >64 free categorical combinations are refused. | **[V]** Continuous: linear equality and inequality (including interpoint), cardinality. Discrete: selection, linear, product, repetition-limit, dependencies, permutation-invariance, custom, batch, cardinality (`baybe/constraints/`). No outcome-constraint class under `baybe/constraints/` **[V]**; whether it can be emulated through objectives is **[A]**. | **[V]** Kalos lacks linear equalities (mixture sums), cardinality limits and dependency constraints. BayBE lacks learned feasibility and outcome constraints. | Add linear equality and cardinality constraints to the 2.0 `SearchSpace`; keep outcome constraints and the feasibility gate. | Kalos: `kalos/core/optimize.py`, `kalos/core/space_filling.py::_validate_linear_constraints`, `kalos/core/feasibility.py`. BayBE: `baybe/constraints/continuous.py`, `discrete.py`. | Mixture and formulation designs become expressible. | M | Every proposal satisfies every constraint to tolerance (property test); infeasible sets are refused with a reason. |
| Multi-objective | **[V]** Independent GPs + qLogNEHVI; per-objective maximize flags; default reference point = worst observed minus 10% of the span; observed Pareto set via `is_non_dominated`. No scalarization, no preference weights, no hypervolume reporting. | **[V]** `ParetoObjective` with four hypervolume acquisitions and qLogNParEGO; `DesirabilityObjective` (weighted geometric or arithmetic mean of normalized targets); `compute_ref_point` helper; `Campaign.identify_non_dominated_configurations`. | **[V]** Kalos has no weighted or desirability objective, no feasibility gate or outcome constraint on the multi-objective path, and does not report achieved hypervolume. | Desirability and Chebyshev scalarization strategies; hypervolume indicator in results; port gating to the multi-objective path. | Kalos: `kalos/core/multiobjective.py`. BayBE: `baybe/objectives/pareto.py`, `desirability.py`, `baybe/acquisition/acqfs.py`. | Stakeholder trade-offs become explicit; progress is measurable. | M | Hypervolume vs evaluations on ZDT/DTLZ-style synthetic tasks against known fronts. |
| Transfer learning | **[V]** None in `kalos/core`: no multi-task GP, no task parameter. (`kalos/scale/transfer.py` exists outside core; not audited here.) | **[V]** `TaskParameter` with modes `INDEX_KERNEL`, `POSITIVE_INDEX_KERNEL`, `NAIVE` and (clone only) `RGPE`; default task kernel `PositiveIndexKernel` with full rank; multi-task fits use leave-one-out pseudo-likelihood instead of marginal likelihood (`BayBEFitCriterionFactory`); `posterior_mean_function` reuses a fitted GP as a prior mean; `simulate_transfer_learning`. | **[V]** A new campaign cannot borrow strength from earlier campaigns on a related system. This is BayBE's clearest functional lead. | Multi-task surrogate in `kalos.surrogates` (task kernel first, prior-mean transfer second), with a negative-transfer check that refuses transfer when it hurts held-out error. | BayBE: `baybe/parameters/categorical.py::TaskParameter`, `baybe/surrogates/gaussian_process/_rgpe.py`, `presets/baybe.py`, `baybe/simulation/transfer_learning.py`. | Fewer runs to reach a target when source data is related. | L | Shifted/scaled synthetic source tasks; regret vs source-data fraction; include an unrelated source to test negative transfer. |
| Asynchronous optimization | **[V]** Stateless: each call takes measured rows plus `pending`. No scheduler; the caller decides when to re-propose. | **[V]** `Campaign.recommend(pending_experiments=...)`; the campaign holds measurements and caches the last recommendation. No worker scheduler found in the modules read; **[A]** that none exists elsewhere. | **[V]** Kalos core has no stateful campaign object, so asynchronous bookkeeping is the caller's job (the HTTP layer does it). | A thin `Campaign` facade in `kalos.optimization` that tracks measured, pending and cancelled runs and is serializable. | Kalos: `kalos/core/optimize.py::_sanitize_pending`. BayBE: `baybe/campaign.py`. | Python users get the loop without the HTTP service. | M | Simulated asynchronous loop with random completion order; no duplicate of an in-flight run. |
| Pending experiments | **[V]** `pending` becomes `X_pending` after clamping and code snapping; malformed rows are dropped with a logged warning; pending rows also count in the distinctness rule. `kalos/bench/pending.py` measures duplicate re-proposals with and without the block. | **[V]** `_set_X_pending` transforms the pending frame and sets `X_pending` (`_builder.py`); pending rows are not passed to non-predictive recommenders (`campaign.py`). | **[V]** A pending block of the wrong width is silently treated as "nothing pending" apart from a log line; the returned batch carries no field saying the pending guard was disabled. | Return `n_pending_considered` and a notice in the batch result. | Kalos: `kalos/core/optimize.py::_sanitize_pending`, `kalos/bench/pending.py`. BayBE: `baybe/acquisition/_builder.py::_set_X_pending`. | A caller bug cannot silently waste a round. | S | Unit test: malformed pending yields an explicit notice. |
| Numerical stability | **[V]** Jitter ladder 1e-8 → 1e-6 → 1e-4 applied for float64 with one Cholesky try per rung; condition number of K + σ²I reported, warned above 1e8, refused above 1e12 (opt-in `check_conditioning`); lengthscale and noise boundary flags; posterior variance clamped at 1e-12; thread-local GPyTorch settings. | **[V]** No jitter, conditioning or retry code on the GP fit path (`grep -rnE "jitter\|NotPSD\|ModelFittingError\|LinAlgError\|cholesky" baybe/` matches only `_rgpe.py`); relies on BoTorch defaults. Optional float32 (`use_single_precision_torch`). | **[V]** Kalos's thread-local fix monkey-patches private GPyTorch/linear_operator/BoTorch classes at import; any upstream rename breaks it. Conditioning thresholds are stated in the code to be unvalidated defaults. | Contract test pinning the patched attributes; calibrate the conditioning thresholds on a near-duplicate sweep. | Kalos: `kalos/core/surrogate.py::_install_thread_local_gp_settings`, `_fit_mll_with_retry`, `condition_report`. | Upgrade safety; evidence-based thresholds. | S | Near-duplicate design sweep: record rung used, condition number and held-out error. |
| Failure recovery | **[V]** `FitError` after the ladder is exhausted (no silent fallback to random); failed restarts recorded as `None`; linear-constraint proposals retried four times, then `RuntimeError`; cache entries fail soft; feasibility classifier falls back to "do not gate" on degenerate labels. | **[V]** Typed exceptions (`IncompatibilityError`, `InfeasibilityError`, `IncompatibleSearchSpaceError`); infeasible subsets are skipped and an error is raised only if none is feasible (`botorch/core.py`). No fit retry. | **[V]** The Kalos cold-start classifier fallback returns P(feasible) = 1 without raising; the caller must check `.fitted`. Refusal reasons are free text, not a typed enum. | Typed decision states in `kalos.reliability` (`ok`, `degraded`, `not_judged`, `refused`) with machine-readable reason codes. | Kalos: `kalos/core/surrogate.py::FitError`, `kalos/core/feasibility.py`, `kalos/core/gates.py`. BayBE: `baybe/exceptions.py`. | Callers branch on codes, not strings. | M | Planted-fault suite (`kalos/bench/faults`): each fault maps to exactly one decision state. |
| Computational performance | **[V]** Content-addressed disk cache of fitted GPs (`SurrogateCache`); threaded CV folds (`KALOS_CV_WORKERS`); baseline pruning; multi-start capped by row count; `KALOS_FAST_ACQ`. Exact GP, O(n³). | **[V]** Surrogate fit caching (comment in `base.py::get_surrogate`), cached campaign recommendations, parallel simulation runs, optional float32, optional `fpsample` (`baybe/settings.py`). | **[V]** Kalos contains no measured comparison against BayBE (`grep -ri baybe kalos pyproject.toml` returns nothing); its existing head-to-head (`kalos/bench/vs_baselines.py`) covers random, LHS, Optuna TPE, Ax and a BoTorch GP-EI arm. **[A]** BayBE's benchmarks do not include Kalos. **[A]** Exact GPs limit both to a few thousand rows. | Wall-clock and peak-memory columns in `kalos.bench.suite`; sparse or additive surrogates only if a benchmark shows the need. | Kalos: `kalos/core/model_cache.py`, `kalos/core/evaluation.py::_oof`. BayBE: `baybe/settings.py`. | Decisions on speed rest on measurements. | M | Fit and propose time vs n and d on the shared suite; same thread count for every framework. |
| Reproducibility | **[V]** Explicit local seeds for the sampler, pruning, initial conditions and repair pool, with no global RNG mutation; restart seeds recorded in `fit_diagnostics`; dependency pins in `kalos/versions.py`; a `serial` test marker for exact-equality tests. Bench modules still seed global torch (`kalos/bench/*.py`). | **[V]** A `random_seed` setting with an on-set hook (`baybe/settings.py`); every object is serializable (`SerialMixin`, `Campaign.from_config`). | **[V]** Kalos core has no serializable description of a campaign, so a run cannot be replayed from one artefact. The alternating optimizer path is unseeded. | Serializable `SearchSpace`/`Objective`/`Campaign` config plus a run manifest (seeds, versions, hardware) in `kalos.bench.suite`. | Kalos: `kalos/core/optimize.py`, `kalos/versions.py`. BayBE: `baybe/serialization/`, `baybe/settings.py`. | Any result can be regenerated from its manifest. | M | Replay test: same manifest gives bit-identical proposals on the seeded paths. |
| Testing infrastructure | **[V]** 198 entries under `tests/`; contract tests for import layers, OpenAPI drift and routes (`tests/contract/`); planted-fault suite; golden scoreboards; `slow`/`serial`/`planted_faults` markers. No property-based tests: `hypothesis` is not imported under `tests/` and is not in `pyproject.toml`. | **[V]** Hypothesis strategies for every object family (`tests/hypothesis_strategies/`, 17 modules), validation tests per object, 277 `def test_` in top-level test files, `tox.ini`, CI workflows including `benchmark.yml`. | **[V]** Kalos has no property-based testing; invariants such as "proposals are in bounds and distinct" are tested by example. | Property-based tests for the 2.0 packages (bounds, constraints, encode/decode, determinism); needs `hypothesis` added to the dev extra (shared-file change). | Kalos: `tests/contract/`, `pyproject.toml`. BayBE: `tests/hypothesis_strategies/`, `.github/workflows/`. | Edge cases found before users find them. | S | Hypothesis suite kept under the 90 s budget; shrunk counter-examples added as regression tests. |
| Docs / developer experience | **[V]** HTTP-first. Core functions take numpy arrays and index lists; docs cover operations (`docs/ARCHITECTURE.md`, `HARDENING.md`, `BENCHMARK.md`). No Python quick-start for the optimizer. | **[V]** Declarative attrs objects with validation, JSON round-trip, `Campaign.recommend` / `add_measurements` / `posterior_stats`, a simulation package (`simulate_experiment`, `simulate_scenarios`), SHAP insights, `examples/` and a Streamlit demo. | **[V]** A Python user cannot run a Kalos loop in ten lines. This is BayBE's largest usability lead. | `kalos.optimization` facade with a ten-line quick-start and runnable examples that are executed in tests. | BayBE: `baybe/campaign.py`, `baybe/simulation/`, `examples/`. | Adoption outside the HTTP service. | M | Example scripts run in CI; API docstrings state the math and the limitation. |

## Where each side is ahead

### Kalos is ahead

These exist in Kalos and have no counterpart in the BayBE modules read. For BayBE the absence is
verified by search (`grep -rnliE "conformal|calibration|coverage" baybe/` and
`grep -rnE "GroupKFold|cross_val" baybe/` return nothing) **[V]**.

- **Promotion gates that fail closed.** `kalos/core/gates.py::check_gates` blocks on a missing or
  NaN metric, separates `failed` from `not_measurable`, and lists gates that were `not_judged`
  with the reason.
- **Leakage-checked grouped cross-validation.** `kalos/core/splits.py::make_splits` keeps
  replicates of one recipe on one side of every split and asserts it
  (`assert_no_group_leakage`); `evaluation.grouped_cv_report` adds a group-level bootstrap interval.
- **Distribution-free intervals with refusal.** `kalos/core/conformal.py` implements split and
  normalized conformal quantiles and returns `available: False` with the minimum sample size
  rather than an infinite or guessed half-width.
- **Measured interval coverage.** `evaluation.interval_calibration` compares nominal and empirical
  coverage of held-out predictive intervals (predictive, not latent, standard deviation).
- **A naive-baseline floor.** `evaluation.group_mean_margin` requires the surrogate to beat the
  per-recipe mean by more than its bootstrap uncertainty.
- **Numerical guard rails.** Jitter ladder, conditioning report, boundary flags, fixed-noise path
  from replicates (table rows above).
- **Learned feasibility and outcome constraints** in the acquisition.
- **Batch distinctness with an honest short batch.**

### BayBE is ahead

- **Transfer learning** (task kernels; RGPE and prior-mean transfer in the clone).
- **Search-space modelling**: typed parameters, discrete candidate tables, chemical and custom
  encodings, a broad constraint library including equalities, cardinality and dependencies.
- **Acquisition breadth** and a **surrogate protocol** with non-GP models.
- **Objective modelling**: target transforms, match-target, desirability.
- **Declarative, serializable public API** and a **simulation/backtesting package**.
- **Property-based testing** across the object model.
- **Clone only**: symmetry-invariant kernels, per-parameter kernel overrides, an LLM-based initial
  recommender.

### Not comparable from source

Which framework finds better optima in fewer experiments is an empirical question. Neither
repository contains a run against the other. Until `kalos.bench.suite` produces one under
identical seeds, budgets and search spaces, no ranking should be stated.

## Patterns worth borrowing from other frameworks

All notes in this section are **[A] ASSUMED** (general knowledge) unless marked **[V]**. Only
BoTorch, GPyTorch and Optuna are installed; Ax, SMAC3, GPJax, do-mpc, MuJoCo, Olympus and EDBO+
are not (`importlib.metadata` lookup failed for each) **[V]**.

| Framework | Pattern worth borrowing | Mark |
| --- | --- | --- |
| BoTorch | Model / acquisition / optimizer as separate composable objects; `X_pending` and `constraints=` as first-class acquisition arguments (both already used in `kalos/core/optimize.py` **[V]**); log-space acquisition values. | [A], usage [V] |
| GPyTorch | Priors and constraints registered on modules and introspectable (`named_priors`, `named_constraints`, used in the snippet above **[V]**). Use this for an automatic "model card" of every fit. | [V] |
| Ax | Generation strategies (quasi-random start, then model-based) as declarative, serializable steps; experiment/trial status tracking (running, completed, abandoned, failed). | [A] |
| Optuna | Ask-and-tell interface; pruning of unpromising trials; pluggable storage; define-by-run conditional search spaces. TPE as a cheap non-GP baseline. | [A] |
| EDBO+ | Optimization over an explicit enumerated reaction scope with chemist-facing CSV round-trips. BayBE ships `edbo` and `edbo_smoothed` GP presets **[V]** (`presets/edbo.py`). | [A], presets [V] |
| Olympus | A registry of emulated experimental datasets and a uniform planner interface, so that planners and tasks form a benchmark matrix. | [A] |
| SMAC3 | Random-forest surrogates for conditional and categorical-heavy spaces; intensification (racing configurations across repeated noisy evaluations). | [A] |
| GPJax | GP components as pure, immutable objects with explicit parameter trees; readable derivations next to code. | [A] |
| do-mpc | Separation of model, estimator, controller and simulator; explicit parameter-uncertainty scenarios. A template for `kalos.twins` structure. | [A] |
| MuJoCo | Deterministic stepping with an explicit state object; separate model (static) from data (dynamic state); system identification against recorded trajectories. | [A] |

## Licence note

| Package | Licence | Evidence |
| --- | --- | --- |
| BayBE | Apache-2.0 | **[V]** installed metadata `License: Apache-2.0`; `LICENSE` file in the clone |
| BoTorch | MIT | **[V]** installed metadata `License-Expression: MIT` |
| GPyTorch | MIT | **[V]** installed metadata `License: MIT` |
| linear_operator | MIT | **[V]** installed metadata `License: MIT` |
| Optuna | MIT | **[V]** installed classifier `License :: OSI Approved :: MIT License` |
| PyTorch | BSD-3-Clause among others | **[V]** installed metadata `License-Expression` lists Apache-2.0, BSD-2/3-Clause, BSL-1.0, MIT |
| Ax | MIT | **[A]** |
| SMAC3 | BSD-3-Clause | **[A]** |
| GPJax | Apache-2.0 | **[A]** |
| MuJoCo | Apache-2.0 | **[A]** |
| Olympus | MIT | **[A]** |
| EDBO+ | MIT | **[A]** |
| do-mpc | LGPL-3.0 | **[A]** |

Evidence command: `.venv/bin/python -c "import importlib.metadata as m; print(m.metadata('baybe').get('License'))"`
(and the same for each installed package).

Rules followed in this work: BayBE was read for ideas only; no BayBE code is copied into Kalos.
Apache-2.0 would permit reuse with attribution and a NOTICE, but original implementations avoid
the obligation entirely. Every **[A]** licence must be confirmed from the project's own `LICENSE`
file before the package becomes a dependency; do-mpc in particular is believed to be copyleft
(LGPL), which would constrain how it may be linked, so treat it as a reference only until verified.
