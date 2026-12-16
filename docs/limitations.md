# Limitations

Current limitations and technical debt in the Kalos numerical core, found by reading the code on
branch `feat/kalos-2.0` (base commit `d13aec7`). Every item cites the file that shows it. Items are
facts about the code as it stands, not about the planned 2.0 packages.

Severity: **High** can produce a wrong or misleading number for a user. **Medium** restricts what
can be modelled or risks silent behaviour change. **Low** is debt or documentation.

The derivations behind the statistical items are in `docs/mathematical_foundations.md`; the
comparison with BayBE is in `docs/competitive_audit.md`.

## Statistical validity

| # | Severity | Limitation | Evidence |
| --- | --- | --- | --- |
| S1 | High | `q_from_residuals` returns the largest residual when there are too few calibration points to certify the requested level (for example 5 points at 90%), instead of refusing. The normalized variant refuses correctly. The helper is called from `kalos/analysis/stages/trust.py` (guarded only against an empty array) and `kalos/scale/readout.py`. | `kalos/core/conformal.py::q_from_residuals`; `python -c "from kalos.core.conformal import q_from_residuals; print(q_from_residuals([1,2,3,4,5], 0.1))"` prints `5.0` |
| S2 | High | Conformal coverage is guaranteed only under exchangeability. Proposals are selected by the acquisition, and calibration scores come from fold models, so the guarantee does not hold at proposals. No covariate-shift correction is implemented. | `kalos/core/conformal.py` (module comment); `kalos/core/optimize.py` |
| S3 | Medium | GP hyperparameters are a point (MAP) estimate. Posterior variance ignores hyperparameter uncertainty and is too narrow at small n. | `kalos/core/surrogate.py::_fit_mll_with_retry` (`fit_gpytorch_mll`) |
| S4 | Medium | Outcome standardization uses plug-in mean and standard deviation; their uncertainty is not propagated. | `kalos/core/surrogate.py::Surrogate.fit` (`Standardize(m=1)`) |
| S5 | Medium | Interval calibration assumes Gaussian predictive distributions and pools rows from different fold models. It is a diagnostic. | `kalos/core/evaluation.py::interval_calibration` (docstring) |
| S6 | Medium | Gate thresholds (Spearman 0.20, AUC 0.65, ECE 0.15, Brier 0.25, 20 runs for ECE) are fixed conventions. The repository does not derive them from a target error rate. | `kalos/core/gates.py::GatesConfig` |
| S7 | Medium | The headline skill metric is rank correlation. It is blind to bias and to scale errors in predictions. | `kalos/core/evaluation.py::grouped_cv_report` |
| S8 | Medium | Fixed noise from replicates is treated as known. With few replicates the variance estimate is itself noisy, and the pooled estimate assumes equal noise across recipes. | `kalos/core/replicates.py::estimate_noise_floor` (docstring) |

## Modelling

| # | Severity | Limitation | Evidence |
| --- | --- | --- | --- |
| M1 | Medium | One surrogate class, one kernel family, not selectable. No surrogate interface. | `kalos/core/surrogate.py::Surrogate` |
| M2 | Medium | Kernel and priors are inherited from the pinned BoTorch defaults (RBF, no output scale, dimension-scaled LogNormal lengthscale prior). A BoTorch upgrade can change the model with no Kalos code change, and no test pins them. | `kalos/core/surrogate.py::Surrogate.fit` passes no `covar_module`; snippet in `docs/competitive_audit.md` |
| M3 | Medium | Inferred noise is homoscedastic and Gaussian. Heteroscedasticity is diagnosed but not modelled; there is no outlier-robust likelihood. | `kalos/core/surrogate.py`; `kalos/core/replicates.py::heteroscedasticity_report` |
| M4 | Medium | Categorical levels are equally dissimilar; no descriptors, ordering or embeddings. No ordered discrete-numeric parameter type. | `kalos/core/surrogate.py::_build_mixed_gp` |
| M5 | Medium | No transfer learning or multi-task model in `kalos/core`. | `grep -rniE "MultiTaskGP\|IndexKernel" kalos/core` returns nothing |
| M6 | Medium | Multi-objective models are independent per objective; correlation between objectives is ignored. | `kalos/core/multiobjective.py::MultiObjectiveSurrogate.fit` (`ModelListGP`) |
| M7 | Medium | The feasibility classifier is a linear logit, so the feasible region it can represent is a half-space in standardized inputs. On degenerate labels it returns P(feasible) = 1 without raising; the caller must check `.fitted`. | `kalos/core/feasibility.py::FeasibilityClassifier` |
| M8 | Low | No input warping or log-scaled parameters; no outcome transforms other than standardization and sign. | `kalos/core/surrogate.py` |
| M9 | Low | Exact GP inference, cubic in rows. Multi-start is disabled above 1000 rows. | `kalos/core/surrogate.py::proposal_restarts` |

## Optimization

| # | Severity | Limitation | Evidence |
| --- | --- | --- | --- |
| O1 | Medium | Single acquisition per path: qLogNEI (single objective) and qLogNEHVI (multi-objective). No exploration-only, UCB, Thompson or information-based strategy. | `kalos/core/optimize.py`, `kalos/core/multiobjective.py` |
| O2 | Medium | The served multi-objective path has no near-duplicate repair, no feasibility gate and no outcome constraint. A batch can contain repeated points. (`kalos.optimization.Campaign` replaces duplicates from a scored pool; the core function is unchanged.) | `kalos/core/multiobjective.py::propose_multiobjective` |
| O3 | Medium | With more than 64 free categorical combinations the optimizer is BoTorch's alternating local search, which takes no seed in 0.18 and draws from the global torch generator. Results on that path are not reproducible from the `seed` argument. | `kalos/core/optimize.py::_optimize_mixed` (comment) |
| O4 | Medium | Linear constraints are refused when more than 64 free categorical combinations exist. No linear equalities, cardinality or dependency constraints. | `kalos/core/optimize.py::propose_batch` |
| O5 | Medium | The q-batch feasibility gate multiplies per-point probabilities as if independent. | `kalos/core/optimize.py::_FeasibilityGatedLogNEI` (docstring) |
| O6 | Low | A pending block of the wrong width is discarded with a log warning only; the returned batch does not report that the pending guard was off. | `kalos/core/optimize.py::_sanitize_pending` |
| O7 | Low | The default hypervolume reference point is a heuristic (worst observed minus 10% of the span); proposals depend on it. | `kalos/core/multiobjective.py::default_ref_point` |
| O8 | Low | The outcome constraint treats target and constraint outcomes as independent. | `kalos/core/optimize.py::propose_batch` (`ModelListGP`) |

## Numerical and technical debt

| # | Severity | Limitation | Evidence |
| --- | --- | --- | --- |
| N1 | Medium | Thread-local GP settings are installed by monkey-patching private classes of GPyTorch, linear_operator and BoTorch at import time. An upstream rename breaks this silently or at import. | `kalos/core/surrogate.py::_install_thread_local_gp_settings` |
| N2 | Medium | Conditioning thresholds (warn 1e8, refuse 1e12) are stated in the code to be defaults, not validated values. The check is opt-in and off for CV folds. | `kalos/core/surrogate.py` (`COND_WARN`, `COND_REFUSE` comment) |
| N3 | Low | Docstrings describe the continuous kernel as Matern; the fitted kernel is RBF. `gp_shape.py` reasons about "the Matern kernel"; the ARD interpretation still holds, the name does not. | `kalos/core/surrogate.py` (fit docstring), `kalos/core/gp_shape.py` (module docstring) |
| N4 | Low | The objective used to compare restarts includes log-prior terms and is divided by n; code and diagnostics call it `restart_mll`. | `kalos/core/surrogate.py::_mll_value`; GPyTorch `ExactMarginalLogLikelihood` |
| N5 | Low | `evaluation._oof` falls back to the data envelope when `bounds` is omitted, so CV can evaluate a different input transform than the deployed model. | `kalos/core/evaluation.py::_oof` |
| N6 | Low | The surrogate cache key contains the Kalos engine version but no torch, BoTorch or GPyTorch version. It relies on the dependency pins moving together with the engine version. | `kalos/core/model_cache.py` (key construction) |
| N7 | Low | Benchmark modules seed the global torch and numpy generators, unlike the core's local generators. | `kalos/bench/benchmark.py`, `pool.py`, `pending.py`, `real_data.py`, `vs_baselines.py` |
| N8 | Low | Core APIs are positional numpy arrays plus index lists (`cat_dims`, `fixed_features`), which is easy to misuse and not serializable. | `kalos/core/optimize.py::propose_batch` signature |
| N9 | Low | There are no property-based tests: the `hypothesis` library is not imported anywhere under `tests/` and is not a declared dependency. | `grep -rnE "^\s*(import hypothesis\|from hypothesis)" tests` returns nothing; `grep -n hypothesis pyproject.toml` returns nothing |

## Not established

- No benchmark in this repository compares Kalos with BayBE. Any statement about relative
  optimization performance is unsupported until `kalos.bench.suite` produces one.
- `kalos/scale/transfer.py` was not audited; item M5 concerns `kalos/core` only.
- Whether the response built in `kalos/analysis/stages/trust.py` labels the S1 case downstream was
  not traced.

## Requests for shared-file changes

These files belong to other owners; the changes are recommended, not made here.

1. `kalos/core/surrogate.py`, `kalos/core/gp_shape.py`: correct "Matern" to "RBF" in docstrings (N3).
2. `kalos/core/conformal.py::q_from_residuals`: return a refusal, or raise, when
   `finite_sample_rank(n, alpha) > n` (S1). This changes user-facing output, so it needs an opt-in
   flag and a `scripts/trust_golden.py` before/after scoreboard.
