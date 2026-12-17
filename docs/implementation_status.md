# Kalos Engine 2.0 — implementation status

Persistent checklist. Updated after every milestone. Statuses: `done` (implemented, tested,
numbers measured), `partial` (implemented, gaps listed), `not started`, `dropped` (with reason).
Nothing here is marked `done` on the strength of a plan.

## Environment of record

- Machine: Apple M4 Max, 14 cores, 36 GB (the machine the work actually ran on).
- Python 3.12.15; torch 2.13.0, botorch 0.18.1, gpytorch 1.15.2 (pinned, `kalos/versions.py`).
- Comparators: baybe 0.15.2, optuna 5.1.0 (installed for benchmarks only).
- Branch: `feat/kalos-2.0`, cut from `refactor/engine-trim-and-speedups` @ 93857ab.

## Phase checklist

| Phase | Item | Status | Evidence / gap |
| --- | --- | --- | --- |
| 0 | Repository inspection, layer placement | done | `scripts/import_layers.py`; `tests/contract` passes |
| 0 | Existing test baseline | done | "Test baseline" below |
| 1 | Competitive audit, maths, limitations, roadmap | done | `docs/competitive_audit.md`, `mathematical_foundations.md`, `limitations.md`, `roadmap.md` |
| 1 | Benchmark framework (`kalos/bench/suite`) | partial | 10 single-objective problems x 10 methods x 30 seeds executed. `baybe_tuned` run (not better than BayBE's default). Batch, constrained and multi-objective tiers at 10 seeds. Multi-objective adapters exist for Kalos and BayBE only. No real dataset |
| 2 | Surrogate interface (`kalos/surrogates`) | partial | GP variants and classical models behind one interface. MultiTaskGP, SVGP and deep ensembles not implemented. The selection rule picked a linear/quadratic model on Hartmann-6 in 9 of 10 seeds where the GP was best in 8 (`docs/surrogates.md`) |
| 2/3 | `Campaign` / `SearchSpace` / `Objective` (`kalos/optimization`) | partial | Mixed variables, constraints, multi-objective, 13 strategies (one experimental). The first `auto` rule did not improve on `qlognei` and was worse in 20-D; it was replaced (see Phase 3). No CLI |
| 3 | Improved BO strategies | partial | `turbo_matern` (opt-in Matern kernel + trust region, now the `auto` default) is significantly better than the served strategy on 5 of 10 problems, worse on none; tied with BayBE's default on 9, worse on 1 (hartmann3). In batch mode (hartmann6, q = 4, 10 seeds) it is significantly better than the served strategy and not different from BayBE; on the constrained problem (10 seeds) it has the lowest median regret and is better than BayBE at p = 0.037 on that one problem. The served API can use the kernel (not the trust region) through the opt-in `KALOS_GP_KERNEL` flag, off by default because its scoreboard shows no benefit (`docs/gp_kernel_flag.md`). Multi-objective (2 problems, 10 seeds): Kalos and BayBE both beat Sobol, no significant difference between them. A single-start fit halves mixed-space latency but was not adopted (`turbo_matern_fit1`) |
| 4 | Reliability (`kalos/reliability`) | done for synthetic evidence | Four decision states; conformal coverage measured. Coverage at BO proposals is below nominal (GP 0.45, conformal 0.70 on Hartmann-6), reported in `docs/uncertainty_and_validation.md` |
| 4 | Transfer learning, multi-fidelity | not started | |
| 5 | Digital twins (`kalos/twins`) | done for synthetic systems | Oscillator, thermal RC, design demo and a fed-batch bioprocess twin (fit past runs, predict a proposed run; synthetic cultures only; runs may name a vessel type and one of six catalogued bioreactor instruments, neither of which changes a prediction; no instrument driver; served as the stateless `POST /api/twin/bioprocess` and shown on the kalos-web Digital twin page, not connected to `Campaign`) executed. No hardware or wet-lab data, no MuJoCo, no neural ODE, no state estimator. `kalos/twins/calibrate.py` lazily imports BayBE for the comparison calibrator |
| 5 | Performance work | not started | Latency and a cProfile were measured; no optimisation was made |
| 6 | Docs, examples, README, CHANGELOG | done | Jupyter notebooks not written |
| 6 | CI | partial | `.github/workflows/benchmarks.yml` (manual, weekly) and `pages.yml` added; the benchmark workflow has not been run on GitHub. The existing CI workflow was not changed |
| 6 | Demo site on GitHub Pages | done | https://itsbrendandang.github.io/kalos-engine/ ; Bioprocess twin workspace shows precomputed engine output for three synthetic requests (`scripts/export_site_twin.py`) with a 3-D vessel schematic; independently reviewed, blockers fixed (`docs/design-review/site/`) |
| - | Wiring into served paths | partial | `kalos.twins` is served by the stateless `POST /api/twin/bioprocess` (no persistence, no settings flag, no `trust_golden` scoreboard). `kalos.optimization`, `kalos.surrogates`, `kalos.reliability` and the benchmark suite are not used by the API |

Known deviations from the requested deliverables: `docs/architecture.md` is the existing
`docs/ARCHITECTURE.md` with a 2.0 section appended (same file on a case-insensitive filesystem,
upper-case name on GitHub); `uv.lock` was not regenerated for the `compare` extra.

## Final verification (integrated tree, with the same uncommitted non-2.0 edits present)

- `ruff check` on every new package, test directory and example: clean. `mypy`: no issues in 238 source files.
- `KALOS_TORCH_THREADS=1 pytest -n 8 -m "not serial"` (after the Matern change, machine kept
  awake with `caffeinate`): **3884 passed, 14 failed, 109 errors, 8 skipped, 2 xfailed** in 389 s.
  The 109 errors and 13 of the 14 failures are the same auth / LLM-provider tests as the baseline
  below. The 14th was
  `tests/test_jobs_api.py::test_a_running_job_does_not_stop_the_same_tenant_submitting_another`.
  An earlier version of this page called it load-dependent; that was wrong. Run alone it crashed
  the test worker with a segmentation fault in about 2 of 3 runs: the test queued a second job,
  the runner started its thread, and the fixture closed the store's SQLite connection while that
  thread was reading. The test now waits for the second job (12 of 12 isolated runs pass). The
  crash was in the test's own setup; production workers are separate processes.
- Full suite re-run after that fix (same command): **3883 passed, 14 failed, 109 errors, 8 skipped,
  2 xfailed** in 402 s. `test_jobs_api.py` passes. The 14 failures are exactly the baseline's
  files below, including one in `tests/test_security_and_memory_fixes.py` (an untracked file that
  is not part of this work), which passed in the previous run and failed in this one and in the
  baseline; it was not investigated.
- Full suite after the third round (flag, multi-objective adapters and fix): **3893 passed, 13
  failed, 109 errors, 8 skipped, 2 xfailed** in 559 s. All failures and errors are in the baseline's
  auth / LLM-provider files; `test_security_and_memory_fixes.py` passed this time.
- `pytest -m serial`: 6 passed, 6 skipped, 1 xpassed.

## Test baseline (before any 2.0 module is imported by existing code)

Command: `KALOS_NO_PAID_CALLS=1 KALOS_STATE_DIR=$(mktemp -d) KALOS_TORCH_THREADS=1 pytest -n 4 -m "not serial"`
(new 2.0 test directories excluded), run on the working tree as found, which carried
uncommitted edits to 22 existing files that are not part of this work.

Result: 3352 passed, 14 failed, 109 errors, 8 skipped, 2 xfailed in 722 s.

- All 109 errors are `tests/test_cross_tenant_isolation_jwt.py`: the test server exits with
  `ProductionConfigError: KALOS_ENV=production requires KALOS_ANON_SALT`.
- The 14 failures are in `test_llm_cascade.py` (6), `test_llm_providers.py` (2), `test_jwt_auth.py` (2),
  `test_security_and_memory_fixes.py`, `test_harmonize_hardening.py`,
  `test_cross_tenant_isolation_jwt.py`, `test_cross_tenant_isolation.py` (1 each).
- Every failing file is in the auth / LLM-provider / settings area touched by the uncommitted
  edits; none imports a 2.0 package. Not yet re-run on a clean checkout, so "pre-existing on the
  committed tree" is unverified.

## Findings from the audit that need a decision (not changed here)

- The served continuous GP is BoTorch's default RBF kernel without an output scale. The
  `gp_shape.py` docstring that said Matern is corrected. Whether the served API should move to the
  Matern kernel is open: it needs a flag in `kalos/config/settings.py` and a `trust_golden`
  scoreboard, and that settings file carries uncommitted edits that are not part of this work.
- Mixed-space ask latency is 1.16 s against BayBE's 0.25 s on mixed_branin_cat4. An earlier
  version of this page guessed the acquisition step; a profile shows about 90 % of it is the GP
  fit (three hyperparameter starts of the mixed kernel). One start is faster but not clearly as
  good (`docs/benchmark_results.md`, third round), so the gap is open.
- `kalos/core/conformal.py::q_from_residuals` returns the largest residual when there are too few
  calibration points. The served analysis now has the opt-in `KALOS_CONFORMAL_STRICT_SMALL_N`
  flag (off by default) that reports no half-width in that case. The function itself and its two
  callers in `kalos/scale/readout.py` are unchanged (one already requires 10 residuals; the other was not examined).
