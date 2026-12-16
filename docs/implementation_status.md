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

| Phase | Item | Status | Evidence |
| --- | --- | --- | --- |
| 0 | Repository inspection, layer placement for new packages | done | `scripts/import_layers.py` |
| 0 | Existing test baseline | done | see "Test baseline" below |
| 1 | Competitive audit, math foundations, limitations, roadmap | done | `docs/competitive_audit.md`, `docs/mathematical_foundations.md`, `docs/limitations.md`, `docs/roadmap.md` |
| 1 | Shared benchmark framework (`kalos/bench/suite`) | in progress | |
| 2 | Modular surrogate interface (`kalos/surrogates`) | in progress | |
| 2/3 | Public `Campaign` / `SearchSpace` / `Objective` API (`kalos/optimization`) | in progress | |
| 4 | Reliability decision states and calibration metrics (`kalos/reliability`) | in progress | |
| 5 | Digital twins and system identification (`kalos/twins`) | in progress | |
| 6 | Docs, examples, CI, README, CHANGELOG | not started | |
| 6 | Demo site on GitHub Pages | done | https://itsbrendandang.github.io/kalos-engine/ (`site/`, `.github/workflows/pages.yml`) |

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

- The continuous GP is BoTorch's default RBF kernel without an output scale; docstrings in
  `kalos/core/surrogate.py` and `kalos/core/gp_shape.py` say Matern.
- `kalos/core/conformal.py::q_from_residuals` returns the largest residual instead of refusing when
  there are too few calibration points. Fixing it changes user-facing output, so it needs an opt-in
  flag and a `scripts/trust_golden.py` scoreboard.
