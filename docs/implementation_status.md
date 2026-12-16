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
| 0 | Existing test baseline | in progress | see below |
| 1 | Competitive audit (`docs/competitive_audit.md`) | in progress | |
| 1 | Shared benchmark framework (`kalos/bench/suite`) | in progress | |
| 2 | Modular surrogate interface (`kalos/surrogates`) | in progress | |
| 2/3 | Public `Campaign` / `SearchSpace` / `Objective` API (`kalos/optimization`) | in progress | |
| 4 | Reliability decision states and calibration metrics (`kalos/reliability`) | in progress | |
| 5 | Digital twins and system identification (`kalos/twins`) | in progress | |
| 6 | Docs, examples, CI, README, CHANGELOG | not started | |
