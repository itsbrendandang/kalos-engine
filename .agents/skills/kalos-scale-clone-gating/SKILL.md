---
name: kalos-scale-clone-gating
description: Work on Kalos 6-stage scale-up gating, categorical clone transfer, MultiScaleTransferGP, Clone x Scale rank-reversal divergence, stage-scoped PDL drift blockers, and opt-in ML feature flags. Not for HTTP proxy UI or literature curation.
---

# Kalos scale-up and clone divergence gating

Read `AGENTS.md` and `docs/ARCHITECTURE.md` before changing stage gates or modeling behavior.

## Scale-up and divergence modules

- Multi-scale transfer and categorical clone encoding live in `kalos/scale/transfer.py` (`MultiScaleTransferGP` candidate alongside baseline `"v0"`).
- Divergence and rank-reversal metrics live in `kalos/scale/readout.py` (`compute_clone_scale_divergence` and `build_divergence`).
- Multi-scale benchmark fixtures and evaluation harness live in `kalos/scale/evaluation.py` (keep synthetic benchmarks explicitly marked `wet_lab_verified: False` until real multi-scale lab data is run).
- Scale HTTP endpoints live in `kalos/api/routers/scale.py` (never coerce categorical `clone` parameters through `float()`).
- Stage scope `[min_L, max_L]`, strain confounding, passage/PDL drift (`_compute_passage_drift` grouped with `scale_label`), and gate evaluation live in `kalos/campaigns/stages.py`.
- Stage gate HTTP routes (`PUT /api/campaigns/{id}/gates/{gate}`) live in `kalos/api/routers/gates.py`.

## Gating and scientific honesty rules

- **Goal awareness:** Resolve campaign goal (`maximize` vs `minimize`) and forward `maximize` into `compute_clone_scale_divergence` so top-clone inversion matches the actual optimization direction.
- **Fail-closed stage scoping:** Include missing-volume clone labels in the stage blocking set so unscaled clones are never silently exempted, while scoping known-scale drift and strain blockers to `stage_scope.clones` and the stage `[min_L, max_L]` window. Unresolved critical blockers return `409 gate_blocked` unless explicit `override: true` and `override_reason` are recorded in append-only `gate_decisions`.
- **No silent ML behavior shifts (`AGENTS.md` section 2):** Opt-in ML features in `kalos/config/settings.py` (`KALOS_FRONTIER_ENGINE`, `KALOS_HIERARCHICAL_BATCH_GP`, `KALOS_TOBIT_CENSORED`, `KALOS_CALIBRATION_MODE`) stay OFF by default until backed by before/after scoreboards.
- **No LOD/2 imputation:** Never invent numeric limits for symbolic `<LOD`/`BLQ` cells (`kalos/analysis/stages/prepare.py`, `kalos/analysis/stages/propose.py`, `kalos/analysis/stages/trust.py`). Only model explicit numeric bounds or explicit `setup["lod"]`, and label standard-GP uncensored CV calibration honestly when Tobit proposals are active (`kalos/analysis/run.py`).

## Verification

```sh
/Users/brendandang/kalos/kalos-engine/.venv/bin/pytest -q \
  tests/test_scale_clone_gating.py tests/test_multiscale_benchmark_harness.py \
  tests/test_ml_frontier_wiring.py tests/test_cqa_bo_http.py \
  tests/test_gates_api.py tests/test_clones_api.py
/Users/brendandang/kalos/kalos-engine/.venv/bin/python scripts/import_layers.py
```
