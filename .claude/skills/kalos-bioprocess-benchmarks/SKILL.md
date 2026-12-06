---
name: kalos-bioprocess-benchmarks
description: Run Kalos bioprocess benchmarks, multi-scale transfer evaluations, prospective track-record scoring, and before/after ML flag evaluations while enforcing data rights and wet-lab honesty rules.
---

# Kalos bioprocess benchmarks and validation

Read `AGENTS.md` (sections 1–3) and `docs/DATA_RIGHTS.md` before adding external datasets or promoting modeling flags.

## Benchmark suites and scoring

- Core frontier, coverage, real-data, and trust-leak benchmarks live under `kalos/bench/`.
- Multi-scale leave-one-scale-out and synthetic CHO benchmark harnesses live in `kalos/scale/evaluation.py` (compare `multi_scale_gp` against `"v0"`).
- Prospective round scoring and intra-class correlation (`ICC`) tracking live in `kalos/campaigns/track_record.py`.
- Baseline regression diffs run via `scripts/trust_golden.py`.

## Evidence and flag promotion checklist

1. Never present synthetic benchmarks or literature-curated retrospective replays as prospective wet-lab runs (`wet_lab_verified` stays `False` until actual lab experiments execute).
2. Before turning any opt-in modeling flag (`KALOS_FRONTIER_ENGINE`, `KALOS_TOBIT_CENSORED`, `KALOS_HIERARCHICAL_BATCH_GP`, `KALOS_CALIBRATION_MODE`, `calibrate_uncertainty`) on by default in `kalos/config/settings.py` or `kalos/analysis/operating_ranges.py`, run `kalos/bench/` and `scripts/trust_golden.py` to record before/after accuracy, interval width, coverage, and runtime metrics.
3. Record provenance and license terms in `docs/DATA_RIGHTS.md` for every external dataset loaded into benchmarks.

## Verification

```sh
/Users/brendandang/kalos/kalos-engine/.venv/bin/pytest -q \
  tests/test_multiscale_benchmark_harness.py \
  tests/test_ml_frontier_wiring.py tests/test_scale_clone_gating.py
```
