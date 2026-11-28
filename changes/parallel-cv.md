### Changed - cross-validation folds fit in parallel worker processes

- Grouped-CV fold fits run in a pool of worker processes (`KALOS_CV_WORKERS`, default the CPUs divided by `KALOS_TORCH_THREADS`; `1` fits them in the engine process). A benchmark's daemon worker fits the folds in its own process. This replaces the thread-based `n_workers` / `cv_workers_setting()` (default 1) that the Phase 2 pipeline added.
- Each worker fits on the engine's torch thread count from the engine's torch RNG state, and a fold that draws from the RNG makes the later folds refit here, so the outputs are byte-identical to fitting the folds one after another: `scripts/trust_golden.py` output and a full analysis of `examples/synthetic_bioprocess` match main at 1 and 4 torch threads.
- TIMING
