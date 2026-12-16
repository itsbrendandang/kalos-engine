"""Kalos 2.0 benchmark suite: shared problems, one ask/tell adapter per optimiser, a
resumable runner, paired statistics and a report generator.

    python -m kalos.bench.suite run --tier smoke
    python -m kalos.bench.suite run --tier main --seeds 30 --workers 6
    python -m kalos.bench.suite report --tier main

Methodology: docs/benchmark_methodology.md. Results: docs/benchmark_results.md.
Heavy dependencies (torch, botorch, baybe, optuna, matplotlib) are imported inside
the functions that need them.
"""
