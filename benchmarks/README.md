# benchmarks/

Stored benchmark outputs. Code lives in `kalos/bench/`.

| path | what | produced by |
|---|---|---|
| `results/vs_baselines*.{json,csv,txt}`, `results/coverage_at_proposals_*`, `results/trust_leaks_*` | the earlier, separately pre-registered benchmarks | `python -m kalos.bench ...` (see `docs/BENCHMARK.md`) |
| `results/kalos2/<tier>.jsonl` | Kalos 2.0 suite: one JSON line per (problem, method, seed) unit, every attempt, including crashes and `unavailable` units | `python -m kalos.bench.suite run --tier <tier>` |
| `results/kalos2/<tier>.part-*.jsonl` | same schema, written by `run --part NAME` so two pools never share a file; `report` merges them | same |
| `results/kalos2/<tier>_tables.md`, `<tier>_summary.json`, `figures/<tier>_*.png` | generated tables, statistics and figures | `python -m kalos.bench.suite report --tier <tier>` |
| `results/kalos2/latency.json`, `kalos_baseline_ask_n100_cprofile.txt` | recommendation-latency baseline and profile | `python -m kalos.bench.suite latency` |
| `results/kalos2/logs/` | stdout of the runs | |

All Kalos 2.0 suite problems are synthetic test functions. Methodology:
`docs/benchmark_methodology.md`. Reading of the results: `docs/benchmark_results.md`.

## Unit record (schema 1)

`problem, method, seed, n_init, n_iter, q, category, dim, status` (`ok` | `failed` |
`unavailable` | `unsupported`), `error`, `traceback`, per-round lists `best_true`,
`regret`, `cum_regret`, `ask_s`, `tell_s`, `fit_s`, `acq_s`, `hv`, and
`init_best_true`, `f_star`, `final_regret`, `final_hv`, `max_hv`,
`n_failed_evaluations`, `n_constraint_violations`, `wall_s`, `peak_rss_mb`,
`env` (CPU, core count, Python, package versions, git SHA at launch).

`f_star` is written to the record by the runner after the fact; optimisers never see it.

## Reproduce

```bash
export KALOS_NO_PAID_CALLS=1 KALOS_TORCH_THREADS=1 KALOS_STATE_DIR=$(mktemp -d)
.venv/bin/python -m kalos.bench.suite run --tier smoke
.venv/bin/python -m kalos.bench.suite run --tier main --seeds 30 --workers 6   # resumable
.venv/bin/python -m kalos.bench.suite report --tier main
```

To re-run from scratch, move the existing `<tier>.jsonl` aside first: the runner skips
units already recorded. Never delete individual lines; the raw file is the audit trail.
