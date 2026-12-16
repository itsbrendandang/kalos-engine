"""Recommendation-latency baseline: one ask at n = 20, 50, 100, 200 points in 6-D.

For each (method, n, repeat) a fresh adapter is told n scrambled-Sobol points of
Hartmann6 (SYNTHETIC, noiseless) and asked for one point. `ask_s` is the wall time of
that ask (it includes the model fit for every method, because all three refit on ask);
`fit_s` / `acq_s` are the adapter's own split where it exposes one (BayBE does not).
Single process, torch threads = 1. Timings taken while other benchmark workers share
the machine are noisy; the JSON records the 1-minute load average at measurement time.

Also writes a cProfile of one `kalos_baseline` ask at n = 100 (top 15 by cumulative time).
"""
from __future__ import annotations

import cProfile
import io
import json
import os
import pstats
import time
from pathlib import Path
from typing import Any

import numpy as np

from .adapters import make_optimizer
from .problems import get_problem, initial_design
from .runner import RESULTS_DIR, environment
from .stats import describe

LATENCY_METHODS = ("kalos_baseline", "baybe_default", "botorch_reference")


def _one_ask(method: str, n: int, seed: int) -> dict[str, Any]:
    prob = get_problem("hartmann6")
    space = prob.space()
    X = initial_design(space, seed, n)
    y = prob.observe(X, seed, 0)
    opt = make_optimizer(method, space, seed, 1)
    t0 = time.perf_counter()
    opt.tell(X, y)
    tell_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    opt.ask(1, np.empty((0, prob.dim)))
    return {"ask_s": time.perf_counter() - t0, "tell_s": tell_s, "fit_s": opt.last_fit_s, "acq_s": opt.last_acq_s}


def run_latency(sizes: tuple[int, ...] = (20, 50, 100, 200), repeats: int = 5,
                out_dir: Path = RESULTS_DIR) -> Path:
    import torch

    torch.set_num_threads(1)
    import warnings

    warnings.filterwarnings("ignore")
    out_dir.mkdir(parents=True, exist_ok=True)
    _one_ask("kalos_baseline", 20, 999)  # warm-up: imports and first-call overheads
    _one_ask("baybe_default", 20, 999)
    _one_ask("botorch_reference", 20, 999)
    rows: list[dict[str, Any]] = []
    for n in sizes:
        for method in LATENCY_METHODS:
            raw: list[dict[str, Any]] = []
            err = None
            for rep in range(repeats):
                try:
                    raw.append(_one_ask(method, n, rep))
                except Exception as e:  # recorded, not dropped
                    err = f"{type(e).__name__}: {e}"
                    break
            row: dict[str, Any] = {"method": method, "n": n, "dim": 6, "repeats_done": len(raw), "error": err,
                                   "load_avg_1m": os.getloadavg()[0], "raw": raw}
            for k in ("ask_s", "tell_s", "fit_s", "acq_s"):
                vals = [r[k] for r in raw if r[k] is not None]
                row[k] = describe(vals) if vals else None
            rows.append(row)
            print(f"n={n:<4} {method:<18} ask median={row['ask_s']['median'] if row['ask_s'] else None}",  # noqa: T201
                  flush=True)

    # cProfile of one kalos_baseline ask at n = 100
    prob = get_problem("hartmann6")
    space = prob.space()
    X = initial_design(space, 0, 100)
    opt = make_optimizer("kalos_baseline", space, 0, 1)
    opt.tell(X, prob.observe(X, 0, 0))
    pr = cProfile.Profile()
    pr.enable()
    opt.ask(1, np.empty((0, 6)))
    pr.disable()
    buf = io.StringIO()
    pstats.Stats(pr, stream=buf).strip_dirs().sort_stats("cumulative").print_stats(15)
    (out_dir / "kalos_baseline_ask_n100_cprofile.txt").write_text(buf.getvalue())
    path = out_dir / "latency.json"
    path.write_text(json.dumps({
        "what": "one ask after telling n Sobol points of Hartmann6 (6-D, synthetic); torch threads = 1",
        "command": f"python -m kalos.bench.suite latency --sizes {','.join(map(str, sizes))} --repeats {repeats}",
        "env": environment(), "rows": rows,
        "profile_file": "kalos_baseline_ask_n100_cprofile.txt",
        "profile_split": {"fit_s": opt.last_fit_s, "acq_s": opt.last_acq_s},
    }, indent=1))
    return path
