"""CLI: `python -m kalos.bench.suite {run,report,latency} ...`."""
from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from .adapters import MAIN_METHODS, METHODS
from .problems import (
    DEV_PROBLEMS,
    EXTRA_PROBLEMS,
    MAIN_PROBLEMS,
    PROBLEMS,
    SMOKE_PROBLEMS,
)
from .runner import RESULTS_DIR, plan_units, run_pool

# tier -> (problems, methods, seeds, n_iter, q, per-problem n_iter overrides)
TIERS: dict[str, dict[str, object]] = {
    "smoke": {"problems": SMOKE_PROBLEMS, "methods": tuple(METHODS), "seeds": 2, "n_iter": 5, "q": 1,
              "overrides": {}},
    "main": {"problems": MAIN_PROBLEMS, "methods": MAIN_METHODS, "seeds": 30, "n_iter": 25, "q": 1,
             "overrides": {"hartmann6_embedded20": 15}},
    "batch": {"problems": ("hartmann6",), "methods": MAIN_METHODS, "seeds": 10, "n_iter": 8, "q": 4,
              "overrides": {}},
    "extra": {"problems": EXTRA_PROBLEMS, "methods": MAIN_METHODS, "seeds": 10, "n_iter": 20, "q": 1,
              "overrides": {}},
    # Development tier: problems that are NOT in `main` (the suite's "tuning" problems plus
    # two unused ones). Design choices are compared here; `main` is then run once.
    "dev": {"problems": DEV_PROBLEMS, "methods": ("kalos_baseline", "kalos_matern", "kalos_turbo",
                                                   "kalos_turbo_matern", "baybe_default"),
            "seeds": 15, "n_iter": 25, "q": 1, "overrides": {}},
    "full": {"problems": tuple(PROBLEMS), "methods": tuple(METHODS), "seeds": 30, "n_iter": 30, "q": 1,
             "overrides": {"hartmann6_embedded20": 20}},
}


def _csv(s: str | None) -> tuple[str, ...] | None:
    return tuple(x for x in s.split(",") if x) if s else None


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kalos.bench.suite")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="run a tier (resumable; appends to benchmarks/results/kalos2/<tier>.jsonl)")
    r.add_argument("--tier", choices=sorted(TIERS), default="smoke")
    r.add_argument("--methods")
    r.add_argument("--problems")
    r.add_argument("--seeds", type=int, help="number of seeds (0..N-1)")
    r.add_argument("--seed-start", type=int, default=0)
    r.add_argument("--iters", type=int)
    r.add_argument("--q", type=int)
    r.add_argument("--workers", type=int, default=6)
    r.add_argument("--part", help="append to <tier>.part-<PART>.jsonl instead of <tier>.jsonl "
                                  "(lets two pools run at once; `report` merges the parts)")
    p = sub.add_parser("report", help="write tables/figures for a tier and refresh docs/benchmark_results.md")
    p.add_argument("--tier", choices=sorted(TIERS), default="main")
    p.add_argument("--no-doc", action="store_true", help="write tables/figures only")
    lat = sub.add_parser("latency", help="fit / recommendation latency at n = 20..200 in 6-D + cProfile")
    lat.add_argument("--repeats", type=int, default=5)
    lat.add_argument("--sizes", default="20,50,100,200")
    a = ap.parse_args(argv)

    if a.cmd == "run":
        t = TIERS[a.tier]
        problems = _csv(a.problems) or t["problems"]
        methods = _csv(a.methods) or t["methods"]
        n_seeds = a.seeds if a.seeds is not None else t["seeds"]
        assert isinstance(n_seeds, int) and isinstance(problems, tuple) and isinstance(methods, tuple)
        n_iter = a.iters if a.iters is not None else t["n_iter"]
        q = a.q if a.q is not None else t["q"]
        assert isinstance(n_iter, int) and isinstance(q, int)
        overrides = {} if a.iters is not None else t["overrides"]
        assert isinstance(overrides, dict)
        units = plan_units(problems, methods, range(a.seed_start, a.seed_start + n_seeds), n_iter, q, overrides)
        out = RESULTS_DIR / (f"{a.tier}.part-{a.part}.jsonl" if a.part else f"{a.tier}.jsonl")
        counts = run_pool(units, out, workers=a.workers)
        print(json.dumps(counts))  # noqa: T201
        return 0
    if a.cmd == "report":
        from .report import write_report

        for path in write_report(a.tier, update_doc=not a.no_doc):
            print(path)  # noqa: T201
        return 0
    from .latency import run_latency

    print(run_latency(tuple(int(s) for s in a.sizes.split(",")), a.repeats))  # noqa: T201
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
