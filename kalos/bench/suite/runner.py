"""Run one (problem, method, seed) unit, or a resumable process pool of them.

Protocol per unit:

1. `initial_design(space, seed, n_init)` - the same rows for every method.
2. Observe them (noise index 0..n_init-1) and `tell` the non-failed ones.
3. `n_iter` rounds of `ask(q)` -> observe (noise index continues) -> `tell`.

Recorded per round: best-so-far TRUE (noiseless) value over every evaluated,
non-failed, a-priori-feasible point (initial design included), simple regret,
cumulative regret of the asked points, ask latency, tell time, and the adapter's own
fit / acquisition split where it exposes one. A crash is a recorded unit with
`status="failed"`, the exception text and the curve up to the crash; it is never a
dropped seed. Failed evaluations (NaN) consume budget and are withheld from `tell`.

Peak RSS is `resource.getrusage(RUSAGE_SELF).ru_maxrss` of a worker process that
runs exactly one unit (`max_tasks_per_child=1`), so it includes interpreter and
library imports; compare methods by difference, not absolute value.
"""
from __future__ import annotations

import importlib.metadata as md
import json
import os
import platform
import resource
import subprocess
import sys
import time
import traceback
import warnings
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from .adapters import AdapterUnavailable, AdapterUnsupported, make_optimizer
from .problems import default_n_init, get_problem, initial_design

RESULTS_DIR = Path("benchmarks/results/kalos2")
TARGET_FRACTION = 0.1  # pre-registered: target = f* + 0.1 * (best of initial design - f*)
SCHEMA = 1


def _pkg(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def environment() -> dict[str, Any]:
    """Hardware, package versions and git SHA (computed once in the parent)."""
    cpu = platform.processor() or platform.machine()
    sha = None
    try:
        cpu = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,  # noqa: S607
                             text=True, check=True).stdout.strip() or cpu
    except (OSError, subprocess.CalledProcessError):
        pass
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,  # noqa: S607
                             check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        pass
    return {
        "python": platform.python_version(), "platform": platform.platform(), "cpu": cpu,
        "cpu_count": os.cpu_count(), "git_sha": sha,
        "packages": {p: _pkg(p) for p in ("torch", "botorch", "gpytorch", "numpy", "scipy", "pandas",
                                           "baybe", "optuna")},
    }


def _peak_rss_mb() -> float:
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1024**2 if sys.platform == "darwin" else 1024)  # bytes on macOS, KiB on Linux


def unit_key(u: dict[str, Any]) -> tuple[Any, ...]:
    return (u["problem"], u["method"], int(u["seed"]), int(u["n_init"]), int(u["n_iter"]), int(u["q"]))


def run_unit(problem: str, method: str, seed: int, n_init: int | None = None, n_iter: int = 25,
             q: int = 1, env: dict[str, Any] | None = None) -> dict[str, Any]:
    """Run one unit and return its JSON-serialisable record (never raises for method errors)."""
    import torch

    torch.set_num_threads(1)
    warnings.filterwarnings("ignore")
    prob = get_problem(problem)
    space = prob.space()
    n0 = default_n_init(prob.dim) if n_init is None else int(n_init)
    rec: dict[str, Any] = {
        "schema": SCHEMA, "problem": problem, "method": method, "seed": int(seed), "n_init": n0,
        "n_iter": int(n_iter), "q": int(q), "category": prob.category, "dim": prob.dim,
        "status": "ok", "error": None, "traceback": None, "env": env,
        "started_unix": time.time(),
    }
    X0 = initial_design(space, seed, n0)
    y0 = prob.observe(X0, seed, 0)
    true0 = prob.true_value(X0)
    ok0 = np.isfinite(y0 if prob.n_obj == 1 else y0.sum(1))
    all_true = [true0[ok0]]
    n_failed_eval = int((~ok0).sum())
    n_violations = 0
    cum_regret = 0.0
    curves: dict[str, list[Any]] = {k: [] for k in (
        "best_true", "regret", "cum_regret", "ask_s", "tell_s", "fit_s", "acq_s", "hv")}

    def best_now() -> float | None:
        if prob.n_obj > 1:
            return None
        vals = np.concatenate(all_true)
        return float(vals.min()) if len(vals) else None

    def hv_now() -> float | None:
        if prob.n_obj == 1 or prob.ref_point is None:
            return None
        from .stats import hypervolume_2d

        return hypervolume_2d(np.vstack(all_true), prob.ref_point)

    rec["init_best_true"] = best_now()
    rec["init_hv"] = hv_now()
    rec["f_star"] = prob.f_star
    rec["max_hv"] = prob.max_hv
    t_unit = time.perf_counter()
    try:
        opt = make_optimizer(method, space, seed, n_iter * q)
        t0 = time.perf_counter()
        if prob.n_obj == 1:
            opt.tell(X0[ok0], y0[ok0])
        rec["init_tell_s"] = time.perf_counter() - t0
        k = n0
        for _ in range(n_iter):
            t0 = time.perf_counter()
            X = np.atleast_2d(np.asarray(opt.ask(q, np.empty((0, prob.dim))), float))
            ask_s = time.perf_counter() - t0
            if X.shape != (q, prob.dim):
                raise RuntimeError(f"ask returned shape {X.shape}, expected {(q, prob.dim)}")
            lo, hi = space.bounds
            if not (np.all(lo - 1e-9 <= X) and np.all(hi + 1e-9 >= X)):
                raise RuntimeError("ask returned a point outside the box")
            feas = space.feasible(X)
            n_violations += int((~feas).sum())
            y = prob.observe(X, seed, k)
            k += q
            okr = np.isfinite(y if prob.n_obj == 1 else y.sum(1))
            n_failed_eval += int((~okr).sum())
            tv = prob.true_value(X)
            counted = okr & feas  # an infeasible or failed point cannot be the incumbent
            all_true.append(tv[counted])
            if prob.n_obj == 1 and prob.f_star is not None:
                # failed / infeasible evaluations are charged the regret of the initial best
                init_gap = (rec["init_best_true"] - prob.f_star) if rec["init_best_true"] is not None else 0.0
                cum_regret += float(np.where(counted, tv - prob.f_star, init_gap).sum())
            t0 = time.perf_counter()
            if prob.n_obj == 1:
                if okr.any():
                    opt.tell(X[okr], y[okr])
                if (~okr).any() and hasattr(opt, "discard"):
                    opt.discard(X[~okr])
            tell_s = time.perf_counter() - t0
            b = best_now()
            curves["best_true"].append(b)
            curves["regret"].append(None if b is None or prob.f_star is None else b - prob.f_star)
            curves["cum_regret"].append(cum_regret if prob.n_obj == 1 else None)
            curves["ask_s"].append(ask_s)
            curves["tell_s"].append(tell_s)
            curves["fit_s"].append(opt.last_fit_s)
            curves["acq_s"].append(opt.last_acq_s)
            curves["hv"].append(hv_now())
    except AdapterUnavailable as e:
        rec["status"], rec["error"] = "unavailable", str(e)
    except AdapterUnsupported as e:
        rec["status"], rec["error"] = "unsupported", str(e)
    except Exception as e:  # a crash is a recorded failure, not a dropped seed
        rec["status"], rec["error"] = "failed", f"{type(e).__name__}: {e}"
        rec["traceback"] = traceback.format_exc()[-2000:]
    rec.update(curves)
    rec["rounds_completed"] = len(curves["best_true"])
    rec["final_best_true"] = curves["best_true"][-1] if curves["best_true"] else None
    rec["final_regret"] = curves["regret"][-1] if curves["regret"] else None
    rec["final_hv"] = curves["hv"][-1] if curves["hv"] else None
    rec["n_failed_evaluations"] = n_failed_eval
    rec["n_constraint_violations"] = n_violations
    rec["wall_s"] = time.perf_counter() - t_unit
    rec["peak_rss_mb"] = _peak_rss_mb()
    return rec


def _worker(args: tuple[str, str, int, int | None, int, int, dict[str, Any] | None]) -> dict[str, Any]:
    os.environ.setdefault("KALOS_TORCH_THREADS", "1")
    os.environ.setdefault("KALOS_NO_PAID_CALLS", "1")
    return run_unit(*args)


def load_records(path: Path) -> list[dict[str, Any]]:
    """Every line of a results file (all attempts, in file order)."""
    if not path.exists():
        return []
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def latest_records(records: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """The last attempt per unit key (an "unavailable" unit may be re-attempted later)."""
    last: dict[tuple[Any, ...], dict[str, Any]] = {}
    for r in records:
        last[unit_key(r)] = r
    return list(last.values())


def finished_keys(path: Path) -> set[tuple[Any, ...]]:
    """Units that will NOT be re-run: ok, failed (a crash stays a crash) and unsupported."""
    return {unit_key(r) for r in load_records(path) if r["status"] in ("ok", "failed", "unsupported")}


def plan_units(problems: Sequence[str], methods: Sequence[str], seeds: Sequence[int], n_iter: int,
               q: int, n_iter_overrides: dict[str, int] | None = None) -> list[tuple[str, str, int, int, int, int]]:
    """Seed-major order, so an interrupted run leaves complete seeds rather than complete methods."""
    out = []
    for s in seeds:
        for p in problems:
            ni = (n_iter_overrides or {}).get(p, n_iter)
            for m in methods:
                out.append((p, m, int(s), default_n_init(get_problem(p).dim), ni, q))
    return out


def run_pool(units: Sequence[tuple[str, str, int, int, int, int]], out_path: Path, workers: int = 6,
             log: bool = True) -> dict[str, int]:
    """Run the units not yet finished in `out_path`, appending one JSON line per unit."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    done = finished_keys(out_path)
    todo = [u for u in units if (u[0], u[1], u[2], u[3], u[4], u[5]) not in done]
    counts = {"planned": len(units), "skipped": len(units) - len(todo), "ok": 0, "failed": 0,
              "unavailable": 0, "unsupported": 0}
    if not todo:
        return counts
    env = environment()
    t0 = time.time()
    if workers <= 1:
        for u in todo:
            r = _worker((*u, env))
            _append(out_path, r)
            counts[r["status"]] += 1
        return counts
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn"),
                             max_tasks_per_child=1) as ex:
        futs = {ex.submit(_worker, (*u, env)): u for u in todo}
        for n, fut in enumerate(as_completed(futs), 1):
            u = futs[fut]
            try:
                r = fut.result()
            except Exception as e:  # the worker process itself died
                r = {"schema": SCHEMA, "problem": u[0], "method": u[1], "seed": u[2], "n_init": u[3],
                     "n_iter": u[4], "q": u[5], "status": "failed", "env": env,
                     "error": f"worker died: {type(e).__name__}: {e}", "rounds_completed": 0}
            _append(out_path, r)
            counts[r["status"]] += 1
            if log:
                print(f"[{n}/{len(todo)} {time.time() - t0:6.0f}s] {r['problem']:<30} {r['method']:<18} "  # noqa: T201
                      f"seed={r['seed']:<3} {r['status']:<11} regret={r.get('final_regret')} "
                      f"wall={r.get('wall_s', 0):.1f}s", flush=True)
    return counts


def _append(path: Path, rec: dict[str, Any]) -> None:
    with path.open("a") as fh:
        fh.write(json.dumps(rec) + "\n")
        fh.flush()
        os.fsync(fh.fileno())
