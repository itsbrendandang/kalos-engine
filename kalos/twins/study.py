"""Seeded, budget-matched calibration study harness used by the examples.

For each seed a `StudyCase` is built (synthetic reference data with that seed's
noise realisation), every requested calibrator is run with the SAME budget, box,
data and initial design, and each result is scored on

- relative parameter error  sqrt(mean(((theta_hat - theta_true)/theta_true)^2)),
- training loss (RMSE to the noisy training data),
- out-of-sample rollout RMSE on unseen experiments versus the NOISE-FREE reference,
- simulator evaluations used and wall-clock runtime,
- whether the Laplace 95 % interval of each parameter contains the truth.

Truth is known only to this harness (never passed to a calibrator). Everything it
produces is SYNTHETIC; no hardware data are involved.
"""
from __future__ import annotations

import multiprocessing as mp
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from kalos.twins.calibrate import CALIBRATORS, CalibrationProblem, calibrate
from kalos.twins.evaluate import rollout_rmse
from kalos.twins.identifiability import analyze_identifiability
from kalos.twins.simulate import Trajectory
from kalos.twins.systems import DynamicSystem, TwinError


@dataclass
class StudyCase:
    """One seeded problem instance. `heldout_clean` are noise-free synthetic references."""

    system: DynamicSystem
    train: list[Trajectory]
    heldout_clean: list[Trajectory]
    theta_true: np.ndarray
    theta0: np.ndarray
    noise_sigma: float
    param_bounds: np.ndarray | None = None


def run_seed(args: tuple[Callable[[int], StudyCase], int, int, tuple[str, ...], dict[str, dict]]) -> list[dict]:
    """Run every method on one seed (worker entry point; torch pinned to one thread)."""
    build_case, seed, budget, methods, options = args
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass
    case = build_case(seed)
    problem = CalibrationProblem(case.system, case.train, theta0=case.theta0, param_bounds=case.param_bounds)
    truth = np.asarray(case.theta_true, float)
    rows = []
    for m in methods:
        res = calibrate(problem, budget, seed, method=m, **options.get(m, {}))
        row: dict[str, Any] = {
            "method": m, "seed": seed, "budget": budget, "available": res.available,
            "converged": res.converged, "message": res.message, "n_evals": res.n_evals,
            "runtime_s": res.runtime_s, "train_loss": res.loss, "history": res.history,
            "n_failed_sims": res.n_failed_sims, "data_kinds": res.data_kinds,
            "theta_hat": None, "param_rel_error": None, "oos_rmse": None,
            "ci_covers": None, "verdict": None,
        }
        if res.theta_hat is not None:
            th = res.theta_hat
            row["theta_hat"] = th.tolist()
            row["param_rel_error"] = float(np.sqrt(np.mean(((th - truth) / truth) ** 2)))
            try:
                row["oos_rmse"] = float(np.mean([rollout_rmse(case.system, th, h) for h in case.heldout_clean]))
                rep = analyze_identifiability(problem, th)
                row["verdict"] = rep.verdict
                if rep.covariance is not None:
                    row["ci_covers"] = [bool(lo <= t <= hi) for lo, t, hi in
                                        zip(rep.ci_lower, truth, rep.ci_upper, strict=True)]
            except TwinError as exc:
                row["message"] += f" | scoring failed: {exc}"
        rows.append(row)
    return rows


def run_study(build_case: Callable[[int], StudyCase], seeds: list[int], budget: int, *,
              methods: tuple[str, ...] = tuple(CALIBRATORS), options: dict[str, dict] | None = None,
              processes: int = 3) -> list[dict]:
    """Run `run_seed` for all seeds on at most `processes` (<= 3) worker processes."""
    jobs = [(build_case, int(s), int(budget), tuple(methods), options or {}) for s in seeds]
    if processes <= 1:
        nested = [run_seed(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(min(processes, 3)) as pool:
            nested = pool.map(run_seed, jobs, chunksize=1)
    return [r for rows in nested for r in rows]


def _stats(v: list[float]) -> dict[str, Any]:
    a = np.asarray(v, float)
    if a.size == 0:
        return {"n": 0, "median": None, "mean": None, "q25": None, "q75": None}
    return {"n": int(a.size), "median": float(np.median(a)), "mean": float(a.mean()),
            "q25": float(np.quantile(a, 0.25)), "q75": float(np.quantile(a, 0.75))}


def paired_bootstrap(a: np.ndarray, b: np.ndarray, *, n_boot: int = 5000, seed: int = 0) -> dict[str, float]:
    """Mean paired difference a - b over seeds with a 95 % percentile bootstrap CI."""
    d = np.asarray(a, float) - np.asarray(b, float)
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(axis=1)
    return {"mean_diff": float(d.mean()), "ci95_lower": float(np.quantile(means, 0.025)),
            "ci95_upper": float(np.quantile(means, 0.975)), "n_pairs": int(d.size)}


METRICS = ("param_rel_error", "train_loss", "oos_rmse", "n_evals", "runtime_s")


def summarise(rows: list[dict], *, reference: str = "kalos_bo", checkpoints: tuple[int, ...] = ()) -> dict:
    """Per-method median/mean/IQR of each metric, Laplace-CI coverage, best-so-far loss at
    evaluation checkpoints, and paired bootstrap differences versus `reference`
    (method minus reference; negative = the method is lower/better on error metrics)."""
    methods = list(dict.fromkeys(r["method"] for r in rows))
    by = {m: sorted((r for r in rows if r["method"] == m), key=lambda r: r["seed"]) for m in methods}
    out: dict[str, Any] = {}
    for m, rs in by.items():
        ok = [r for r in rs if r["theta_hat"] is not None]
        s: dict[str, Any] = {k: _stats([r[k] for r in ok if r[k] is not None]) for k in METRICS}
        cov = [c for r in ok if r["ci_covers"] is not None for c in r["ci_covers"]]
        s["ci95_coverage"] = {"n_intervals": len(cov), "coverage": float(np.mean(cov)) if cov else None,
                              "n_runs_with_finite_ci": sum(r["ci_covers"] is not None for r in ok),
                              "n_runs": len(rs)}
        s["verdicts"] = {v: sum(r["verdict"] == v for r in ok) for v in {r["verdict"] for r in ok if r["verdict"]}}
        s["n_available"] = sum(r["available"] for r in rs)
        s["n_converged"] = sum(r["converged"] for r in rs)
        s["best_so_far_median_at"] = {
            str(c): float(np.median([r["history"][min(c, len(r["history"])) - 1] for r in ok]))
            for c in checkpoints if ok and all(r["history"] for r in ok)}
        if m != reference and reference in by:
            ref = {r["seed"]: r for r in by[reference] if r["theta_hat"] is not None}
            pairs = [(r, ref[r["seed"]]) for r in ok if r["seed"] in ref]
            s["paired_vs_" + reference] = {
                k: paired_bootstrap(np.array([a[k] for a, _ in pairs]), np.array([b[k] for _, b in pairs]))
                for k in METRICS if pairs and all(a[k] is not None and b[k] is not None for a, b in pairs)}
        out[m] = s
    return out


def padded_histories(rows: list[dict], method: str, budget: int) -> np.ndarray:
    """(n_seeds, budget) best-so-far losses; a run that stopped early is extended flat."""
    hs = []
    for r in rows:
        if r["method"] == method and r["history"]:
            h = list(r["history"])[:budget]
            hs.append(h + [h[-1]] * (budget - len(h)))
    return np.asarray(hs, float)


def markdown_table(summary: dict) -> str:
    """Markdown table of medians [IQR] per method (generated from the measured summary)."""
    def cell(s: dict, fmt: str) -> str:
        if s["median"] is None:
            return "n/a"
        return f"{s['median']:{fmt}} [{s['q25']:{fmt}}, {s['q75']:{fmt}}]"
    lines = ["| method | param rel. error | train RMSE | out-of-sample RMSE | evals used | runtime s | 95% CI coverage (n) |",
             "|---|---|---|---|---|---|---|"]
    for m, s in summary.items():
        c = s["ci95_coverage"]
        cov = "n/a" if c["coverage"] is None else f"{c['coverage']:.2f} ({c['n_intervals']})"
        lines.append(f"| {m} | {cell(s['param_rel_error'], '.3g')} | {cell(s['train_loss'], '.3g')} | "
                     f"{cell(s['oos_rmse'], '.3g')} | {cell(s['n_evals'], '.0f')} | "
                     f"{cell(s['runtime_s'], '.2f')} | {cov} |")
    return "\n".join(lines)
