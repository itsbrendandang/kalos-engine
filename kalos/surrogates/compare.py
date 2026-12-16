"""Synthetic surrogate comparison: `python -m kalos.surrogates.compare`.

For each SYNTHETIC test function and seed it (a) draws a training design, (b) runs
`select_surrogate` on it (grouped 5-fold CV), and (c) fits every candidate on the full
training set and scores it on 500 fresh test points. Step (c) is an independent check
of step (b): it shows whether cross-validation picked a model that is actually good.

All data here is simulated from closed-form functions (`wet_lab_verified = False`);
nothing in the output says anything about a real bioprocess.

Writes `<out>/<function>.json` (per-seed records and aggregates) and `<out>/summary.md`.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

CANDIDATES: tuple[str, ...] = (
    "gp", "gp_matern52", "gp_matern32", "gp_rq", "gp_additive", "gp_warped", "heteroscedastic_gp",
    "bayesian_linear", "bayesian_quadratic", "random_forest", "extra_trees", "gradient_boosting",
)
N_TEST = 500
METRICS = ("rmse", "nlpd", "coverage", "interval_width")


def _branin(X: np.ndarray) -> np.ndarray:
    x1, x2 = X[:, 0], X[:, 1]
    b, c, r, s, t = 5.1 / (4 * np.pi**2), 5 / np.pi, 6.0, 10.0, 1 / (8 * np.pi)
    return np.asarray((x2 - b * x1**2 + c * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s)


_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])
_H_A = np.array([
    [10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14], [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14],
])
_H_P = 1e-4 * np.array([
    [1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
    [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381],
])


def _hartmann6(X: np.ndarray) -> np.ndarray:
    inner = np.einsum("kj,ikj->ik", _H_A, (X[:, None, :] - _H_P[None]) ** 2)
    return np.asarray(-(np.exp(-inner) @ _H_ALPHA))


def _friedman1(X: np.ndarray) -> np.ndarray:
    return np.asarray(
        10 * np.sin(np.pi * X[:, 0] * X[:, 1]) + 20 * (X[:, 2] - 0.5) ** 2 + 10 * X[:, 3] + 5 * X[:, 4]
    )


def _mixed(X: np.ndarray) -> np.ndarray:
    x1, x2, c = X[:, 0], X[:, 1], X[:, 2]
    return np.asarray(np.sin(6 * x1) * (1 + c) + np.where(c == 1, 2 * x2, 0.0) - np.where(c == 2, 3 * x2**2, 0.0))


#: name -> (function, lower, upper, n_train, noise sd, cat_dims, description)
FUNCTIONS: dict[str, dict[str, Any]] = {
    "branin": {
        "f": _branin, "lower": [-5.0, 0.0], "upper": [10.0, 15.0], "n": 20, "noise_sd": 0.0, "cat_dims": None,
        "about": "Branin, d=2, n=20, noiseless",
    },
    "hartmann6": {
        "f": _hartmann6, "lower": [0.0] * 6, "upper": [1.0] * 6, "n": 60, "noise_sd": 0.0, "cat_dims": None,
        "about": "Hartmann-6, d=6, n=60, noiseless",
    },
    "friedman1": {
        "f": _friedman1, "lower": [0.0] * 10, "upper": [1.0] * 10, "n": 80, "noise_sd": 1.0, "cat_dims": None,
        "about": "Friedman-1, d=10 (5 inert inputs), n=80, Gaussian noise sd=1",
    },
    "mixed_categorical": {
        "f": _mixed, "lower": [0.0, 0.0, 0.0], "upper": [1.0, 1.0, 2.0], "n": 40, "noise_sd": 0.1, "cat_dims": [2],
        "about": "2 continuous + 1 three-level categorical (integer coded), n=40, Gaussian noise sd=0.1",
    },
}


def draw(name: str, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Uniform random design and (noisy) observations for a registered function."""
    spec = FUNCTIONS[name]
    lo, hi = np.asarray(spec["lower"]), np.asarray(spec["upper"])
    X = rng.uniform(lo, hi, size=(n, lo.size))
    for j in spec["cat_dims"] or []:
        X[:, j] = rng.integers(int(lo[j]), int(hi[j]) + 1, size=n).astype(float)
    y = spec["f"](X) + spec["noise_sd"] * rng.standard_normal(n)
    return X, y


def run_one(task: tuple[str, int]) -> dict[str, Any]:
    """One (function, seed): CV selection plus an independent test-set score per model."""
    import torch

    from kalos.surrogates.base import CapabilityError, SurrogateFitError
    from kalos.surrogates.registry import get_surrogate
    from kalos.surrogates.selection import select_surrogate

    torch.set_num_threads(1)
    name, seed = task
    spec = FUNCTIONS[name]
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    X, y = draw(name, spec["n"], rng)
    Xt, yt = draw(name, N_TEST, rng)
    bounds = np.array([spec["lower"], spec["upper"]], float)
    t0 = time.perf_counter()
    report = select_surrogate(X, y, candidates=CANDIDATES, bounds=bounds, cat_dims=spec["cat_dims"], seed=seed)
    test: dict[str, Any] = {}
    for cand in CANDIDATES:
        try:
            t1 = time.perf_counter()
            model = get_surrogate(cand).fit(X, y, bounds=bounds, cat_dims=spec["cat_dims"])
            row = model.evaluate(Xt, yt)
            row["fit_predict_seconds"] = round(time.perf_counter() - t1, 4)
            test[cand] = row
        except CapabilityError as exc:
            test[cand] = {"status": "unsupported", "reason": str(exc)}
        except SurrogateFitError as exc:
            test[cand] = {"status": "failed", "reason": str(exc)}
    return {
        "function": name, "seed": seed, "chosen": report.chosen, "status": report.status,
        "cv": report.to_dict(), "test": test, "seconds": round(time.perf_counter() - t0, 2),
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample sd over seeds of every test and CV metric, per model."""
    models: dict[str, Any] = {}
    for cand in CANDIDATES:
        tests = [r["test"][cand] for r in records]
        ok = [t for t in tests if "rmse" in t]
        if not ok:
            models[cand] = {"status": tests[0].get("status", "failed"), "reason": tests[0].get("reason"), "n_seeds": 0}
            continue
        entry: dict[str, Any] = {"status": "ok", "n_seeds": len(ok), "n_failed": len(tests) - len(ok)}
        for m in (*METRICS, "fit_predict_seconds"):
            vals = np.array([t[m] for t in ok], float)
            entry[f"test_{m}_mean"] = float(vals.mean())
            entry[f"test_{m}_sd"] = float(vals.std(ddof=1)) if vals.size > 1 else None
        cv_rows = [row for r in records for row in r["cv"]["table"] if row["name"] == cand and row["status"] == "ok"]
        for m in ("rmse", "nlpd", "coverage"):
            vals = np.array([row[m] for row in cv_rows], float)
            entry[f"cv_{m}_mean"] = float(vals.mean()) if vals.size else None
        entry["cv_seconds_mean"] = (
            float(np.mean([row["fit_seconds"] + row["predict_seconds"] for row in cv_rows])) if cv_rows else None
        )
        models[cand] = entry
    chosen = Counter(r["chosen"] for r in records)
    regrets = []
    oracle: Counter[str] = Counter()
    for r in records:
        nlpds = {c: t["nlpd"] for c, t in r["test"].items() if t.get("nlpd") is not None
                 and t.get("uncertainty_kind") == "posterior"}
        best = min(nlpds, key=lambda c: nlpds[c])
        oracle[best] += 1
        if r["chosen"] in nlpds:
            regrets.append(nlpds[r["chosen"]] - nlpds[best])
    return {
        "models": models,
        "chosen_counts": dict(chosen),
        "oracle_test_nlpd_counts": dict(oracle),
        "chosen_minus_oracle_test_nlpd_mean": float(np.mean(regrets)) if regrets else None,
        "chosen_minus_oracle_test_nlpd_max": float(np.max(regrets)) if regrets else None,
    }


def _fmt(mean: float | None, sd: float | None = None, digits: int = 3) -> str:
    if mean is None:
        return "-"
    if abs(mean) >= 1e4:
        return f"{mean:.2e}" + (f" ± {sd:.2e}" if sd is not None else "")
    return f"{mean:.{digits}f}" + (f" ± {sd:.{digits}f}" if sd is not None else "")


def markdown(results: dict[str, Any], seeds: int, command: str) -> str:
    """The summary tables (test metrics are means ± sample sd over seeds)."""
    lines = [
        "<!-- generated by kalos.surrogates.compare; do not edit by hand -->",
        f"Synthetic functions only. {seeds} seeds; test metrics on {N_TEST} fresh points per seed "
        "(mean ± sd over seeds). Coverage is the measured fraction of test points inside the nominal "
        "90% interval. `chosen` = how many seeds `select_surrogate` picked the model; `oracle` = how "
        "many seeds it had the lowest test NLPD among models with a predictive distribution.",
        "", f"Reproduce: `{command}`", "",
    ]
    for name, res in results.items():
        agg = res["aggregate"]
        lines += [
            f"### {name} — {FUNCTIONS[name]['about']}", "",
            "| model | kind | test RMSE | test NLPD | coverage@0.9 | width | CV NLPD | fit+predict s | chosen | oracle |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for cand, e in agg["models"].items():
            if e["status"] != "ok":
                lines.append(f"| {cand} | - | {e['status']} | | | | | | | |")
                continue
            kind = res["records"][0]["test"][cand]["uncertainty_kind"]
            lines.append(
                f"| {cand} | {kind} | {_fmt(e['test_rmse_mean'], e['test_rmse_sd'])} "
                f"| {_fmt(e['test_nlpd_mean'], e['test_nlpd_sd'], 2)} "
                f"| {_fmt(e['test_coverage_mean'], e['test_coverage_sd'], 2)} "
                f"| {_fmt(e['test_interval_width_mean'], None)} | {_fmt(e['cv_nlpd_mean'], None, 2)} "
                f"| {_fmt(e['test_fit_predict_seconds_mean'], None, 2)} "
                f"| {agg['chosen_counts'].get(cand, 0)} | {agg['oracle_test_nlpd_counts'].get(cand, 0)} |"
            )
        lines += [
            "",
            f"Chosen model's test NLPD minus the oracle's: mean "
            f"{_fmt(agg['chosen_minus_oracle_test_nlpd_mean'])}, max {_fmt(agg['chosen_minus_oracle_test_nlpd_max'])} nats.",
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path("benchmarks/results/surrogates"))
    parser.add_argument("--functions", nargs="*", default=list(FUNCTIONS))
    args = parser.parse_args(argv)
    tasks = [(f, s) for f in args.functions for s in range(args.seeds)]
    if args.workers > 1:
        import multiprocessing as mp

        with mp.get_context("spawn").Pool(args.workers) as pool:
            records = pool.map(run_one, tasks, chunksize=1)
    else:
        records = [run_one(t) for t in tasks]
    args.out.mkdir(parents=True, exist_ok=True)
    command = f"KALOS_TORCH_THREADS=1 .venv/bin/python -m kalos.surrogates.compare --seeds {args.seeds} --workers {args.workers}"
    results: dict[str, Any] = {}
    for name in args.functions:
        recs = [r for r in records if r["function"] == name]
        results[name] = {
            "function": name, "about": FUNCTIONS[name]["about"], "synthetic": True, "wet_lab_verified": False,
            "n_train": FUNCTIONS[name]["n"], "n_test": N_TEST, "seeds": args.seeds, "candidates": list(CANDIDATES),
            "command": command, "aggregate": aggregate(recs), "records": recs,
        }
        (args.out / f"{name}.json").write_text(json.dumps(results[name], indent=1, allow_nan=False) + "\n")
    (args.out / "summary.md").write_text(markdown(results, args.seeds, command) + "\n")
    print(markdown(results, args.seeds, command))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
