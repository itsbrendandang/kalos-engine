"""Information-driven experiment design benchmark on a damped oscillator - SYNTHETIC data.

A hidden reference oscillator (damping 0.4, stiffness 9.0) is probed sequentially.
Start: one short, weakly informative off-resonance experiment. Each round one
experiment is chosen from a fixed candidate set (free responses and sinusoidal
forcings at several frequencies/amplitudes/sampling windows) by one of

  improvement   lambda = 1  (largest predicted gain in peak |x| over the best observed)
  information   lambda = 0  (D-optimal expected Fisher information gain)
  mixed         lambda = 0.5 of the min-max normalised terms
  random        uniform over the candidate set

then the model is refitted by least squares. Reported per round: relative parameter
error and the log volume of the Laplace confidence ellipsoid. Costs are NOT used
(all rounds count as one experiment). No physical hardware is involved.

Run:  KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/active_learning_design.py
Out:  benchmarks/results/twins/active_learning_design.json, active_learning_design.png
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import time
from functools import partial
from pathlib import Path

import numpy as np

from kalos.twins import DampedOscillator
from kalos.twins.design import STRATEGIES, CandidateExperiment, run_design_loop
from kalos.twins.simulate import Trajectory
from kalos.twins.study import paired_bootstrap

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "twins"
THETA_TRUE = [0.4, 9.0]
THETA_START = [1.0, 20.0]
SIGMA = 0.05


def sine(amp: float, omega: float, t: float) -> float:
    return amp * math.sin(omega * t)


def peak(tr: Trajectory) -> float:
    return float(np.max(np.abs(tr.observations[:, 0])))


def candidates() -> list[CandidateExperiment]:
    out = []
    windows = {"short": tuple(np.arange(0.0, 4.0001, 0.1)), "long": tuple(np.arange(0.0, 10.0001, 0.1))}
    for wname, t in windows.items():
        for x0 in (0.5, 1.0):
            out.append(CandidateExperiment((x0, 0.0), t, None, cost=t[-1], label=f"free x0={x0} {wname}"))
        for omega in (1.0, 2.0, 3.0, 4.5, 6.0):
            for amp in (0.5, 1.0):
                out.append(CandidateExperiment((0.0, 0.0), t, partial(sine, amp, omega), cost=t[-1],
                                               label=f"sine A={amp} w={omega} {wname}"))
    return out


def initial() -> CandidateExperiment:
    return CandidateExperiment((0.0, 0.0), tuple(np.arange(0.0, 2.0001, 0.1)), partial(sine, 0.5, 6.0),
                               cost=2.0, label="initial: sine A=0.5 w=6.0, 2 s")


def run_seed(args: tuple[int, int]) -> list[dict]:
    seed, rounds = args
    osc = DampedOscillator()
    return [run_design_loop(osc, THETA_TRUE, candidates(), initial(), sigma=SIGMA, n_rounds=rounds,
                            strategy=s, seed=seed, outcome_fn=peak, lam=0.5, fit_budget=50, theta0=THETA_START)
            for s in STRATEGIES]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--rounds", type=int, default=5)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with mp.get_context("spawn").Pool(3) as pool:
        runs = [r for rows in pool.map(run_seed, [(s, a.rounds) for s in range(a.seeds)], chunksize=1) for r in rows]
    summary: dict = {}
    for s in STRATEGIES:
        rs = sorted((r for r in runs if r["strategy"] == s), key=lambda r: r["seed"])
        err = np.array([r["param_rel_error"] for r in rs])
        vol = np.array([r["log_ci_volume"] for r in rs])
        out = np.array([r["best_observed_outcome"] for r in rs])
        summary[s] = {
            "n_seeds": len(rs),
            "param_rel_error_median_by_round": np.median(err, axis=0).tolist(),
            "param_rel_error_q25_by_round": np.quantile(err, 0.25, axis=0).tolist(),
            "param_rel_error_q75_by_round": np.quantile(err, 0.75, axis=0).tolist(),
            "log_ci_volume_median_by_round": np.median(vol, axis=0).tolist(),
            "best_outcome_median_by_round": np.median(out, axis=0).tolist(),
            "final_param_rel_error_mean": float(err[:, -1].mean()),
            "final_log_ci_volume_mean": float(vol[:, -1].mean()),
        }
    rnd = sorted((r for r in runs if r["strategy"] == "random"), key=lambda r: r["seed"])
    for s in STRATEGIES:
        if s == "random":
            continue
        rs = sorted((r for r in runs if r["strategy"] == s), key=lambda r: r["seed"])
        summary[s]["paired_vs_random_final"] = {
            "param_rel_error": paired_bootstrap(np.array([r["param_rel_error"][-1] for r in rs]),
                                                np.array([r["param_rel_error"][-1] for r in rnd])),
            "log_ci_volume": paired_bootstrap(np.array([r["log_ci_volume"][-1] for r in rs]),
                                              np.array([r["log_ci_volume"][-1] for r in rnd])),
        }
    payload = {
        "dataset": "SYNTHETIC reference (damped oscillator); no physical hardware validation",
        "command": f"examples/active_learning_design.py --seeds {a.seeds} --rounds {a.rounds}",
        "theta_true": THETA_TRUE, "noise_sigma": SIGMA, "n_candidates": len(candidates()),
        "lambda_mixed": 0.5, "summary": summary, "runs": runs, "wall_time_s": time.perf_counter() - t0,
    }
    (OUT / "active_learning_design.json").write_text(json.dumps(payload, indent=1, default=float))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(1, a.rounds + 2)
    for i, s in enumerate(STRATEGIES):
        axes[0].plot(x, summary[s]["param_rel_error_median_by_round"], "o-", color=f"C{i}", label=s)
        axes[0].fill_between(x, summary[s]["param_rel_error_q25_by_round"],
                             summary[s]["param_rel_error_q75_by_round"], color=f"C{i}", alpha=0.15)
        axes[1].plot(x, summary[s]["log_ci_volume_median_by_round"], "o-", color=f"C{i}", label=s)
    axes[0].set(yscale="log", xlabel="experiments run", ylabel="relative parameter error (median, IQR)")
    axes[1].set(xlabel="experiments run", ylabel="log CI volume, -1/2 logdet F (median)")
    axes[0].legend(fontsize=8)
    fig.suptitle(f"Experiment design on a SYNTHETIC oscillator, {a.seeds} seeds")
    fig.tight_layout()
    fig.savefig(OUT / "active_learning_design.png", dpi=130)

    print(f"SYNTHETIC design benchmark: {a.seeds} seeds, {a.rounds} rounds, {payload['wall_time_s']:.0f} s")
    idx = sorted({0, min(2, a.rounds), a.rounds})
    at = " / ".join(str(i + 1) for i in idx)
    print(f"| strategy | median param rel. error after {at} experiments | median log CI volume after {at} "
          "| final vs random: param err mean diff [95% CI] | final vs random: log vol mean diff [95% CI] |")
    print("|---|---|---|---|---|")
    for s in STRATEGIES:
        e, v = summary[s]["param_rel_error_median_by_round"], summary[s]["log_ci_volume_median_by_round"]
        pr = summary[s].get("paired_vs_random_final")
        pe = "-" if pr is None else "{mean_diff:.4f} [{ci95_lower:.4f}, {ci95_upper:.4f}]".format(**pr["param_rel_error"])
        pv = "-" if pr is None else "{mean_diff:.2f} [{ci95_lower:.2f}, {ci95_upper:.2f}]".format(**pr["log_ci_volume"])
        print(f"| {s} | " + " / ".join(f"{e[i]:.3g}" for i in idx) + " | " + " / ".join(f"{v[i]:.2f}" for i in idx)
              + f" | {pe} | {pv} |")
    for s in STRATEGIES:
        r0 = next(r for r in runs if r["strategy"] == s and r["seed"] == 0)
        print(s, "seed 0 picks:", r0["chosen"])


if __name__ == "__main__":
    main()
