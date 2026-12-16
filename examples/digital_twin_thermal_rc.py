"""Digital-twin calibration demo on a lumped thermal RC network - ALL DATA ARE SYNTHETIC.

Truth: a 2R2C network (R_i=0.5, R_e=2.0, C_i=2.0, C_e=20.0, ambient 20) observed only
through the interior temperature with Gaussian noise (sigma = 0.1). The true
parameters are hidden; the initial simulator is deliberately wrong. Same protocol
as the oscillator demo: six calibrators, identical budget/box/data/initial design
per seed, scoring on UNSEEN inputs and initial conditions, Laplace-CI coverage.
A misspecified 1R1C model is also fitted to show model discrepancy and the
identifiability verdicts. No physical hardware is involved.

Run:  KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/digital_twin_thermal_rc.py
Out:  benchmarks/results/twins/thermal_rc_calibration.json, thermal_rc_*.png
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from kalos.twins import ThermalRC, simulate, synthetic_reference
from kalos.twins.calibrate import CALIBRATORS, CalibrationProblem, calibrate
from kalos.twins.evaluate import discrepancy_summary, rollout_rmse
from kalos.twins.identifiability import analyze_identifiability
from kalos.twins.study import (
    StudyCase,
    markdown_table,
    padded_histories,
    run_study,
    summarise,
)

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "twins"
THETA_TRUE = np.array([0.5, 2.0, 2.0, 20.0])
THETA_WRONG = np.array([2.0, 5.0, 10.0, 100.0])
SIGMA = 0.1
T = np.linspace(0.0, 80.0, 81)


def heat_then_cool(t: float) -> float:
    return 10.0 if t < 40.0 else 0.0


def square_wave(t: float) -> float:
    return 8.0 if int(t // 10.0) % 2 == 0 else 0.0


def constant_heat(t: float) -> float:
    return 5.0


def build_case(seed: int) -> StudyCase:
    sys_ = ThermalRC(order=2)
    train = [
        synthetic_reference(sys_, THETA_TRUE, [20.0, 20.0], T, heat_then_cool, noise_sigma=SIGMA,
                            seed=1000 * seed + 1, label="train: heat then cool"),
        synthetic_reference(sys_, THETA_TRUE, [35.0, 30.0], T, noise_sigma=SIGMA,
                            seed=1000 * seed + 2, label="train: free cooling"),
    ]
    held = [
        synthetic_reference(sys_, THETA_TRUE, [20.0, 20.0], T, square_wave, label="unseen square-wave input"),
        synthetic_reference(sys_, THETA_TRUE, [28.0, 22.0], T, constant_heat, label="unseen IC + constant heat"),
    ]
    return StudyCase(sys_, train, held, THETA_TRUE, THETA_WRONG, SIGMA)


def misspecified_1r1c(seed: int, budget: int) -> dict:
    """Fit a 1R1C model to the 2R2C data of this seed (least squares) and report discrepancy."""
    case = build_case(seed)
    m1 = ThermalRC(order=1)
    assert all(t.s0 is not None for t in case.train + case.heldout_clean)
    tr1 = [replace(t, s0=t.s0[:1]) for t in case.train]  # type: ignore[index]
    he1 = [replace(t, s0=t.s0[:1], states=None) for t in case.heldout_clean]  # type: ignore[index]
    p1 = CalibrationProblem(m1, tr1, theta0=np.array([5.0, 50.0]))
    fit = calibrate(p1, budget, seed, method="least_squares")
    rep = analyze_identifiability(p1, fit.theta_hat)
    return {
        "seed": seed, "theta_hat": fit.theta_hat.tolist(), "train_rmse": fit.loss, "n_evals": fit.n_evals,
        "oos_rmse": float(np.mean([rollout_rmse(m1, fit.theta_hat, h) for h in he1])),
        "verdict": rep.verdict, "reason": rep.reason,
        "discrepancy_train": discrepancy_summary(m1, fit.theta_hat, tr1, noise_sigma=SIGMA),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=12)
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--processes", type=int, default=3)
    ap.add_argument("--bo-batch", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    # q=3 proposals per GP refit for BOTH BO calibrators: fully sequential (q=1) BO on this
    # 4-parameter problem costs ~30 s (Kalos) / ~65 s (BayBE) per seed, beyond the demo time box.
    bo = {"kalos_bo": {"q": a.bo_batch}, "baybe_bo": {"q": a.bo_batch}}
    rows = run_study(build_case, list(range(a.seeds)), a.budget, options=bo, processes=a.processes)
    summary = summarise(rows, checkpoints=tuple(sorted({20, 40, 60, a.budget})))
    mis = [misspecified_1r1c(s, a.budget) for s in range(a.seeds)]

    case = build_case(0)
    problem = CalibrationProblem(case.system, case.train, theta0=THETA_WRONG)
    fits = {r["method"]: r for r in rows if r["seed"] == 0}
    ls_theta = np.array(fits["least_squares"]["theta_hat"])
    ident = analyze_identifiability(problem, ls_theta)
    disc2 = discrepancy_summary(case.system, ls_theta, case.train, noise_sigma=SIGMA)
    payload = {
        "dataset": "SYNTHETIC reference (2R2C thermal network); no physical hardware validation",
        "command": f"examples/digital_twin_thermal_rc.py --seeds {a.seeds} --budget {a.budget}",
        "theta_true": THETA_TRUE.tolist(), "theta_initial_wrong": THETA_WRONG.tolist(),
        "noise_sigma": SIGMA, "n_seeds": a.seeds, "budget": a.budget, "bo_batch_q": a.bo_batch,
        "param_names": list(case.system.param_names), "summary": summary, "runs": rows,
        "misspecified_1r1c": {
            "runs": mis,
            "median_train_rmse": float(np.median([m["train_rmse"] for m in mis])),
            "median_oos_rmse": float(np.median([m["oos_rmse"] for m in mis])),
            "verdicts": {v: sum(m["verdict"] == v for m in mis) for v in {m["verdict"] for m in mis}},
            "discrepancy_verdicts": {v: sum(m["discrepancy_train"]["verdict"] == v for m in mis)
                                     for v in {m["discrepancy_train"]["verdict"] for m in mis}},
        },
        "seed0": {"identifiability_2r2c_least_squares": ident.to_dict(), "discrepancy_2r2c_train": disc2},
        "wall_time_s": time.perf_counter() - t0,
    }
    (OUT / "thermal_rc_calibration.json").write_text(json.dumps(payload, indent=1, default=float))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ref = case.heldout_clean[0]
    ax.plot(ref.t, ref.observations[:, 0], "k-", lw=2.5, label="SYNTHETIC reference (noise-free)")
    w = simulate(case.system, THETA_WRONG, ref.s0, ref.t, ref.u)
    ax.plot(w.t, w.observations[:, 0], color="0.6", ls=":", label="initial wrong simulator")
    for i, (m, r) in enumerate(fits.items()):
        if r["theta_hat"] is not None:
            s = simulate(case.system, r["theta_hat"], ref.s0, ref.t, ref.u)
            ax.plot(s.t, s.observations[:, 0], color=f"C{i}", lw=1, label=f"{m} (simulated)")
    m1 = ThermalRC(order=1)
    s1 = simulate(m1, mis[0]["theta_hat"], ref.s0[:1], ref.t, ref.u)
    ax.plot(s1.t, s1.observations[:, 0], "m--", lw=1.2, label="misspecified 1R1C, least_squares (simulated)")
    ax.set(xlabel="t", ylabel="interior temperature",
           title=f"Unseen square-wave heat input, seed 0, budget {a.budget} - SYNTHETIC data")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "thermal_rc_trajectories.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(1, a.budget + 1)
    for i, m in enumerate(CALIBRATORS):
        h = padded_histories(rows, m, a.budget)
        if h.size:
            ax.plot(x, np.median(h, axis=0), color=f"C{i}", label=m)
            ax.fill_between(x, np.quantile(h, 0.25, axis=0), np.quantile(h, 0.75, axis=0), color=f"C{i}", alpha=0.15)
    ax.axhline(SIGMA, color="k", ls="--", lw=0.8, label="noise sigma")
    ax.set(yscale="log", xlabel="simulator evaluations", ylabel="best-so-far RMSE",
           title=f"Thermal 2R2C: median and IQR over {a.seeds} seeds - SYNTHETIC data")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "thermal_rc_best_so_far.png", dpi=130)

    print(f"SYNTHETIC thermal 2R2C study: {a.seeds} seeds, budget {a.budget}, {payload['wall_time_s']:.0f} s")
    print(markdown_table(summary))
    for m, s in summary.items():
        print(m, "verdicts", s["verdicts"], "converged", s["n_converged"], "best-so-far median at",
              s["best_so_far_median_at"], "paired vs kalos_bo:",
              {k: [round(v["mean_diff"], 4), round(v["ci95_lower"], 4), round(v["ci95_upper"], 4)]
               for k, v in s.get("paired_vs_kalos_bo", {}).items()})
    print("seed0 2R2C least_squares:", ident.verdict, "|", ident.reason)
    print("seed0 2R2C train discrepancy:", disc2["verdict"], disc2["reason"])
    mm = payload["misspecified_1r1c"]
    print("1R1C misspecified: median train RMSE", mm["median_train_rmse"], "median OOS RMSE", mm["median_oos_rmse"],
          "identifiability", mm["verdicts"], "discrepancy", mm["discrepancy_verdicts"])


if __name__ == "__main__":
    main()
