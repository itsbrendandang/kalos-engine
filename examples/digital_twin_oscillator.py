"""Digital-twin calibration demo on a damped oscillator - ALL DATA ARE SYNTHETIC.

Protocol (no physical hardware involved):
1. Reference dynamics x'' = -0.4 x' - 9 x + u generate SYNTHETIC reference
   trajectories; Gaussian measurement noise (sigma = 0.05) is added per seed.
2. The true parameters are hidden from the calibrators; the initial simulator is
   deliberately wrong (damping 2.0, stiffness 30.0).
3. Six calibrators run with the same simulator-evaluation budget, box, data and
   initial design for every seed.
4. Scoring on UNSEEN initial conditions and an unseen forced input, parameter
   error, Laplace-CI coverage of the truth across seeds.

Run:  KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/digital_twin_oscillator.py
Out:  benchmarks/results/twins/oscillator_calibration.json, oscillator_*.png
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np

from kalos.twins import (
    DampedOscillator,
    NonlinearOscillator,
    simulate,
    synthetic_reference,
)
from kalos.twins.calibrate import CALIBRATORS, CalibrationProblem, calibrate
from kalos.twins.evaluate import evaluate_twin
from kalos.twins.hybrid import compare_hybrid_to_physics
from kalos.twins.identifiability import (
    analyze_identifiability,
    profile_likelihood,
    propagate_uncertainty,
)
from kalos.twins.study import (
    StudyCase,
    markdown_table,
    padded_histories,
    run_study,
    summarise,
)

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "twins"
THETA_TRUE = np.array([0.4, 9.0])
THETA_WRONG = np.array([2.0, 30.0])
SIGMA = 0.05
T = np.linspace(0.0, 8.0, 81)


def forcing(t: float) -> float:
    return math.sin(2.0 * t)


def build_case(seed: int) -> StudyCase:
    sys_ = DampedOscillator()
    train = [
        synthetic_reference(sys_, THETA_TRUE, [1.0, 0.0], T, noise_sigma=SIGMA, seed=1000 * seed + 1, label="train A"),
        synthetic_reference(sys_, THETA_TRUE, [0.0, 2.0], T, noise_sigma=SIGMA, seed=1000 * seed + 2, label="train B"),
    ]
    held = [
        synthetic_reference(sys_, THETA_TRUE, [-1.5, 1.0], T, label="unseen IC 1"),
        synthetic_reference(sys_, THETA_TRUE, [0.5, -3.0], T, label="unseen IC 2"),
        synthetic_reference(sys_, THETA_TRUE, [0.0, 0.0], T, forcing, label="unseen forced input"),
    ]
    return StudyCase(sys_, train, held, THETA_TRUE, THETA_WRONG, SIGMA)


def hybrid_demo() -> dict:
    """Truth has an unmodelled cubic stiffness; physics-only vs hybrid on held-out ICs (SYNTHETIC)."""
    truth, physics = NonlinearOscillator(), DampedOscillator(observe_velocity=True)
    th, t = [0.3, 4.0, 3.0, 0.0], np.linspace(0.0, 8.0, 161)
    train = [synthetic_reference(truth, th, s0, t, noise_sigma=0.005, seed=i)
             for i, s0 in enumerate([[1.5, 0.0], [-1.0, 1.0], [0.5, -2.0]])]
    held = [synthetic_reference(truth, th, s0, t, noise_sigma=0.005, seed=10 + i)
            for i, s0 in enumerate([[1.2, 0.5], [-0.8, -1.0]])]
    fit = calibrate(CalibrationProblem(physics, train), 150, 0, method="least_squares")
    out = compare_hybrid_to_physics(physics, fit.theta_hat, train, held, noise_sigma=0.005)
    out["physics_theta_hat"] = fit.theta_hat.tolist()
    out["truth"] = "x'' = -0.3 x' - 4 x - 3 x^3 (SYNTHETIC)"
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--budget", type=int, default=40)
    ap.add_argument("--processes", type=int, default=3)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rows = run_study(build_case, list(range(a.seeds)), a.budget, processes=a.processes)
    summary = summarise(rows, checkpoints=tuple(sorted({10, 20, 30, a.budget})))

    # Single-seed deep dive (seed 0, least squares): uncertainty, profile, evaluation, bands.
    case = build_case(0)
    problem = CalibrationProblem(case.system, case.train, theta0=THETA_WRONG)
    fits = {r["method"]: r for r in rows if r["seed"] == 0}
    ls_theta = np.array(fits["least_squares"]["theta_hat"])
    ident = analyze_identifiability(problem, ls_theta)
    half = 4.0 * float(ident.std_errors[0])  # profile grid spans +/- 4 Laplace standard errors
    prof = profile_likelihood(problem, ls_theta, 0, grid=np.linspace(max(0.0, ls_theta[0] - half), ls_theta[0] + half, 21))
    band = propagate_uncertainty(case.system, ls_theta, ident.covariance, [-1.5, 1.0], T, 200, 0)
    clean = case.heldout_clean[0].observations
    band_cov = float(np.mean((clean >= band.lower) & (clean <= band.upper)))
    evaluation = evaluate_twin(case.system, ls_theta, case.train, case.heldout_clean, noise_sigma=SIGMA)
    wrong_eval = evaluate_twin(case.system, THETA_WRONG, case.train, case.heldout_clean, noise_sigma=SIGMA)
    payload = {
        "dataset": "SYNTHETIC reference (damped oscillator); no physical hardware validation",
        "command": f"examples/digital_twin_oscillator.py --seeds {a.seeds} --budget {a.budget}",
        "theta_true": THETA_TRUE.tolist(), "theta_initial_wrong": THETA_WRONG.tolist(),
        "noise_sigma": SIGMA, "n_seeds": a.seeds, "budget": a.budget,
        "param_names": list(case.system.param_names), "summary": summary, "runs": rows,
        "seed0": {
            "identifiability_least_squares": ident.to_dict(), "profile_likelihood_damping": prof.to_dict(),
            "band": band.to_dict(), "band_pointwise_coverage_of_clean_reference": band_cov,
            "evaluation_calibrated": evaluation, "evaluation_initial_wrong_simulator": wrong_eval,
        },
        "hybrid_cubic_stiffness": hybrid_demo(),
        "wall_time_s": time.perf_counter() - t0,
    }
    (OUT / "oscillator_calibration.json").write_text(json.dumps(payload, indent=1, default=float))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ref = case.heldout_clean[0]
    ax.plot(ref.t, ref.observations[:, 0], "k-", lw=2.5, label="SYNTHETIC reference (noise-free)")
    w = simulate(case.system, THETA_WRONG, ref.s0, ref.t)
    ax.plot(w.t, w.observations[:, 0], color="0.6", ls=":", label="initial wrong simulator")
    ax.fill_between(band.t, band.lower[:, 0], band.upper[:, 0], color="C0", alpha=0.2,
                    label="least_squares 95% band (predicted)")
    for i, (m, r) in enumerate(fits.items()):
        if r["theta_hat"] is not None:
            s = simulate(case.system, r["theta_hat"], ref.s0, ref.t)
            ax.plot(s.t, s.observations[:, 0], color=f"C{i}", lw=1, label=f"{m} (simulated)")
    ax.set(xlabel="t", ylabel="x", title=f"Unseen initial condition, seed 0, budget {a.budget} - SYNTHETIC data")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "oscillator_trajectories.png", dpi=130)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    x = np.arange(1, a.budget + 1)
    for i, m in enumerate(CALIBRATORS):
        h = padded_histories(rows, m, a.budget)
        if h.size:
            ax.plot(x, np.median(h, axis=0), color=f"C{i}", label=m)
            ax.fill_between(x, np.quantile(h, 0.25, axis=0), np.quantile(h, 0.75, axis=0), color=f"C{i}", alpha=0.15)
    ax.axhline(SIGMA, color="k", ls="--", lw=0.8, label="noise sigma")
    ax.set(yscale="log", xlabel="simulator evaluations", ylabel="best-so-far RMSE",
           title=f"Median and IQR over {a.seeds} seeds - SYNTHETIC data")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "oscillator_best_so_far.png", dpi=130)

    print(f"SYNTHETIC oscillator study: {a.seeds} seeds, budget {a.budget}, {payload['wall_time_s']:.0f} s")
    print(markdown_table(summary))
    for m, s in summary.items():
        print(m, "best-so-far median at", s["best_so_far_median_at"], "paired vs kalos_bo:",
              {k: [round(v["mean_diff"], 4), round(v["ci95_lower"], 4), round(v["ci95_upper"], 4)]
               for k, v in s.get("paired_vs_kalos_bo", {}).items()})
    print("seed0 least_squares:", ident.verdict, "|", ident.reason)
    print("seed0 CI:", ident.ci_lower.tolist(), ident.ci_upper.tolist(), "band coverage of clean ref:", band_cov)
    hy = payload["hybrid_cubic_stiffness"]
    print("hybrid held-out RMSE physics", hy["physics_heldout_rmse"], "hybrid", hy["hybrid_heldout_rmse"])


if __name__ == "__main__":
    main()
