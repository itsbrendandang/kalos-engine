"""Bioprocess digital twin demo: fit past fed-batch runs, predict the next one - ALL DATA ARE SYNTHETIC.

Two synthetic "cultures" generate the runs:

- `matched`: the twin's own model (Monod growth, Luedeking-Piret product formation).
- `mismatched`: the same plus substrate inhibition (Haldane, Ki = 60 g/L) and a
  maintenance demand, which the twin's model does not contain. This is the honest
  case: a real culture is never exactly the model.

For each culture and seed: five past runs (different inocula, batch glucose and
constant feed rates, sampled every 2 h with noise) are fitted; leave-one-run-out
validation is reported; then four NEW feed strategies are predicted and compared
with what the synthetic culture actually does. The true parameters are never given
to the twin. No wet-lab data and no hardware are involved, so nothing here is
wet-lab verified.

Run:  KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/digital_twin_bioprocess.py
Out:  benchmarks/results/twins/bioprocess_twin.json, bioprocess_twin_prediction.png
"""
from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from kalos.twins import (
    BioprocessTwin,
    FedBatchBioreactor,
    constant_feed,
    exponential_feed,
    run_from_measurements,
    simulate,
)

OUT = Path(__file__).resolve().parents[1] / "benchmarks" / "results" / "twins"
THETA_TRUE = np.array([0.35, 0.4, 0.5, 0.25, 0.008])
S_FEED = 400.0
T = np.arange(0.0, 30.1, 2.0)
REL_NOISE, ABS_NOISE = 0.03, 0.02
LEVEL = 0.9


class InhibitedCulture(FedBatchBioreactor):
    """Synthetic truth the twin's model does not contain: Haldane inhibition + maintenance."""

    name = "fed_batch_inhibited_truth"
    KI, MAINT = 60.0, 0.02

    def rhs(self, t, s, u, theta):
        mu_max, ks, yxs, alpha, beta = theta
        x, sub, p, v = s
        sp = max(float(sub), 0.0)
        mu = mu_max * sp / (ks + sp + sp * sp / self.KI)
        feed = max(float(u), 0.0)
        d = feed / v
        maint = self.MAINT * x * sp / (0.05 + sp)
        return np.array([mu * x - d * x, -mu * x / yxs - maint + d * (self.s_feed - sub),
                         (alpha * mu + beta) * x - d * p, feed])


def observe_run(truth: FedBatchBioreactor, s0, feed, rng: np.random.Generator, label: str):
    clean = simulate(truth, THETA_TRUE, s0, T, feed, kind="synthetic_reference", method="LSODA")
    y = clean.observations
    noisy = np.clip(y + (REL_NOISE * np.abs(y) + ABS_NOISE) * rng.standard_normal(y.shape), 0.0, None)
    return run_from_measurements(T, noisy[:, 0], noisy[:, 1], noisy[:, 2], v0=float(s0[3]),
                                 kind="synthetic_reference", feed=feed, label=label)


def past_runs(truth: FedBatchBioreactor, rng: np.random.Generator):
    designs = [((0.2, 15.0, 0.0, 2.0), constant_feed(0.010, start=10.0)),
               ((0.3, 20.0, 0.0, 2.0), constant_feed(0.020, start=10.0)),
               ((0.2, 25.0, 0.0, 2.0), constant_feed(0.030, start=12.0)),
               ((0.4, 10.0, 0.0, 2.0), constant_feed(0.015, start=8.0)),
               ((0.3, 15.0, 0.0, 2.0), constant_feed(0.025, start=8.0))]
    return [observe_run(truth, np.array(s0), feed, rng, f"past run {i + 1}") for i, (s0, feed) in enumerate(designs)]


def candidates():
    return [
        {"label": "A: constant 0.018 L/h from 9 h", "s0": (0.3, 18.0, 0.0, 2.0), "t_eval": T,
         "feed": constant_feed(0.018, start=9.0)},
        {"label": "B: constant 0.028 L/h from 9 h", "s0": (0.3, 18.0, 0.0, 2.0), "t_eval": T,
         "feed": constant_feed(0.028, start=9.0)},
        {"label": "C: exponential 0.006 L/h x exp(0.08 t) from 9 h", "s0": (0.3, 18.0, 0.0, 2.0), "t_eval": T,
         "feed": exponential_feed(0.006, 0.08, start=9.0, max_rate=0.03)},
        {"label": "D: constant 0.060 L/h from 9 h (outside the fitted feed range)", "s0": (0.3, 18.0, 0.0, 2.0),
         "t_eval": T, "feed": constant_feed(0.060, start=9.0)},
    ]


def one_seed(culture: str, seed: int) -> dict:
    truth = (InhibitedCulture if culture == "mismatched" else FedBatchBioreactor)(s_feed=S_FEED)
    rng = np.random.default_rng(1000 + seed)
    twin = BioprocessTwin(s_feed=S_FEED, level=LEVEL, seed=seed).fit(past_runs(truth, rng))
    status = twin.status()
    val = twin.validate()
    rows = []
    ranked = twin.rank_candidates(candidates())
    by_label = {c["label"]: c for c in candidates()}
    for pred in ranked:
        c = by_label[pred.label]
        true_final = float(simulate(truth, THETA_TRUE, c["s0"], T, c["feed"], kind="synthetic_reference",
                                    method="LSODA").observations[-1, 2])
        row = {"label": pred.label, "status": pred.status, "true_final_P": true_final,
               "extrapolation": pred.extrapolation, "reason": pred.reason}
        if pred.status == "predicted":
            f = pred.final["P"]
            row.update(predicted_final_P=f["central"], lower=f["lower"], upper=f["upper"],
                       abs_error=abs(f["central"] - true_final), true_in_band=bool(f["lower"] <= true_final <= f["upper"]))
        rows.append(row)
    pred_order = [r["label"][0] for r in rows if r["status"] == "predicted"]
    true_order = [r["label"][0] for r in sorted((r for r in rows if r["status"] == "predicted"),
                                                key=lambda r: -r["true_final_P"])]
    return {"culture": culture, "seed": seed, "can_predict": status.get("can_predict"),
            "n_candidates_predicted": len(pred_order),
            "params_at_bound": [k for k, v in (status.get("parameters") or {}).items() if v["at_bound"]],
            "identifiability": status.get("identifiability"), "fit_nrmse": status.get("fit_nrmse"),
            "parameters": status.get("parameters"), "validation": val.to_dict(), "candidates": rows,
            "predicted_order": pred_order, "true_order": true_order,
            "best_candidate_correct": bool(pred_order and pred_order[0] == true_order[0])}


def _job(job: tuple[str, int]) -> dict:
    return one_seed(*job)


def summarise(rows: list[dict]) -> dict:
    out: dict = {}
    for culture in ("matched", "mismatched"):
        rs = [r for r in rows if r["culture"] == culture]
        ok = [r for r in rs if r["can_predict"] and r["n_candidates_predicted"] == 4]
        cand = [c for r in ok for c in r["candidates"] if c["status"] == "predicted"]
        inside = [c for c in cand if not c["extrapolation"]]
        outside = [c for c in cand if c["extrapolation"]]

        def frac(v):
            return None if not v else float(np.mean(v))

        vals = [r["validation"] for r in ok if r["validation"]["status"] == "measured"]
        out[culture] = {
            "seeds": len(rs), "seeds_with_all_four_candidates_predicted": len(ok),
            "seeds_with_a_parameter_at_its_bound": sum(bool(r["params_at_bound"]) for r in rs),
            "identifiability_verdicts": {v: sum(r["identifiability"] == v for r in rs)
                                         for v in sorted({str(r["identifiability"]) for r in rs})},
            "leave_one_run_out": {
                "seeds_measured": len(vals),
                "median_band_hit_rate": None if not vals else float(np.median([v["band_hit_rate"] for v in vals])),
                "median_nrmse_P": None if not vals else float(np.median([v["nrmse_by_channel"]["P"] for v in vals])),
            },
            "new_runs_inside_fitted_range": {
                "n": len(inside), "median_abs_error_final_P": None if not inside else float(np.median([c["abs_error"] for c in inside])),
                "median_true_final_P": None if not inside else float(np.median([c["true_final_P"] for c in inside])),
                "true_final_P_in_band": frac([c["true_in_band"] for c in inside])},
            "new_runs_flagged_extrapolation": {
                "n": len(outside), "median_abs_error_final_P": None if not outside else float(np.median([c["abs_error"] for c in outside])),
                "median_true_final_P": None if not outside else float(np.median([c["true_final_P"] for c in outside])),
                "true_final_P_in_band": frac([c["true_in_band"] for c in outside])},
            "best_candidate_correct": frac([r["best_candidate_correct"] for r in ok]),
            "full_order_correct": frac([r["predicted_order"] == r["true_order"] for r in ok]),
        }
    return out


def figure(path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    truth = InhibitedCulture(s_feed=S_FEED)
    twin = BioprocessTwin(s_feed=S_FEED, level=LEVEL, seed=0).fit(past_runs(truth, np.random.default_rng(1000)))
    c = candidates()[1]
    tt = np.linspace(0.0, 30.0, 121)
    pred = twin.predict_run(c["s0"], tt, c["feed"], label=c["label"])
    true = simulate(truth, THETA_TRUE, c["s0"], tt, c["feed"], kind="synthetic_reference", method="LSODA").observations
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    for j, (ax, nm) in enumerate(zip(axes, ("biomass X", "substrate S", "product P"), strict=True)):
        if pred.status == "predicted":
            ax.fill_between(pred.t, pred.lower[:, j], pred.upper[:, j], color="#257de0", alpha=0.2,
                            label=f"{int(LEVEL * 100)} % model band (nominal)")
            ax.plot(pred.t, pred.median[:, j], color="#257de0", label="twin prediction")
        ax.plot(tt, true[:, j], color="#333333", ls="--", label="synthetic culture (hidden from the twin)")
        ax.set_title(f"{nm} [g/L]")
        ax.set_xlabel("time [h]")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.suptitle("SYNTHETIC data, mismatched culture: predicted next run vs what the synthetic culture does", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=140)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    t0 = time.perf_counter()
    jobs = [(culture, s) for culture in ("matched", "mismatched") for s in range(a.seeds)]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        rows = list(pool.map(_job, jobs))
    summary = summarise(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bioprocess_twin.json").write_text(json.dumps(
        {"data": "SYNTHETIC", "wet_lab_verified": False, "level": LEVEL, "theta_true_hidden_from_twin": THETA_TRUE.tolist(),
         "summary": summary, "rows": rows}, indent=1, default=float))
    figure(OUT / "bioprocess_twin_prediction.png")
    print("ALL DATA ARE SYNTHETIC; nothing here is wet-lab verified.")  # noqa: T201
    print(json.dumps(summary, indent=1))  # noqa: T201
    print(f"wall-clock {time.perf_counter() - t0:.1f} s")  # noqa: T201


if __name__ == "__main__":
    main()
