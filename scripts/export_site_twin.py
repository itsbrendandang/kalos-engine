"""Write `site/bioprocess-twin.json`: the engine's own answer to three SYNTHETIC
requests, for the static demo's Bioprocess twin workspace.

The demo does not re-implement the twin in JavaScript. It draws exactly what
`kalos.twins.service.bioprocess_twin_report` returned here, plus the runs that
were sent. Everything is simulated: no wet-lab data, `wet_lab_verified` false.

    python scripts/export_site_twin.py            # rewrite the file (about three minutes)

Datasets:

- `microbioreactor`: five simulated 12 mL microbioreactor runs (the `past_runs` designs
  at 0.006 of the volume and feed rate, numpy seed 2000); two proposed microbioreactor
  runs and one in a bench bioreactor that no fitted run was made in.
- `bench`: the five 2 L runs of `examples/digital_twin_bioprocess.py` (`past_runs`,
  numpy seed 1000), values rounded to 4 decimals as in the kalos-web example sheet,
  stated as bench bioreactor runs; four proposed runs, one of them in a pilot
  bioreactor that no fitted run was made in.
- `flask_to_bench`: three shake flask runs at 0.1 L and two bench bioreactor runs
  at 2 L from the same kinetic parameters, so the check from one vessel to the
  next has something to hold out.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "examples"))

from digital_twin_bioprocess import (  # noqa: E402
    ABS_NOISE,
    REL_NOISE,
    S_FEED,
    THETA_TRUE,
    T,
    past_runs,
)

from kalos.twins import FedBatchBioreactor, constant_feed, simulate  # noqa: E402
from kalos.twins.service import bioprocess_twin_report  # noqa: E402
from kalos.twins.vessels import CLINICAL_KEY, CLINICAL_LABEL, VESSEL_LABEL  # noqa: E402

OUT = ROOT / "site" / "bioprocess-twin.json"


def _run(label: str, t: np.ndarray, y: np.ndarray, v0: float, rate: float, start: float, vessel: str) -> dict[str, Any]:
    y = np.round(y, 4)
    return {"label": label, "kind": "synthetic_reference", "v0_l": v0, "t_h": t.tolist(),
            "biomass_g_l": y[:, 0].tolist(), "substrate_g_l": y[:, 1].tolist(), "product_g_l": y[:, 2].tolist(),
            "feed": {"profile": "sampled", "t_h": t.tolist(), "rates_l_h": [rate if x >= start else 0.0 for x in t]},
            "vessel": vessel}


def _candidate(label: str, v0: float, rate: float, vessel: str, duration: float,
               instrument: str | None = None) -> dict[str, Any]:
    """A proposed run. `instrument` is the page's statement of where it is planned, not data."""
    extra = {"instrument": instrument} if instrument else {}
    return {"label": label, "x0_g_l": 0.3, "s0_g_l": 18.0, "p0_g_l": 0.0, "v0_l": v0, "duration_h": duration,
            "feed": {"profile": "constant", "rate_l_h": rate, "start_h": 9.0}, "vessel": vessel, **extra}


def bench_request() -> dict[str, Any]:
    feeds = [(0.010, 10.0), (0.020, 10.0), (0.030, 12.0), (0.015, 8.0), (0.025, 8.0)]  # as in past_runs
    runs = past_runs(FedBatchBioreactor(s_feed=S_FEED), np.random.default_rng(1000))
    return {"s_feed_g_l": S_FEED,
            "runs": [_run(r.label, r.t, r.observations, float(r.meta["v0"]), rate, start, "bench_bioreactor")
                     for r, (rate, start) in zip(runs, feeds, strict=True)],
            "candidates": [_candidate("A: 0.018 L/h from 9 h", 2.0, 0.018, "bench_bioreactor", 30.0),
                           _candidate("B: 0.028 L/h from 9 h", 2.0, 0.028, "bench_bioreactor", 30.0),
                           _candidate("C: 0.060 L/h from 9 h", 2.0, 0.06, "bench_bioreactor", 30.0),
                           _candidate("D: B at 200 L, 2.8 L/h from 9 h", 200.0, 2.8, "pilot_bioreactor", 30.0)],
            "validate": True, "scale_up_check": True}


def microbioreactor_request() -> dict[str, Any]:
    scale = 0.006  # 2 L designs at 12 mL: same concentrations, volume and feed rate scaled together
    designs = [((0.2, 15.0, 0.0), 0.010, 10.0), ((0.3, 20.0, 0.0), 0.020, 10.0), ((0.2, 25.0, 0.0), 0.030, 12.0),
               ((0.4, 10.0, 0.0), 0.015, 8.0), ((0.3, 15.0, 0.0), 0.025, 8.0)]
    rng = np.random.default_rng(2000)
    v0 = 2.0 * scale
    runs = []
    for i, (c0, rate, start) in enumerate(designs):
        y = simulate(FedBatchBioreactor(s_feed=S_FEED), THETA_TRUE, (*c0, v0), T, constant_feed(rate * scale, start=start),
                     kind="synthetic_reference", method="LSODA").observations
        y = np.clip(y + (REL_NOISE * np.abs(y) + ABS_NOISE) * rng.standard_normal(y.shape), 0.0, None)
        runs.append(_run(f"microbioreactor run {i + 1}", T, y, v0, rate * scale, start, "microbioreactor"))
    return {"s_feed_g_l": S_FEED, "runs": runs,
            "candidates": [_candidate("A: 0.108 mL/h from 9 h", v0, 0.018 * scale, "microbioreactor", 30.0,
                                      "sartorius_ambr_15_cell_culture"),
                           _candidate("B: 0.168 mL/h from 9 h", v0, 0.028 * scale, "microbioreactor", 30.0,
                                      "pioreactor_pioreactor_20ml"),
                           _candidate("C: B in a 2 L bench bioreactor", 2.0, 0.028, "bench_bioreactor", 30.0)],
            "validate": True, "scale_up_check": True}


def flask_to_bench_request() -> dict[str, Any]:
    t = np.arange(0.0, 24.1, 2.0)
    designs = [((0.2, 15.0, 0.0, 0.1), 0.0005, 10.0, "shake_flask"), ((0.3, 20.0, 0.0, 0.1), 0.0010, 10.0, "shake_flask"),
               ((0.4, 10.0, 0.0, 0.1), 0.0015, 8.0, "shake_flask"), ((0.25, 18.0, 0.0, 2.0), 0.015, 9.0, "bench_bioreactor"),
               ((0.35, 12.0, 0.0, 2.0), 0.025, 9.0, "bench_bioreactor")]
    runs = []
    for i, (s0, rate, start, vessel) in enumerate(designs):
        y = simulate(FedBatchBioreactor(s_feed=S_FEED), THETA_TRUE, s0, t, constant_feed(rate, start=start),
                     kind="synthetic_reference", method="LSODA").observations
        rng = np.random.default_rng(100 + i)
        y = np.clip(y + (0.02 * np.abs(y) + 0.01) * rng.standard_normal(y.shape), 0.0, None)
        name = f"{'flask' if vessel == 'shake_flask' else 'bench'} run {i + 1}"
        runs.append(_run(name, t, y, s0[3], rate, start, vessel))
    return {"s_feed_g_l": S_FEED, "runs": runs,
            "candidates": [_candidate("Bench: 0.018 L/h from 9 h", 2.0, 0.018, "bench_bioreactor", 24.0),
                           _candidate("Pilot: the same at 200 L, 1.8 L/h", 200.0, 1.8, "pilot_bioreactor", 24.0)],
            "validate": True, "scale_up_check": True}


def main() -> None:
    datasets = []
    for key, label, request in (("microbioreactor", "Microbioreactor runs", microbioreactor_request()),
                                ("bench", "Bench runs only", bench_request()),
                                ("flask_to_bench", "Flask to bench", flask_to_bench_request())):
        # offline export: the route's work bound on the two checks does not apply here
        report = bioprocess_twin_report(request, bound_checks=False)
        report.pop("fitted", None)  # not drawn by the demo
        datasets.append({"id": key, "label": label, "request": request, "report": report})
        print(key, "predictions", [(p["label"], p["status"]) for p in report["predictions"]], file=sys.stderr)
    doc = {"generated_by": "scripts/export_site_twin.py (kalos.twins.service.bioprocess_twin_report)",
           "data": "synthetic_reference: simulated cultures, not lab data",
           "vessel_labels": {**VESSEL_LABEL, CLINICAL_KEY: CLINICAL_LABEL}, "datasets": datasets}
    OUT.write_text(json.dumps(doc, separators=(",", ":")) + "\n")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
