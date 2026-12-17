"""Write the static feed map for the three synthetic requests in export_site_twin.

Run with python scripts/export_site_sweep.py. Each dataset gets one fit. Each
cell calls predict_run with the first candidate's settings and the same seed
as rank_candidates, so the original proposal is an exact check on the map.

The fitted logs turn on at the first positive sample and stay flat. Each
axis spans those starts or rates plus a quarter of the span on both ends,
clipped at zero and (for starts) the run duration. The nearest interior
tick is replaced by the first proposal's value. Tick spacing can thus vary.
Only the engine decides which cells warrant extrapolation notes.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kalos.twins import (  # noqa: E402
    BioprocessTwin,
    constant_feed,
    run_from_measurements,
)
from kalos.twins.service import (  # noqa: E402
    FIT_BUDGET,
    LEVEL,
    N_SAMPLES,
    PREDICTION_POINTS,
    SEED,
)
from scripts import export_site_twin as main_export  # noqa: E402

OUT = ROOT / "site" / "bioprocess-sweep.json"
REQUESTS = {
    "microbioreactor": main_export.microbioreactor_request,
    "bench": main_export.bench_request,
    "flask_to_bench": main_export.flask_to_bench_request,
}
PADDING = 0.25
STATE = ("x0_g_l", "s0_g_l", "p0_g_l", "v0_l")
Record = dict[str, Any]


def _constant(feed: Record) -> bool:
    return feed["profile"] == "constant" and feed.get("stop_h") is None


def _step(feed: Record) -> tuple[float, float]:
    """Only the demo's explicit constants and exact zero-to-plateau logs."""
    if _constant(feed):
        return feed["start_h"], feed["rate_l_h"]
    if feed["profile"] == "sampled":
        samples = list(zip(feed["t_h"], feed["rates_l_h"], strict=True))
        for start, rate in samples:
            if rate > 0:
                if all(r == (rate if t >= start else 0) for t, r in samples):
                    return start, rate
                break
    raise ValueError("Cannot derive a single feed step. Check the synthetic demo profiles.")


def fit(request: Record) -> BioprocessTwin:
    runs = []
    for run in request["runs"]:
        if run["kind"] != "synthetic_reference":
            raise ValueError("The demo accepts only synthetic reference runs.")
        spec = run["feed"]
        start, rate = _step(spec)
        feed = constant_feed(rate, start=start)
        if spec["profile"] == "sampled":
            # The service declares *every* sample as a solver breakpoint, even
            # on a plateau. Dropping these changes the numerical fit.
            feed.breakpoints = tuple(spec["t_h"])  # type: ignore[attr-defined]
        runs.append(run_from_measurements(
            run["t_h"], run["biomass_g_l"], run["substrate_g_l"], run["product_g_l"],
            v0=run["v0_l"], kind=run["kind"], feed=feed, label=run["label"], vessel=run["vessel"],
        ))
    twin = BioprocessTwin(s_feed=request["s_feed_g_l"], level=LEVEL, n_samples=N_SAMPLES, seed=SEED)
    return twin.fit(runs, budget=FIT_BUDGET)


def _axis(values: tuple[float, ...], anchor: float, size: int, limit: float = float("inf")) -> list[float]:
    """Pad by a quarter of the fitted span and keep the proposal as an exact tick."""
    lo, hi = min(values), max(values)
    pad = (hi - lo) * PADDING
    left, right = max(0.0, lo - pad), min(limit, hi + pad)
    if not (2 <= size <= 9 and left < lo < hi < right and left < anchor < right):
        raise ValueError("Cannot bracket these feeds. Check the demo range, proposal and grid size.")
    ticks = np.linspace(left, right, size).tolist()
    if size > 2:
        ticks[min(range(1, size - 1), key=lambda i: abs(ticks[i] - anchor))] = anchor
    return ticks


def _points(runs: list[Record], *, fitted: bool) -> list[Record]:
    points = []
    for run in runs:
        feed = run["feed"]
        if _constant(feed):
            point = {"label": run["label"], "start_h": feed["start_h"], "rate_l_h": feed["rate_l_h"]}
            if fitted:
                point["final_product_observed"] = run["product_g_l"][-1]
            points.append(point)
    return points


def dataset(key: str, *, size: int = 9) -> Record:
    request = REQUESTS[key]()
    first = request["candidates"][0]
    if not _constant(first["feed"]):
        raise ValueError("The first demo proposal must have a constant feed without a stop time.")
    starts, rates = zip(*(_step(r["feed"]) for r in request["runs"]), strict=True)
    x = _axis(starts, first["feed"]["start_h"], size, first["duration_h"])
    y = _axis(rates, first["feed"]["rate_l_h"], size)
    twin = fit(request)
    status = twin.status()
    cells = []
    if status["can_predict"]:
        s0 = tuple(first[k] for k in STATE)
        times = np.linspace(0.0, first["duration_h"], PREDICTION_POINTS)
        for j, rate in enumerate(y):
            for i, start in enumerate(x):
                p = twin.predict_run(s0, times, constant_feed(rate, start=start),
                                     label=first["label"], vessel=first["vessel"])
                cells.append({
                    "i": i, "j": j, "status": p.status, "reason": p.reason or None,
                    "final_product": p.final["P"] if p.status == "predicted" else None,
                    "final_volume_l": p.final_volume_l, "extrapolation": p.extrapolation,
                })
    return {
        "id": key, "level": LEVEL, "can_predict": status["can_predict"],
        "reason": status.get("reason"), "fix": status.get("fix"),
        "base": {**{k: first[k] for k in ("label", *STATE, "duration_h", "vessel")},
                 "s_feed_g_l": request["s_feed_g_l"]},
        "x": {"key": "start_h", "label": "Feed start", "unit": "h", "values": x},
        "y": {"key": "rate_l_h", "label": "Feed rate", "unit": "L/h", "values": y},
        "cells": cells,
        "fitted_points": _points(request["runs"], fitted=True),
        "proposed_points": _points(request["candidates"], fitted=False),
    }


def encode(datasets: list[Record]) -> bytes:
    sources = {d["id"]: d["request"] for d in json.loads(main_export.OUT.read_bytes())["datasets"]}
    omitted = {name: sum(len(sources[d["id"]][runs]) - len(d[name]) for d in datasets)
               for name, runs in (("fitted_points", "runs"), ("proposed_points", "candidates"))}
    doc = {
        "generated_by": "scripts/export_site_sweep.py",
        "data": "synthetic_reference: simulated cultures, not lab data",
        "note": (
            f"This simulation varies the first proposal's feed across the fitted ranges plus {PADDING:.0%} "
            "on each side where feasible, with Monte Carlo bands that omit model error and no lab verification "
            f"(markers exclude {omitted['fitted_points']} fitted and {omitted['proposed_points']} proposed "
            "runs without an open-ended constant profile)."
        ),
        "datasets": datasets,
    }
    return (json.dumps(doc, allow_nan=False, separators=(",", ":")) + "\n").encode()


def main() -> None:
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=3) as pool:
        datasets = list(pool.map(dataset, REQUESTS))
    OUT.write_bytes(encode(datasets))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size} bytes) in {perf_counter() - start:.2f} s")


if __name__ == "__main__":
    main()
