"""Mixed search space with hard constraints, failed runs, pending runs, save/load.

    .venv/bin/python examples/constrained_mixed_campaign.py

SYNTHETIC DATA. `simulate` is an invented formulation-yield function; the
"crashes" are an invented rule. Nothing printed is a real measurement.
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from kalos.optimization import (
    Campaign,
    ConditionalConstraint,
    Forbidden,
    LinearConstraint,
    NonlinearConstraint,
    Objective,
    SearchSpace,
)

# The core's documented small acquisition budget (4 restarts, 64 raw samples), so the
# categorical enumeration in this example finishes quickly. Unset it for the full budget.
os.environ.setdefault("KALOS_FAST_ACQ", "1")


def heat_load(row: dict) -> float:
    """Synthetic engineering limit: temperature x number of stages."""
    return row["temperature"] * row["stages"]


def build_space() -> SearchSpace:
    return SearchSpace(
        continuous={"temperature": (20.0, 80.0), "additive": (0.0, 5.0), "co_additive": (0.0, 5.0)},
        integer={"stages": (1, 4)},
        discrete={"flow": [0.5, 1.0, 2.0]},
        ordinal={"purity_grade": ["tech", "lab", "ultra"]},
        categorical={"solvent": ["water", "ethanol", "dmso"]},
        fixed={"reactor": "R1"},
        constraints=[
            LinearConstraint({"additive": 1.0, "co_additive": 1.0}, 6.0, "<=", name="total_additive"),
            NonlinearConstraint(heat_load, "<=", 200.0, name="heat_load"),
            Forbidden({"solvent": "dmso", "purity_grade": "tech"}, name="no_tech_dmso"),
            ConditionalConstraint("co_additive", "solvent", ["ethanol", "dmso"], name="co_additive_needs_organic"),
        ],
    )


def simulate(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Synthetic yield; rows with temperature > 60 and flow 2.0 'crash' (NaN)."""
    y = (60.0 - 0.02 * (df["temperature"] - 55.0) ** 2 + 3.0 * df["additive"] - 0.5 * df["additive"] ** 2
         + 1.5 * df["co_additive"] + 2.0 * df["stages"] + 4.0 * (df["solvent"] == "ethanol")
         + 1.0 * df["purity_grade"].map({"tech": 0, "lab": 1, "ultra": 2}) - 2.0 * (df["flow"] - 1.0) ** 2
         + 0.5 * rng.standard_normal(len(df)))
    y = y.to_numpy(dtype=float).copy()
    y[((df["temperature"] > 60.0) & (df["flow"] == 2.0)).to_numpy()] = np.nan
    return y


def main() -> None:
    rng = np.random.default_rng(1)
    space = build_space()
    campaign = Campaign(space, Objective.maximize("yield"), strategy="auto", seed=7)
    print(space)
    print("auto rule needs min(max(2*d, 5), 20) =", min(max(2 * space.dim, 5), 20), "observations before modelling\n")

    for round_no in range(1, 3):
        rec = campaign.recommend(batch_size=8)
        mask = space.is_feasible(rec).mask
        rec["yield"] = simulate(rec, rng)
        counts = campaign.add_observations(rec)
        info = campaign.last_recommendation_info
        best = campaign.best()
        print(f"round {round_no}: strategy={info['strategy']['name']:8s} returned={info['returned']} "
              f"violations={int((~mask).sum())} failed_runs={counts['failed']} "
              f"repaired={info['repaired_from_feasible_pool']} best_yield={best['yield']:.2f} "
              f"({info['timings']['total_s']:.1f} s)")

    # Two runs are in flight: the next batch must avoid them.
    pending = campaign.recommend(batch_size=2)
    nxt = campaign.recommend(batch_size=3, pending=pending)
    info = campaign.last_recommendation_info
    print(f"\nmodel-based batch ({info['strategy']['name']}; rounding dropped "
          f"{info['dropped_infeasible_after_rounding']} infeasible, repaired {info['repaired_from_feasible_pool']}):")
    print(nxt.round(3).to_string(index=False))
    print("hard-constraint violations in it:", int((~space.is_feasible(nxt).mask).sum()))
    print("rows equal to a pending run:", int(len(nxt.merge(pending, how="inner"))))

    # Save / load: callable-backed constraints are re-supplied by name.
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "campaign.json"
        campaign.save(path)
        restored = Campaign.load(path, callables={"heat_load": heat_load})
        same = restored.recommend(batch_size=3, pending=pending).equals(nxt)
    print("reloaded campaign reproduces the same batch:", same)

    report = campaign.evaluate()
    print(f"\nobservations={report.n_observations} failed={report.n_failed}")
    print("metrics:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in report.metrics.items()})
    print("reliability state:", report.reliability["state"])
    print("best observed:", report.best)


if __name__ == "__main__":
    main()
