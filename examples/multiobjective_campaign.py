"""Two competing objectives: Pareto optimisation (qLogNEHVI) and a scalarised run.

    .venv/bin/python examples/multiobjective_campaign.py

SYNTHETIC DATA. `simulate` is an invented strength-vs-cost trade-off with noise;
nothing printed is a real measurement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kalos.optimization import (
    Campaign,
    LinearConstraint,
    MultiObjective,
    Objective,
    SearchSpace,
    hypervolume,
)

REFERENCE = [0.0, 3.0]  # strength >= 0 (maximised), cost <= 3 (minimised): fixed so rounds are comparable


def simulate(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    out = df.copy()
    out["strength"] = (np.sqrt(df["filler"]) + 0.6 * df["cure_time"] + 0.02 * rng.standard_normal(len(df))).to_numpy()
    out["cost"] = (2.0 * df["filler"] + 0.8 * df["cure_time"] ** 2 + 0.02 * rng.standard_normal(len(df))).to_numpy()
    return out


def main() -> None:
    rng = np.random.default_rng(2)
    space = SearchSpace(
        continuous={"filler": (0.0, 1.0), "cure_time": (0.0, 1.0)},
        constraints=[LinearConstraint({"filler": 1.0, "cure_time": 1.0}, 1.5, "<=", name="process_window")],
    )
    objectives = [Objective.maximize("strength"), Objective.minimize("cost")]
    directions = ["maximize", "minimize"]

    campaign = Campaign(space, MultiObjective(objectives, reference_point=REFERENCE), strategy="auto", seed=3)
    for round_no in range(1, 5):
        rec = campaign.recommend(batch_size=4)
        info = campaign.last_recommendation_info
        campaign.add_observations(simulate(rec, rng))
        obs = campaign.observations
        hv = hypervolume(obs[["strength", "cost"]].to_numpy(), REFERENCE, directions)
        print(f"round {round_no}: strategy={info['strategy']['name']:9s} n={campaign.n_observations:2d} "
              f"pareto_points={len(campaign.best()):2d} hypervolume={hv:.4f} ({info['timings']['total_s']:.1f} s)")

    print("\nobserved Pareto front (non-dominated rows):")
    print(campaign.best().sort_values("cost").round(3).to_string(index=False))
    report = campaign.evaluate()
    for name in ("strength", "cost"):
        m = report.metrics[name]
        print(f"{name}: rmse={m['rmse']:.4f} spearman={m['spearman']:.3f} coverage_90={m['coverage_90']:.2f}")
    print("hypervolume:", round(report.metrics["hypervolume"]["value"], 4),
          "| reference:", report.metrics["hypervolume"]["reference_rule"])
    print("reliability state:", report.reliability["state"])

    # Scalarised alternative: one compromise point instead of a front.
    scalar = Campaign(space, MultiObjective(objectives, weights=[0.5, 0.5], scalarization="chebyshev"),
                      strategy="auto", seed=3)
    for _ in range(4):
        rec = scalar.recommend(batch_size=4)
        scalar.add_observations(simulate(rec, rng))
    print("\nscalarised (augmented Chebyshev, equal weights) best compromise:",
          {k: round(float(v), 3) for k, v in scalar.best().items()})
    print("strategy used last:", scalar.last_recommendation_info["strategy"]["name"])


if __name__ == "__main__":
    main()
