"""Quickstart: tune two controller gains with the public Kalos campaign API.

    .venv/bin/python examples/quickstart_campaign.py

SYNTHETIC DATA. `simulate` below is a made-up analytic "trajectory error" with
Gaussian noise, standing in for an experiment or simulator. No number printed
here is a measurement of anything real, and one seeded run is an illustration,
not a benchmark.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from kalos.optimization import Campaign, Objective, SearchSpace

TRUE_OPTIMUM = {"damping": 0.7, "stiffness": 12.0}  # known only because the data are synthetic


def simulate(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Synthetic noisy objective: a tilted bowl with its minimum at TRUE_OPTIMUM."""
    err = (df["damping"] - 0.7) ** 2 + 0.01 * (df["stiffness"] - 12.0) ** 2 + 0.05
    return (err + 0.01 * rng.standard_normal(len(df))).to_numpy()


def main() -> None:
    rng = np.random.default_rng(0)
    space = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})
    campaign = Campaign(
        search_space=space,
        objective=Objective.minimize("trajectory_error"),
        strategy="auto",
        seed=42,
    )

    for round_no in range(1, 5):
        recommendations = campaign.recommend(batch_size=4)
        info = campaign.last_recommendation_info
        recommendations["trajectory_error"] = simulate(recommendations, rng)
        campaign.add_observations(recommendations)
        print(f"round {round_no}: strategy={info['strategy']['name']:8s} "
              f"n={campaign.n_observations:2d} best={campaign.best()['trajectory_error']:.4f} "
              f"({info['timings']['total_s']:.1f} s)")

    print("\nwhy this strategy:", campaign.last_recommendation_info["strategy"]["why"])
    print("\nnext batch:")
    print(campaign.recommend(batch_size=4).round(3).to_string(index=False))

    report = campaign.evaluate()
    print("\ncross-validated surrogate metrics (", report.cv["method"], "):", sep="")
    for key, value in report.metrics.items():
        print(f"  {key}: {value:.4f}" if isinstance(value, float) else f"  {key}: {value}")
    print("reliability state:", report.reliability["state"], f"(source: {report.reliability['source']})")
    for reason in report.reliability["reasons"]:
        if reason.get("passed") is False:
            print("  not passed:", reason["code"], "-", reason["message"])
    print("best observed:", {k: round(float(v), 4) for k, v in report.best.items()})
    print("synthetic optimum (for reference only):", TRUE_OPTIMUM)


if __name__ == "__main__":
    main()
