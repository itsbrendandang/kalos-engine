"""Kalos public, domain-agnostic optimisation API.

    from kalos.optimization import Campaign, SearchSpace, Objective

    space = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})
    campaign = Campaign(search_space=space, objective=Objective.minimize("trajectory_error"),
                        strategy="auto", seed=42)
    campaign.add_observations(data)
    recommendations = campaign.recommend(batch_size=4)
    report = campaign.evaluate()

Importing this package does not import torch / botorch; they load on the first
model-based `recommend()` or `evaluate()`.
"""
from __future__ import annotations

from .campaign import SCHEMA_VERSION, Campaign, CampaignReport
from .constraints import (
    ConditionalConstraint,
    Constraint,
    Forbidden,
    LinearConstraint,
    NonlinearConstraint,
)
from .objective import MultiObjective, Objective, augmented_chebyshev, weighted_sum
from .pareto import (
    default_reference_point,
    hypervolume,
    is_pareto_efficient,
    pareto_front,
)
from .space import (
    CategoricalParameter,
    ContinuousParameter,
    DiscreteParameter,
    Feasibility,
    FixedParameter,
    IntegerParameter,
    OrdinalParameter,
    SearchSpace,
)
from .strategies import (
    MIN_FAILURES_FOR_FEASIBILITY,
    STRATEGIES,
    CampaignState,
    RecommendationError,
    Strategy,
    get_strategy,
    register_strategy,
    resolve_auto,
)

__all__ = [
    "MIN_FAILURES_FOR_FEASIBILITY",
    "SCHEMA_VERSION",
    "STRATEGIES",
    "Campaign",
    "CampaignReport",
    "CampaignState",
    "CategoricalParameter",
    "ConditionalConstraint",
    "Constraint",
    "ContinuousParameter",
    "DiscreteParameter",
    "Feasibility",
    "FixedParameter",
    "Forbidden",
    "IntegerParameter",
    "LinearConstraint",
    "MultiObjective",
    "NonlinearConstraint",
    "Objective",
    "OrdinalParameter",
    "RecommendationError",
    "SearchSpace",
    "Strategy",
    "augmented_chebyshev",
    "default_reference_point",
    "get_strategy",
    "hypervolume",
    "is_pareto_efficient",
    "pareto_front",
    "register_strategy",
    "resolve_auto",
    "weighted_sum",
]
