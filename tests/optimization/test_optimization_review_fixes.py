"""A strategy that returns no finite score must not yield an arbitrary pick (December 2026 review)."""
from __future__ import annotations

import numpy as np

from kalos.optimization import (
    Campaign,
    Objective,
    SearchSpace,
    Strategy,
    register_strategy,
)


class _AllNaN(Strategy):
    name = "review_all_nan"

    def propose(self, state, batch_size, pending):
        return np.empty((0, 1))

    def score(self, state, X, pending):
        return np.full(len(X), np.nan)


def test_all_non_finite_scores_give_an_explained_short_batch():
    register_strategy("review_all_nan", _AllNaN)
    c = Campaign(SearchSpace(continuous={"x": (0.0, 1.0)}), Objective.minimize("y"), strategy="review_all_nan",
                 seed=0)
    recs = c.recommend(2)
    info = c.last_recommendation_info
    assert len(recs) == 0
    assert info["short_batch_reason"] and "does not rank" in info["short_batch_reason"]
