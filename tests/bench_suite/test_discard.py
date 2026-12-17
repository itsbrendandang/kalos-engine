"""Failures on constrained Branin consume budget, never become measurements."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.bench.suite.adapters import make_optimizer
from kalos.bench.suite.problems import default_n_init, get_problem, initial_design


@pytest.mark.slow
@pytest.mark.parametrize("method", ["baybe_default", "botorch_reference", "kalos_baseline"])
def test_discard_avoids_repeating_a_failed_proposal(method: str) -> None:
    if method == "baybe_default":
        pytest.importorskip("baybe")
    seed = 3
    problem = get_problem("constrained_branin")
    space = problem.space()
    initial = initial_design(space, seed, default_n_init(problem.dim))
    opt = make_optimizer(method, space, seed, budget=20)
    opt.tell(initial, problem.observe(initial, seed, 0))
    pending = np.empty((0, problem.dim))
    for i in range(20):
        point = opt.ask(1, pending)
        y = problem.observe(point, seed, len(initial) + i)
        if not np.isfinite(y).all():
            opt.discard(point)
            assert len(opt.X) == len(opt.y) == len(initial) + i
            assert not np.allclose(opt.ask(1, pending), point)
            return
        opt.tell(point, y)
    pytest.fail("Expected a failed evaluation for this seed")
