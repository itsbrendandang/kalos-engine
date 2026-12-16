"""The fairness contract, asserted on the code paths the runner actually uses."""
from __future__ import annotations

import inspect
from typing import ClassVar

import numpy as np
import pytest

from kalos.bench.suite import adapters, runner
from kalos.bench.suite.adapters import METHODS, Optimizer, make_optimizer
from kalos.bench.suite.problems import (
    SearchSpace,
    get_problem,
    initial_design,
    noise_draw,
)


class _Spy(Optimizer):
    """Records everything the runner hands an optimiser; proposes the box centre."""

    name = "spy"
    seen: ClassVar[dict[str, list]] = {}

    def __init__(self, space: SearchSpace, seed: int, budget: int) -> None:
        super().__init__(space, seed, budget)
        self.log: dict[str, list] = {"tell_X": [], "tell_y": [], "ask_q": [], "space": [space], "budget": [budget]}
        _Spy.seen[self.tag] = self.log  # type: ignore[attr-defined]

    def tell(self, X, y) -> None:
        self.log["tell_X"].append(np.array(X))
        self.log["tell_y"].append(np.array(y))

    def ask(self, q, pending):
        self.log["ask_q"].append(q)
        return np.tile(self.space.bounds.mean(0), (q, 1))


@pytest.fixture
def spies(monkeypatch):
    made = {}
    for tag in ("spy_a", "spy_b"):
        made[tag] = type(tag, (_Spy,), {"name": tag, "tag": tag})
        monkeypatch.setitem(METHODS, tag, made[tag])
    _Spy.seen = {}
    return made


@pytest.mark.parametrize("problem", ["hartmann6_noisy_homoscedastic", "hartmann6_noisy_outliers", "mixed_branin_cat4"])
def test_same_init_noise_bounds_and_budget_for_every_method(spies, problem: str) -> None:
    ra = runner.run_unit(problem, "spy_a", seed=4, n_iter=6, q=2)
    rb = runner.run_unit(problem, "spy_b", seed=4, n_iter=6, q=2)
    a, b = _Spy.seen["spy_a"], _Spy.seen["spy_b"]
    assert ra["status"] == rb["status"] == "ok"
    # identical initial design and identical noisy observations of it
    assert np.array_equal(a["tell_X"][0], b["tell_X"][0])
    assert np.array_equal(a["tell_y"][0], b["tell_y"][0])
    assert len(a["tell_X"][0]) == ra["n_init"] == rb["n_init"]
    # both spies ask the same points, so the noise per evaluation index must match exactly
    for ya, yb in zip(a["tell_y"][1:], b["tell_y"][1:], strict=True):
        assert np.array_equal(ya, yb)
    # identical bounds / structure, exact budget and batch size
    assert np.array_equal(a["space"][0].bounds, b["space"][0].bounds)
    assert a["ask_q"] == b["ask_q"] == [2] * 6
    assert a["budget"] == b["budget"] == [12]
    assert sum(len(x) for x in a["tell_X"]) == ra["n_init"] + 12
    assert ra["rounds_completed"] == 6 and len(ra["regret"]) == 6


def test_noise_depends_only_on_problem_seed_and_index() -> None:
    p = get_problem("hartmann6_noisy_homoscedastic")
    X1, X2 = np.full((3, 6), 0.2), np.full((3, 6), 0.9)
    assert np.array_equal(p.noise(X1, 7, 10), p.noise(X2, 7, 10))  # homoscedastic: location-free
    assert not np.array_equal(p.noise(X1, 7, 10), p.noise(X1, 8, 10))
    assert not np.array_equal(p.noise(X1, 7, 10), p.noise(X1, 7, 11))
    assert p.noise(X1, 7, 10)[1] == p.noise(X1, 7, 11)[0]  # index, not call order
    h = get_problem("hartmann6_noisy_heteroscedastic")
    lo, hi = h.noise(np.zeros((1, 6)), 7, 3)[0], h.noise(np.ones((1, 6)), 7, 3)[0]
    assert hi / lo == pytest.approx(1.75 / 0.25)  # same z, input-dependent scale
    assert noise_draw("x", 1, 2) == noise_draw("x", 1, 2)


def test_outlier_rate_is_about_five_percent() -> None:
    p = get_problem("hartmann6_noisy_outliers")
    e = p.noise(np.zeros((4000, 6)), 0, 0)
    rate = float((np.abs(e) > 6 * p.noise_model.sigma).mean())
    assert 0.03 < rate < 0.07


def test_initial_design_is_shared_and_seed_dependent() -> None:
    sp = get_problem("hartmann6").space()
    assert np.array_equal(initial_design(sp, 3, 14), initial_design(sp, 3, 14))
    assert not np.array_equal(initial_design(sp, 3, 14), initial_design(sp, 4, 14))


def test_optimisers_never_receive_the_objective_or_f_star() -> None:
    fields = set(SearchSpace.__dataclass_fields__)
    assert not fields & {"f", "f_star", "x_star", "noise_model", "failure", "max_hv", "ref_point"}
    assert list(inspect.signature(Optimizer.__init__).parameters) == ["self", "space", "seed", "budget"]
    src = inspect.getsource(adapters)
    assert ".f_star" not in src and "x_star" not in src and "true_value" not in src
    assert "get_problem" not in src and "PROBLEMS" not in src


def test_minimisation_everywhere_sign_handled_by_adapter() -> None:
    """A minimiser fed y = f must drive Branin down, not up (catches a flipped sign)."""
    r = runner.run_unit("branin", "optuna_tpe", seed=0, n_iter=40, q=1)
    assert r["status"] == "ok" and r["final_regret"] < r["init_best_true"] - r["f_star"]
    assert all(b2 <= b1 + 1e-12 for b1, b2 in zip(r["best_true"], r["best_true"][1:], strict=False))


@pytest.mark.parametrize("method", ["random", "sobol", "lhs"])
def test_design_adapters_deterministic_per_seed(method: str) -> None:
    sp = get_problem("mixed_branin_cat4").space()

    def draw(seed: int) -> np.ndarray:
        o = make_optimizer(method, sp, seed, 12)
        return np.vstack([o.ask(3, np.empty((0, 3))) for _ in range(4)])

    a, b, c = draw(5), draw(5), draw(6)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert np.all(a >= sp.bounds[0]) and np.all(a <= sp.bounds[1])
    assert set(np.unique(a[:, 2])) <= {0.0, 1.0, 2.0, 3.0}


def test_design_adapters_respect_linear_constraints() -> None:
    sp = get_problem("constrained_branin").space()
    for method in ("random", "sobol", "lhs"):
        X = make_optimizer(method, sp, 0, 30).ask(30, np.empty((0, 2)))
        assert sp.feasible(X).all()


def test_missing_kalos_optimization_is_reported_not_substituted(monkeypatch) -> None:
    import importlib

    real = importlib.import_module

    def fake(name, *a, **k):
        if name == "kalos.optimization":
            raise ModuleNotFoundError("No module named 'kalos.optimization'")
        return real(name, *a, **k)

    monkeypatch.setattr(adapters.importlib, "import_module", fake)
    r = runner.run_unit("branin", "kalos_auto", seed=0, n_iter=2)
    assert r["status"] == "unavailable" and "kalos.optimization" in r["error"]
    assert r["rounds_completed"] == 0 and r["final_regret"] is None


def test_moo_is_unsupported_for_model_based_and_runs_for_designs() -> None:
    r = runner.run_unit("zdt1_5", "optuna_tpe", seed=0, n_iter=2)
    assert r["status"] == "unsupported"
    r = runner.run_unit("zdt1_5", "sobol", seed=0, n_iter=5, q=2)
    assert r["status"] == "ok" and 0 < r["final_hv"] <= r["max_hv"]
    assert all(h2 >= h1 for h1, h2 in zip(r["hv"], r["hv"][1:], strict=False))
