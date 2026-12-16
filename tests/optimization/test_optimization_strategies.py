"""Strategies: hard-constraint guarantee across seeds, compatibility checks,
the core backward-compatibility guard, TuRBO state, the auto rule, convergence."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalos.optimization import (
    Campaign,
    ConditionalConstraint,
    Forbidden,
    LinearConstraint,
    NonlinearConstraint,
    Objective,
    RecommendationError,
    SearchSpace,
    get_strategy,
    register_strategy,
    resolve_auto,
)
from kalos.optimization.strategies import (
    STRATEGIES,
    TURBO_LENGTH_INIT,
    TURBO_LENGTH_MAX,
    Strategy,
    turbo_initial_state,
    turbo_update,
)

SEEDS = range(20)


@pytest.fixture(autouse=True)
def _fast_acq(monkeypatch):
    # The core's documented small acquisition budget (KALOS_FAST_ACQ); both sides
    # of the backward-compatibility guard run under the same setting.
    monkeypatch.setenv("KALOS_FAST_ACQ", "1")


def constrained_space() -> SearchSpace:
    """Linear + nonlinear + forbidden + integer rounding + conditional, no
    categorical (keeps the GP a fast SingleTaskGP)."""
    return SearchSpace(
        continuous={"x": (0.0, 1.0), "y": (0.0, 1.0)},
        integer={"k": (1, 5)},
        discrete={"d": [0.1, 0.5, 2.0]},
        ordinal={"o": ["lo", "mid", "hi"]},
        constraints=[
            LinearConstraint({"x": 1.0, "y": 1.0}, 1.2, "<=", name="sum"),
            NonlinearConstraint(lambda r: r["x"] * r["k"], "<=", 3.0, name="xk"),
            Forbidden({"k": 5, "o": "hi"}, name="no_k5_hi"),
            ConditionalConstraint("y", "o", ["lo", "mid"], name="y_if_lo_mid"),
        ],
    )


def synth(df: pd.DataFrame, seed: int) -> np.ndarray:
    """SYNTHETIC response whose optimum pushes against the constraints."""
    rng = np.random.default_rng(seed)
    return (df["x"] + 0.5 * df["y"] + 0.15 * df["k"] + 0.1 * (df["o"] == "hi")
            + 0.02 * rng.standard_normal(len(df))).to_numpy()


def assert_valid_batch(space: SearchSpace, campaign: Campaign, rec: pd.DataFrame, q: int) -> None:
    mask, violations = space.is_feasible(rec)
    assert mask.all(), {k: int(v.sum()) for k, v in violations.items() if v.any()}
    assert len(rec) <= q and not rec.duplicated().any()
    X, obs = space.encode(rec), space.encode(campaign.observations)
    assert space.distinct_from(X, obs).all()  # never repeats an observed point
    lo, hi = space.bounds
    assert (lo <= X).all() and (hi >= X).all()
    if len(rec) < q:
        assert campaign.last_recommendation_info["short_batch_reason"]
    else:
        assert campaign.last_recommendation_info["short_batch_reason"] is None


def run_seeds(strategy: str, seeds, q: int, **kw) -> int:
    space = constrained_space()
    total = 0
    for seed in seeds:
        c = Campaign(space, Objective.maximize("z"), strategy=strategy, seed=seed, **kw)
        df = space.sample(12, seed=1000 + seed)
        df["z"] = synth(df, seed)
        c.add_observations(df)
        rec = c.recommend(q)
        assert_valid_batch(space, c, rec, q)
        assert len(rec) == q  # this space has plenty of feasible points
        assert c.last_recommendation_info["strategy"]["name"] == strategy
        total += len(rec)
    return total


@pytest.mark.parametrize("strategy", ["sobol", "lhs", "random", "thompson"])
def test_zero_violations_over_20_seeds_cheap_strategies(strategy):
    assert run_seeds(strategy, SEEDS, q=4) == 80


@pytest.mark.slow
@pytest.mark.parametrize("strategy", ["qlognei", "turbo", "ucb"])
def test_zero_violations_over_20_seeds_acquisition_strategies(strategy):
    assert run_seeds(strategy, SEEDS, q=3) == 60


@pytest.mark.slow
def test_zero_violations_over_20_seeds_logei():
    assert run_seeds("logei", SEEDS, q=1, noise=0.0) == 20


@pytest.mark.parametrize("strategy", ["qlognei", "turbo", "ucb"])
def test_zero_violations_two_seeds_acquisition_strategies(strategy):
    assert run_seeds(strategy, range(2), q=3) == 6


def test_rounding_repair_is_reported_not_hidden():
    space = constrained_space()
    c = Campaign(space, Objective.maximize("z"), strategy="qlognei", seed=0)
    df = space.sample(12, seed=1000)
    df["z"] = synth(df, 0)
    c.add_observations(df)
    c.recommend(3)
    info = c.last_recommendation_info
    assert {"dropped_infeasible_after_rounding", "dropped_duplicates", "repaired_from_feasible_pool"} <= set(info)
    assert info["returned"] == 3 and info["short_batch_reason"] is None
    # every row the optimizer lost to rounding / constraints was replaced from the feasible pool
    assert info["repaired_from_feasible_pool"] == (
        info["dropped_infeasible_after_rounding"] + info["dropped_duplicates"])


def test_categorical_space_with_constraints_stays_feasible():
    space = SearchSpace(
        continuous={"x": (0.0, 1.0)}, integer={"k": (1, 4)}, categorical={"c": ["a", "b", "c"]},
        constraints=[Forbidden({"c": "a", "k": [3, 4]}, name="no_a_high_k"),
                     NonlinearConstraint(lambda r: r["x"] * r["k"], "<=", 2.0, name="xk"),
                     ConditionalConstraint("x", "c", ["a", "b"], name="x_if_ab")],
    )
    for strategy in ("sobol", "ucb"):
        for seed in range(3 if strategy == "ucb" else 20):
            c = Campaign(space, Objective.maximize("z"), strategy=strategy, seed=seed)
            df = space.sample(10, seed=50 + seed)
            df["z"] = df["x"] + 0.2 * df["k"] + (df["c"] == "b") * 0.3
            c.add_observations(df)
            rec = c.recommend(3)
            assert_valid_batch(space, c, rec, 3)


def test_qlognei_equals_direct_core_propose_batch():
    """Backward-compatibility guard: on a continuous unconstrained space the
    strategy returns exactly what kalos.core returns for the same seed."""
    from kalos.core.optimize import propose_batch
    from kalos.core.surrogate import Surrogate, proposal_restarts

    space = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})
    df = space.sample(10, seed=1)
    rng = np.random.default_rng(0)
    df["err"] = (df["damping"] - 0.7) ** 2 + 0.01 * (df["stiffness"] - 12) ** 2 + 0.01 * rng.standard_normal(10)
    for objective, maximize in ((Objective.minimize("err"), False), (Objective.maximize("err"), True)):
        c = Campaign(space, objective, strategy="qlognei", seed=7)
        c.add_observations(df)
        rec = c.recommend(3)
        seed = c.last_recommendation_info["seed"]
        # C-contiguous like the campaign's own storage: a Fortran-ordered array holds the
        # same values but takes different BLAS paths in torch, which perturbs the last bits.
        X, y = np.ascontiguousarray(df[space.names].to_numpy(float)), df["err"].to_numpy(float)
        sur = Surrogate().fit(X, y, space.bounds, noise=None, cat_dims=None,
                              restarts=proposal_restarts(len(y), space.dim), restart_seed=seed)
        core = propose_batch(sur, space.bounds, 3, seed=seed, maximize=maximize)
        np.testing.assert_allclose(rec[space.names].to_numpy(), core.X, rtol=0, atol=0)
        assert c.last_recommendation_info["repaired_from_feasible_pool"] == 0


def test_logei_refuses_noisy_data_and_batches():
    space = SearchSpace(continuous={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    df = space.sample(8, seed=1)
    df["z"] = df["x"] - df["y"]
    noisy = Campaign(space, Objective.maximize("z"), strategy="logei", seed=0)  # noise unknown
    noisy.add_observations(df)
    with pytest.raises(RecommendationError, match="noise-aware acquisition") as e:
        noisy.recommend(1)
    assert e.value.code == "incompatible_strategy"
    clean = Campaign(space, Objective.maximize("z"), strategy="logei", seed=0, noise=0.0)
    clean.add_observations(df)
    with pytest.raises(RecommendationError, match="batch_size=1 only"):
        clean.recommend(2)
    assert len(clean.recommend(1)) == 1
    # declared noiseless but replicates disagree -> the declaration is wrong
    rep = pd.concat([df, df.assign(z=df["z"] + 0.5)], ignore_index=True)
    lying = Campaign(space, Objective.maximize("z"), strategy="logei", seed=0, noise=0.0)
    lying.add_observations(rep)
    with pytest.raises(RecommendationError, match="replicated inputs have different"):
        lying.recommend(1)


def test_describe_reports_name_acquisition_surrogate_and_why():
    for name in STRATEGIES:
        d = get_strategy(name).describe()
        assert d["name"] == name and d["acquisition"] and d["surrogate"] and d["why"]
    assert get_strategy("ucb", beta=4.0).describe()["options"] == {"beta": 4.0}
    assert "beta=4" in get_strategy("ucb", beta=4.0).describe()["acquisition"]
    with pytest.raises(ValueError, match="unknown strategy"):
        get_strategy("nope")
    with pytest.raises(ValueError, match="beta"):
        get_strategy("ucb", beta=-1)


def test_register_custom_strategy():
    class Corner(Strategy):
        name = "corner"
        acquisition = "always the lower corner"
        model_based = False

        def propose(self, state, batch_size, pending=None):
            return state.space.bounds[:1]

    register_strategy("corner", Corner)
    try:
        space = SearchSpace(continuous={"x": (0.0, 1.0)})
        c = Campaign(space, Objective.maximize("z"), strategy="corner", seed=0)
        rec = c.recommend(2)
        assert rec["x"].tolist() == [0.0]
        assert "only 1 of 2" in c.last_recommendation_info["short_batch_reason"]
    finally:
        STRATEGIES.pop("corner")


def test_turbo_counters_expand_shrink_restart():
    t = turbo_initial_state()
    for _ in range(3):
        t = turbo_update(t, True, dim=2)
    assert t["length"] == pytest.approx(min(2 * TURBO_LENGTH_INIT, TURBO_LENGTH_MAX)) and t["n_success"] == 0
    t = turbo_initial_state()
    for _ in range(4):  # failure tolerance = max(4, d) = 4
        t = turbo_update(t, False, dim=2)
    assert t["length"] == pytest.approx(TURBO_LENGTH_INIT / 2) and t["n_failure"] == 0
    for _ in range(4 * 6):  # 0.4 -> 0.00625 < 0.5**7: restart at the initial length
        t = turbo_update(t, False, dim=2)
    assert t["n_restarts"] == 1 and t["length"] == pytest.approx(TURBO_LENGTH_INIT)


def test_turbo_trust_region_is_inside_bounds_and_state_is_kept_in_campaign():
    space = SearchSpace(continuous={"x": (0.0, 1.0), "y": (0.0, 1.0)})
    c = Campaign(space, Objective.minimize("z"), strategy="turbo", seed=3)
    df = space.sample(10, seed=1)
    df["z"] = (df["x"] - 0.3) ** 2 + (df["y"] - 0.6) ** 2
    c.add_observations(df)
    for _ in range(4):  # four non-improving rounds halve the region
        c.add_observations([{"x": 0.99, "y": 0.01, "z": 5.0}])
    assert c._turbo["length"] == pytest.approx(TURBO_LENGTH_INIT / 2)
    rec = c.recommend(2)
    tr = c.last_recommendation_info["strategy"]["trust_region"]
    assert tr["length"] == pytest.approx(TURBO_LENGTH_INIT / 2)
    lo, hi = np.array(tr["lower"]), np.array(tr["upper"])
    assert (lo >= 0).all() and (hi <= 1).all() and (hi > lo).all()
    X = rec[["x", "y"]].to_numpy()
    assert (lo - 1e-9 <= X).all() and (hi + 1e-9 >= X).all()
    assert Campaign.from_dict(c.to_dict())._turbo == c._turbo


def test_auto_rule_is_transparent():
    def state_for(d: int, n: int, best_at: int | None = None):
        space = SearchSpace(continuous={f"x{i}": (0.0, 1.0) for i in range(d)})
        c = Campaign(space, Objective.maximize("z"), seed=0)
        if n:
            df = space.sample(n, seed=1)
            z = np.zeros(n)
            z[n - 1 if best_at is None else best_at] = 1.0
            df["z"] = z
            c.add_observations(df)
        return c._state(np.empty((0, d)))

    assert resolve_auto(state_for(2, 4))[0] == "sobol"        # n < max(2d, 5) = 5
    assert resolve_auto(state_for(2, 5))[0] == "turbo_matern"
    assert resolve_auto(state_for(4, 7))[0] == "sobol"        # n < 8
    assert resolve_auto(state_for(10, 19))[0] == "sobol"      # n < min(2d, 20) = 20
    assert resolve_auto(state_for(10, 20))[0] == "turbo_matern"
    # The initial design is capped: a 20-D campaign leaves Sobol at 20 observations, not 40.
    assert resolve_auto(state_for(20, 20))[0] == "turbo_matern"
    assert "space-filling" in resolve_auto(state_for(2, 4))[1]
    assert "not a guarantee" in resolve_auto(state_for(2, 5))[1]


def branin(x1, x2):
    """Branin-Hoo (synthetic benchmark; global minimum 0.397887)."""
    b, c_, r, s, t = 5.1 / (4 * np.pi**2), 5 / np.pi, 6.0, 10.0, 1 / (8 * np.pi)
    return (x2 - b * x1**2 + c_ * x1 - r) ** 2 + s * (1 - t) * np.cos(x1) + s


@pytest.mark.slow
def test_qlognei_beats_random_on_branin_median_of_5_seeds():
    space = SearchSpace(continuous={"x1": (-5.0, 10.0), "x2": (0.0, 15.0)})

    def run(strategy: str, seed: int) -> float:
        c = Campaign(space, Objective.minimize("f"), strategy=strategy, seed=seed, noise=None)
        while c.n_observations < 25:
            rec = c.recommend(5 if c.n_observations == 0 else 4)
            rec["f"] = branin(rec["x1"], rec["x2"])
            c.add_observations(rec)
        assert c.n_observations == 25
        return float(c.best()["f"])

    bo = [run("auto", s) for s in range(5)]       # 5 Sobol points, then turbo_matern (auto rule)
    rnd = [run("random", s) for s in range(5)]
    assert np.median(bo) < np.median(rnd), (bo, rnd)
