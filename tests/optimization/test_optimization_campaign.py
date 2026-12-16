"""Campaign: observations, recommendation guarantees, evaluation, serialisation."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from kalos.optimization import (
    Campaign,
    LinearConstraint,
    MultiObjective,
    NonlinearConstraint,
    Objective,
    RecommendationError,
    SearchSpace,
)


@pytest.fixture(autouse=True)
def _fast_acq(monkeypatch):
    # The core's documented small acquisition budget; keeps GP tests quick.
    monkeypatch.setenv("KALOS_FAST_ACQ", "1")


def space2() -> SearchSpace:
    return SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})


def synth(df: pd.DataFrame, seed: int = 0, noise: float = 0.01) -> np.ndarray:
    """SYNTHETIC objective (a smooth bowl + Gaussian noise); not real data."""
    rng = np.random.default_rng(seed)
    return ((df["damping"] - 0.7) ** 2 + 0.01 * (df["stiffness"] - 12.0) ** 2
            + noise * rng.standard_normal(len(df))).to_numpy()


def seeded_campaign(n: int = 8, strategy: str = "auto", seed: int = 42, **kw) -> Campaign:
    s = space2()
    c = Campaign(search_space=s, objective=Objective.minimize("trajectory_error"), strategy=strategy, seed=seed, **kw)
    df = s.sample(n, seed=1)
    df["trajectory_error"] = synth(df)
    c.add_observations(df)
    return c


def test_documented_usage_end_to_end():
    c = seeded_campaign()
    rec = c.recommend(batch_size=4)
    assert list(rec.columns) == ["damping", "stiffness"] and len(rec) == 4
    assert bool(c.search_space.is_feasible(rec).mask.all()) and not rec.duplicated().any()
    info = c.last_recommendation_info
    assert info["strategy"]["name"] == "qlognei" and "validated by the benchmark suite" in info["strategy"]["why"]
    assert info["short_batch_reason"] is None and info["timings"]["total_s"] > 0
    report = c.evaluate()
    assert set(report.metrics) >= {"rmse", "spearman", "coverage_90", "mean_interval_width_90", "nlpd"}
    assert report.reliability["state"] in {"reliable", "exploratory", "insufficient_evidence", "refused"}
    assert isinstance(report.reliability["reasons"], list) and "metrics" in report.reliability
    assert report.n_observations == 8 and report.n_failed == 0
    assert report.best["trajectory_error"] == c.observations["trajectory_error"].min()
    json.dumps(report.to_dict())


def test_accepts_list_of_dicts_and_keeps_replicates():
    c = Campaign(space2(), Objective.minimize("e"), seed=0)
    rows = [{"damping": 0.5, "stiffness": 5.0, "e": 1.0}, {"damping": 0.5, "stiffness": 5.0, "e": 1.2}]
    assert c.add_observations(rows) == {"added": 2, "failed": 0}
    assert c.n_observations == 2 and len(c.observations) == 2


@pytest.mark.parametrize("n", [0, 1, 2, 3])
def test_tiny_campaigns_use_the_space_filling_design(n):
    c = Campaign(space2(), Objective.minimize("trajectory_error"), seed=3)
    if n:
        df = c.search_space.sample(n, seed=1)
        df["trajectory_error"] = synth(df)
        c.add_observations(df)
    rec = c.recommend(3)
    assert len(rec) == 3 and c.last_recommendation_info["strategy"]["name"] == "sobol"
    assert c.evaluate().reliability["state"] == "insufficient_evidence"
    assert c.evaluate().metrics == {}


def test_model_strategy_with_one_observation_is_refused_not_randomised():
    c = seeded_campaign(n=1, strategy="qlognei")
    with pytest.raises(RecommendationError, match="at least 2 successful") as e:
        c.recommend(2)
    assert e.value.code == "insufficient_data"


def test_failed_evaluations_are_not_objective_values():
    c = seeded_campaign(n=8)
    best_before = c.best()
    bad = [
        {"damping": 0.7, "stiffness": 12.0, "trajectory_error": float("nan")},
        {"damping": 0.71, "stiffness": 12.0, "trajectory_error": None},
        {"damping": 0.72, "stiffness": 12.0, "trajectory_error": -999.0, "failed": True},
    ]
    assert c.add_observations(bad) == {"added": 0, "failed": 3}
    assert c.n_observations == 8 and c.n_failed == 3
    assert c.best() == best_before  # the -999 of a failed run never becomes "best"
    state = c._state(np.empty((0, 2)))
    assert len(state.y_model) == 8 and np.isfinite(state.y_model).all() and len(state.X_failed) == 3
    assert c.observations["trajectory_error"].isna().sum() == 3
    rec = c.recommend(2)
    failed_X = c.observations.loc[c.observations["failed"], ["damping", "stiffness"]].to_numpy()
    assert not any((np.abs(rec.to_numpy() - f) < 1e-9).all(axis=1).any() for f in failed_X)


def test_enough_failures_fit_the_core_feasibility_classifier():
    c = seeded_campaign(n=10, strategy="qlognei")
    fails = c.search_space.sample(6, seed=9)
    fails["trajectory_error"] = np.nan
    c.add_observations(fails)
    rec = c.recommend(2)
    assert len(rec) == 2
    assert any("feasibility classifier fit on 6 failed" in n for n in c.last_recommendation_info["notes"])


def test_inf_and_bad_inputs_are_rejected_with_clear_errors():
    c = Campaign(space2(), Objective.minimize("e"), seed=0)
    with pytest.raises(ValueError, match="infinite values are rejected"):
        c.add_observations([{"damping": 0.5, "stiffness": 5.0, "e": float("inf")}])
    with pytest.raises(ValueError, match="not a number"):
        c.add_observations([{"damping": 0.5, "stiffness": 5.0, "e": "high"}])
    with pytest.raises(ValueError, match="missing objective column"):
        c.add_observations([{"damping": 0.5, "stiffness": 5.0}])
    with pytest.raises(ValueError, match=r"row 0: parameter 'damping': value 9\.0 is outside its bounds"):
        c.add_observations([{"damping": 9.0, "stiffness": 5.0, "e": 1.0}])
    with pytest.raises(ValueError, match="finite"):
        c.add_observations([{"damping": float("nan"), "stiffness": 5.0, "e": 1.0}])
    assert c.n_observations == 0 and c.n_failed == 0  # nothing partially stored
    with pytest.raises(ValueError, match="batch_size"):
        c.recommend(0)
    with pytest.raises(ValueError, match="unknown strategy"):
        Campaign(space2(), Objective.minimize("e"), strategy="magic")
    with pytest.raises(ValueError, match="also parameter names"):
        Campaign(space2(), Objective.minimize("damping"))
    with pytest.raises(ValueError, match="noise"):
        Campaign(space2(), Objective.minimize("e"), noise=-1.0)


def test_log_transform_rejects_non_positive_objective():
    c = Campaign(space2(), Objective.minimize("e", transform="log"), seed=0)
    with pytest.raises(ValueError, match="non-positive"):
        c.add_observations([{"damping": 0.5, "stiffness": 5.0, "e": 0.0}])


def test_constant_objective_is_handled_honestly():
    s = space2()
    c = Campaign(s, Objective.minimize("e"), strategy="qlognei", seed=5)
    df = s.sample(8, seed=1)
    df["e"] = 1.0
    c.add_observations(df)
    try:
        rec = c.recommend(2)
    except RecommendationError as exc:  # an explicit refusal is acceptable
        assert exc.reason
    else:
        assert bool(s.is_feasible(rec).mask.all()) and len(rec) <= 2
    assert c.evaluate().reliability["state"] != "reliable"


def test_duplicate_inputs_are_replicates_and_grouped_in_cv():
    s = space2()
    c = Campaign(s, Objective.minimize("trajectory_error"), strategy="qlognei", seed=2)
    df = pd.concat([s.sample(6, seed=1)] * 2, ignore_index=True)
    df["trajectory_error"] = synth(df, noise=0.05)
    c.add_observations(df)
    rec = c.recommend(2)
    assert len(rec) == 2 and bool(s.is_feasible(rec).mask.all())
    rep = c.evaluate()
    assert rep.metrics["n"] == 12 and rep.metrics["n_groups"] == 6


def test_same_seed_same_recommendation_different_seed_differs():
    for strategy in ("sobol", "qlognei"):
        a = seeded_campaign(strategy=strategy, seed=11).recommend(3)
        b = seeded_campaign(strategy=strategy, seed=11).recommend(3)
        other = seeded_campaign(strategy=strategy, seed=12).recommend(3)
        pd.testing.assert_frame_equal(a, b)
        assert not np.allclose(a.to_numpy(), other.to_numpy())


def test_pending_points_are_not_reproposed():
    c = seeded_campaign(strategy="qlognei", seed=4)
    first = c.recommend(2)
    second = c.recommend(2, pending=first)
    lo, hi = c.search_space.bounds
    for p in first.to_numpy():
        assert (np.abs((second.to_numpy() - p) / (hi - lo)).max(axis=1) > 1e-6).all()
    # exhaustible discrete space: 6 points, 2 observed, 2 pending -> exactly the 2 remaining
    s = SearchSpace(integer={"k": (1, 3)}, ordinal={"o": ["lo", "hi"]})
    d = Campaign(s, Objective.maximize("z"), strategy="sobol", seed=0)
    d.add_observations([{"k": 1, "o": "lo", "z": 0.0}, {"k": 2, "o": "hi", "z": 1.0}])
    pending = [{"k": 3, "o": "lo"}, {"k": 3, "o": "hi"}]
    rec = d.recommend(4, pending=pending)
    assert sorted(map(tuple, rec.to_numpy().tolist())) == [(1, "hi"), (2, "lo")]
    assert "only 2 of 4" in d.last_recommendation_info["short_batch_reason"]
    assert "No infeasible or random point was added" in d.last_recommendation_info["short_batch_reason"]


def test_serialization_roundtrip_reproduces_next_recommendation(tmp_path):
    con = NonlinearConstraint(lambda r: r["damping"] * r["stiffness"], "<=", 30.0, name="power")
    s = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)},
                    constraints=[LinearConstraint({"damping": 5.0, "stiffness": 1.0}, 25.0, "<=", name="budget"), con])
    c = Campaign(s, Objective.minimize("trajectory_error"), strategy="qlognei", seed=42)
    df = s.sample(8, seed=1)
    df["trajectory_error"] = synth(df)
    df.loc[7, "trajectory_error"] = np.nan  # one failed evaluation survives the round trip
    c.add_observations(df)
    path = tmp_path / "campaign.json"
    c.save(path)
    payload = json.loads(path.read_text())
    assert payload["schema_version"] == 1 and payload["observations"]["Y"][7] == [None]
    with pytest.raises(ValueError, match="callables="):
        Campaign.load(path)
    c2 = Campaign.load(path, callables={"power": con.fn})
    assert c2.to_dict() == c.to_dict()
    assert c2.n_observations == 7 and c2.n_failed == 1
    rec, rec2 = c.recommend(3), c2.recommend(3)
    pd.testing.assert_frame_equal(rec, rec2)
    assert bool(s.is_feasible(rec).mask.all())
    with pytest.raises(ValueError, match="schema_version"):
        Campaign.from_dict({**c.to_dict(), "schema_version": 99})


def test_large_categorical_space_recommendation():
    levels = [f"L{i}" for i in range(50)]
    s = SearchSpace(continuous={"x": (0.0, 1.0)}, categorical={"c": levels})
    c = Campaign(s, Objective.maximize("z"), strategy="thompson", seed=6)
    df = s.sample(12, seed=2)
    df["z"] = df["x"] + (df["c"] == "L3") * 0.5
    c.add_observations(df)
    rec = c.recommend(3)
    assert len(rec) == 3 and set(rec["c"]) <= set(levels) and bool(s.is_feasible(rec).mask.all())
    assert Campaign(s, Objective.maximize("z"), seed=6).recommend(8)["c"].isin(levels).all()


def test_surrogate_fit_failure_raises_typed_error_not_random_fallback(monkeypatch):
    from kalos.core import surrogate as core_surrogate

    def boom(self, *a, **k):
        raise core_surrogate.FitError("planted fit failure")

    monkeypatch.setattr(core_surrogate.Surrogate, "fit", boom)
    c = seeded_campaign(strategy="qlognei")
    with pytest.raises(RecommendationError, match="planted fit failure") as e:
        c.recommend(2)
    assert e.value.code == "surrogate_fit_failed" and "random" in e.value.reason
    rep = c.evaluate()
    assert rep.reliability["state"] == "refused" and rep.metrics == {}
    assert rep.reliability["reasons"][0]["code"] == "surrogate_fit_failed"


def mo_data(s: SearchSpace, n: int) -> pd.DataFrame:
    """SYNTHETIC two-objective trade-off."""
    df = s.sample(n, seed=1)
    df["strength"] = df["a"] + 0.2 * df["b"]
    df["cost"] = df["a"] ** 2 + df["b"]
    return df


@pytest.mark.slow
def test_multiobjective_pareto_campaign_routes_to_qlognehvi():
    s = SearchSpace(continuous={"a": (0.0, 1.0), "b": (0.0, 1.0)})
    mo = MultiObjective([Objective.maximize("strength"), Objective.minimize("cost")])
    c = Campaign(s, mo, seed=1)
    assert c.recommend(2).shape == (2, 2) and c.last_recommendation_info["strategy"]["name"] == "sobol"
    c.add_observations(mo_data(s, 8))
    rec = c.recommend(2)
    assert c.last_recommendation_info["strategy"]["name"] == "qlognehvi"
    assert 1 <= len(rec) <= 2 and bool(s.is_feasible(rec).mask.all())
    front = c.best()
    assert isinstance(front, pd.DataFrame) and 1 <= len(front) <= 8
    rep = c.evaluate()
    assert set(rep.metrics) == {"strength", "cost", "hypervolume"} and rep.metrics["hypervolume"]["value"] > 0
    assert Campaign.from_dict(c.to_dict()).to_dict() == c.to_dict()
    bad = Campaign(s, mo, strategy="ucb", seed=1)
    bad.add_observations(mo_data(s, 8))
    with pytest.raises(RecommendationError, match="single-objective"):
        bad.recommend(1)


def test_multiobjective_scalarised_campaign_uses_single_objective_path():
    s = SearchSpace(continuous={"a": (0.0, 1.0), "b": (0.0, 1.0)})
    mo = MultiObjective([Objective.maximize("strength"), Objective.minimize("cost")], weights=[1, 1])
    c = Campaign(s, mo, strategy="thompson", seed=1)
    c.add_observations(mo_data(s, 8))
    rec = c.recommend(2)
    assert len(rec) == 2 and c.last_recommendation_info["strategy"]["name"] == "thompson"
    assert set(c.best()) == {"a", "b", "strength", "cost"}
