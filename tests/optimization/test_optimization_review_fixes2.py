"""Campaign validation must refit the strategy's surrogate on each training split."""
import pytest

from kalos.optimization import Campaign, MultiObjective, Objective, SearchSpace

pytest.importorskip("torch")

from kalos.core.multiobjective import MultiObjectiveSurrogate  # noqa: E402
from kalos.core.surrogate import Surrogate  # noqa: E402


def _campaign(strategy, *, mixed=False, pareto=False):
    space = SearchSpace(continuous={"x": (0., 1.)}, categorical={"kind": ["a", "b"]} if mixed else {})
    objective = Objective.minimize("y")
    if pareto:
        objective = MultiObjective([objective, Objective.maximize("z")])
    campaign = Campaign(space, objective, strategy=strategy, noise=0.001, seed=7)
    rows = [{"x": i / 5, "y": (i / 5 - 0.3)**2} for i in range(5)]
    for i, row in enumerate(rows):
        if mixed:
            row["kind"] = "ab"[i % 2]
        if pareto:
            row["z"] = row["x"]**2
    campaign.add_observations(rows)
    return campaign


@pytest.mark.parametrize(("strategy", "kernel", "kernel_class", "starts"), [
    ("qlognei_matern", "matern_dimscaled", "MaternKernel", 3),
    ("auto", "matern_dimscaled", "MaternKernel", 3),
    ("turbo_matern_fit1", "matern_dimscaled", "MaternKernel", 1),
    ("qlognei", "default", "RBFKernel", 3),
])
def test_cv_reuses_full_campaign_fit_settings(monkeypatch, strategy, kernel, kernel_class, starts):
    monkeypatch.setenv("KALOS_GP_KERNEL", "matern_dimscaled" if kernel == "default" else "default")
    monkeypatch.setenv("KALOS_FAST_ACQ", "1")
    campaign = _campaign(strategy)
    fit = Surrogate.fit
    calls = []

    def record(self, *args, **kwargs):
        result = fit(self, *args, **kwargs)
        calls.append((type(self.model.covar_module).__name__, kwargs.get("restarts", 1),
                      kwargs.get("restart_seed", 0), kwargs["noise"]))
        return result

    monkeypatch.setattr(Surrogate, "fit", record)
    campaign.recommend(pending=[{"x": 0.91}])
    info = campaign.last_recommendation_info
    report = campaign.evaluate()
    assert calls == [(kernel_class, starts, info["seed"], campaign.noise)] * 6
    for details in (info["strategy"], report.cv):
        assert details["kernel"] == kernel
        assert details["kernel_class"] == kernel_class
        assert details["restarts"] == starts
    assert report.metrics["n_groups"] == 5


@pytest.mark.parametrize("strategy", ["auto", "qlognei_matern"])
def test_mixed_metadata_describes_fitted_kernel(monkeypatch, strategy):
    monkeypatch.setenv("KALOS_FAST_ACQ", "1")
    campaign = _campaign(strategy, mixed=True)
    campaign.recommend()
    info = campaign.last_recommendation_info["strategy"]
    assert "matern" not in (info["surrogate"] + info["why"]).lower()
    assert "MixedSingleTaskGP" in info["surrogate"]
    for details in (info, campaign.evaluate().cv):
        assert details["kernel"] == "default"
        assert details["kernel_class"] == "AdditiveKernel"
        assert details["restarts"] == 3


def test_evaluation_resolves_current_strategy_without_stale_recommendation():
    campaign = _campaign("auto")
    before = campaign.evaluate()
    assert before.cv["kernel"] == "matern_dimscaled"
    campaign.strategy = "sobol"
    campaign.recommend()
    assert "kernel" not in campaign.last_recommendation_info["strategy"]
    assert campaign.evaluate().cv["restarts"] == 1


def test_pareto_cv_fits_the_same_model_list(monkeypatch):
    campaign = _campaign("auto", pareto=True)
    fit = MultiObjectiveSurrogate.fit
    calls = []

    def record(self, X, Y, *args, **kwargs):
        calls.append((len(X), kwargs["maximize"], kwargs["restarts"], kwargs["restart_seed"]))
        return fit(self, X, Y, *args, **kwargs)

    monkeypatch.setattr(MultiObjectiveSurrogate, "fit", record)
    campaign.recommend()
    info = campaign.last_recommendation_info
    report = campaign.evaluate()
    assert calls == [(n, [False, True], 3, info["seed"]) for n in [5, 4, 4, 4, 4, 4]]
    assert report.cv["kernel_class"] == info["strategy"]["kernel_class"] == "RBFKernel"
    assert report.cv["restarts"] == 3
    assert report.metrics["y"]["n"] == report.metrics["z"]["n"] == 5


def test_registered_strategy_uses_its_fit_options_for_recommendation_and_cv(monkeypatch):
    from kalos.optimization.strategies import STRATEGIES, ThompsonStrategy

    class SingleStartThompson(ThompsonStrategy):
        name = "single_start_thompson"
        kernel = "matern_dimscaled"
        fit_restarts = 1

    monkeypatch.setitem(STRATEGIES, SingleStartThompson.name, SingleStartThompson)
    campaign = _campaign(SingleStartThompson.name)
    campaign.strategy_options["pool"] = 12
    campaign.recommend()
    for details in (campaign.last_recommendation_info["strategy"], campaign.evaluate().cv):
        assert details["kernel"] == "matern_dimscaled"
        assert details["restarts"] == 1


def test_cv_resolves_restart_limit_once_on_all_observations(monkeypatch):
    from kalos.core import surrogate

    calls = []

    def restart_limit(n, d):
        calls.append((n, d))
        return 1 if n > 4 else 3

    monkeypatch.setattr(surrogate, "proposal_restarts", restart_limit)
    report = _campaign("auto").evaluate()
    assert calls == [(5, 1)]
    assert report.cv["restarts"] == 1
