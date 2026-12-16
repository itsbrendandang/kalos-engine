"""The opt-in `matern_dimscaled` kernel and the strategies that use it."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from kalos.core.surrogate import KERNELS, Surrogate  # noqa: E402
from kalos.optimization import Campaign, Objective, SearchSpace  # noqa: E402
from kalos.optimization.strategies import STRATEGIES  # noqa: E402


def _data(n: int = 16, d: int = 3, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.random((n, d))
    y = np.sin(3.0 * X[:, 0]) + X[:, 1] ** 2
    return X, y, np.vstack([np.zeros(d), np.ones(d)])


def test_default_kernel_is_unchanged_and_matern_is_opt_in():
    X, y, box = _data()
    default = Surrogate().fit(X, y, box)
    assert type(default.model.covar_module).__name__ == "RBFKernel"
    assert default.kernel == "default"
    matern = Surrogate().fit(X, y, box, kernel="matern_dimscaled")
    assert type(matern.model.covar_module).__name__ == "MaternKernel"
    assert float(matern.model.covar_module.nu) == 2.5
    assert matern.kernel == "matern_dimscaled"
    assert KERNELS == ("default", "matern_dimscaled")


def test_explicit_default_kernel_gives_the_same_predictions():
    X, y, box = _data()
    a = Surrogate().fit(X, y, box).posterior(X[:5])
    b = Surrogate().fit(X, y, box, kernel="default").posterior(X[:5])
    np.testing.assert_array_equal(np.asarray(a[0]), np.asarray(b[0]))
    np.testing.assert_array_equal(np.asarray(a[1]), np.asarray(b[1]))


@pytest.mark.parametrize("d", [1, 4, 16])
def test_lengthscale_prior_mode_scales_with_sqrt_d(d: int):
    X, y, box = _data(n=12, d=max(d, 2))
    X, box = X[:, :d], box[:, :d]
    prior = Surrogate().fit(X, y, box, kernel="matern_dimscaled").model.covar_module.lengthscale_prior
    assert float(prior.mode) == pytest.approx(math.exp(math.sqrt(2.0) - 3.0) * math.sqrt(d), rel=1e-6)


def test_unknown_kernel_is_refused():
    X, y, box = _data()
    with pytest.raises(ValueError, match="unknown kernel"):
        Surrogate().fit(X, y, box, kernel="rq")


def test_fixed_noise_and_restarts_work_with_the_matern_kernel():
    X, y, box = _data()
    s = Surrogate().fit(X, y, box, kernel="matern_dimscaled", noise=1e-4, restarts=2, restart_seed=3)
    assert type(s.model.likelihood).__name__ == "FixedNoiseGaussianLikelihood"
    mean = np.asarray(s.posterior(X)[0]).ravel()
    assert np.max(np.abs(mean - y)) < 0.05


def test_mixed_space_keeps_its_own_kernel():
    X, y, box = _data()
    X = X.copy()
    X[:, 2] = np.arange(len(X)) % 3
    box = box.copy()
    box[1, 2] = 2.0
    s = Surrogate().fit(X, y, box, cat_dims=[2], kernel="matern_dimscaled")
    assert s.kernel == "default"


def _campaign(strategy: str, seed: int = 7) -> Campaign:
    c = Campaign(search_space=SearchSpace(continuous={"a": (0.0, 1.0), "b": (0.0, 1.0)}),
                 objective=Objective.minimize("y"), strategy=strategy, seed=seed)
    rng = np.random.default_rng(1)
    d = pd.DataFrame(rng.random((8, 2)), columns=["a", "b"])
    d["y"] = (d.a - 0.3) ** 2 + (d.b - 0.7) ** 2
    c.add_observations(d)
    return c


@pytest.mark.parametrize("strategy", ["qlognei_matern", "turbo_matern"])
def test_matern_strategies_are_registered_seeded_and_labelled(strategy: str):
    assert strategy in STRATEGIES
    first = _campaign(strategy).recommend(batch_size=2)
    again = _campaign(strategy).recommend(batch_size=2)
    pd.testing.assert_frame_equal(first, again)
    c = _campaign(strategy)
    c.recommend(batch_size=1)
    assert "matern_dimscaled" in c.last_recommendation_info["strategy"]["surrogate"]


# --- KALOS_GP_KERNEL: the served default kernel is an opt-in setting -----------------------


def _toy(n: int = 12):
    import numpy as np

    rng = np.random.default_rng(3)
    X = rng.uniform(0, 1, (n, 2))
    y = np.sin(4 * X[:, 0]) + X[:, 1] ** 2
    return X, y, np.array([[0.0, 0.0], [1.0, 1.0]])


def test_gp_kernel_flag_defaults_to_the_previous_kernel(monkeypatch):
    from kalos.config.settings import gp_kernel_setting
    from kalos.core.surrogate import Surrogate

    monkeypatch.delenv("KALOS_GP_KERNEL", raising=False)
    assert gp_kernel_setting() == "default"
    X, y, b = _toy()
    assert Surrogate().fit(X, y, b).kernel == "default"


def test_gp_kernel_flag_switches_fits_that_name_no_kernel(monkeypatch):
    from gpytorch.kernels import MaternKernel

    from kalos.core.surrogate import Surrogate

    monkeypatch.setenv("KALOS_GP_KERNEL", "matern_dimscaled")
    X, y, b = _toy()
    s = Surrogate().fit(X, y, b)
    assert s.kernel == "matern_dimscaled"
    assert isinstance(s.model.covar_module, MaternKernel)
    # A caller that names a kernel is not overridden by the flag.
    assert Surrogate().fit(X, y, b, kernel="default").kernel == "default"


def test_gp_kernel_flag_rejects_unknown_values_and_disables_the_cache(monkeypatch, tmp_path):
    import pytest

    from kalos.analysis.stages.trust import get_surrogate_cache
    from kalos.config.env import ConfigError
    from kalos.config.settings import check_env_settings

    monkeypatch.setenv("KALOS_GP_KERNEL", "rbf-ish")
    with pytest.raises(ConfigError, match="KALOS_GP_KERNEL"):
        check_env_settings()
    monkeypatch.setenv("KALOS_GP_KERNEL", "matern_dimscaled")
    assert get_surrogate_cache(tmp_path) is None
    monkeypatch.setenv("KALOS_GP_KERNEL", "default")
    assert get_surrogate_cache(tmp_path) is not None


# --- KALOS_CONFORMAL_STRICT_SMALL_N ---------------------------------------------------------


def test_min_n_for_alpha_matches_the_conformal_rank():
    from kalos.core.conformal import min_n_for_alpha, q_from_residuals

    assert min_n_for_alpha(0.1) == 9 and min_n_for_alpha(0.2) == 4
    # Unchanged default behaviour below the minimum: the largest residual.
    assert q_from_residuals([0.1, 0.5, 0.2], alpha=0.1) == 0.5


def test_conformal_strict_flag_is_off_by_default_and_validated(monkeypatch):
    import pytest

    from kalos.config.env import ConfigError
    from kalos.config.settings import (
        check_env_settings,
        conformal_strict_small_n_setting,
    )

    monkeypatch.delenv("KALOS_CONFORMAL_STRICT_SMALL_N", raising=False)
    assert conformal_strict_small_n_setting() is False
    monkeypatch.setenv("KALOS_CONFORMAL_STRICT_SMALL_N", "1")
    assert conformal_strict_small_n_setting() is True
    monkeypatch.setenv("KALOS_CONFORMAL_STRICT_SMALL_N", "perhaps")
    with pytest.raises(ConfigError, match="KALOS_CONFORMAL_STRICT_SMALL_N"):
        check_env_settings()
