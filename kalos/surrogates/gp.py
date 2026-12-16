"""Gaussian-process surrogates (BoTorch, float64, CPU).

* `GPSurrogate` wraps `kalos.core.surrogate.Surrogate`, the production GP path
  (BoTorch `SingleTaskGP`, or `MixedSingleTaskGP` when `cat_dims` is given).
* `KernelGP` is a `SingleTaskGP` with a selectable kernel and optional input warping.
* `HeteroscedasticGP` is a two-stage plug-in model for input-dependent noise.

All three return the predictive standard deviation (latent + observation noise) from
`predict`, and the latent one from `latent`. torch/botorch are imported inside
functions so importing this module stays cheap.
"""
from __future__ import annotations

import contextlib
import math
from typing import Any, ClassVar

import numpy as np

from kalos.surrogates.base import (
    CapabilityError,
    InvalidInputError,
    SerializationError,
    SurrogateFitError,
    SurrogateModel,
)

KERNELS: tuple[str, ...] = ("matern52", "matern32", "rbf", "rq", "additive")
_PREDICT_JITTERS: tuple[float | None, ...] = (None, 1e-8, 1e-6, 1e-4)
#: E[log chi^2_1] = -(euler_gamma + log 2); added back when smoothing log squared residuals.
_LOG_CHI2_BIAS = 1.2703628454614782

_GP_CAVEAT = (
    "Gaussian-process predictive interval (latent uncertainty plus fitted or supplied "
    "observation noise) under a Gaussian likelihood with point-estimated (MAP) "
    "hyperparameters; hyperparameter uncertainty is ignored, so intervals tend to be too "
    "narrow on small data. Nominal level only: coverage is not measured here."
)


def _state_to_json(model: Any) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in model.state_dict().items():
        t = value.detach().cpu()
        # Constraint bounds can be +/-inf, which JSON cannot carry: write those as strings.
        data = [v if not isinstance(v, float) or math.isfinite(v) else repr(v) for v in t.reshape(-1).tolist()]
        out[key] = {"shape": list(t.shape), "dtype": str(t.dtype).replace("torch.", ""), "data": data}
    return out


def _load_state(model: Any, state: dict[str, Any]) -> None:
    import torch

    try:
        tensors = {
            k: torch.tensor(
                [float(x) if isinstance(x, str) else x for x in v["data"]], dtype=getattr(torch, v["dtype"])
            ).reshape(v["shape"])
            for k, v in state.items()
        }
        model.load_state_dict(tensors, strict=True)
    except (KeyError, RuntimeError, AttributeError, TypeError, ValueError) as exc:
        raise SerializationError(f"stored GP hyperparameters do not match the rebuilt model: {exc}") from exc


def _gp_posterior(model: Any, X: np.ndarray, *, observation_noise: bool, full_cov: bool) -> tuple[np.ndarray, np.ndarray]:
    """Posterior mean and variance (or full covariance) in target units.

    Retries a failed Cholesky with escalating diagonal jitter (1e-8, 1e-6, 1e-4 in
    standardized units) and raises `SurrogateFitError` if every rung fails.
    """
    import linear_operator
    import torch
    from gpytorch.utils.errors import NotPSDError

    Xt = torch.as_tensor(X, dtype=torch.double)
    model.eval()
    last: Exception | None = None
    for jitter in _PREDICT_JITTERS:
        try:
            with contextlib.ExitStack() as stack:
                stack.enter_context(torch.no_grad())
                if jitter is not None:
                    stack.enter_context(
                        linear_operator.settings.cholesky_jitter(float_value=jitter, double_value=jitter)
                    )
                post = model.posterior(Xt, observation_noise=observation_noise)
                mean = post.mean.squeeze(-1).cpu().numpy()
                if full_cov:
                    second = post.distribution.covariance_matrix.cpu().numpy()
                else:
                    second = post.variance.squeeze(-1).cpu().numpy()
            return np.asarray(mean, float), np.asarray(second, float)
        except (torch.linalg.LinAlgError, NotPSDError) as exc:
            last = exc
            model.train()
            model.eval()  # drop the cached (failed) prediction strategy
    raise SurrogateFitError(
        "the GP posterior could not be computed: the kernel matrix is not positive definite "
        "even with a diagonal jitter of 1e-4 (near-duplicate rows with conflicting targets?)"
    ) from last


class _TorchGP(SurrogateModel):
    """Shared predict/sample/serialize logic for models holding one BoTorch GP."""

    supports_known_noise: ClassVar[bool] = True
    supports_sampling: ClassVar[bool] = True
    uncertainty_kind = "posterior"
    caveat: ClassVar[str] = _GP_CAVEAT

    def __init__(self) -> None:
        super().__init__()
        self._model: Any = None

    def _gp(self) -> Any:
        if self._model is None:
            raise SurrogateFitError(f"{type(self).__name__} is not fitted; call fit(X, y) first")
        return self._model

    def _check_domain(self, X: np.ndarray) -> None:
        return None

    def _predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self._check_domain(X)
        mean, var = _gp_posterior(self._gp(), X, observation_noise=True, full_cov=False)
        return mean, np.sqrt(np.maximum(var, 0.0))

    def latent(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """`(mean, std)` of the LATENT function (no observation noise). This is the
        uncertainty an acquisition function reasons about; it cannot be checked against
        a noisy held-out measurement."""
        from kalos.surrogates.base import as_matrix

        Xtr, _, _ = self._require_fit()
        Xa = as_matrix(X, d=Xtr.shape[1])
        self._check_domain(Xa)
        mean, var = _gp_posterior(self._gp(), Xa, observation_noise=False, full_cov=False)
        return mean, np.sqrt(np.maximum(var, 0.0))

    def _sample(self, X: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        """Draw from the joint latent posterior `N(mean, cov)` via a symmetric
        eigen-factor (negative eigenvalues from round-off are clipped to zero)."""
        self._check_domain(X)
        mean, cov = _gp_posterior(self._gp(), X, observation_noise=False, full_cov=True)
        w, v = np.linalg.eigh(0.5 * (cov + cov.T))
        factor = v * np.sqrt(np.clip(w, 0.0, None))
        return mean + rng.standard_normal((n_samples, X.shape[0])) @ factor.T

    def _state(self) -> dict[str, Any]:
        return {"state_dict": _state_to_json(self._gp())}


class GPSurrogate(_TorchGP):
    """The production Kalos GP (`kalos.core.surrogate.Surrogate`), behind the interface.

    Continuous inputs: BoTorch `SingleTaskGP` with its 0.18 defaults (ARD RBF kernel,
    `LogNormal(sqrt(2) + log(d)/2, sqrt(3))` lengthscale prior, no output scale,
    `LogNormal(-4, 1)` noise prior with a 1e-4 floor in standardized units), inputs
    normalized to `bounds`, target standardized. With `cat_dims`: `MixedSingleTaskGP`
    (categorical kernel on the coded columns). A known `noise` variance fixes the
    likelihood noise; at new points BoTorch then adds the MEAN training noise.

    `load` refits through the production path to rebuild the exact module structure,
    then overwrites every parameter with the stored values (so it costs one fit).
    """

    name: ClassVar[str] = "gp"
    supports_categorical: ClassVar[bool] = True
    complexity: ClassVar[int] = 30

    def __init__(self, restarts: int = 1, restart_seed: int = 0) -> None:
        super().__init__()
        self.restarts = int(restarts)
        self.restart_seed = int(restart_seed)
        self._core: Any = None

    def _config(self) -> dict[str, Any]:
        return {"restarts": self.restarts, "restart_seed": self.restart_seed}

    def _fit(self) -> None:
        from kalos.core.surrogate import FitError, Surrogate

        X, y, box = self._require_fit()
        core = Surrogate()
        try:
            core.fit(
                X, y, box, noise=self._noise, cat_dims=self._cat_dims or None,
                restarts=self.restarts, restart_seed=self.restart_seed,
            )
        except FitError as exc:
            raise SurrogateFitError(str(exc)) from exc
        self._core, self._model = core, core.model
        self.fit_info.update(core.fit_diagnostics)

    @property
    def core(self) -> Any:
        """The underlying `kalos.core.surrogate.Surrogate` (for the acquisition code)."""
        self._gp()
        return self._core

    def _restore(self, state: dict[str, Any]) -> None:
        self._fit()
        _load_state(self._gp(), state["state_dict"])


class KernelGP(_TorchGP):
    """BoTorch `SingleTaskGP` with a selectable ARD kernel.

    Kernels (all on inputs normalized to `bounds`, target standardized, float64):

    * `"matern52"`, `"matern32"`, `"rbf"`: one ARD kernel, no output scale.
    * `"rq"`: ARD rational quadratic, free `alpha`.
    * `"additive"`: `sum_j s_j * Matern52(x_j)`, one 1-D kernel and output scale per
      input. It cannot represent interactions between inputs.

    Lengthscale prior: the BoTorch 0.18 dimension-scaled default,
    `LogNormal(loc = sqrt(2) + log(d) / 2, scale = sqrt(3))` with a 0.025 lower bound
    (`d = 1` for each additive component). Noise: inferred with BoTorch's
    `LogNormal(-4, 1)` prior (floor 1e-4, standardized units), or fixed when `noise`
    is given. `warp=True` adds a learned Kumaraswamy input warp per dimension
    (`LogNormal(0, sqrt(0.75))` priors on both concentrations); a warped model refuses
    to predict outside `bounds`, where the warp is undefined.

    Fitting is MAP via `fit_gpytorch_mll` with the core jitter ladder (1e-8, 1e-6, 1e-4).
    Categorical columns are not supported.
    """

    name: ClassVar[str] = "kernel_gp"
    complexity: ClassVar[int] = 35

    def __init__(self, kernel: str = "matern52", warp: bool = False) -> None:
        super().__init__()
        if kernel not in KERNELS:
            raise InvalidInputError(f"unknown kernel {kernel!r}; choose one of {KERNELS}")
        self.kernel = kernel
        self.warp = bool(warp)

    def _config(self) -> dict[str, Any]:
        return {"kernel": self.kernel, "warp": self.warp}

    def _covar(self, d: int) -> Any:
        from gpytorch.constraints import GreaterThan
        from gpytorch.kernels import (
            AdditiveKernel,
            MaternKernel,
            RBFKernel,
            RQKernel,
            ScaleKernel,
        )
        from gpytorch.priors import LogNormalPrior

        def ls_kwargs(dims: int) -> dict[str, Any]:
            prior = LogNormalPrior(loc=math.sqrt(2.0) + 0.5 * math.log(dims), scale=math.sqrt(3.0))
            return {
                "ard_num_dims": dims,
                "lengthscale_prior": prior,
                "lengthscale_constraint": GreaterThan(2.5e-2, transform=None, initial_value=prior.mode),
            }

        if self.kernel == "matern52":
            return MaternKernel(nu=2.5, **ls_kwargs(d))
        if self.kernel == "matern32":
            return MaternKernel(nu=1.5, **ls_kwargs(d))
        if self.kernel == "rbf":
            return RBFKernel(**ls_kwargs(d))
        if self.kernel == "rq":
            return RQKernel(**ls_kwargs(d))
        parts = []
        for j in range(d):
            part = ScaleKernel(MaternKernel(nu=2.5, active_dims=[j], **ls_kwargs(1)))
            part.outputscale = 1.0 / d
            parts.append(part)
        return AdditiveKernel(*parts)

    def _build(self) -> Any:
        import torch
        from botorch.models import SingleTaskGP
        from botorch.models.transforms.input import (
            ChainedInputTransform,
            Normalize,
            Warp,
        )
        from botorch.models.transforms.outcome import Standardize
        from gpytorch.priors import LogNormalPrior

        X, y, box = self._require_fit()
        n, d = X.shape
        Xt = torch.as_tensor(X, dtype=torch.double)
        yt = torch.as_tensor(y, dtype=torch.double).reshape(-1, 1)
        normalize = Normalize(d=d, bounds=torch.as_tensor(box, dtype=torch.double))
        transform: Any = normalize
        if self.warp:
            warp = Warp(
                d=d, indices=list(range(d)),
                concentration1_prior=LogNormalPrior(0.0, math.sqrt(0.75)),
                concentration0_prior=LogNormalPrior(0.0, math.sqrt(0.75)),
            )
            transform = ChainedInputTransform(normalize=normalize, warp=warp)
        kwargs: dict[str, Any] = {
            "covar_module": self._covar(d), "input_transform": transform,
            "outcome_transform": Standardize(m=1),
        }
        if self._noise is not None:
            yvar = np.broadcast_to(np.asarray(self._noise, float), (n,)).copy()
            kwargs["train_Yvar"] = torch.as_tensor(yvar, dtype=torch.double).reshape(-1, 1)
        return SingleTaskGP(Xt, yt, **kwargs).to(torch.double)

    def _fit(self) -> None:
        from gpytorch.mlls import ExactMarginalLogLikelihood

        from kalos.core.surrogate import FitError, _fit_mll_with_retry

        model = self._build()
        try:
            diag = _fit_mll_with_retry(ExactMarginalLogLikelihood(model.likelihood, model))
        except FitError as exc:
            raise SurrogateFitError(str(exc)) from exc
        self._model = model
        self.fit_info.update(diag)
        self.fit_info.update(kernel=self.kernel, warp=self.warp, fixed_noise=self._noise is not None)

    def _restore(self, state: dict[str, Any]) -> None:
        self._model = self._build()
        _load_state(self._model, state["state_dict"])

    def _check_domain(self, X: np.ndarray) -> None:
        if not self.warp:
            return
        _, _, box = self._require_fit()
        lo, hi = box[0], box[1]
        if np.any(np.less(X, lo)) or np.any(np.greater(X, hi)):
            raise CapabilityError(
                "a warped KernelGP cannot predict outside its fit bounds (the Kumaraswamy "
                "warp is only defined on the unit box); pass wider bounds at fit time or use warp=False"
            )

    def loo_residuals(self) -> np.ndarray:
        """Closed-form leave-one-out residuals `y_i - mu_{-i}(x_i)` in target units,
        at the fitted hyperparameters: `r_i = [K_y^-1 (y - m)]_i / [K_y^-1]_ii`
        (Rasmussen & Williams eq. 5.12). Hyperparameters are NOT refit per fold."""
        import torch

        model = self._gp()
        if self._noise is not None:
            raise CapabilityError("loo_residuals is implemented for inferred-noise models only")
        model.train()
        try:
            with torch.no_grad():
                out = model.likelihood(model(*model.train_inputs))
                k = out.covariance_matrix
                resid = (model.train_targets - out.mean).reshape(-1, 1)
                k_inv = torch.linalg.inv(k)
                loo = (k_inv @ resid).reshape(-1) / torch.diagonal(k_inv)
                scale = float(model.outcome_transform.stdvs.reshape(-1)[0])
        except torch.linalg.LinAlgError as exc:
            raise SurrogateFitError("the kernel matrix is singular; LOO residuals are unavailable") from exc
        finally:
            model.eval()
        return np.asarray(loo.cpu().numpy(), float) * scale


class HeteroscedasticGP(SurrogateModel):
    """Two-stage plug-in GP for input-dependent noise (a "most likely" heteroscedastic GP,
    one iteration).

    1. Fit a homoscedastic `KernelGP` and take its closed-form leave-one-out residuals `r_i`.
    2. Fit a second `KernelGP` to `z_i = log(r_i^2) + 1.2704` (the constant removes
       `E[log chi^2_1]`), giving a smooth log noise variance `g(x)`.
    3. Refit the mean GP with fixed per-point noise `exp(g(x_i))`.

    Predictive variance at `x` is `latent_var(x) + exp(g(x))`. Limitations: the noise
    model is a plug-in point estimate (its own uncertainty is ignored); a single squared
    residual is a very noisy variance estimate, so this needs replicates or dense data
    to help; and when the true noise is constant it only adds variance to the fit.
    Requires at least 4 rows and a non-constant target.
    """

    name: ClassVar[str] = "heteroscedastic_gp"
    supports_sampling: ClassVar[bool] = True
    uncertainty_kind = "posterior"
    complexity: ClassVar[int] = 45
    min_rows: ClassVar[int] = 4
    caveat: ClassVar[str] = (
        "Two-stage heteroscedastic GP: the input-dependent noise is a plug-in estimate from "
        "smoothed log squared leave-one-out residuals and its uncertainty is ignored. "
        "Nominal level only: coverage is not measured here."
    )

    def __init__(self, kernel: str = "matern52") -> None:
        super().__init__()
        if kernel not in KERNELS:
            raise InvalidInputError(f"unknown kernel {kernel!r}; choose one of {KERNELS}")
        self.kernel = kernel
        self._noise_gp: KernelGP | None = None
        self._mean_gp: KernelGP | None = None

    def _config(self) -> dict[str, Any]:
        return {"kernel": self.kernel}

    def _noise_var(self, X: np.ndarray) -> np.ndarray:
        assert self._noise_gp is not None
        g, _ = self._noise_gp.latent(X)
        return np.clip(np.exp(np.clip(g, -700.0, 700.0)), self._floor, None)

    def _fit(self) -> None:
        X, y, box = self._require_fit()
        var_y = float(np.var(y))
        if var_y <= 0.0:
            raise SurrogateFitError(
                "HeteroscedasticGP needs a non-constant target: with zero spread there are no "
                "residuals to model. Use 'gp' instead."
            )
        self._floor = 1e-6 * var_y
        stage1 = KernelGP(self.kernel).fit(X, y, bounds=box)
        r2 = np.maximum(stage1.loo_residuals() ** 2, self._floor)
        self._noise_gp = KernelGP(self.kernel).fit(X, np.log(r2) + _LOG_CHI2_BIAS, bounds=box)
        noise = self._noise_var(X)
        self._mean_gp = KernelGP(self.kernel).fit(X, y, bounds=box, noise=noise)
        self.fit_info.update(
            noise_var_min=float(noise.min()), noise_var_max=float(noise.max()), noise_floor=self._floor
        )

    def _parts(self) -> tuple[KernelGP, KernelGP]:
        if self._noise_gp is None or self._mean_gp is None:
            raise SurrogateFitError("HeteroscedasticGP is not fitted; call fit(X, y) first")
        return self._noise_gp, self._mean_gp

    def _predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _, mean_gp = self._parts()
        mean, latent_std = mean_gp.latent(X)
        return mean, np.sqrt(latent_std**2 + self._noise_var(X))

    def latent(self, X: Any) -> tuple[np.ndarray, np.ndarray]:
        """`(mean, std)` of the latent function (no observation noise)."""
        return self._parts()[1].latent(X)

    def _sample(self, X: np.ndarray, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        return self._parts()[1]._sample(X, n_samples, rng)

    def _state(self) -> dict[str, Any]:
        noise_gp, mean_gp = self._parts()
        return {"noise_gp": noise_gp.serialize(), "mean_gp": mean_gp.serialize(), "floor": self._floor}

    def _restore(self, state: dict[str, Any]) -> None:
        self._floor = float(state["floor"])
        self._noise_gp = KernelGP.load(state["noise_gp"])
        self._mean_gp = KernelGP.load(state["mean_gp"])


__all__ = ["KERNELS", "GPSurrogate", "HeteroscedasticGP", "KernelGP"]
