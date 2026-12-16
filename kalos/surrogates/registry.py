"""Name -> surrogate factory.

Each entry is `(module, class name, default kwargs)`; classes are imported on first use
so `import kalos.surrogates` does not pull in torch or scikit-learn.
"""
from __future__ import annotations

from importlib import import_module
from typing import Any

from kalos.surrogates.base import InvalidInputError, SerializationError, SurrogateModel

_GP = "kalos.surrogates.gp"
_CL = "kalos.surrogates.classical"

_REGISTRY: dict[str, tuple[str, str, dict[str, Any]]] = {
    "gp": (_GP, "GPSurrogate", {}),
    "kernel_gp": (_GP, "KernelGP", {}),
    "gp_matern52": (_GP, "KernelGP", {"kernel": "matern52"}),
    "gp_matern32": (_GP, "KernelGP", {"kernel": "matern32"}),
    "gp_rbf": (_GP, "KernelGP", {"kernel": "rbf"}),
    "gp_rq": (_GP, "KernelGP", {"kernel": "rq"}),
    "gp_additive": (_GP, "KernelGP", {"kernel": "additive"}),
    "gp_warped": (_GP, "KernelGP", {"kernel": "matern52", "warp": True}),
    "heteroscedastic_gp": (_GP, "HeteroscedasticGP", {}),
    "bayesian_linear": (_CL, "BayesianLinearSurrogate", {}),
    "bayesian_quadratic": (_CL, "BayesianLinearSurrogate", {"quadratic": True}),
    "random_forest": (_CL, "RandomForestSurrogate", {}),
    "extra_trees": (_CL, "ExtraTreesSurrogate", {}),
    "gradient_boosting": (_CL, "GradientBoostingSurrogate", {}),
}

#: Documented but NOT implemented; `get_surrogate` refuses these by name.
NOT_IMPLEMENTED: dict[str, str] = {
    "multitask_gp": "multi-task GP (BoTorch MultiTaskGP with a task-index column) is not implemented",
    "sparse_gp": "sparse variational GP is not implemented (exact GPs cover the n <= ~2000 regime here)",
    "deep_ensemble": "deep ensembles are not implemented",
}


def available_surrogates() -> list[str]:
    """Registered names, in registration order."""
    return list(_REGISTRY)


def surrogate_class(name: str) -> type[SurrogateModel]:
    """The class behind a registered name (imports its module)."""
    if name in NOT_IMPLEMENTED:
        raise NotImplementedError(NOT_IMPLEMENTED[name])
    if name not in _REGISTRY:
        raise InvalidInputError(f"unknown surrogate {name!r}; available: {available_surrogates()}")
    module, cls_name, _ = _REGISTRY[name]
    cls: type[SurrogateModel] = getattr(import_module(module), cls_name)
    return cls


def get_surrogate(name: str, **kwargs: Any) -> SurrogateModel:
    """Instantiate a registered surrogate; `kwargs` override the entry's defaults."""
    cls = surrogate_class(name)
    return cls(**{**_REGISTRY[name][2], **kwargs})


def load_surrogate(payload: dict[str, Any]) -> SurrogateModel:
    """Rebuild any serialized surrogate, dispatching on `payload["model"]`."""
    try:
        name = payload["model"]
    except (KeyError, TypeError) as exc:
        raise SerializationError("payload has no 'model' field") from exc
    for key, (_, _, defaults) in _REGISTRY.items():
        if not defaults and surrogate_class(key).name == name:
            return surrogate_class(key).load(payload)
    raise SerializationError(f"payload names an unknown surrogate {name!r}")


__all__ = ["NOT_IMPLEMENTED", "available_surrogates", "get_surrogate", "load_surrogate", "surrogate_class"]
