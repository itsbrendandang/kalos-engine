"""Modular surrogate models behind one interface (numpy in, numpy out).

    from kalos.surrogates import get_surrogate, select_surrogate
    model = get_surrogate("gp").fit(X, y, bounds=bounds)
    pred = model.posterior(X_new, coverage=0.9)

See `docs/surrogates.md` for each model's uncertainty semantics and limitations.
Importing this package is light: torch, botorch and scikit-learn load on first use.
"""
from __future__ import annotations

from typing import Any

from kalos.surrogates.base import (
    CapabilityError,
    InvalidInputError,
    Prediction,
    SerializationError,
    SurrogateFitError,
    SurrogateModel,
    regression_metrics,
)
from kalos.surrogates.registry import (
    available_surrogates,
    get_surrogate,
    load_surrogate,
    surrogate_class,
)

_LAZY = {
    "GPSurrogate": "kalos.surrogates.gp",
    "KernelGP": "kalos.surrogates.gp",
    "HeteroscedasticGP": "kalos.surrogates.gp",
    "BayesianLinearSurrogate": "kalos.surrogates.classical",
    "RandomForestSurrogate": "kalos.surrogates.classical",
    "ExtraTreesSurrogate": "kalos.surrogates.classical",
    "GradientBoostingSurrogate": "kalos.surrogates.classical",
    "SelectionReport": "kalos.surrogates.selection",
    "select_surrogate": "kalos.surrogates.selection",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY:
        from importlib import import_module

        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'kalos.surrogates' has no attribute {name!r}")


__all__ = [
    "BayesianLinearSurrogate", "CapabilityError", "ExtraTreesSurrogate", "GPSurrogate",
    "GradientBoostingSurrogate", "HeteroscedasticGP", "InvalidInputError", "KernelGP", "Prediction",
    "RandomForestSurrogate", "SelectionReport", "SerializationError", "SurrogateFitError",
    "SurrogateModel", "available_surrogates", "get_surrogate", "load_surrogate", "regression_metrics",
    "select_surrogate", "surrogate_class",
]
