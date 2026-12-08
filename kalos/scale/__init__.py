"""ScaleBridge v0: physics-informed scale-up prediction for kalos.

Standalone library layer (no portal/CLI integration - see the package's
tests for usage). Three modules:

  - `kalos.scale.features` - physics-informed scale features computed from
    columns a batch sheet actually has (`scale_L`, `agitation_rpm`,
    `airflow_L_per_min`): log volume ratio, a specific-power (P/V) proxy, a
    superficial gas velocity proxy, a van't-Riet-form kLa proxy, and a
    hydrostatic-pressure proxy for the scale-dependent pCO2 driver. Every
    constant is a fittable parameter with a literature-typical default -
    see each function's docstring for the citation.
  - `kalos.scale.transfer` - `ScaleUpTransferModel`: the v0 transfer model,
    a `kalos.core.surrogate.Surrogate` GP over process + physics-scale
    features (feature-engineering over the proven surrogate, not a new
    model class).
  - `kalos.scale.evaluation` - `leave_one_scale_out_report`: honest
    cross-scale evaluation (per-scale + extrapolation-direction breakdown)
    against naive baselines, reusing `kalos.core.evaluation.logo_report`.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .candidates import (
        DEFAULT_FIDELITY_FEATURE,
        DEFAULT_PHYSICS_MEAN_FEATURES,
        MultiFidelitySurrogate,
        PhysicsMeanSurrogate,
        ScaleCandidateModel,
    )
    from .evaluation import leave_one_scale_out_report
    from .features import (
        DEFAULT_GEOMETRY,
        DEFAULT_POWER_NUMBER,
        DEFAULT_VANT_RIET,
        PHYSICS_FEATURE_COLUMNS,
        GeometryAssumptions,
        PowerNumberAssumption,
        VantRietParams,
        compute_scale_features,
        hydrostatic_pressure_proxy,
        kla_proxy,
        log_volume_ratio,
        specific_power_proxy,
        superficial_gas_velocity_proxy,
        tank_geometry_proxy,
    )
    from .transfer import (
        DEFAULT_SCALE_FEATURE_CONFIG,
        ScaleFeatureConfig,
        ScaleUpTransferModel,
        build_feature_matrix,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "DEFAULT_FIDELITY_FEATURE": (".candidates", "DEFAULT_FIDELITY_FEATURE"),
    "DEFAULT_PHYSICS_MEAN_FEATURES": (".candidates", "DEFAULT_PHYSICS_MEAN_FEATURES"),
    "MultiFidelitySurrogate": (".candidates", "MultiFidelitySurrogate"),
    "PhysicsMeanSurrogate": (".candidates", "PhysicsMeanSurrogate"),
    "ScaleCandidateModel": (".candidates", "ScaleCandidateModel"),
    "leave_one_scale_out_report": (".evaluation", "leave_one_scale_out_report"),
    "DEFAULT_GEOMETRY": (".features", "DEFAULT_GEOMETRY"),
    "DEFAULT_POWER_NUMBER": (".features", "DEFAULT_POWER_NUMBER"),
    "DEFAULT_VANT_RIET": (".features", "DEFAULT_VANT_RIET"),
    "PHYSICS_FEATURE_COLUMNS": (".features", "PHYSICS_FEATURE_COLUMNS"),
    "GeometryAssumptions": (".features", "GeometryAssumptions"),
    "PowerNumberAssumption": (".features", "PowerNumberAssumption"),
    "VantRietParams": (".features", "VantRietParams"),
    "compute_scale_features": (".features", "compute_scale_features"),
    "hydrostatic_pressure_proxy": (".features", "hydrostatic_pressure_proxy"),
    "kla_proxy": (".features", "kla_proxy"),
    "log_volume_ratio": (".features", "log_volume_ratio"),
    "specific_power_proxy": (".features", "specific_power_proxy"),
    "superficial_gas_velocity_proxy": (".features", "superficial_gas_velocity_proxy"),
    "tank_geometry_proxy": (".features", "tank_geometry_proxy"),
    "DEFAULT_SCALE_FEATURE_CONFIG": (".transfer", "DEFAULT_SCALE_FEATURE_CONFIG"),
    "ScaleFeatureConfig": (".transfer", "ScaleFeatureConfig"),
    "ScaleUpTransferModel": (".transfer", "ScaleUpTransferModel"),
    "build_feature_matrix": (".transfer", "build_feature_matrix"),
}


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_name, attr_name = target
    from importlib import import_module

    mod = import_module(mod_name, __name__)
    val = getattr(mod, attr_name)
    globals()[name] = val
    return val

__all__ = [
    "DEFAULT_FIDELITY_FEATURE",
    "DEFAULT_GEOMETRY",
    "DEFAULT_PHYSICS_MEAN_FEATURES",
    "DEFAULT_POWER_NUMBER",
    "DEFAULT_SCALE_FEATURE_CONFIG",
    "DEFAULT_VANT_RIET",
    "PHYSICS_FEATURE_COLUMNS",
    "GeometryAssumptions",
    "MultiFidelitySurrogate",
    "PhysicsMeanSurrogate",
    "PowerNumberAssumption",
    "ScaleCandidateModel",
    "ScaleFeatureConfig",
    "ScaleUpTransferModel",
    "VantRietParams",
    "build_feature_matrix",
    "compute_scale_features",
    "hydrostatic_pressure_proxy",
    "kla_proxy",
    "leave_one_scale_out_report",
    "log_volume_ratio",
    "specific_power_proxy",
    "superficial_gas_velocity_proxy",
    "tank_geometry_proxy",
]
