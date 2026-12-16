"""kalos.twins - digital twins and system identification (optional, domain-agnostic).

Mechanistic state-space models, ODE simulation with mandatory data provenance,
budget-counted simulator calibration (six calibrators, one interface),
identifiability and parameter uncertainty, a hybrid physics + residual model,
evaluation metrics and information-driven experiment design.

numpy + scipy only at import time; torch/BoTorch and BayBE are imported lazily
inside the two BO calibrators. See docs/digital_twins.md. No physical hardware
validation has been done: every demonstration uses SYNTHETIC reference data.
"""
from kalos.twins.calibrate import (
    CALIBRATORS,
    CalibrationProblem,
    CalibrationResult,
    calibrate,
    initial_design,
)
from kalos.twins.simulate import (
    KINDS,
    Trajectory,
    add_measurement_noise,
    simulate,
    synthetic_reference,
)
from kalos.twins.systems import (
    BudgetError,
    DampedOscillator,
    DataError,
    DiscreteStateSpace,
    DynamicSystem,
    IntegrationError,
    NonlinearOscillator,
    ParameterError,
    Pendulum,
    PhysicalCheck,
    ThermalRC,
    TwinError,
)

__all__ = [
    "CALIBRATORS",
    "KINDS",
    "BudgetError",
    "CalibrationProblem",
    "CalibrationResult",
    "DampedOscillator",
    "DataError",
    "DiscreteStateSpace",
    "DynamicSystem",
    "IntegrationError",
    "NonlinearOscillator",
    "ParameterError",
    "Pendulum",
    "PhysicalCheck",
    "ThermalRC",
    "Trajectory",
    "TwinError",
    "add_measurement_noise",
    "calibrate",
    "initial_design",
    "simulate",
    "synthetic_reference",
]
