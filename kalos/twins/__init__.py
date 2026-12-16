"""kalos.twins - digital twins and system identification (optional, domain-agnostic).

Mechanistic state-space models, ODE simulation with mandatory data provenance,
budget-counted simulator calibration (six calibrators, one interface),
identifiability and parameter uncertainty, a hybrid physics + residual model,
evaluation metrics and information-driven experiment design.

numpy + scipy only at import time; torch/BoTorch and BayBE are imported lazily
inside the two BO calibrators. See docs/digital_twins.md. No physical hardware
validation has been done: every demonstration uses SYNTHETIC reference data.
"""
from kalos.twins.bioprocess import (
    BioprocessTwin,
    FedBatchBioreactor,
    RunPrediction,
    ScaleUpCheck,
    TwinValidation,
    constant_feed,
    exponential_feed,
    run_from_measurements,
)
from kalos.twins.calibrate import (
    CALIBRATORS,
    CalibrationProblem,
    CalibrationResult,
    calibrate,
    initial_design,
)
from kalos.twins.instruments import INSTRUMENT_KEYS, INSTRUMENT_LABEL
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
from kalos.twins.vessels import VESSEL_KEYS, VESSEL_LABEL

__all__ = [
    "CALIBRATORS",
    "INSTRUMENT_KEYS",
    "INSTRUMENT_LABEL",
    "KINDS",
    "VESSEL_KEYS",
    "VESSEL_LABEL",
    "BioprocessTwin",
    "BudgetError",
    "CalibrationProblem",
    "CalibrationResult",
    "DampedOscillator",
    "DataError",
    "DiscreteStateSpace",
    "DynamicSystem",
    "FedBatchBioreactor",
    "IntegrationError",
    "NonlinearOscillator",
    "ParameterError",
    "Pendulum",
    "PhysicalCheck",
    "RunPrediction",
    "ScaleUpCheck",
    "ThermalRC",
    "Trajectory",
    "TwinError",
    "TwinValidation",
    "add_measurement_noise",
    "calibrate",
    "constant_feed",
    "exponential_feed",
    "initial_design",
    "run_from_measurements",
    "simulate",
    "synthetic_reference",
]
