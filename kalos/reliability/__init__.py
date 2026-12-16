"""Statistical validation and uncertainty for Kalos Engine 2.0.

A torch-free (numpy / scipy / scikit-learn), domain-agnostic layer on top of
the existing trust gates in ``kalos.core``. It adds metrics, leakage-checked
validation, conformal intervals with an explicit statement of which guarantee
holds, diagnostics, a transparent four-state decision layer and selective
prediction accounting. It does not replace or change ``kalos.core.gates``.

See docs/uncertainty_and_validation.md for definitions, defaults and the
measured results (``python -m kalos.reliability.experiments``).
"""
from __future__ import annotations

from .decision import (
    Reason,
    ReliabilityConfig,
    ReliabilityDecision,
    assess,
    assess_predictions,
    from_promotion_result,
)
from .validation import (
    CVResult,
    cross_validate,
    detect_leakage,
    forward_chaining,
    grouped_kfold,
    leave_one_group_out,
)

__all__ = [
    "CVResult", "Reason", "ReliabilityConfig", "ReliabilityDecision", "assess", "assess_predictions",
    "cross_validate", "detect_leakage", "forward_chaining", "from_promotion_result", "grouped_kfold",
    "leave_one_group_out",
]
