"""Vessel progression for the bioprocess twin: the ordered stages a culture moves
through on the way from a well plate to material for a first clinical trial.

This is a DEFINITION, not data: a fixed, ordered list of names. It carries no
volumes, no geometry and no performance numbers. Every number reported next to a
stage (how many runs, their starting volumes) is counted from the runs the caller
sent, in `kalos.twins.service`.

A run's vessel is whatever the caller states; it is never inferred from the volume
and it has no default. The last stage is not a vessel and the twin does not model
it: it is listed so the report can say so in place, not leave it out.
"""
from __future__ import annotations

from typing import Any

#: Culture vessels, smallest stage first. The order is what "earlier" and "later" mean.
VESSELS: tuple[tuple[str, str], ...] = (
    ("well_plate_6", "6-well plate"),
    ("microbioreactor", "microbioreactor"),
    ("shake_flask", "shake flask"),
    ("bench_bioreactor", "bench bioreactor"),
    ("pilot_bioreactor", "pilot bioreactor"),
    ("production_bioreactor", "production bioreactor"),
)
VESSEL_KEYS: tuple[str, ...] = tuple(k for k, _ in VESSELS)
VESSEL_LABEL: dict[str, str] = dict(VESSELS)

CLINICAL_KEY = "phase_1_clinical"
CLINICAL_LABEL = "Phase 1 clinical trial"
CLINICAL_NOTE = (
    "Not modelled. The twin predicts biomass, substrate and product in a culture. It says nothing "
    "about product quality, safety, dose or any clinical outcome, and it is not a GMP batch record."
)

ONE_PARAMETER_SET_NOTE = (
    "One set of kinetic parameters is fitted across every vessel. The model has no oxygen transfer, "
    "mixing, shear or pH term, and those are what change between a plate, a flask and a stirred tank. "
    "A prediction for a vessel with no fitted run rests on that assumption alone."
)
DEFINITION_NOTE = (
    "The stage list and its order are a fixed definition, not data. Run counts and volumes are "
    "counted from the runs sent."
)


def vessel_order(key: str) -> int:
    """Position of a vessel in the progression (0 = earliest). Raises `ValueError` for an unknown key."""
    return VESSEL_KEYS.index(key)


def vessel_names(keys: Any) -> str:
    """Labels of `keys` in progression order, comma-separated."""
    return ", ".join(VESSEL_LABEL[k] for k in sorted(set(keys), key=vessel_order))
