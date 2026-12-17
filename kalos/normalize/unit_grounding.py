"""Check proposed conversions against raw headers and cells before applying them."""
from __future__ import annotations

import re

import pandas as pd

from .header_units import parse_header_unit
from .timeseries import (
    convert_bioprocess_value,
    is_known_bioprocess_unit,
    parse_bioprocess_value,
)


class GroundingError(ValueError):
    """A declared unit or timepoint conflicts with the source table."""


def _conversion_unit(header: str) -> str | None:
    unit = parse_header_unit(header)
    if unit is not None:
        return unit
    # The conversion registry also knows explicit units outside the
    # general parser's vocabulary, such as (°F) or [mmHg].
    bracket = re.search(r"[(\[]([^()\[\]]+)[)\]]$", header.strip())
    if bracket and is_known_bioprocess_unit(bracket.group(1)):
        return bracket.group(1).strip()
    # The general payload parser deliberately ignores bare one-letter suffixes.
    # Only resolve them for explicit temperature names, never e.g. yield_C.
    match = re.fullmatch(r"temp(?:erature)?[_ ]([CFK])", header.strip(), re.I)
    return match.group(1).upper() if match else None


def _signature(token: str) -> tuple[str, float, float]:
    # All registry conversions are affine. The base suffix identifies the
    # dimension, and the images of 0 and 1 determine offset and scale exactly.
    zero, suffix = convert_bioprocess_value(0.0, token)
    one, _ = convert_bioprocess_value(1.0, token)
    return suffix, zero, one


def check_unit_grounding(name: str, series: pd.Series, declared: str) -> None:
    """A column default needs a matching header or unambiguous cell evidence.

    Explicit cells can use different scales within a dimension. Their own
    units always take precedence over the column default.
    """
    header = _conversion_unit(name)

    def refusal(reason: str) -> GroundingError:
        return GroundingError(
            f"Column {name[:100]!r}, declared unit {str(declared)[:100]!r}, "
            f"header unit {header[:100] if header else 'none'}. "
            f"{reason} State the unit in the column header or in the cells and correct the declaration."
        )

    if not isinstance(declared, str) or not is_known_bioprocess_unit(declared):
        raise refusal("The declared unit is unsupported.")
    expected = _signature(declared)
    if header and (not is_known_bioprocess_unit(header) or _signature(header) != expected):
        raise refusal("The declared conversion does not match the header.")

    matched = False
    other_scale = False
    bare = False
    for raw in series:
        value, token = parse_bioprocess_value(raw)
        if token is None:
            bare |= value is not None
            continue
        actual = _signature(token)
        if actual[0] != expected[0]:
            raise refusal(f"Cell unit {token[:100]!r} has a different dimension.")
        matched |= actual == expected
        other_scale |= actual != expected
    if not header and (not matched or (bare and other_scale)):
        raise refusal("The cells do not establish this conversion for the column.")
