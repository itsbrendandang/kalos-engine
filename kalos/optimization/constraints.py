"""Hard constraints on a `SearchSpace`.

Every constraint answers one question on DECODED rows (a DataFrame whose columns
are parameter names in their own units / labels): which rows violate it.
`SearchSpace.is_feasible` evaluates all of them after rounding and decoding, so a
recommendation is validated in exactly the form the experimenter receives.

- `LinearConstraint`: `sum(coeffs[name] * x[name]) <sense> rhs` over numeric
  parameters. An inequality whose parameters are all continuous is also handed to
  the core optimizer (`linear_constraints`), so the acquisition is optimized
  inside the feasible polytope rather than repaired afterwards.
- `NonlinearConstraint`: `fn(row_dict) <sense> rhs` for an arbitrary callable.
  Enforced by validation + repair only (the optimizer does not see it).
- `Forbidden`: a forbidden combination (dict of name -> value or collection of
  values, all must match) or a predicate `fn(row_dict) -> bool` (True = forbidden).
- `ConditionalConstraint`: `parameter` is only ACTIVE when `depends_on` takes one
  of `active_when`. When inactive its value is canonicalised to `inactive_value`
  so two rows that differ only in an inactive parameter are the same experiment.

Limitation: callables are not serialisable. `to_dict` records their name, and
`constraint_from_dict` needs the callable again via `callables={name: fn}`.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Collection, Mapping
from typing import Any

import numpy as np
import pandas as pd

LIN_TOL = 1e-6
"""Tolerance of a constraint check: `tol = LIN_TOL * max(1, |rhs|)` (the same rule
`kalos.core.space_filling._linear_ok` applies to the optimizer's own rows)."""

_SENSES = ("<=", ">=", "==")


def _check_sense(sense: str, who: str) -> str:
    if sense not in _SENSES:
        raise ValueError(f"{who}: sense must be one of {_SENSES}, got {sense!r}")
    return sense


def _violates(lhs: np.ndarray, sense: str, rhs: float) -> np.ndarray:
    tol = LIN_TOL * max(1.0, abs(rhs))
    with np.errstate(invalid="ignore"):
        if sense == "<=":
            ok = lhs <= rhs + tol
        elif sense == ">=":
            ok = lhs >= rhs - tol
        else:
            ok = np.abs(lhs - rhs) <= tol
    return ~(ok & np.isfinite(lhs))


class Constraint:
    """Base class. Subclasses implement `violated(df) -> bool array` and `to_dict`."""

    name: str

    def violated(self, df: pd.DataFrame) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def parameters(self) -> tuple[str, ...]:
        """Parameter names this constraint is known to read (empty for callables)."""
        return ()

    def to_dict(self) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError


class LinearConstraint(Constraint):
    """`sum_i coeffs[name_i] * x[name_i]  <sense>  rhs`, sense in `<=`, `>=`, `==`."""

    def __init__(
        self, coeffs: Mapping[str, float], rhs: float, sense: str = "<=", name: str | None = None
    ) -> None:
        if not coeffs:
            raise ValueError("LinearConstraint: coeffs is empty; give {parameter_name: coefficient}")
        clean: dict[str, float] = {}
        for k, v in coeffs.items():
            try:
                fv = float(v)
            except (TypeError, ValueError):
                raise ValueError(
                    f"LinearConstraint: coefficient for {k!r} is {v!r}; it must be a number"
                ) from None
            if not math.isfinite(fv):
                raise ValueError(f"LinearConstraint: coefficient for {k!r} is {v!r}; it must be finite")
            clean[str(k)] = fv
        if not any(clean.values()):
            raise ValueError("LinearConstraint: all coefficients are zero; the constraint constrains nothing")
        if not math.isfinite(float(rhs)):
            raise ValueError(f"LinearConstraint: rhs is {rhs!r}; it must be finite")
        self.coeffs = clean
        self.rhs = float(rhs)
        self.sense = _check_sense(sense, "LinearConstraint")
        terms = " + ".join(f"{c:g}*{n}" for n, c in clean.items())
        self.name = name or f"linear[{terms} {self.sense} {self.rhs:g}]"

    def parameters(self) -> tuple[str, ...]:
        return tuple(self.coeffs)

    def lhs(self, df: pd.DataFrame) -> np.ndarray:
        out = np.zeros(len(df), dtype=float)
        for n, c in self.coeffs.items():
            out += c * pd.to_numeric(df[n], errors="coerce").to_numpy(dtype=float)
        return out

    def violated(self, df: pd.DataFrame) -> np.ndarray:
        return _violates(self.lhs(df), self.sense, self.rhs)

    def as_geq(self) -> tuple[dict[str, float], float]:
        """The inequality in the core optimizer's `sum(c*x) >= rhs` form."""
        if self.sense == "==":
            raise ValueError("an equality has no single '>=' form")
        s = 1.0 if self.sense == ">=" else -1.0
        return {n: s * c for n, c in self.coeffs.items()}, s * self.rhs

    def to_dict(self) -> dict[str, Any]:
        return {"type": "linear", "coeffs": dict(self.coeffs), "rhs": self.rhs,
                "sense": self.sense, "name": self.name}


class NonlinearConstraint(Constraint):
    """`fn(row_dict) <sense> rhs`. A non-finite or failing `fn` counts as a violation
    of that row only when it returns NaN/inf; an exception is re-raised with the
    constraint name and the offending row, because a broken constraint function
    must not be mistaken for an infeasible region."""

    def __init__(
        self,
        fn: Callable[[dict[str, Any]], float],
        sense: str = "<=",
        rhs: float = 0.0,
        name: str | None = None,
    ) -> None:
        if not callable(fn):
            raise ValueError("NonlinearConstraint: fn must be callable: fn(row_dict) -> float")
        self.fn = fn
        self.sense = _check_sense(sense, "NonlinearConstraint")
        self.rhs = float(rhs)
        self.name = name or f"nonlinear[{getattr(fn, '__name__', 'fn')} {self.sense} {self.rhs:g}]"

    def violated(self, df: pd.DataFrame) -> np.ndarray:
        vals = np.empty(len(df), dtype=float)
        for i, rec in enumerate(df.to_dict("records")):
            row = {str(k): v for k, v in rec.items()}
            try:
                vals[i] = float(self.fn(row))
            except Exception as exc:
                raise ValueError(
                    f"constraint {self.name!r}: fn raised {type(exc).__name__}: {exc} on row {row}; "
                    "fix the function so it returns a float for every valid row"
                ) from exc
        return _violates(vals, self.sense, self.rhs)

    def to_dict(self) -> dict[str, Any]:
        return {"type": "nonlinear", "name": self.name, "sense": self.sense, "rhs": self.rhs,
                "callable": True}


class Forbidden(Constraint):
    """A forbidden combination. `combination` is either a dict
    `{name: value | collection of values}` (a row is forbidden when EVERY listed
    parameter matches) or a predicate `fn(row_dict) -> bool` (True = forbidden)."""

    def __init__(
        self,
        combination: Mapping[str, Any] | Callable[[dict[str, Any]], bool],
        name: str | None = None,
    ) -> None:
        self.predicate: Callable[[dict[str, Any]], bool] | None = None
        self.combination: dict[str, tuple[Any, ...]] | None = None
        if callable(combination):
            self.predicate = combination
            self.name = name or f"forbidden[{getattr(combination, '__name__', 'predicate')}]"
        elif isinstance(combination, Mapping) and combination:
            combo: dict[str, tuple[Any, ...]] = {}
            for k, v in combination.items():
                if isinstance(v, (str, bytes)) or not isinstance(v, Collection):
                    combo[str(k)] = (v,)
                else:
                    combo[str(k)] = tuple(v)
            self.combination = combo
            self.name = name or f"forbidden[{combo}]"
        else:
            raise ValueError(
                "Forbidden: combination must be a non-empty dict {parameter: value(s)} or a predicate"
            )

    def parameters(self) -> tuple[str, ...]:
        return tuple(self.combination or ())

    def violated(self, df: pd.DataFrame) -> np.ndarray:
        if self.predicate is not None:
            out = np.zeros(len(df), dtype=bool)
            for i, rec in enumerate(df.to_dict("records")):
                row = {str(k): v for k, v in rec.items()}
                try:
                    out[i] = bool(self.predicate(row))
                except Exception as exc:
                    raise ValueError(
                        f"constraint {self.name!r}: predicate raised {type(exc).__name__}: {exc} on row {row}"
                    ) from exc
            return out
        assert self.combination is not None
        hit = np.ones(len(df), dtype=bool)
        for n, values in self.combination.items():
            hit &= df[n].isin(list(values)).to_numpy()
        return hit

    def to_dict(self) -> dict[str, Any]:
        if self.predicate is not None:
            return {"type": "forbidden", "name": self.name, "callable": True}
        assert self.combination is not None
        return {"type": "forbidden", "name": self.name,
                "combination": {k: list(v) for k, v in self.combination.items()}}


class ConditionalConstraint(Constraint):
    """`parameter` is active only when `depends_on` is in `active_when`.

    When inactive the parameter is held at `inactive_value` (default: the space's
    canonical value - lower bound / first level - resolved by `SearchSpace`).
    A row violates the constraint when the parameter is inactive but not at that
    canonical value; `SearchSpace` canonicalises every row it produces, so this
    only ever fires on rows supplied from outside.
    """

    def __init__(
        self,
        parameter: str,
        depends_on: str,
        active_when: Collection[Any],
        inactive_value: Any = None,
        name: str | None = None,
    ) -> None:
        if parameter == depends_on:
            raise ValueError(f"ConditionalConstraint: {parameter!r} cannot depend on itself")
        if isinstance(active_when, (str, bytes)) or not isinstance(active_when, Collection):
            active_when = (active_when,)
        if len(active_when) == 0:
            raise ValueError(
                f"ConditionalConstraint: active_when for {parameter!r} is empty, so the parameter "
                "would never be active; declare it under fixed= instead"
            )
        self.parameter = str(parameter)
        self.depends_on = str(depends_on)
        self.active_when = tuple(active_when)
        self.inactive_value = inactive_value
        self.name = name or f"conditional[{parameter} active when {depends_on} in {list(self.active_when)}]"

    def parameters(self) -> tuple[str, ...]:
        return (self.parameter, self.depends_on)

    def active(self, df: pd.DataFrame) -> np.ndarray:
        return df[self.depends_on].isin(list(self.active_when)).to_numpy()

    def violated(self, df: pd.DataFrame) -> np.ndarray:
        inactive = ~self.active(df)
        col = df[self.parameter]
        if isinstance(self.inactive_value, (int, float)) and not isinstance(self.inactive_value, bool):
            at_canon = np.isclose(pd.to_numeric(col, errors="coerce").to_numpy(dtype=float),
                                  float(self.inactive_value), rtol=0.0, atol=1e-9)
        else:
            at_canon = (col == self.inactive_value).to_numpy()
        return inactive & ~at_canon

    def to_dict(self) -> dict[str, Any]:
        return {"type": "conditional", "name": self.name, "parameter": self.parameter,
                "depends_on": self.depends_on, "active_when": list(self.active_when),
                "inactive_value": self.inactive_value}


def constraint_from_dict(
    d: Mapping[str, Any], callables: Mapping[str, Callable[..., Any]] | None = None
) -> Constraint:
    """Rebuild a constraint from `to_dict()`. Callable-backed constraints need
    their function again: `callables={constraint_name: fn}`."""
    kind = d.get("type")
    name = d.get("name")
    if kind == "linear":
        return LinearConstraint(d["coeffs"], d["rhs"], d.get("sense", "<="), name=name)
    if kind == "conditional":
        return ConditionalConstraint(d["parameter"], d["depends_on"], d["active_when"],
                                     d.get("inactive_value"), name=name)
    if kind in ("nonlinear", "forbidden") and d.get("callable"):
        fn = (callables or {}).get(str(name))
        if fn is None:
            raise ValueError(
                f"constraint {name!r} is backed by a Python callable, which JSON cannot store; "
                f"pass it again as callables={{{name!r}: fn}}"
            )
        if kind == "nonlinear":
            return NonlinearConstraint(fn, d.get("sense", "<="), d.get("rhs", 0.0), name=name)
        return Forbidden(fn, name=name)
    if kind == "forbidden":
        return Forbidden(d["combination"], name=name)
    raise ValueError(f"unknown constraint type {kind!r}")
