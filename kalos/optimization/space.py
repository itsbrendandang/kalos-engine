"""`SearchSpace`: typed parameters, a numeric encoding the core GP understands,
and hard-constraint validation on the decoded rows.

ENCODING (one column per non-fixed parameter, in the order continuous, integer,
discrete, ordinal, categorical):

- continuous: the value itself, box `[lower, upper]`.
- integer:    the value as a float, box `[lower, upper]`; the optimizer works on
  the relaxation and `snap` rounds to the nearest integer.
- discrete:   the numeric value, box `[min(values), max(values)]`; `snap` moves to
  the nearest allowed value.
- ordinal:    the level's position `0..k-1` (ordered, so modelled as numeric);
  `snap` rounds.
- categorical: an integer level code `0..k-1`, reported in `cat_dims` /
  `cat_cardinalities` exactly as `kalos.core` expects (CategoricalKernel).
- fixed parameters are not model inputs; `decode` adds them back as constants.

Limitation: relax-then-snap is a heuristic for integer / discrete / ordinal
parameters - the acquisition optimum of the relaxation is not guaranteed to
round to the optimum of the discrete problem. Every row is therefore re-validated
after snapping (`is_feasible`), never assumed feasible.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .constraints import (
    ConditionalConstraint,
    Constraint,
    LinearConstraint,
    constraint_from_dict,
)

DEDUP_TOL = 1e-6
"""Two encoded rows are the same experiment when every coordinate differs by less
than `DEDUP_TOL` of that parameter's range (any differing level is distinct)."""


@dataclass(frozen=True)
class ContinuousParameter:
    name: str
    lower: float
    upper: float


@dataclass(frozen=True)
class IntegerParameter:
    name: str
    lower: int
    upper: int


@dataclass(frozen=True)
class DiscreteParameter:
    name: str
    values: tuple[float, ...]


@dataclass(frozen=True)
class OrdinalParameter:
    name: str
    levels: tuple[Any, ...]


@dataclass(frozen=True)
class CategoricalParameter:
    name: str
    levels: tuple[Any, ...]


@dataclass(frozen=True)
class FixedParameter:
    name: str
    value: Any


Parameter = (
    ContinuousParameter | IntegerParameter | DiscreteParameter | OrdinalParameter | CategoricalParameter
)


@dataclass(frozen=True)
class Feasibility:
    """Result of `SearchSpace.is_feasible`: `mask[i]` is True when row i breaks no
    hard constraint; `violations[name][i]` is True when row i breaks `name`
    (`"bounds"` covers box limits and level membership). Unpacks as a 2-tuple."""

    mask: np.ndarray
    violations: dict[str, np.ndarray]

    def __iter__(self) -> Iterator[Any]:
        return iter((self.mask, self.violations))


def _num(name: str, v: Any, what: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"parameter {name!r}: {what} is {v!r}; it must be a number") from None
    if not math.isfinite(f):
        raise ValueError(f"parameter {name!r}: {what} is {v!r}; it must be finite")
    return f


def _levels(name: str, levels: Any, kind: str) -> tuple[Any, ...]:
    if isinstance(levels, (str, bytes)) or not isinstance(levels, Sequence):
        raise ValueError(f"parameter {name!r}: {kind} levels must be a list, got {levels!r}")
    lv = tuple(levels)
    if len(lv) < 2:
        raise ValueError(
            f"parameter {name!r}: {kind} needs at least 2 levels, got {list(lv)}; "
            "declare a single-valued parameter under fixed="
        )
    if len(set(lv)) != len(lv):
        raise ValueError(f"parameter {name!r}: duplicate levels in {list(lv)}; remove the repeats")
    return lv


class SearchSpace:
    """A mixed design space with hard constraints. See the module docstring for
    the encoding.

        SearchSpace(
            continuous={"temp": (20.0, 40.0)},
            integer={"n_layers": (1, 6)},
            discrete={"dose": [0.1, 0.5, 1.0]},
            categorical={"solvent": ["water", "dmso"]},
            ordinal={"grade": ["low", "mid", "high"]},
            fixed={"operator": "A"},
            constraints=[LinearConstraint({"temp": 1.0}, 35.0, "<=")],
        )
    """

    def __init__(
        self,
        continuous: Mapping[str, tuple[float, float]] | None = None,
        integer: Mapping[str, tuple[int, int]] | None = None,
        discrete: Mapping[str, Sequence[float]] | None = None,
        categorical: Mapping[str, Sequence[Any]] | None = None,
        ordinal: Mapping[str, Sequence[Any]] | None = None,
        fixed: Mapping[str, Any] | None = None,
        constraints: Sequence[Constraint] | None = None,
    ) -> None:
        params: list[Parameter] = []
        for name, b in (continuous or {}).items():
            lo, hi = self._pair(name, b)
            if not lo < hi:
                raise ValueError(
                    f"parameter {name!r}: bounds ({lo}, {hi}) must satisfy lower < upper; "
                    "declare a constant under fixed="
                )
            params.append(ContinuousParameter(str(name), lo, hi))
        for name, b in (integer or {}).items():
            lo, hi = self._pair(name, b)
            if lo != round(lo) or hi != round(hi):
                raise ValueError(f"parameter {name!r}: integer bounds ({lo}, {hi}) must be whole numbers")
            if not lo < hi:
                raise ValueError(
                    f"parameter {name!r}: integer bounds ({lo:g}, {hi:g}) must satisfy lower < upper; "
                    "declare a constant under fixed="
                )
            params.append(IntegerParameter(str(name), int(lo), int(hi)))
        for name, vals in (discrete or {}).items():
            if isinstance(vals, (str, bytes)) or not isinstance(vals, Sequence):
                raise ValueError(f"parameter {name!r}: discrete values must be a list of numbers, got {vals!r}")
            vs = sorted({_num(str(name), v, "a discrete value") for v in vals})
            if len(vs) < 2:
                raise ValueError(
                    f"parameter {name!r}: discrete needs at least 2 distinct values, got {list(vals)}; "
                    "declare a constant under fixed="
                )
            params.append(DiscreteParameter(str(name), tuple(vs)))
        for name, lv in (ordinal or {}).items():
            params.append(OrdinalParameter(str(name), _levels(str(name), lv, "ordinal")))
        for name, lv in (categorical or {}).items():
            params.append(CategoricalParameter(str(name), _levels(str(name), lv, "categorical")))
        self.fixed: dict[str, Any] = {str(k): v for k, v in (fixed or {}).items()}
        names = [p.name for p in params] + list(self.fixed)
        dup = sorted({n for n in names if names.count(n) > 1})
        if dup:
            raise ValueError(f"parameter name(s) {dup} declared more than once; every name must be unique")
        if not params:
            raise ValueError("SearchSpace has no free parameter; declare at least one non-fixed parameter")
        self.parameters: tuple[Parameter, ...] = tuple(params)
        self.names: list[str] = [p.name for p in params]
        self._index = {n: j for j, n in enumerate(self.names)}
        self.constraints: list[Constraint] = list(constraints or [])
        self._validate_constraints()

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _pair(name: str, b: Any) -> tuple[float, float]:
        try:
            lo, hi = b
        except (TypeError, ValueError):
            raise ValueError(f"parameter {name!r}: bounds must be (lower, upper), got {b!r}") from None
        return _num(str(name), lo, "lower bound"), _num(str(name), hi, "upper bound")

    def _validate_constraints(self) -> None:
        seen: set[str] = set()
        for c in self.constraints:
            if not isinstance(c, Constraint):
                raise ValueError(f"constraints must be Constraint objects, got {type(c).__name__}")
            if c.name in seen:
                raise ValueError(f"two constraints are named {c.name!r}; give each a unique name=")
            seen.add(c.name)
            for n in c.parameters():
                if n not in self._index and n not in self.fixed:
                    raise ValueError(
                        f"constraint {c.name!r} refers to unknown parameter {n!r}; "
                        f"known parameters: {self.names + list(self.fixed)}"
                    )
            if isinstance(c, LinearConstraint):
                for n in c.coeffs:
                    if n in self.fixed:
                        _num(n, self.fixed[n], "the fixed value used in a linear constraint")
                    elif isinstance(self.parameters[self._index[n]], (CategoricalParameter, OrdinalParameter)):
                        raise ValueError(
                            f"constraint {c.name!r}: parameter {n!r} is categorical/ordinal and has no "
                            "numeric value; use Forbidden(...) or NonlinearConstraint(...) instead"
                        )
            if isinstance(c, ConditionalConstraint):
                if c.parameter not in self._index:
                    raise ValueError(
                        f"constraint {c.name!r}: conditional parameter {c.parameter!r} must be a free "
                        "(non-fixed) parameter"
                    )
                p = self.parameters[self._index[c.parameter]]
                if c.inactive_value is None:
                    c.inactive_value = self._canonical(p)
                else:
                    self._encode_value(p, c.inactive_value)  # raises if not a legal value
                if c.depends_on in self._index:
                    parent = self.parameters[self._index[c.depends_on]]
                    if isinstance(parent, (CategoricalParameter, OrdinalParameter)):
                        bad = [v for v in c.active_when if v not in parent.levels]
                        if bad:
                            raise ValueError(
                                f"constraint {c.name!r}: active_when values {bad} are not levels of "
                                f"{c.depends_on!r} ({list(parent.levels)})"
                            )
        self._check_linear_feasible()

    def _check_linear_feasible(self) -> None:
        """LP relaxation: do the linear constraints admit ANY point of the box?"""
        lin = [c for c in self.constraints if isinstance(c, LinearConstraint)]
        if not lin:
            return
        from scipy.optimize import linprog

        d = len(self.names)
        lower, upper = self.bounds
        a_ub: list[np.ndarray] = []
        b_ub: list[float] = []
        a_eq: list[np.ndarray] = []
        b_eq: list[float] = []
        for c in lin:
            row = np.zeros(d)
            rhs = c.rhs
            for n, coef in c.coeffs.items():
                if n in self.fixed:
                    rhs -= coef * float(self.fixed[n])
                else:
                    row[self._index[n]] = coef
            if c.sense == "==":
                a_eq.append(row)
                b_eq.append(rhs)
            else:
                s = 1.0 if c.sense == "<=" else -1.0
                a_ub.append(s * row)
                b_ub.append(s * rhs)
        res = linprog(
            np.zeros(d),
            A_ub=np.array(a_ub) if a_ub else None,
            b_ub=np.array(b_ub) if b_ub else None,
            A_eq=np.array(a_eq) if a_eq else None,
            b_eq=np.array(b_eq) if b_eq else None,
            bounds=list(zip(lower, upper)),
            method="highs",
        )
        if res.status == 2:
            raise ValueError(
                "the linear constraints are contradictory within the parameter bounds: no point "
                f"satisfies all of {[c.name for c in lin]}. Relax a constraint or widen a bound."
            )

    # ------------------------------------------------------------- properties
    @property
    def dim(self) -> int:
        return len(self.names)

    @property
    def all_names(self) -> list[str]:
        """Free parameter names followed by fixed ones (the decoded column order)."""
        return self.names + list(self.fixed)

    @property
    def bounds(self) -> np.ndarray:
        """`(2, d)` array `[lower_row, upper_row]` in encoded units."""
        lo, hi = [], []
        for p in self.parameters:
            if isinstance(p, (ContinuousParameter, IntegerParameter)):
                lo.append(float(p.lower))
                hi.append(float(p.upper))
            elif isinstance(p, DiscreteParameter):
                lo.append(p.values[0])
                hi.append(p.values[-1])
            else:
                lo.append(0.0)
                hi.append(float(len(p.levels) - 1))
        return np.array([lo, hi], dtype=float)

    @property
    def cat_dims(self) -> list[int]:
        return [j for j, p in enumerate(self.parameters) if isinstance(p, CategoricalParameter)]

    @property
    def cat_cardinalities(self) -> list[int]:
        return [len(p.levels) for p in self.parameters if isinstance(p, CategoricalParameter)]

    @property
    def is_purely_continuous(self) -> bool:
        return all(isinstance(p, ContinuousParameter) for p in self.parameters)

    # ------------------------------------------------------------ encode/decode
    @staticmethod
    def _canonical(p: Parameter) -> Any:
        if isinstance(p, (ContinuousParameter, IntegerParameter)):
            return p.lower
        if isinstance(p, DiscreteParameter):
            return p.values[0]
        return p.levels[0]

    def _encode_value(self, p: Parameter, v: Any) -> float:
        if isinstance(p, (CategoricalParameter, OrdinalParameter)):
            try:
                return float(p.levels.index(v))
            except ValueError:
                raise ValueError(
                    f"parameter {p.name!r}: value {v!r} is not one of its levels {list(p.levels)}; "
                    "fix the value or add the level to the search space"
                ) from None
        f = _num(p.name, v, "value")
        if isinstance(p, DiscreteParameter):
            if not any(abs(f - a) <= 1e-9 * max(1.0, abs(a)) for a in p.values):
                raise ValueError(
                    f"parameter {p.name!r}: value {v!r} is not one of the allowed discrete values "
                    f"{list(p.values)}"
                )
            return f
        if isinstance(p, IntegerParameter) and f != round(f):
            raise ValueError(f"parameter {p.name!r}: value {v!r} is not an integer; round it first")
        if f < p.lower - 1e-9 or f > p.upper + 1e-9:
            raise ValueError(
                f"parameter {p.name!r}: value {v!r} is outside its bounds [{p.lower}, {p.upper}]; "
                "fix the value or widen the bounds"
            )
        return f

    def _frame(self, data: Any) -> pd.DataFrame:
        if isinstance(data, pd.DataFrame):
            return data.reset_index(drop=True)
        if isinstance(data, Mapping):
            return pd.DataFrame([dict(data)])
        return pd.DataFrame(list(data))

    def encode(self, df: Any) -> np.ndarray:
        """Decoded rows (DataFrame / list of dicts / one dict) -> `(n, d)` float array.

        Raises `ValueError` naming the parameter and the offending value for a
        missing column, an out-of-bounds value, or an unknown level."""
        frame = self._frame(df)
        missing = [n for n in self.names if n not in frame.columns]
        if missing:
            raise ValueError(
                f"missing parameter column(s) {missing}; the data must have one column per "
                f"parameter: {self.names}"
            )
        for n, v in self.fixed.items():
            if n in frame.columns:
                bad = frame[n][frame[n] != v]
                if len(bad):
                    raise ValueError(
                        f"parameter {n!r} is fixed at {v!r} but row {bad.index[0]} has "
                        f"{bad.iloc[0]!r}; remove it from fixed= or correct the data"
                    )
        X = np.empty((len(frame), self.dim), dtype=float)
        for j, p in enumerate(self.parameters):
            col = frame[p.name].tolist()
            for i, v in enumerate(col):
                try:
                    X[i, j] = self._encode_value(p, v)
                except ValueError as exc:
                    raise ValueError(f"row {i}: {exc}") from None
        return X

    def snap(self, X: Any) -> np.ndarray:
        """Clip into the box, round integer / ordinal / categorical columns, move
        discrete columns to the nearest allowed value, canonicalise inactive
        conditional parameters. Idempotent."""
        Xa = np.array(X, dtype=float, copy=True).reshape(-1, self.dim)
        lower, upper = self.bounds
        Xa = np.clip(Xa, lower, upper)
        for j, p in enumerate(self.parameters):
            if isinstance(p, ContinuousParameter):
                continue
            if isinstance(p, DiscreteParameter):
                vals = np.asarray(p.values)
                Xa[:, j] = vals[np.abs(Xa[:, [j]] - vals[None, :]).argmin(axis=1)]
            else:
                Xa[:, j] = np.clip(np.rint(Xa[:, j]), lower[j], upper[j])
        for c in self.constraints:
            if isinstance(c, ConditionalConstraint):
                jc = self._index[c.parameter]
                inactive = ~self._active_encoded(c, Xa)
                Xa[inactive, jc] = self._encode_value(self.parameters[jc], c.inactive_value)
        return Xa

    def _active_encoded(self, c: ConditionalConstraint, Xa: np.ndarray) -> np.ndarray:
        if c.depends_on in self.fixed:
            return np.full(len(Xa), self.fixed[c.depends_on] in c.active_when, dtype=bool)
        jp = self._index[c.depends_on]
        vals = self._decode_column(jp, Xa[:, jp])
        return np.array([v in c.active_when for v in vals], dtype=bool)

    def _decode_column(self, j: int, col: np.ndarray) -> list[Any]:
        p = self.parameters[j]
        if isinstance(p, (CategoricalParameter, OrdinalParameter)):
            return [p.levels[int(k)] for k in col]
        if isinstance(p, IntegerParameter):
            return [int(k) for k in col]
        return [float(k) for k in col]

    def decode(self, X: Any) -> pd.DataFrame:
        """Encoded `(n, d)` array -> DataFrame of valid values (snapped first), with
        fixed parameters appended as constant columns."""
        Xa = self.snap(X)
        data: dict[str, list[Any]] = {
            p.name: self._decode_column(j, Xa[:, j]) for j, p in enumerate(self.parameters)
        }
        for n, v in self.fixed.items():
            data[n] = [v] * len(Xa)
        return pd.DataFrame(data, columns=self.all_names)

    # ---------------------------------------------------------------- feasibility
    def is_feasible(self, df: Any) -> Feasibility:
        """Check every hard constraint on decoded rows. Returns `Feasibility(mask,
        violations)`; `violations["bounds"]` flags a row outside the box or with an
        unknown level. Rows are checked as given (no snapping)."""
        frame = self._frame(df)
        for n, v in self.fixed.items():
            if n not in frame.columns:
                frame = frame.assign(**{n: [v] * len(frame)})
        n_rows = len(frame)
        bad_bounds = np.zeros(n_rows, dtype=bool)
        for p in self.parameters:
            if p.name not in frame.columns:
                raise ValueError(f"missing parameter column {p.name!r}; expected columns {self.names}")
            for i, v in enumerate(frame[p.name].tolist()):
                try:
                    self._encode_value(p, v)
                except ValueError:
                    bad_bounds[i] = True
        violations: dict[str, np.ndarray] = {"bounds": bad_bounds}
        ok_rows = ~bad_bounds
        for c in self.constraints:
            v = np.zeros(n_rows, dtype=bool)
            if ok_rows.any():
                v[ok_rows] = c.violated(frame[ok_rows])
            violations[c.name] = v
        mask = ~np.any(np.stack(list(violations.values())), axis=0)
        return Feasibility(mask, violations)

    def feasible_encoded(self, X: np.ndarray) -> np.ndarray:
        """Feasibility mask for SNAPPED encoded rows."""
        if len(X) == 0:
            return np.zeros(0, dtype=bool)
        if not self.constraints:
            return np.ones(len(X), dtype=bool)
        return self.is_feasible(self.decode(X)).mask

    def contains(self, row: Mapping[str, Any]) -> bool:
        """True when `row` is a valid point: in bounds, known levels, no hard
        constraint violated."""
        try:
            return bool(self.is_feasible([dict(row)]).mask[0])
        except ValueError:
            return False

    def distinct_from(self, X: np.ndarray, ref: np.ndarray | None, tol: float = DEDUP_TOL) -> np.ndarray:
        """Mask over rows of `X`: True when the row is at least `tol` (fraction of
        each parameter's range, max over parameters) from every row of `ref`."""
        if ref is None or len(ref) == 0 or len(X) == 0:
            return np.ones(len(X), dtype=bool)
        lower, upper = self.bounds
        w = upper - lower
        a = (np.asarray(X, float) - lower) / w
        b = (np.asarray(ref, float).reshape(-1, self.dim) - lower) / w
        out = np.ones(len(a), dtype=bool)
        for s in range(0, len(a), 1024):
            dist = np.abs(a[s:s + 1024, None, :] - b[None, :, :]).max(axis=2)
            out[s:s + 1024] = dist.min(axis=1) >= tol
        return out

    # ------------------------------------------------------------------ sampling
    def linear_inequalities_for_optimizer(self) -> tuple[list[tuple[list[int], list[float], float]], bool]:
        """Linear inequalities expressible to the core optimizer as
        `(indices, coefficients, rhs)` meaning `sum(c*x) >= rhs`, and whether EVERY
        constraint of the space was expressible (False -> validation/repair must
        carry the rest). Only inequalities over continuous (+ fixed) parameters pass."""
        out: list[tuple[list[int], list[float], float]] = []
        complete = True
        for c in self.constraints:
            if isinstance(c, ConditionalConstraint):
                complete = False
                continue
            if not isinstance(c, LinearConstraint) or c.sense == "==":
                complete = False
                continue
            coeffs, rhs = c.as_geq()
            idx: list[int] = []
            coef: list[float] = []
            ok = True
            for n, v in coeffs.items():
                if n in self.fixed:
                    rhs -= v * float(self.fixed[n])
                elif isinstance(self.parameters[self._index[n]], ContinuousParameter):
                    if v != 0.0:
                        idx.append(self._index[n])
                        coef.append(v)
                else:
                    ok = False
            if ok and idx:
                out.append((idx, coef, rhs))
            else:
                complete = False
        return out, complete

    def _project_equalities(self, X: np.ndarray) -> np.ndarray:
        """Euclidean projection (in range-scaled coordinates, continuous parameters
        only) onto each linear equality in turn. Points pushed out of the box are
        rejected later by `is_feasible`; this only makes a measure-zero set
        reachable by sampling."""
        lower, upper = self.bounds
        w = upper - lower
        for c in self.constraints:
            if not (isinstance(c, LinearConstraint) and c.sense == "=="):
                continue
            a = np.zeros(self.dim)
            rhs = c.rhs
            free = np.zeros(self.dim, dtype=bool)
            for n, v in c.coeffs.items():
                if n in self.fixed:
                    rhs -= v * float(self.fixed[n])
                    continue
                j = self._index[n]
                a[j] = v
                free[j] = isinstance(self.parameters[j], ContinuousParameter)
            aw = np.where(free, a * w, 0.0)  # gradient in scaled coordinates, movable dims
            denom = float(aw @ aw)
            if denom <= 0.0:
                continue
            resid = X @ a - rhs
            X = X + np.outer(resid / denom, -aw * w)
        return X

    def sample_encoded(
        self,
        n: int,
        method: str = "sobol",
        seed: int | None = None,
        *,
        lower: np.ndarray | None = None,
        upper: np.ndarray | None = None,
        exclude: np.ndarray | None = None,
        max_rounds: int = 6,
    ) -> np.ndarray:
        """Up to `n` distinct, snapped, FEASIBLE encoded rows (rejection sampling;
        fewer than `n` when the feasible region is too small to find them).

        `lower` / `upper` restrict the box (trust regions). `exclude` rows are
        never returned. With constraints the retained points are a rejection
        sub-sample, so an LHS / Sobol design keeps its space-filling property only
        approximately."""
        if method not in ("sobol", "lhs", "random"):
            raise ValueError(f"sample method must be 'sobol', 'lhs' or 'random', got {method!r}")
        n = int(n)
        if n <= 0:
            return np.empty((0, self.dim))
        lo0, hi0 = self.bounds
        lo = lo0 if lower is None else np.maximum(lo0, np.asarray(lower, float))
        hi = hi0 if upper is None else np.minimum(hi0, np.asarray(upper, float))
        ss = np.random.SeedSequence(seed)
        from scipy.stats import qmc

        kept = np.empty((0, self.dim))
        for child in ss.spawn(max_rounds):
            m = 1 << max(6, int(math.ceil(math.log2(max(4 * n, 64)))))
            rng = np.random.default_rng(child)
            if method == "sobol":
                U = qmc.Sobol(self.dim, scramble=True, rng=rng).random(m)
            elif method == "lhs":
                U = qmc.LatinHypercube(self.dim, rng=rng).random(m)
            else:
                U = rng.random((m, self.dim))
            X = np.empty_like(U)
            for j, p in enumerate(self.parameters):
                if isinstance(p, ContinuousParameter):
                    X[:, j] = lo[j] + U[:, j] * (hi[j] - lo[j])
                elif isinstance(p, DiscreteParameter):
                    vals = np.asarray([v for v in p.values if lo[j] - 1e-12 <= v <= hi[j] + 1e-12] or p.values)
                    X[:, j] = vals[np.minimum((U[:, j] * len(vals)).astype(int), len(vals) - 1)]
                else:  # integer / ordinal / categorical: equal mass per level
                    a, b = math.ceil(lo[j] - 1e-9), math.floor(hi[j] + 1e-9)
                    if b < a:
                        a = b = int(round((lo[j] + hi[j]) / 2))
                    X[:, j] = a + np.minimum((U[:, j] * (b - a + 1)).astype(int), b - a)
            X = self.snap(self._project_equalities(X))
            X = X[self.feasible_encoded(X)]
            if len(X):
                _, first = np.unique(np.round(X, 12), axis=0, return_index=True)
                X = X[np.sort(first)]
                X = X[self.distinct_from(X, exclude)]
                X = X[self.distinct_from(X, kept)]
                kept = np.vstack([kept, X])
            if len(kept) >= n:
                break
        return kept[:n]

    def sample(self, n: int, method: str = "sobol", seed: int | None = None) -> pd.DataFrame:
        """`n` feasible design points as a decoded DataFrame. Raises `ValueError`
        when rejection sampling finds fewer than `n` feasible distinct points (the
        message says how many were found)."""
        X = self.sample_encoded(n, method, seed)
        if len(X) < int(n):
            raise ValueError(
                f"only {len(X)} distinct feasible point(s) found for a request of {n}: the "
                "constraints leave too small a feasible region (or the discrete space has fewer "
                "points). Relax a constraint or request fewer points."
            )
        return self.decode(X)

    # -------------------------------------------------------------- serialisation
    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"continuous": {}, "integer": {}, "discrete": {}, "ordinal": {},
                             "categorical": {}, "fixed": dict(self.fixed),
                             "constraints": [c.to_dict() for c in self.constraints]}
        for p in self.parameters:
            if isinstance(p, ContinuousParameter):
                d["continuous"][p.name] = [p.lower, p.upper]
            elif isinstance(p, IntegerParameter):
                d["integer"][p.name] = [p.lower, p.upper]
            elif isinstance(p, DiscreteParameter):
                d["discrete"][p.name] = list(p.values)
            elif isinstance(p, OrdinalParameter):
                d["ordinal"][p.name] = list(p.levels)
            else:
                d["categorical"][p.name] = list(p.levels)
        return d

    @classmethod
    def from_dict(
        cls, d: Mapping[str, Any], callables: Mapping[str, Callable[..., Any]] | None = None
    ) -> SearchSpace:
        return cls(
            continuous={k: tuple(v) for k, v in d.get("continuous", {}).items()},
            integer={k: tuple(v) for k, v in d.get("integer", {}).items()},
            discrete=d.get("discrete") or None,
            categorical=d.get("categorical") or None,
            ordinal=d.get("ordinal") or None,
            fixed=d.get("fixed") or None,
            constraints=[constraint_from_dict(c, callables) for c in d.get("constraints", [])],
        )

    def __repr__(self) -> str:
        return f"SearchSpace({len(self.names)} free parameters {self.names}, {len(self.constraints)} constraints)"
