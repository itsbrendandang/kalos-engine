"""Objectives: direction, optional transform, optional target, and scalarisation.

Two derived views of a raw objective column `y`:

- `model_values(y)`: what the surrogate is fit on. `identity`: `y`; `log`:
  `ln(y)` (requires `y > 0`); with a target `t`: `-|T(y) - T(t)|`.
- `internal(y)`: the same quantity signed so that LARGER IS BETTER
  (`model_values` for maximize / match, `-model_values` for minimize).

The core qLogNEI path receives `model_values` plus a `maximize` flag (the GP stays
in the objective's own sign); strategies written here use `internal`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

_DIRECTIONS = ("minimize", "maximize", "match")
_TRANSFORMS = ("identity", "log")


@dataclass(frozen=True)
class Objective:
    """One objective column. Build with `Objective.minimize(name)`,
    `Objective.maximize(name)` or `Objective.match(name, target)`."""

    name: str
    direction: str = "maximize"
    transform: str = "identity"
    target: float | None = None

    def __post_init__(self) -> None:
        if not self.name or not isinstance(self.name, str):
            raise ValueError(f"Objective name must be a non-empty string, got {self.name!r}")
        if self.direction not in _DIRECTIONS:
            raise ValueError(f"objective {self.name!r}: direction must be one of {_DIRECTIONS}, got {self.direction!r}")
        if self.transform not in _TRANSFORMS:
            raise ValueError(f"objective {self.name!r}: transform must be one of {_TRANSFORMS}, got {self.transform!r}")
        if (self.direction == "match") != (self.target is not None):
            raise ValueError(
                f"objective {self.name!r}: target= goes with direction 'match' (use Objective.match(name, target))"
            )
        if self.target is not None:
            if not math.isfinite(float(self.target)):
                raise ValueError(f"objective {self.name!r}: target must be finite, got {self.target!r}")
            if self.transform == "log" and float(self.target) <= 0:
                raise ValueError(f"objective {self.name!r}: a log transform needs target > 0, got {self.target!r}")

    @classmethod
    def minimize(cls, name: str, transform: str = "identity") -> Objective:
        return cls(name, "minimize", transform)

    @classmethod
    def maximize(cls, name: str, transform: str = "identity") -> Objective:
        return cls(name, "maximize", transform)

    @classmethod
    def match(cls, name: str, target: float, transform: str = "identity") -> Objective:
        return cls(name, "match", transform, float(target))

    @property
    def maximize_model(self) -> bool:
        """Whether larger `model_values` are better."""
        return self.direction != "minimize"

    def _t(self, y: np.ndarray) -> np.ndarray:
        if self.transform == "log":
            if (y <= 0).any():
                bad = float(y[y <= 0][0])
                raise ValueError(
                    f"objective {self.name!r} uses transform='log' but has the non-positive value "
                    f"{bad!r}; use transform='identity' or correct the data"
                )
            return np.log(y)
        return y

    def model_values(self, y: Any) -> np.ndarray:
        ya = np.asarray(y, dtype=float).reshape(-1)
        t = self._t(ya)
        if self.direction == "match":
            assert self.target is not None
            return -np.abs(t - float(self._t(np.array([float(self.target)]))[0]))
        return t

    def internal(self, y: Any) -> np.ndarray:
        m = self.model_values(y)
        return m if self.maximize_model else -m

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "direction": self.direction, "transform": self.transform,
                "target": self.target}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Objective:
        return cls(d["name"], d.get("direction", "maximize"), d.get("transform", "identity"), d.get("target"))


def weighted_sum(Y_internal: Any, weights: Sequence[float]) -> np.ndarray:
    """`sum_i w_i * z_i` on larger-is-better columns. Reaches only the convex part
    of a Pareto front."""
    Y = np.asarray(Y_internal, float)
    return Y @ _weights(weights, Y.shape[1])


def augmented_chebyshev(Y_internal: Any, weights: Sequence[float], rho: float = 0.05) -> np.ndarray:
    """Augmented Chebyshev scalarisation in maximisation form:
    `min_i(w_i * z_i) + rho * sum_i(w_i * z_i)` on larger-is-better columns. Can
    reach non-convex front regions; `rho > 0` breaks ties toward Pareto-optimal points."""
    Y = np.asarray(Y_internal, float)
    wz = Y * _weights(weights, Y.shape[1])[None, :]
    return wz.min(axis=1) + float(rho) * wz.sum(axis=1)


def _weights(weights: Sequence[float], m: int) -> np.ndarray:
    w = np.asarray(weights, float).reshape(-1)
    if len(w) != m:
        raise ValueError(f"{len(w)} weights given for {m} objectives; give one weight per objective")
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() <= 0:
        raise ValueError(f"weights must be finite, non-negative and not all zero, got {list(w)}")
    return w / w.sum()


class MultiObjective:
    """Several objectives.

    - `weights=None` (default): Pareto optimisation with qLogNEHVI
      (`kalos.core.multiobjective`). `reference_point` (objectives' own units and
      sign, one value per objective) defaults to the core rule: worst observed
      value minus 10 % of the observed span, per objective.
    - `weights=[...]`: scalarised single-objective optimisation. Each objective is
      first min-max normalised to [0, 1] over the OBSERVED data in its
      larger-is-better form (so the scalar changes as data arrives), then combined
      by `scalarization` (`"chebyshev"`, the default, or `"weighted_sum"`).
    """

    def __init__(
        self,
        objectives: Sequence[Objective],
        reference_point: Sequence[float] | None = None,
        weights: Sequence[float] | None = None,
        scalarization: str | None = None,
    ) -> None:
        objs = list(objectives)
        if len(objs) < 2:
            raise ValueError("MultiObjective needs at least 2 objectives; pass a single Objective otherwise")
        if not all(isinstance(o, Objective) for o in objs):
            raise ValueError("MultiObjective takes Objective instances")
        names = [o.name for o in objs]
        if len(set(names)) != len(names):
            raise ValueError(f"objective names must be unique, got {names}")
        if reference_point is not None:
            rp = [float(v) for v in reference_point]
            if len(rp) != len(objs) or not np.isfinite(rp).all():
                raise ValueError(f"reference_point needs one finite value per objective ({len(objs)}), got {reference_point!r}")
            self.reference_point: list[float] | None = rp
        else:
            self.reference_point = None
        self.weights: list[float] | None = None
        if weights is not None:
            self.weights = [float(v) for v in _weights(weights, len(objs))]
        if scalarization not in (None, "chebyshev", "weighted_sum"):
            raise ValueError(f"scalarization must be 'chebyshev' or 'weighted_sum', got {scalarization!r}")
        if scalarization is not None and weights is None:
            raise ValueError("scalarization needs weights=[...]; without weights the campaign uses qLogNEHVI")
        self.scalarization = scalarization or ("chebyshev" if weights is not None else None)
        self.objectives = objs

    @property
    def names(self) -> list[str]:
        return [o.name for o in self.objectives]

    @property
    def directions(self) -> list[str]:
        return [o.direction for o in self.objectives]

    def internal(self, Y: Any) -> np.ndarray:
        Ya = np.asarray(Y, float).reshape(-1, len(self.objectives))
        return np.column_stack([o.internal(Ya[:, i]) for i, o in enumerate(self.objectives)])

    def scalarize(self, Y: Any) -> np.ndarray:
        """Larger-is-better scalar per row (requires `weights`)."""
        if self.weights is None:
            raise ValueError("scalarize() needs MultiObjective(weights=[...])")
        Z = self.internal(Y)
        lo, hi = Z.min(axis=0), Z.max(axis=0)
        Zn = (Z - lo) / np.where(hi > lo, hi - lo, 1.0)
        if self.scalarization == "weighted_sum":
            return weighted_sum(Zn, self.weights)
        return augmented_chebyshev(Zn, self.weights)

    def to_dict(self) -> dict[str, Any]:
        return {"objectives": [o.to_dict() for o in self.objectives],
                "reference_point": self.reference_point, "weights": self.weights,
                "scalarization": self.scalarization if self.weights is not None else None}

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> MultiObjective:
        return cls([Objective.from_dict(o) for o in d["objectives"]], d.get("reference_point"),
                   d.get("weights"), d.get("scalarization"))
