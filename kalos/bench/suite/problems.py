"""Benchmark problems with known optima (all SYNTHETIC; everything is minimised).

A `Problem` owns the noiseless objective `f`, the optimum `f_star` and the noise
model. An optimiser never receives a `Problem`: it receives `problem.space()`, a
`SearchSpace` that carries only bounds, categorical structure and the linear
constraints known a priori. That split is how "no method sees f_star" is enforced
in code rather than by convention.

Noise is a pure function of (problem, seed, evaluation index): every method that
runs the same (problem, seed) gets the same standard-normal draw at evaluation k.
For the heteroscedastic model the draw is identical and only its scale depends on
where the method chose to evaluate.

Limitations: the mixed, constrained and embedded problems are constructions of this
suite (built from Branin / Hartmann6 so their optima are known exactly); they are
not standard literature benchmarks. `f_star` values are validated numerically in
`tests/bench_suite/test_bench_suite_problems.py`.
"""
from __future__ import annotations

import zlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy.stats import qmc

Array = np.ndarray


@dataclass(frozen=True)
class LinearConstraint:
    """`sum_k coefficients[k] * x[indices[k]] <= rhs` in raw units, known a priori."""

    indices: tuple[int, ...]
    coefficients: tuple[float, ...]
    rhs: float

    def slack(self, X: Array) -> Array:
        """rhs - lhs per row; negative means violated."""
        X = np.atleast_2d(np.asarray(X, float))
        return self.rhs - X[:, list(self.indices)] @ np.asarray(self.coefficients, float)


@dataclass(frozen=True)
class NoiseModel:
    """Observation noise added to the noiseless value.

    kind: "none" | "homoscedastic" | "heteroscedastic" | "outliers".
      homoscedastic   y = f + sigma * z
      heteroscedastic y = f + sigma * (0.25 + 1.5 * u0) * z, u0 = first coordinate
                      rescaled to [0, 1] (noise sd grows 7x across the box)
      outliers        y = f + sigma * z, and with probability `outlier_prob` an extra
                      `outlier_scale * sigma * sign` shift
    z, the outlier coin and the sign are drawn from a generator keyed by
    (problem name, seed, evaluation index) only.
    """

    kind: str = "none"
    sigma: float = 0.0
    outlier_prob: float = 0.05
    outlier_scale: float = 10.0


@dataclass(frozen=True)
class SearchSpace:
    """What an optimiser is allowed to know about a problem. No objective, no optimum."""

    name: str
    bounds: Array  # (2, d): [lower_row, upper_row]; categorical dims hold codes 0..card-1
    cat_dims: tuple[int, ...] = ()
    cardinalities: tuple[int, ...] = ()
    constraints: tuple[LinearConstraint, ...] = ()
    n_obj: int = 1

    @property
    def dim(self) -> int:
        return int(self.bounds.shape[1])

    @property
    def cont_dims(self) -> tuple[int, ...]:
        return tuple(i for i in range(self.dim) if i not in self.cat_dims)

    def feasible(self, X: Array) -> Array:
        """Row mask: inside every a-priori linear constraint (tolerance 1e-9)."""
        X = np.atleast_2d(np.asarray(X, float))
        ok = np.ones(len(X), dtype=bool)
        for c in self.constraints:
            ok &= c.slack(X) >= -1e-9
        return ok

    def from_unit(self, U: Array) -> Array:
        """Map unit-cube rows to the box; categorical dims become integer codes."""
        U = np.atleast_2d(np.asarray(U, float))
        lo, hi = self.bounds[0], self.bounds[1]
        X = lo + U * (hi - lo)
        for j, card in zip(self.cat_dims, self.cardinalities, strict=True):
            X[:, j] = np.minimum(np.floor(U[:, j] * card), card - 1)
        return X


@dataclass(frozen=True)
class Problem:
    """A minimisation problem with a known optimum.

    f maps (n, d) -> (n,) for single-objective problems and (n, d) -> (n, n_obj) for
    multi-objective ones, and is NOISELESS. `failure` (optional) marks rows inside a
    region the optimiser is not told about, where the evaluation fails (returns NaN).
    """

    name: str
    bounds: Array
    f: Callable[[Array], Array]
    f_star: float | None
    category: str
    cat_dims: tuple[int, ...] = ()
    cardinalities: tuple[int, ...] = ()
    constraints: tuple[LinearConstraint, ...] = ()
    noise_model: NoiseModel = field(default_factory=NoiseModel)
    x_star: Array | None = None
    failure: Callable[[Array], Array] | None = None
    n_obj: int = 1
    ref_point: tuple[float, ...] | None = None
    max_hv: float | None = None
    role: str = "final"  # "tuning" problems may be used to pick configs; "final" never

    @property
    def dim(self) -> int:
        return int(self.bounds.shape[1])

    def space(self) -> SearchSpace:
        return SearchSpace(self.name, self.bounds.copy(), self.cat_dims, self.cardinalities,
                           self.constraints, self.n_obj)

    def true_value(self, X: Array) -> Array:
        return np.asarray(self.f(np.atleast_2d(np.asarray(X, float))), float)

    def failed(self, X: Array) -> Array:
        X = np.atleast_2d(np.asarray(X, float))
        if self.failure is None:
            return np.zeros(len(X), dtype=bool)
        return np.asarray(self.failure(X), dtype=bool)

    def noise(self, X: Array, seed: int, start_index: int) -> Array:
        """Noise for rows evaluated as evaluations start_index, start_index+1, ..."""
        X = np.atleast_2d(np.asarray(X, float))
        nm = self.noise_model
        out = np.zeros(len(X))
        if nm.kind == "none" or nm.sigma == 0.0:
            return out
        for i in range(len(X)):
            z, coin, sign = noise_draw(self.name, seed, start_index + i)
            scale = nm.sigma
            if nm.kind == "heteroscedastic":
                lo, hi = self.bounds[0, 0], self.bounds[1, 0]
                scale = nm.sigma * (0.25 + 1.5 * (X[i, 0] - lo) / (hi - lo))
            elif nm.kind not in ("homoscedastic", "outliers"):
                raise ValueError(f"unknown noise kind {nm.kind!r}")
            out[i] = scale * z
            if nm.kind == "outliers" and coin < nm.outlier_prob:
                out[i] += nm.outlier_scale * nm.sigma * sign
        return out

    def observe(self, X: Array, seed: int, start_index: int) -> Array:
        """Noisy observation; NaN where the evaluation fails. Single-objective only adds noise
        to the scalar; multi-objective problems here are noiseless."""
        y = self.true_value(X)
        if self.n_obj == 1:
            y = y + self.noise(X, seed, start_index)
        bad = self.failed(X)
        y = y.astype(float)
        y[bad] = np.nan
        return y


def _key(name: str) -> int:
    return zlib.crc32(name.encode())


def noise_draw(name: str, seed: int, index: int) -> tuple[float, float, float]:
    """(standard normal, uniform coin, +-1 sign) for evaluation `index` of (name, seed)."""
    rng = np.random.default_rng([_key(name), int(seed), int(index), 7919])
    z = float(rng.standard_normal())
    coin = float(rng.random())
    sign = 1.0 if rng.random() < 0.5 else -1.0
    return z, coin, sign


def initial_design(space: SearchSpace, seed: int, n: int) -> Array:
    """The shared initial design for (problem, seed): scrambled Sobol, a-priori feasible.

    Every method that runs (problem, seed) is handed exactly these rows. With linear
    constraints, Sobol points are drawn in order and infeasible ones skipped.
    """
    eng = qmc.Sobol(d=space.dim, scramble=True, seed=np.random.default_rng([_key(space.name), int(seed), 101]))
    rows: list[Array] = []
    for _ in range(64):
        X = space.from_unit(eng.random(max(n, 8)))
        rows.extend(X[space.feasible(X)])
        if len(rows) >= n:
            return np.asarray(rows[:n], float)
    raise RuntimeError(f"could not draw {n} feasible initial points for {space.name}")


# ---------------------------------------------------------------------------- functions
def branin(X: Array) -> Array:
    x1, x2 = X[:, 0], X[:, 1]
    b, c = 5.1 / (4 * np.pi**2), 5 / np.pi
    return (x2 - b * x1**2 + c * x1 - 6) ** 2 + 10 * (1 - 1 / (8 * np.pi)) * np.cos(x1) + 10


BRANIN_FSTAR = 0.39788735772973816

_H3_A = np.array([[3.0, 10, 30], [0.1, 10, 35], [3.0, 10, 30], [0.1, 10, 35]])
_H3_P = 1e-4 * np.array([[3689, 1170, 2673], [4699, 4387, 7470], [1091, 8732, 5547], [381, 5743, 8828]])
_H6_A = np.array([[10, 3, 17, 3.5, 1.7, 8], [0.05, 10, 17, 0.1, 8, 14],
                  [3, 3.5, 1.7, 10, 17, 8], [17, 8, 0.05, 10, 0.1, 14]])
_H6_P = 1e-4 * np.array([[1312, 1696, 5569, 124, 8283, 5886], [2329, 4135, 8307, 3736, 1004, 9991],
                         [2348, 1451, 3522, 2883, 3047, 6650], [4047, 8828, 8732, 5743, 1091, 381]])
_H_ALPHA = np.array([1.0, 1.2, 3.0, 3.2])


def _hartmann(X: Array, A: Array, P: Array) -> Array:
    inner = np.einsum("kj,nkj->nk", A, (X[:, None, :] - P[None, :, :]) ** 2)
    return -(np.exp(-inner) @ _H_ALPHA)


def hartmann3(X: Array) -> Array:
    return _hartmann(X, _H3_A, _H3_P)


def hartmann6(X: Array) -> Array:
    return _hartmann(X, _H6_A, _H6_P)


H3_FSTAR, H6_FSTAR = -3.86278214782076, -3.32236801141551
H3_XSTAR = np.array([0.114614, 0.555649, 0.852547])
H6_XSTAR = np.array([0.20169, 0.150011, 0.476874, 0.275332, 0.311652, 0.6573])


def ackley(X: Array) -> Array:
    d = X.shape[1]
    return (-20 * np.exp(-0.2 * np.sqrt((X**2).sum(1) / d)) - np.exp(np.cos(2 * np.pi * X).sum(1) / d)
            + 20 + np.e)


def rosenbrock(X: Array) -> Array:
    return (100 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1 - X[:, :-1]) ** 2).sum(1)


def rastrigin(X: Array) -> Array:
    return 10 * X.shape[1] + (X**2 - 10 * np.cos(2 * np.pi * X)).sum(1)


def levy(X: Array) -> Array:
    w = 1 + (X - 1) / 4
    mid = ((w[:, :-1] - 1) ** 2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1) ** 2)).sum(1)
    return (np.sin(np.pi * w[:, 0]) ** 2 + mid
            + (w[:, -1] - 1) ** 2 * (1 + np.sin(2 * np.pi * w[:, -1]) ** 2))


def styblinski_tang(X: Array) -> Array:
    return 0.5 * (X**4 - 16 * X**2 + 5 * X).sum(1)


ST_FSTAR_PER_DIM, ST_XSTAR = -39.16616570377142, -2.903534027771177


def beale(X: Array) -> Array:
    x, y = X[:, 0], X[:, 1]
    return (1.5 - x + x * y) ** 2 + (2.25 - x + x * y**2) ** 2 + (2.625 - x + x * y**3) ** 2


def currin(U: Array) -> Array:
    """Currin exponential on [0,1]^2 (as used in the Branin-Currin pair)."""
    x1, x2 = U[:, 0], U[:, 1]
    with np.errstate(divide="ignore", over="ignore"):
        factor = np.where(x2 > 0, 1 - np.exp(-1 / (2 * np.where(x2 > 0, x2, 1.0))), 1.0)
    num = 2300 * x1**3 + 1900 * x1**2 + 2092 * x1 + 60
    den = 100 * x1**3 + 500 * x1**2 + 4 * x1 + 20
    return factor * num / den


def branin_currin(U: Array) -> Array:
    """Two objectives on [0,1]^2: Branin with inputs rescaled to its native box, and Currin."""
    Xb = np.column_stack([15 * U[:, 0] - 5, 15 * U[:, 1]])
    return np.column_stack([branin(Xb), currin(U)])


def zdt1(X: Array) -> Array:
    f1 = X[:, 0]
    g = 1 + 9 * X[:, 1:].mean(1)
    return np.column_stack([f1, g * (1 - np.sqrt(f1 / g))])


# ---------------------------------------------------------------------------- registry
def _box(lo: float, hi: float, d: int) -> Array:
    return np.array([[lo] * d, [hi] * d], float)


EMBED_DIMS = (1, 4, 7, 10, 13, 17)  # the 6 relevant coordinates of the 20-D embedding
MIXED_SHIFT = (0.0, 2.0, 5.0, 1.0)  # additive offset per level of the categorical


def _mixed(X: Array) -> Array:
    """Branin in (x1, x2) plus a 4-level categorical (column 2).

    level 0: branin(x1, x2)            <- holds the global optimum, f* = Branin f*
    level 1: branin(x1, 15 - x2) + 2   (mirrored surface)
    level 2: 1.5 * branin(x1, x2) + 5
    level 3: branin(5 - x1, x2) + 1    (mirrored in x1; evaluated outside Branin's native
                                        x1 range is avoided by clipping to [-5, 10])
    """
    c = np.rint(X[:, 2]).astype(int)
    x1, x2 = X[:, 0], X[:, 1]
    v0 = branin(np.column_stack([x1, x2]))
    v1 = branin(np.column_stack([x1, 15 - x2])) + MIXED_SHIFT[1]
    v2 = 1.5 * v0 + MIXED_SHIFT[2]
    v3 = branin(np.column_stack([np.clip(5 - x1, -5, 10), x2])) + MIXED_SHIFT[3]
    return np.choose(c, [v0, v1, v2, v3])


def _mixed_h3(X: Array) -> Array:
    """Hartmann-3 in (x1, x2, x3) plus a 3-level categorical (column 3). Development problem.

    level 0: hartmann3(x)               <- holds the global optimum, f* = Hartmann-3 f*
    level 1: hartmann3(1 - x) + 0.5     (mirrored surface)
    level 2: 0.7 * hartmann3(x) + 0.3
    """
    c = np.rint(X[:, 3]).astype(int)
    x = X[:, :3]
    v0 = hartmann3(x)
    return np.choose(c, [v0, hartmann3(1.0 - x) + 0.5, 0.7 * v0 + 0.3])


CONSTR_HOLE_CENTER, CONSTR_HOLE_RADIUS = (9.42478, 2.475), 2.0


def _constr_failure(X: Array) -> Array:
    return np.hypot(X[:, 0] - CONSTR_HOLE_CENTER[0], X[:, 1] - CONSTR_HOLE_CENTER[1]) < CONSTR_HOLE_RADIUS


def _build() -> dict[str, Problem]:
    P: dict[str, Problem] = {}

    def add(p: Problem) -> None:
        P[p.name] = p

    branin_box = np.array([[-5.0, 0.0], [10.0, 15.0]])
    add(Problem("branin", branin_box, branin, BRANIN_FSTAR, "synthetic", x_star=np.array([np.pi, 2.275])))
    add(Problem("hartmann3", _box(0, 1, 3), hartmann3, H3_FSTAR, "synthetic", x_star=H3_XSTAR))
    add(Problem("hartmann6", _box(0, 1, 6), hartmann6, H6_FSTAR, "synthetic", x_star=H6_XSTAR))
    # Asymmetric boxes so the optimum is never the box centre (a centre-first design would
    # otherwise hit it by construction).
    for d in (2, 5, 10):
        add(Problem(f"ackley{d}", _box(-16.384, 32.768, d), ackley, 0.0, "synthetic", x_star=np.zeros(d),
                    role="tuning" if d == 2 else "final"))
    for d in (2, 4):
        add(Problem(f"rosenbrock{d}", _box(-2.048, 2.048, d), rosenbrock, 0.0, "synthetic",
                    x_star=np.ones(d), role="tuning" if d == 2 else "final"))
    for d in (4,):
        add(Problem(f"rastrigin{d}", _box(-3.12, 5.12, d), rastrigin, 0.0, "synthetic", x_star=np.zeros(d)))
        add(Problem(f"levy{d}", _box(-5.0, 10.0, d), levy, 0.0, "synthetic", x_star=np.ones(d)))
        add(Problem(f"styblinski_tang{d}", _box(-5.0, 5.0, d), styblinski_tang, ST_FSTAR_PER_DIM * d,
                    "synthetic", x_star=np.full(d, ST_XSTAR)))
    add(Problem("beale", _box(-4.5, 4.5, 2), beale, 0.0, "synthetic", x_star=np.array([3.0, 0.5]),
                role="tuning"))

    # Noisy variants. sigma = 0.2 is ~6% of Hartmann6's range (|f*| = 3.32).
    for kind in ("homoscedastic", "heteroscedastic", "outliers"):
        add(Problem(f"hartmann6_noisy_{kind}", _box(0, 1, 6), hartmann6, H6_FSTAR, "noisy",
                    noise_model=NoiseModel(kind, 0.2), x_star=H6_XSTAR))

    add(Problem("mixed_branin_cat4", np.array([[-5.0, 0.0, 0.0], [10.0, 15.0, 3.0]]), _mixed, BRANIN_FSTAR,
                "mixed", cat_dims=(2,), cardinalities=(4,), x_star=np.array([np.pi, 2.275, 0.0])))

    add(Problem("mixed_hartmann3_cat3", np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 2.0]]), _mixed_h3,
                H3_FSTAR, "mixed", cat_dims=(3,), cardinalities=(3,), x_star=np.append(H3_XSTAR, 0.0),
                role="tuning"))

    # Constrained Branin: x2 - x1 <= 10 removes the (-pi, 12.275) optimum; an undeclared
    # failure disc of radius 2 covers the (9.42478, 2.475) optimum. (pi, 2.275) remains.
    add(Problem("constrained_branin", branin_box, branin, BRANIN_FSTAR, "constrained",
                constraints=(LinearConstraint((1, 0), (1.0, -1.0), 10.0),), failure=_constr_failure,
                x_star=np.array([np.pi, 2.275])))

    def embedded(X: Array) -> Array:
        return hartmann6(X[:, list(EMBED_DIMS)])

    xs = np.full(20, 0.5)
    xs[list(EMBED_DIMS)] = H6_XSTAR
    add(Problem("hartmann6_embedded20", _box(0, 1, 20), embedded, H6_FSTAR, "high_dim", x_star=xs))

    # Multi-objective. Max hypervolume: ZDT1 is exact for the continuous front
    # f2 = 1 - sqrt(f1) with reference (11, 11): (11 - 1 + 2/3) + 10 * 11. The
    # Branin-Currin value is BoTorch's published constant for reference (18, 6).
    add(Problem("branin_currin", _box(0, 1, 2), branin_currin, None, "multi_objective", n_obj=2,
                ref_point=(18.0, 6.0), max_hv=59.36011874867746))
    add(Problem("zdt1_5", _box(0, 1, 5), zdt1, None, "multi_objective", n_obj=2,
                ref_point=(11.0, 11.0), max_hv=120.0 + 2.0 / 3.0))
    return P


PROBLEMS: dict[str, Problem] = _build()

MAIN_PROBLEMS = ("branin", "hartmann3", "hartmann6", "ackley5", "rosenbrock4", "levy4",
                 "styblinski_tang4", "hartmann6_noisy_homoscedastic", "mixed_branin_cat4",
                 "hartmann6_embedded20")
SMOKE_PROBLEMS = ("branin", "mixed_branin_cat4")
EXTRA_PROBLEMS = ("constrained_branin", "branin_currin", "zdt1_5")
TUNING_PROBLEMS = tuple(n for n, p in PROBLEMS.items() if p.role == "tuning")
DEV_PROBLEMS = (*TUNING_PROBLEMS, "rastrigin4", "ackley10")
assert not set(DEV_PROBLEMS) & set(MAIN_PROBLEMS)


def get_problem(name: str) -> Problem:
    try:
        return PROBLEMS[name]
    except KeyError:
        raise KeyError(f"unknown problem {name!r}; choose from {sorted(PROBLEMS)}") from None


def default_n_init(dim: int) -> int:
    """Initial-design size: 2(d+1), capped at 20."""
    return min(2 * (dim + 1), 20)
