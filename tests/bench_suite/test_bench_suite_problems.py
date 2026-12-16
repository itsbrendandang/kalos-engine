"""f_star of every benchmark problem is validated numerically (no trusted constants)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from kalos.bench.suite.problems import (
    EMBED_DIMS,
    MAIN_PROBLEMS,
    PROBLEMS,
    get_problem,
    initial_design,
)
from kalos.bench.suite.stats import hypervolume_2d

SINGLE = [n for n, p in PROBLEMS.items() if p.n_obj == 1]


@pytest.mark.parametrize("name", SINGLE)
def test_f_star_is_attained_at_x_star(name: str) -> None:
    p = get_problem(name)
    assert p.x_star is not None and p.f_star is not None
    assert p.space().feasible(p.x_star[None])[0]
    assert not p.failed(p.x_star[None])[0]
    assert np.all(p.x_star >= p.bounds[0]) and np.all(p.x_star <= p.bounds[1])
    assert p.true_value(p.x_star[None])[0] == pytest.approx(p.f_star, abs=2e-4)


@pytest.mark.parametrize("name", SINGLE)
def test_nothing_in_the_box_beats_f_star(name: str) -> None:
    """Global check: 20k Sobol points + L-BFGS-B polish from the best feasible ones."""
    p = get_problem(name)
    assert p.f_star is not None
    sp = p.space()
    X = initial_design(sp, 12345, 20_000)
    ok = ~p.failed(X)
    vals = p.true_value(X)[ok]
    assert vals.min() >= p.f_star - 1e-6
    cont = list(sp.cont_dims)
    best = p.f_star + 1e9
    for x0 in X[ok][np.argsort(vals)[:5]]:
        def g(z: np.ndarray, x0: np.ndarray = x0) -> float:
            x = x0.copy()
            x[cont] = z
            pen = 1e6 if (p.failed(x[None])[0] or not sp.feasible(x[None])[0]) else 0.0
            return float(p.true_value(x[None])[0]) + pen
        res = minimize(g, x0[cont], method="L-BFGS-B", bounds=list(zip(p.bounds[0, cont], p.bounds[1, cont], strict=True)))
        best = min(best, float(res.fun))
    assert best >= p.f_star - 1e-5
    if name not in ("ackley10", "rastrigin4", "hartmann6_embedded20", "ackley5"):
        # easy enough that multi-start polish must also FIND the optimum
        assert best == pytest.approx(p.f_star, abs=1e-3)


def test_x_star_polish_confirms_local_optimality() -> None:
    for name in SINGLE:
        p = get_problem(name)
        assert p.x_star is not None and p.f_star is not None
        cont = list(p.space().cont_dims)

        def g(z: np.ndarray, p=p, cont=cont) -> float:
            x = p.x_star.copy()
            x[cont] = z
            return float(p.true_value(x[None])[0])
        res = minimize(g, p.x_star[cont], method="L-BFGS-B",
                       bounds=list(zip(p.bounds[0, cont], p.bounds[1, cont], strict=True)))
        assert res.fun == pytest.approx(p.f_star, abs=1e-5), name


def test_mixed_optimum_is_in_level_zero() -> None:
    p = get_problem("mixed_branin_cat4")
    X = initial_design(p.space(), 3, 8192)
    v = p.true_value(X)
    for level in (1, 2, 3):
        assert v[X[:, 2] == level].min() > p.f_star + 0.9
    assert set(np.unique(X[:, 2])) == {0.0, 1.0, 2.0, 3.0}


def test_embedded_ignores_irrelevant_dims() -> None:
    p = get_problem("hartmann6_embedded20")
    rng = np.random.default_rng(0)
    X = rng.random((50, 20))
    X2 = X.copy()
    irrelevant = [i for i in range(20) if i not in EMBED_DIMS]
    X2[:, irrelevant] = rng.random((50, len(irrelevant)))
    assert np.allclose(p.true_value(X), p.true_value(X2))


def test_constrained_problem_structure() -> None:
    p = get_problem("constrained_branin")
    sp = p.space()
    assert not sp.feasible(np.array([[-np.pi, 12.275]]))[0]  # removed by the linear constraint
    assert p.failed(np.array([[9.42478, 2.475]]))[0]  # inside the undeclared failure disc
    assert np.isnan(p.observe(np.array([[9.42478, 2.475]]), 0, 0)[0])
    assert sp.feasible(initial_design(sp, 0, 64)).all()


def test_branin_currin_matches_botorch_and_zdt1_max_hv() -> None:
    import torch
    from botorch.test_functions.multi_objective import ZDT1, BraninCurrin

    U = np.random.default_rng(1).random((64, 2))
    bc = BraninCurrin()
    assert np.allclose(get_problem("branin_currin").true_value(U), bc(torch.as_tensor(U)).numpy(), atol=1e-9)
    assert get_problem("branin_currin").max_hv == pytest.approx(bc._max_hv)
    assert get_problem("branin_currin").ref_point == pytest.approx(tuple(bc._ref_point))
    X5 = np.random.default_rng(2).random((64, 5))
    assert np.allclose(get_problem("zdt1_5").true_value(X5), ZDT1(dim=5)(torch.as_tensor(X5)).numpy(), atol=1e-9)
    # dense sample of the true front f2 = 1 - sqrt(f1) converges to the closed-form max HV
    z = get_problem("zdt1_5")
    f1 = np.linspace(0, 1, 200_001)
    hv = hypervolume_2d(np.column_stack([f1, 1 - np.sqrt(f1)]), z.ref_point or ())
    assert hv == pytest.approx(z.max_hv, abs=1e-4)
    assert hv <= (z.max_hv or 0) + 1e-12


def test_main_tier_problems_are_final_evaluation_only() -> None:
    assert all(get_problem(n).role == "final" for n in MAIN_PROBLEMS)
