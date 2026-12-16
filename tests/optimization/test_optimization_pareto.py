"""Pareto utilities, objectives and scalarisation."""
from __future__ import annotations

import numpy as np
import pytest

from kalos.optimization import (
    MultiObjective,
    Objective,
    augmented_chebyshev,
    default_reference_point,
    hypervolume,
    is_pareto_efficient,
    pareto_front,
    weighted_sum,
)


def test_pareto_extraction_max_max():
    Y = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [1.0, 1.0], [2.0, 1.5]])
    assert is_pareto_efficient(Y, ["maximize", "maximize"]).tolist() == [True, True, True, False, False]
    np.testing.assert_array_equal(pareto_front(Y, ["maximize", "maximize"]), Y[:3])


def test_pareto_extraction_mixed_directions():
    # maximize the first, minimize the second
    Y = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [2.0, 3.0], [0.5, 2.0]])
    assert is_pareto_efficient(Y, ["maximize", "minimize"]).tolist() == [True, True, True, False, False]


def test_hypervolume_matches_hand_computed_2d_case():
    # Front (1,3), (2,2), (3,1) vs reference (0,0), both maximised:
    # union of rectangles = 3*1 + 2*1 + 1*1 = 6.
    Y = np.array([[1.0, 3.0], [2.0, 2.0], [3.0, 1.0], [1.0, 1.0]])
    assert hypervolume(Y, [0.0, 0.0], ["maximize", "maximize"]) == pytest.approx(6.0)
    # Same geometry with the second objective minimised (y2 -> -y2, ref 0 -> 0).
    Ymin = Y * np.array([1.0, -1.0])
    assert hypervolume(Ymin, [0.0, 0.0], ["maximize", "minimize"]) == pytest.approx(6.0)
    # One point: a single 2 x 3 rectangle.
    assert hypervolume([[2.0, 3.0]], [0.0, 0.0], ["maximize", "maximize"]) == pytest.approx(6.0)


def test_hypervolume_refuses_undominated_reference_point():
    Y = np.array([[1.0, 3.0], [2.0, 2.0]])
    with pytest.raises(ValueError, match="not dominated by any"):
        hypervolume(Y, [5.0, 5.0], ["maximize", "maximize"])
    with pytest.raises(ValueError, match="NaN/inf"):
        hypervolume([[1.0, np.nan]], [0.0, 0.0], ["maximize", "maximize"])


def test_default_reference_point_rule():
    Y = np.array([[0.0, 10.0], [10.0, 0.0]])
    np.testing.assert_allclose(default_reference_point(Y, ["maximize", "maximize"]), [-1.0, -1.0])
    np.testing.assert_allclose(default_reference_point(Y, ["maximize", "minimize"]), [-1.0, 11.0])
    assert hypervolume(Y, default_reference_point(Y, ["maximize", "minimize"]), ["maximize", "minimize"]) > 0


def test_objective_directions_and_transforms():
    y = np.array([1.0, 10.0, 100.0])
    np.testing.assert_allclose(Objective.maximize("f").internal(y), y)
    np.testing.assert_allclose(Objective.minimize("f").internal(y), -y)
    np.testing.assert_allclose(Objective.minimize("f", transform="log").model_values(y), np.log(y))
    np.testing.assert_allclose(Objective.match("f", 10.0).internal(y), [-9.0, 0.0, -90.0])
    assert Objective.minimize("f").maximize_model is False and Objective.match("f", 1.0).maximize_model is True
    with pytest.raises(ValueError, match="non-positive"):
        Objective.minimize("f", transform="log").model_values([1.0, 0.0])
    with pytest.raises(ValueError, match="direction"):
        Objective("f", "up")
    with pytest.raises(ValueError, match="transform"):
        Objective.minimize("f", transform="sqrt")
    o = Objective.match("f", 2.0, transform="log")
    assert Objective.from_dict(o.to_dict()) == o


def test_scalarisation_helpers():
    Z = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    np.testing.assert_allclose(weighted_sum(Z, [1, 1]), [0.5, 0.5, 0.5])
    np.testing.assert_allclose(weighted_sum(Z, [3, 1]), [0.75, 0.5, 0.25])
    # Chebyshev prefers the balanced point; weighted sum cannot tell them apart.
    cheb = augmented_chebyshev(Z, [1, 1], rho=0.05)
    np.testing.assert_allclose(cheb, [0.025, 0.275, 0.025])
    with pytest.raises(ValueError, match="one weight per objective"):
        weighted_sum(Z, [1, 1, 1])
    with pytest.raises(ValueError, match="non-negative"):
        augmented_chebyshev(Z, [1, -1])


def test_multiobjective_validation_and_roundtrip():
    a, b = Objective.maximize("a"), Objective.minimize("b")
    with pytest.raises(ValueError, match="at least 2"):
        MultiObjective([a])
    with pytest.raises(ValueError, match="unique"):
        MultiObjective([a, Objective.minimize("a")])
    with pytest.raises(ValueError, match="one finite value per objective"):
        MultiObjective([a, b], reference_point=[0.0])
    with pytest.raises(ValueError, match="needs weights"):
        MultiObjective([a, b], scalarization="chebyshev")
    mo = MultiObjective([a, b], weights=[2, 1], scalarization="weighted_sum")
    assert mo.weights == pytest.approx([2 / 3, 1 / 3])
    assert MultiObjective.from_dict(mo.to_dict()).to_dict() == mo.to_dict()
    # a: larger better, b: smaller better -> row 0 is best on both after normalisation
    s = mo.scalarize(np.array([[10.0, 1.0], [0.0, 5.0]]))
    np.testing.assert_allclose(s, [1.0, 0.0])
