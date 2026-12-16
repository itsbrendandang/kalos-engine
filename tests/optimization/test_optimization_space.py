"""SearchSpace / constraints: encoding round-trips, validation, sampling."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from kalos.optimization import (
    ConditionalConstraint,
    Forbidden,
    LinearConstraint,
    NonlinearConstraint,
    SearchSpace,
)


def mixed_space(constraints=None) -> SearchSpace:
    return SearchSpace(
        continuous={"x": (0.0, 1.0), "y": (-2.0, 3.0)},
        integer={"k": (1, 5)},
        discrete={"d": [0.1, 0.5, 2.0]},
        ordinal={"o": ["lo", "mid", "hi"]},
        categorical={"c": ["a", "b", "c"]},
        fixed={"operator": "A"},
        constraints=constraints,
    )


def all_constraints():
    return [
        LinearConstraint({"x": 1.0, "y": 1.0}, 2.0, "<=", name="sum"),
        NonlinearConstraint(lambda r: r["x"] * r["k"], "<=", 3.0, name="xk"),
        Forbidden({"c": "a", "o": "hi"}, name="no_a_hi"),
        Forbidden(lambda r: r["k"] == 5 and r["d"] == 2.0, name="no_k5_d2"),
        ConditionalConstraint("y", "c", ["a", "b"], name="y_if_ab"),
    ]


def test_encoding_layout_matches_core_conventions():
    s = mixed_space()
    assert s.names == ["x", "y", "k", "d", "o", "c"]
    assert s.all_names == [*s.names, "operator"]
    assert s.cat_dims == [5] and s.cat_cardinalities == [3]
    np.testing.assert_allclose(s.bounds, [[0, -2, 1, 0.1, 0, 0], [1, 3, 5, 2.0, 2, 2]])


def test_decode_encode_roundtrip_randomized():
    s = mixed_space()
    lo, hi = s.bounds
    for seed in range(50):
        rng = np.random.default_rng(seed)
        raw = lo + rng.random((40, s.dim)) * (hi - lo)
        df = s.decode(raw)
        assert bool(s.is_feasible(df).mask.all())
        X = s.encode(df)
        np.testing.assert_array_equal(X, s.snap(raw))  # decode(encode(.)) is exact
        pd.testing.assert_frame_equal(s.decode(X), df)
        np.testing.assert_array_equal(s.snap(X), X)  # snap is idempotent
        assert set(df["k"]) <= {1, 2, 3, 4, 5} and set(df["d"]) <= {0.1, 0.5, 2.0}
        assert set(df["o"]) <= {"lo", "mid", "hi"} and set(df["c"]) <= {"a", "b", "c"}
        assert (df["operator"] == "A").all()


def test_decode_clips_out_of_box_values_into_bounds():
    s = mixed_space()
    df = s.decode(np.array([[9.0, -9.0, 99.0, 1.4, 7.0, -3.0]]))
    assert df.iloc[0].to_dict() == {"x": 1.0, "y": -2.0, "k": 5, "d": 2.0, "o": "hi", "c": "a", "operator": "A"}


@pytest.mark.parametrize(
    "row, needle",
    [
        ({"x": 1.5}, "'x'"),
        ({"k": 2.5}, "not an integer"),
        ({"d": 0.3}, "allowed discrete values"),
        ({"c": "zzz"}, "not one of its levels"),
        ({"o": "huge"}, "not one of its levels"),
        ({"x": float("nan")}, "finite"),
        ({"operator": "B"}, "fixed"),
    ],
)
def test_encode_errors_name_parameter_and_value(row, needle):
    s = mixed_space()
    base = {"x": 0.5, "y": 0.0, "k": 2, "d": 0.5, "o": "mid", "c": "b"}
    with pytest.raises(ValueError, match=needle):
        s.encode([{**base, **row}])


def test_missing_column_error_lists_columns():
    with pytest.raises(ValueError, match=r"missing parameter column\(s\) \['y'"):
        mixed_space().encode([{"x": 0.1}])


@pytest.mark.parametrize(
    "kwargs, needle",
    [
        ({"continuous": {"x": (1.0, 1.0)}}, "lower < upper"),
        ({"continuous": {"x": (0.0, float("inf"))}}, "finite"),
        ({"integer": {"k": (0.5, 3)}}, "whole numbers"),
        ({"categorical": {"c": ["a"]}}, "at least 2 levels"),
        ({"categorical": {"c": ["a", "a"]}}, "duplicate levels"),
        ({"discrete": {"d": [1.0]}}, "at least 2 distinct"),
        ({"continuous": {"x": (0, 1)}, "fixed": {"x": 1}}, "more than once"),
        ({"fixed": {"z": 1}}, "no free parameter"),
    ],
)
def test_invalid_space_definitions(kwargs, needle):
    with pytest.raises(ValueError, match=needle):
        SearchSpace(**kwargs)


def test_contradictory_linear_constraints_raise():
    with pytest.raises(ValueError, match="contradictory"):
        SearchSpace(
            continuous={"x": (0, 1), "y": (0, 1)},
            constraints=[LinearConstraint({"x": 1, "y": 1}, 1.5, ">="), LinearConstraint({"x": 1, "y": 1}, 0.5, "<=")],
        )
    with pytest.raises(ValueError, match="contradictory"):
        SearchSpace(continuous={"x": (0, 1)}, constraints=[LinearConstraint({"x": 1}, 5.0, "==")])


def test_invalid_constraints_raise():
    with pytest.raises(ValueError, match="unknown parameter 'nope'"):
        SearchSpace(continuous={"x": (0, 1)}, constraints=[LinearConstraint({"nope": 1}, 1.0)])
    with pytest.raises(ValueError, match="categorical/ordinal"):
        SearchSpace(continuous={"x": (0, 1)}, categorical={"c": ["a", "b"]},
                    constraints=[LinearConstraint({"c": 1}, 1.0)])
    with pytest.raises(ValueError, match="sense"):
        LinearConstraint({"x": 1}, 1.0, "<")
    with pytest.raises(ValueError, match="all coefficients are zero"):
        LinearConstraint({"x": 0}, 1.0)
    with pytest.raises(ValueError, match="not levels"):
        SearchSpace(continuous={"x": (0, 1)}, categorical={"c": ["a", "b"]},
                    constraints=[ConditionalConstraint("x", "c", ["zzz"])])
    with pytest.raises(ValueError, match="unique name"):
        SearchSpace(continuous={"x": (0, 1)},
                    constraints=[LinearConstraint({"x": 1}, 1.0, name="a"), LinearConstraint({"x": 1}, 0.9, name="a")])


def test_is_feasible_reports_each_violation():
    s = mixed_space(all_constraints())
    ok = {"x": 0.2, "y": 0.5, "k": 2, "d": 0.5, "o": "mid", "c": "b"}
    rows = [
        ok,
        {**ok, "x": 1.0, "y": 1.5},          # sum = 2.5 > 2
        {**ok, "x": 0.9, "k": 4},            # x*k = 3.6 > 3
        {**ok, "c": "a", "o": "hi"},         # forbidden combination
        {**ok, "k": 5, "d": 2.0},            # forbidden predicate
        {**ok, "c": "c", "y": 0.5},          # y inactive but not canonical (-2.0)
        {**ok, "c": "c", "y": -2.0},         # y inactive and canonical: fine
        {**ok, "x": 7.0},                    # out of bounds
    ]
    mask, viol = s.is_feasible(rows)
    assert mask.tolist() == [True, False, False, False, False, False, True, False]
    assert viol["sum"].tolist() == [False, True, False, False, False, False, False, False]
    assert viol["xk"][2] and viol["no_a_hi"][3] and viol["no_k5_d2"][4] and viol["y_if_ab"][5]
    assert viol["bounds"].tolist() == [False] * 7 + [True]
    assert s.contains(ok) and not s.contains(rows[1]) and not s.contains({"x": 1})


def test_conditional_parameter_is_canonicalised_on_decode():
    s = mixed_space(all_constraints())
    X = s.encode([{"x": 0.2, "y": 2.5, "k": 2, "d": 0.5, "o": "mid", "c": "b"}])
    X[0, s.names.index("c")] = 2.0  # switch to level "c": y becomes inactive
    assert s.decode(X)["y"].iloc[0] == -2.0


@pytest.mark.parametrize("method", ["sobol", "lhs", "random"])
def test_sample_is_feasible_distinct_and_seeded(method):
    s = mixed_space(all_constraints())
    for seed in range(20):
        df = s.sample(16, method=method, seed=seed)
        assert len(df) == 16 and bool(s.is_feasible(df).mask.all())
        assert not df.duplicated().any()
        pd.testing.assert_frame_equal(df, s.sample(16, method=method, seed=seed))
    assert not s.sample(8, method, seed=1).equals(s.sample(8, method, seed=2))


def test_sample_with_linear_equality_lands_on_the_hyperplane():
    s = SearchSpace(continuous={"a": (0, 1), "b": (0, 1), "c": (0, 1)},
                    constraints=[LinearConstraint({"a": 1, "b": 1, "c": 1}, 1.0, "==", name="mix")])
    df = s.sample(20, seed=0)
    np.testing.assert_allclose(df[["a", "b", "c"]].sum(axis=1), 1.0, atol=1e-6)


def test_sample_reports_when_too_few_feasible_points():
    s = SearchSpace(integer={"k": (1, 3)}, ordinal={"o": ["lo", "hi"]})  # 6 points in total
    assert len(s.sample(6, seed=0)) == 6
    with pytest.raises(ValueError, match="only 6 distinct feasible"):
        s.sample(7, seed=0)
    with pytest.raises(ValueError, match="sample method"):
        s.sample(2, method="grid")


def test_large_categorical_space_roundtrip():
    levels = [f"L{i}" for i in range(50)]
    s = SearchSpace(continuous={"x": (0, 1)}, categorical={"c": levels})
    assert s.cat_cardinalities == [50]
    df = s.sample(256, seed=3)
    assert set(df["c"]) <= set(levels) and len(set(df["c"])) > 40
    pd.testing.assert_frame_equal(s.decode(s.encode(df)), df)


def test_to_dict_from_dict_roundtrip_and_callable_resupply():
    cons = all_constraints()
    s = mixed_space(cons)
    d = s.to_dict()
    with pytest.raises(ValueError, match="callables="):
        SearchSpace.from_dict(d)
    s2 = SearchSpace.from_dict(d, callables={"xk": cons[1].fn, "no_k5_d2": cons[3].predicate})
    assert s2.to_dict() == d
    pd.testing.assert_frame_equal(s.sample(12, seed=5), s2.sample(12, seed=5))


def test_linear_inequalities_for_optimizer_only_passes_continuous_ones():
    s = mixed_space([LinearConstraint({"x": 1.0, "y": 1.0}, 2.0, "<=", name="sum"),
                     LinearConstraint({"x": 1.0, "k": 1.0}, 5.0, "<=", name="with_int")])
    lin, complete = s.linear_inequalities_for_optimizer()
    assert lin == [([0, 1], [-1.0, -1.0], -2.0)] and complete is False
