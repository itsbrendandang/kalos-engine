"""select_surrogate: leakage-free folds, the documented ranking rule, refusals (synthetic data)."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kalos.surrogates import InvalidInputError, select_surrogate
from kalos.surrogates.selection import (
    MIN_GROUPS,
    RANKING_RULE,
    _rank,
    duplicate_row_groups,
    grouped_folds,
)

CANDS = ("gp", "bayesian_linear", "random_forest")


def _linear(n: int = 30, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 3))
    return X, 2.0 * X[:, 0] - 1.5 * X[:, 1] + 0.5 * X[:, 2] + 0.2 * rng.standard_normal(n)


def _smooth(n: int = 40, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.uniform(size=(n, 2))
    return X, np.sin(6 * X[:, 0]) * np.cos(4 * X[:, 1]) + 0.02 * rng.standard_normal(n)


def test_duplicate_rows_never_straddle_folds() -> None:
    rng = np.random.default_rng(0)
    base = rng.uniform(size=(9, 2))
    X = np.vstack([base, base, base[:4]])
    groups = duplicate_row_groups(X)
    assert len(set(groups.tolist())) == 9
    for seed in range(5):
        folds = grouped_folds(len(X), groups, 4, seed)
        assert len(folds) == 4
        assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(len(X)))
        for tr, te in folds:
            assert not set(groups[tr].tolist()) & set(groups[te].tolist())
            train_rows = {tuple(r) for r in X[tr].round(6)}
            assert not any(tuple(r) in train_rows for r in X[te].round(6))
    assert not np.array_equal(grouped_folds(len(X), groups, 4, 0)[0][1], grouped_folds(len(X), groups, 4, 1)[0][1])


def test_selection_picks_linear_model_on_linear_data() -> None:
    X, y = _linear()
    report = select_surrogate(X, y, candidates=CANDS, bounds=np.array([[0.0] * 3, [1.0] * 3]), seed=0)
    assert report.status == "ok" and report.chosen == "bayesian_linear"
    assert report.table[0]["name"] == "bayesian_linear" and report.table[0]["rank"] == 1
    codes = {r["code"] for r in report.reasons}
    assert codes & {"lowest_nlpd_within_guardrail", "simplest_within_one_se_of_best_nlpd"}
    assert "point_model_ranked_on_rmse" in codes
    assert json.dumps(report.to_dict(), allow_nan=False)
    assert report.rule == RANKING_RULE


@pytest.mark.slow
def test_selection_picks_gp_on_smooth_nonlinear_function() -> None:
    X, y = _smooth()
    report = select_surrogate(X, y, candidates=CANDS, bounds=np.array([[0.0, 0.0], [1.0, 1.0]]), seed=0)
    assert report.chosen == "gp"
    gp, lin = report.row("gp"), report.row("bayesian_linear")
    assert gp["nlpd"] < lin["nlpd"] and gp["rmse"] < 0.5 * lin["rmse"]
    rf = report.row("random_forest")
    assert rf["distributional"] is False and rf["rank"] == 3 and rf["coverage_guardrail"] == "not_applicable"
    for row in report.table:
        for key in ("rmse", "spearman", "nlpd", "coverage_error", "interval_width", "fit_seconds", "predict_seconds"):
            assert row[key] is not None and np.isfinite(row[key])


def test_insufficient_data_is_an_explicit_refusal() -> None:
    X, y = _linear(4)
    report = select_surrogate(X, y, candidates=CANDS)
    assert report.status == "insufficient_data" and report.chosen is None and report.table == []
    assert report.reasons[0]["code"] == "insufficient_data" and "fix" in report.reasons[0]["detail"]
    # Many rows but only two distinct recipes: no leakage-free split can be scored.
    Xd = np.vstack([np.tile([0.1, 0.2, 0.3], (10, 1)), np.tile([0.7, 0.8, 0.9], (10, 1))])
    dup = select_surrogate(Xd, np.arange(20.0), candidates=CANDS)
    assert dup.status == "insufficient_data" and dup.n_groups == 2 < MIN_GROUPS


def test_unsupported_and_unknown_candidates_are_reported_not_dropped() -> None:
    rng = np.random.default_rng(2)
    X = rng.uniform(size=(24, 3))
    X[:, 2] = rng.integers(0, 2, size=24)
    y = X[:, 0] + X[:, 2] + 0.05 * rng.standard_normal(24)
    report = select_surrogate(X, y, candidates=("bayesian_linear", "random_forest"), cat_dims=[2])
    lin = report.row("bayesian_linear")
    assert lin["status"] == "unsupported" and lin["rank"] is None and "categorical" in lin["reason"]
    assert report.chosen == "random_forest"
    codes = [r["code"] for r in report.reasons]
    assert "candidate_unsupported" in codes and "chosen_has_no_predictive_distribution" in codes
    with pytest.raises(InvalidInputError, match="unknown surrogate"):
        select_surrogate(X, y, candidates=("nope",))
    with pytest.raises(NotImplementedError):
        select_surrogate(X, y, candidates=("multitask_gp",))


def test_explicit_groups_and_candidate_kwargs() -> None:
    X, y = _linear(24)
    groups = np.repeat(np.arange(6), 4)
    report = select_surrogate(
        X, y, groups=groups, n_splits=10,
        candidates=[("lin", "bayesian_linear", {}), ("quad", "bayesian_linear", {"quadratic": True})],
    )
    assert report.n_groups == 6 and report.n_splits == 6 and sorted(report.fold_sizes) == [4] * 6
    assert {r["name"] for r in report.table} == {"lin", "quad"}
    assert any(r["code"] == "n_splits_reduced_to_group_count" for r in report.reasons)
    with pytest.raises(InvalidInputError, match="groups has"):
        select_surrogate(X, y, groups=groups[:-1])


def _row(name: str, nlpd: float, cov: float, rmse: float, *, dist: bool = True, cx: int = 30, se: float = 0.05) -> dict:
    return {
        "name": name, "status": "ok", "reason": None, "distributional": dist, "complexity": cx, "nlpd": nlpd,
        "nlpd_se": se, "coverage": cov, "coverage_error": abs(cov - 0.9), "rmse": rmse, "rank": None,
        "uncertainty_kind": "posterior" if dist else "ensemble_spread",
    }


def test_ranking_rule_guardrail_tie_break_and_point_models() -> None:
    # Lowest NLPD but badly over-confident: demoted behind models inside the guard-rail.
    rows = [_row("overconfident", -1.0, 0.55, 0.1), _row("gp", -0.5, 0.88, 0.2), _row("lin", -0.48, 0.91, 0.21, cx=10),
            _row("forest", -9.0, 0.9, 0.05, dist=False, cx=60)]
    chosen, reasons = _rank(rows, n=100)
    codes = {r["code"] for r in reasons}
    assert chosen == "lin" and "simplest_within_one_se_of_best_nlpd" in codes  # within 1 SE of gp, simpler
    assert [r["name"] for r in rows] == ["lin", "gp", "overconfident", "forest"]
    assert "point_model_has_lower_rmse" in codes and "point_model_ranked_on_rmse" in codes
    # Outside one SE the lower NLPD wins regardless of complexity.
    chosen2, reasons2 = _rank([_row("gp", -0.5, 0.88, 0.2), _row("lin", -0.3, 0.91, 0.21, cx=10)], n=100)
    assert chosen2 == "gp" and reasons2[-1]["code"] == "lowest_nlpd_within_guardrail"
    # Nobody inside the guard-rail: still chooses by NLPD, and says so.
    chosen3, reasons3 = _rank([_row("a", 0.1, 0.5, 1.0), _row("b", 0.4, 0.4, 1.0)], n=100)
    assert chosen3 == "a" and reasons3[0]["code"] == "no_candidate_within_coverage_guardrail"


@pytest.mark.slow
def test_nested_selection_reports_outer_fold_estimate() -> None:
    X, y = _linear(36, seed=3)
    report = select_surrogate(X, y, candidates=("bayesian_linear", "bayesian_quadratic", "random_forest"),
                              n_splits=4, seed=1, nested=True)
    nested = report.nested
    assert nested is not None and nested["status"] == "ok"
    assert len(nested["inner_choices"]) == 4 and 0.0 <= nested["choice_stability"] <= 1.0
    assert nested["metrics"]["n"] == 36 and np.isfinite(nested["metrics"]["rmse"])
    plain = report.row(report.chosen)
    assert nested["optimism"]["rmse"] == pytest.approx(nested["metrics"]["rmse"] - plain["rmse"])
    again = select_surrogate(X, y, candidates=("bayesian_linear", "bayesian_quadratic", "random_forest"),
                             n_splits=4, seed=1, nested=True)
    assert again.nested["metrics"]["rmse"] == nested["metrics"]["rmse"]  # seeded and deterministic
