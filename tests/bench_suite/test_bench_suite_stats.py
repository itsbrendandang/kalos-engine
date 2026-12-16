"""Statistics against hand-computed cases."""
from __future__ import annotations

import math

import pytest

from kalos.bench.suite import stats


def test_describe_hand_case() -> None:
    d = stats.describe([1, 2, 3, 4])
    assert d["n"] == 4 and d["median"] == 2.5 and d["mean"] == 2.5
    assert d["std"] == pytest.approx(math.sqrt(5 / 3))
    assert d["iqr"] == pytest.approx(3.25 - 1.75)
    assert stats.describe([7.0])["std"] == 0.0 and stats.describe([])["n"] == 0


def test_log_regret_auc_hand_case() -> None:
    # log10 = [0, -1, -2] -> trapezoids (-0.5, -1.5) -> area -2 over horizon 2 -> -1
    assert stats.log_regret_auc([1.0, 0.1, 0.01]) == pytest.approx(-1.0)
    assert stats.log_regret_auc([0.0, 0.0]) == pytest.approx(-8.0)  # floored at 1e-8
    assert stats.log_regret_auc([100.0]) == pytest.approx(2.0)


def test_evals_to_target() -> None:
    assert stats.evals_to_target([5, 3, 0.9, 0.2], init_regret=10, fraction=0.1) == 3
    assert stats.evals_to_target([5, 3, 0.9, 0.2], init_regret=10, fraction=0.1, q=4) == 12
    assert stats.evals_to_target([5, 3], init_regret=10, fraction=0.1) is None


def test_paired_bootstrap_ci() -> None:
    a, b = [3.0, 4.0, 5.0, 6.0], [1.0, 2.0, 3.0, 4.0]  # every difference is exactly 2
    assert stats.paired_bootstrap_median_diff(a, b) == (2.0, 2.0, 2.0)
    med, lo, hi = stats.paired_bootstrap_median_diff([1, 2, 3, 4, 5], [0, 0, 0, 0, 0], seed=1)
    assert med == 3.0 and 1.0 <= lo <= 3.0 <= hi <= 5.0
    assert stats.paired_bootstrap_median_diff([1, 2, 3, 4, 5], [0] * 5, seed=1) == (med, lo, hi)  # seeded


def test_wilcoxon_and_rank_biserial_hand_case() -> None:
    a, b = [1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 4.0, 6.0, 8.0, 4.5]
    # d = [-1, -2, -3, -4, 0.5]; |d| ranks = [2, 3, 4, 5, 1]; W+ = 1, W- = 14
    assert stats.rank_biserial(a, b) == pytest.approx((1 - 14) / 15)
    # exact two-sided p: P(W+ <= 1) * 2 = 2 * 2/32
    assert stats.wilcoxon_p(a, b) == pytest.approx(0.125)
    assert stats.wilcoxon_p([1, 2], [1, 2]) == 1.0 and stats.rank_biserial([1, 2], [1, 2]) == 0.0
    assert stats.win_tie_loss(a + [9.0], b + [9.0]) == (4, 1, 1)


def test_cliffs_delta_hand_case() -> None:
    assert stats.cliffs_delta([1, 2], [3, 4]) == -1.0
    # pairs: (1,2)<,(1,0)>,(3,2)>,(3,0)> -> (3 - 1) / 4
    assert stats.cliffs_delta([1, 3], [2, 0]) == pytest.approx(0.5)


def test_holm_hand_case() -> None:
    out = stats.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})
    assert stats.holm({"a": 0.9, "b": 0.8}) == pytest.approx({"b": 1.0, "a": 1.0})


def test_hypervolume_2d_hand_case() -> None:
    assert stats.hypervolume_2d([[1, 1]], (2, 2)) == 1.0
    # (0,1) and (1,0) w.r.t. (2,2): 2*1 + 1*1 = 3 ; dominated (1.5,1.5) adds nothing
    assert stats.hypervolume_2d([[0, 1], [1, 0], [1.5, 1.5]], (2, 2)) == 3.0
    assert stats.hypervolume_2d([[3, 0]], (2, 2)) == 0.0 and stats.hypervolume_2d([], (2, 2)) == 0.0


def test_paired_uses_shared_seeds_only() -> None:
    p = stats.paired({0: 1.0, 1: 2.0, 2: 9.0}, {0: 2.0, 1: 4.0, 5: 0.0})
    assert p["n"] == 2 and p["median_diff"] == -1.5 and (p["win"], p["tie"], p["loss"]) == (2, 0, 0)
    assert stats.paired({0: 1.0}, {1: 1.0}) == {"n": 0}
