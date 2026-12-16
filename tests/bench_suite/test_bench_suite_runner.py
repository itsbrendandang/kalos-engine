"""End-to-end units, crash recording and resumability."""
from __future__ import annotations

import json

import numpy as np
import pytest

from kalos.bench.suite import runner
from kalos.bench.suite.adapters import METHODS, Optimizer


def test_random_end_to_end_record_shape() -> None:
    r = runner.run_unit("hartmann3", "random", seed=1, n_iter=3, q=2)
    assert r["status"] == "ok" and r["n_init"] == 8 and r["rounds_completed"] == 3
    for k in ("best_true", "regret", "cum_regret", "ask_s", "tell_s"):
        assert len(r[k]) == 3
    assert r["regret"][-1] == pytest.approx(r["best_true"][-1] - r["f_star"]) and r["regret"][-1] >= 0
    assert r["cum_regret"] == sorted(r["cum_regret"]) and r["peak_rss_mb"] > 1
    assert r["final_regret"] <= r["init_best_true"] - r["f_star"] + 1e-12
    json.dumps(r)  # serialisable
    assert runner.run_unit("hartmann3", "random", seed=1, n_iter=3, q=2)["best_true"] == r["best_true"]


@pytest.mark.slow
def test_kalos_baseline_end_to_end_three_iterations() -> None:
    r = runner.run_unit("branin", "kalos_baseline", seed=0, n_iter=3, q=1)
    assert r["status"] == "ok", r["error"]
    assert r["rounds_completed"] == 3 and all(t > 0 for t in r["ask_s"])
    assert all(f is not None and f > 0 for f in r["fit_s"]) and all(a is not None for a in r["acq_s"])


class _Crasher(Optimizer):
    name = "crasher"

    def tell(self, X, y) -> None:
        return None

    def ask(self, q, pending):
        self.round += 1
        if self.round == 3:
            raise FloatingPointError("cholesky blew up")
        return np.tile(self.space.bounds.mean(0), (q, 1))


def test_crash_is_a_recorded_failure_with_partial_curve(monkeypatch) -> None:
    monkeypatch.setitem(METHODS, "crasher", _Crasher)
    r = runner.run_unit("branin", "crasher", seed=0, n_iter=5)
    assert r["status"] == "failed" and "FloatingPointError: cholesky blew up" in r["error"]
    assert r["rounds_completed"] == 2 and "Traceback" in r["traceback"]


def test_out_of_box_or_wrong_shape_ask_is_a_failure(monkeypatch) -> None:
    class Bad(_Crasher):
        name = "bad"

        def ask(self, q, pending):
            return np.tile(self.space.bounds[1] + 1.0, (q, 1))

    monkeypatch.setitem(METHODS, "bad", Bad)
    r = runner.run_unit("branin", "bad", seed=0, n_iter=2)
    assert r["status"] == "failed" and "outside the box" in r["error"]


def test_failed_evaluations_and_violations_are_counted(monkeypatch) -> None:
    class Hole(_Crasher):
        name = "hole"

        def ask(self, q, pending):
            self.round += 1
            pts = {1: [9.42478, 2.475], 2: [-3.0, 14.0]}  # failure disc; violates x2 - x1 <= 10
            return np.array([pts.get(self.round, [3.0, 2.0])] * q)

    monkeypatch.setitem(METHODS, "hole", Hole)
    r = runner.run_unit("constrained_branin", "hole", seed=0, n_iter=3)
    assert r["status"] == "ok" and r["n_constraint_violations"] == 1
    init_failed = r["n_failed_evaluations"] - 1
    assert init_failed >= 0
    assert r["best_true"][0] == r["best_true"][1] == r["init_best_true"]  # neither bad point counts


def test_pool_is_resumable_and_skips_finished_units(tmp_path) -> None:
    out = tmp_path / "t.jsonl"
    units = runner.plan_units(["branin"], ["random", "sobol"], [0, 1], n_iter=2, q=1)
    assert [u[2] for u in units] == [0, 0, 1, 1]  # seed-major
    c1 = runner.run_pool(units[:3], out, workers=1, log=False)
    assert c1["ok"] == 3 and len(out.read_text().splitlines()) == 3
    c2 = runner.run_pool(units, out, workers=1, log=False)
    assert c2["skipped"] == 3 and c2["ok"] == 1 and len(out.read_text().splitlines()) == 4
    c3 = runner.run_pool(units, out, workers=1, log=False)
    assert c3["skipped"] == 4 and len(out.read_text().splitlines()) == 4


def test_unavailable_units_are_retried_and_latest_wins(tmp_path) -> None:
    out = tmp_path / "t.jsonl"
    base = {"problem": "branin", "method": "kalos_auto", "seed": 0, "n_init": 6, "n_iter": 2, "q": 1}
    out.write_text(json.dumps({**base, "status": "unavailable"}) + "\n" + json.dumps({**base, "status": "ok"}) + "\n")
    assert len(runner.load_records(out)) == 2  # every attempt stays in the raw file
    assert [r["status"] for r in runner.latest_records(runner.load_records(out))] == ["ok"]
    out.write_text(json.dumps({**base, "status": "unavailable"}) + "\n")
    assert runner.finished_keys(out) == set()  # will be re-attempted
