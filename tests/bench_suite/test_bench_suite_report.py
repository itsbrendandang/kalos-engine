"""Report statistics on a small hand-built results file (no optimiser runs)."""
from __future__ import annotations

import json

import pytest

from kalos.bench.suite import report


def _rec(method: str, seed: int, curve: list[float], status: str = "ok", **kw) -> dict:
    return {"problem": "toy", "method": method, "seed": seed, "n_init": 4, "n_iter": 3, "q": 1, "dim": 2,
            "status": status, "f_star": 0.0, "init_best_true": 10.0, "regret": curve, "ask_s": [0.1] * len(curve),
            "fit_s": [None] * len(curve), "peak_rss_mb": 100.0, "error": kw.get("error"), "env": None,
            "rounds_completed": len(curve)}


def test_analyse_hand_case_and_shared_seeds(tmp_path) -> None:
    recs = [
        _rec("kalos_baseline", 0, [5.0, 1.0, 0.1]), _rec("kalos_baseline", 1, [5.0, 5.0, 2.0]),
        _rec("baybe_default", 0, [5.0, 0.5, 0.5]), _rec("baybe_default", 1, [9.0, 9.0, 4.0]),
        _rec("baybe_default", 2, [1.0, 1.0, 1.0]),  # seed 2 has no kalos record -> excluded everywhere
        _rec("random", 0, [8.0], status="failed", error="Boom: x"), _rec("random", 1, [8.0, 8.0, 8.0]),
        _rec("kalos_auto", 0, [], status="unavailable", error="kalos.optimization is not importable"),
    ]
    a = report.analyse(recs)
    e = a["per_problem"]["toy"]
    assert e["seeds"] == [0, 1] and a["methods"] == ["kalos_baseline", "baybe_default", "random"]
    k = e["methods"]["kalos_baseline"]
    assert k["final_regret"]["median"] == pytest.approx(1.05)
    assert k["success_prob"] == 0.5 and k["evals_to_target_median_of_successes"] == 2  # target = 1.0
    # crashed unit keeps its last regret (8.0), padded to the horizon, and is counted
    r = e["methods"]["random"]
    assert r["n_crashed"] == 1 and r["final_regret"]["median"] == 8.0 and r["curve_median"] == [8.0, 8.0, 8.0]
    assert a["failures"] == [{"problem": "toy", "method": "random", "seed": 0, "rounds_completed": 1, "error": "Boom: x"}]
    assert a["not_run"][0][:2] == ("kalos_auto", "unavailable")
    p = a["paired"]["final_regret|baybe_default|vs|kalos_baseline"]["toy"]
    assert p["n"] == 2 and p["median_diff"] == pytest.approx((0.4 + 2.0) / 2) and (p["win"], p["loss"]) == (0, 2)

    (tmp_path / "t.jsonl").write_text("\n".join(json.dumps(x) for x in recs[:4]) + "\n")
    (tmp_path / "t.part-b.jsonl").write_text("\n".join(json.dumps(x) for x in recs[4:]) + "\n")
    doc = tmp_path / "doc.md"
    doc.write_text("# title\n\nhand text\n\n<!-- BEGIN GENERATED:t -->\nold\n<!-- END GENERATED:t -->\n\ntail text\n")
    written = report.write_report("t", results_dir=tmp_path, doc=doc)
    text = doc.read_text()
    assert "hand text" in text and "tail text" in text and "old" not in text.split("BEGIN GENERATED")[1].split("\n")[1]
    assert "SHORT of the 30-seed target" in text and "Boom: x" in text and "t_regret_curves.png" in text
    assert all(p.exists() for p in written)
