"""Contract: every refusal or not-judged reason in the served analysis path carries a fix.

AGENTS.md: "Return `not_judged` or an explicit refusal with a reason and actionable fix
whenever data cannot support an answer." A reason alone tells the scientist what went
wrong; the fix tells them what to do next. This file holds that rule in three ways:

1. It drives the real `model_verdict` over a grid that reaches every branch and fails if
   any reason on a `refused` or `not_yet` verdict lacks a non-empty `fix`, or if a
   count-based fix does not name the number of runs or groups still missing.
2. It reads `kalos/analysis/verdict.py` with the AST and fails if a reason dict that is
   appended to `reasons` has no `"fix"` key, or if the grid no longer reaches a reason
   code the source can emit (a new code must be added to the grid, and so be checked).
3. It drives `trust_gate.clears_floor` through both not-judged branches and checks the
   other refusal builders in `kalos/analysis` (`strain_block._refusal`,
   `setup_settings.SetupPlan._refuse`, `operating_ranges.NotComputed`) are never given
   an empty fix.
"""
from __future__ import annotations

import ast
import itertools
import re
from pathlib import Path

import pytest

from kalos.analysis import verdict as vd
from kalos.analysis.parts import trust_gate as tg

ROOT = Path(__file__).resolve().parents[2]
ANALYSIS = ROOT / "kalos" / "analysis"

# Same plain-words rule as tests/test_verdict.py: the verdict speaks to a scientist.
JARGON = ("spearman", "posterior", "auc", "ece", "calibration", "compliant", "validated")

FLOOR = 0.2
RUNS = (1, vd.MIN_RUNS_TO_JUDGE - 1, vd.MIN_RUNS_TO_JUDGE, vd.MIN_RUNS_FOR_RELIABLE - 1,
        vd.MIN_RUNS_FOR_RELIABLE, 40)
GROUPS = (0, 1, vd.MIN_GROUPS_TO_PROPOSE - 1, vd.MIN_GROUPS_TO_PROPOSE,
          vd.MIN_GROUPS_FOR_RELIABLE - 1, vd.MIN_GROUPS_FOR_RELIABLE, 15)
# (spearman, ci95): unscored, no interval, no ordering, weak, unsure, ok.
SCORES: tuple[tuple[float | None, list[float] | None], ...] = (
    (None, None), (float("nan"), None), (0.5, None),
    (-0.4, [-0.7, 0.0]), (0.1, [0.01, 0.3]), (0.1, [-0.2, 0.3]),
    (0.4, [-0.05, 0.7]), (0.6, [0.3, 0.8]),
)


def _grid() -> list[dict]:
    out = []
    for n_runs, n_groups, (rho, ci) in itertools.product(RUNS, GROUPS, SCORES):
        out.append(vd.model_verdict(n_runs=n_runs, n_groups=n_groups, spearman=rho, ci95=ci, floor=FLOOR))
    return out


GRID = _grid()


def _source_reason_codes() -> tuple[set[str], list[str]]:
    """Codes of the reason dicts appended to `reasons` in verdict.py, and any such dict
    literal that has no "fix" key (as `file:line code`)."""
    tree = ast.parse((ANALYSIS / "verdict.py").read_text(encoding="utf-8"))
    codes: set[str] = set()
    missing: list[str] = []
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "append" and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "reasons"):
            continue
        for arg in node.args:
            if isinstance(arg, ast.Dict):
                keys = {k.value for k in arg.keys if isinstance(k, ast.Constant)}
                code = next((v.value for k, v in zip(arg.keys, arg.values)
                             if isinstance(k, ast.Constant) and k.value == "code"
                             and isinstance(v, ast.Constant)), None)
                if code is not None:
                    codes.add(str(code))
                if "fix" not in keys:
                    missing.append(f"verdict.py:{node.lineno} {code}")
            else:
                missing.append(f"verdict.py:{node.lineno} (not a dict literal: cannot check its fix)")
    return codes, missing


def test_every_reason_dict_in_the_source_has_a_fix_key() -> None:
    codes, missing = _source_reason_codes()
    assert codes, "found no reason dicts in verdict.py: the AST walk is broken"
    assert missing == [], f"reason dicts without a fix: {missing}"


def test_the_grid_reaches_every_reason_code_the_source_can_emit() -> None:
    """A new reason code must be reachable from the grid above, so it is driven and checked."""
    codes, _ = _source_reason_codes()
    reached = {r["code"] for v in GRID for r in v["reasons"]}
    assert codes <= reached, f"reason codes the grid never produces (extend RUNS/GROUPS/SCORES): {sorted(codes - reached)}"


def test_every_refused_or_not_yet_reason_carries_a_fix() -> None:
    states = {v["state"] for v in GRID}
    assert {"refused", "not_yet", "reliable"} <= states
    bad = []
    for v in GRID:
        if v["state"] == "reliable":
            assert v["reasons"] == []
            continue
        assert v["reasons"], f"a {v['state']} verdict with no reason: {v}"
        for r in v["reasons"]:
            fix = r.get("fix")
            if not (isinstance(fix, str) and fix.strip()):
                bad.append((v["state"], v["n_runs"], v["n_groups"], r["code"]))
            elif any(w in fix.lower() for w in JARGON):
                bad.append((v["state"], r["code"], "jargon", fix))
            elif fix.strip() == r["plain"].strip():
                bad.append((v["state"], r["code"], "fix repeats the reason", fix))
    assert bad == [], bad


def _need(fix: str) -> int:
    m = re.search(r"\b(\d+) more\b", fix)
    assert m, f"a count-based fix must say how many more: {fix!r}"
    return int(m.group(1))


@pytest.mark.parametrize("n_groups", range(0, vd.MIN_GROUPS_TO_PROPOSE))
def test_refused_too_few_groups_fix_names_how_many_more_groups(n_groups: int) -> None:
    v = vd.model_verdict(n_runs=30, n_groups=n_groups, spearman=0.5, ci95=None, floor=FLOOR)
    assert v["state"] == "refused"
    (r,) = [r for r in v["reasons"] if r["code"] == "too_few_groups"]
    assert _need(r["fix"]) == vd.MIN_GROUPS_TO_PROPOSE - n_groups


@pytest.mark.parametrize("n_groups", range(vd.MIN_GROUPS_TO_PROPOSE, vd.MIN_GROUPS_FOR_RELIABLE))
def test_not_yet_too_few_groups_fix_names_how_many_more_groups(n_groups: int) -> None:
    v = vd.model_verdict(n_runs=30, n_groups=n_groups, spearman=0.6, ci95=[0.3, 0.8], floor=FLOOR)
    (r,) = [r for r in v["reasons"] if r["code"] == "too_few_groups"]
    assert _need(r["fix"]) == vd.MIN_GROUPS_FOR_RELIABLE - n_groups


@pytest.mark.parametrize("n_runs", [1, 5, vd.MIN_RUNS_TO_JUDGE - 1])
def test_too_few_rows_to_judge_fix_names_how_many_more_runs(n_runs: int) -> None:
    v = vd.model_verdict(n_runs=n_runs, n_groups=10, spearman=0.6, ci95=[0.3, 0.8], floor=FLOOR)
    (r,) = [r for r in v["reasons"] if r["code"] == "too_few_rows_to_judge"]
    assert _need(r["fix"]) == vd.MIN_RUNS_TO_JUDGE - n_runs


@pytest.mark.parametrize("n_runs", [vd.MIN_RUNS_TO_JUDGE, vd.MIN_RUNS_FOR_RELIABLE - 1])
def test_too_few_rows_fix_names_how_many_more_runs(n_runs: int) -> None:
    v = vd.model_verdict(n_runs=n_runs, n_groups=10, spearman=0.6, ci95=[0.3, 0.8], floor=FLOOR)
    (r,) = [r for r in v["reasons"] if r["code"] == "too_few_rows"]
    assert _need(r["fix"]) == vd.MIN_RUNS_FOR_RELIABLE - n_runs


def test_refusal_for_carries_what_would_help() -> None:
    for v in GRID:
        ref = vd.refusal_for(v)
        if v["state"] != "refused":
            assert ref is None
            continue
        assert ref is not None and ref["what_would_help"].strip()


@pytest.mark.parametrize(("n_runs", "n_groups", "ci95"), [
    (1, 10, [0.1, 0.5]), (tg.MIN_ROWS_TO_JUDGE - 1, 10, [0.1, 0.5]),
    (30, 0, None), (30, tg.MIN_GROUPS_TO_JUDGE - 1, None), (30, 10, None),
])
def test_trust_floor_not_judged_carries_a_fix(n_runs: int, n_groups: int, ci95: list[float] | None) -> None:
    out = tg.clears_floor(rho=0.5, ci95=ci95, floor=FLOOR, n_runs=n_runs, n_groups=n_groups)
    assert out["verdict"] == "not_judged"
    assert isinstance(out["not_judged_fix"], str) and out["not_judged_fix"].strip()
    if n_runs < tg.MIN_ROWS_TO_JUDGE:
        assert _need(out["not_judged_fix"]) == tg.MIN_ROWS_TO_JUDGE - n_runs
    elif n_groups < tg.MIN_GROUPS_TO_JUDGE:
        assert _need(out["not_judged_fix"]) == tg.MIN_GROUPS_TO_JUDGE - n_groups


def test_trust_floor_judged_has_no_fix() -> None:
    out = tg.clears_floor(rho=0.5, ci95=[0.1, 0.7], floor=FLOOR, n_runs=30, n_groups=10)
    assert out["judged"] is True and out["not_judged_fix"] is None


# Other refusal builders in kalos/analysis: (function or class name, index of the fix
# argument when passed positionally, its keyword name).
_BUILDERS = {
    "_refusal": (2, "fix"),               # parts/strain_block.py
    "_refuse": (2, "fix"),                # setup_settings.SetupPlan._refuse (and callers in stages/)
    "NotComputed": (2, "what_would_fix_it"),  # operating_ranges.py
}


def _empty(node: ast.expr | None) -> bool:
    return node is None or (isinstance(node, ast.Constant) and (node.value is None or node.value == ""))


def test_no_analysis_refusal_builder_is_given_an_empty_fix() -> None:
    bad, seen = [], 0
    for path in sorted(ANALYSIS.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", None)
            if name not in _BUILDERS:
                continue
            idx, kw = _BUILDERS[name]
            if any(a.arg is None for a in node.keywords) or any(isinstance(a, ast.Starred) for a in node.args):
                continue  # **kwargs / *args forwarding: checked where the values are built
            seen += 1
            arg = node.args[idx] if len(node.args) > idx else next(
                (k.value for k in node.keywords if k.arg == kw), None)
            if _empty(arg):
                bad.append(f"{path.relative_to(ROOT)}:{node.lineno} {name}(...) without a fix")
    assert seen >= 10, f"found only {seen} refusal builder calls: the AST walk is broken"
    assert bad == [], bad
