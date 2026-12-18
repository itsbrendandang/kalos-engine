"""Contract: every trust-outcome spelling in the engine is known to `kalos.util.trust_vocabulary`.

The module maps each spelling the engine uses for "reliable / exploratory / not judged /
refused" to one canonical outcome (docs/TRUST_VOCABULARY.md). This test reads every
source file under kalos/ and packages/kalos-assist/kalos_assist/ with the AST (nothing is
imported or executed) and fails when a spelling appears that the module does not know.
Two scans:

1. Trust-shaped words. Every string constant that looks like a trust outcome
   (`TRUST_SHAPED`: `not_*`, `*refus*`, `insufficient*`, `withheld`, `*untrusted`,
   `trusted`, `reliable`, `exploratory`, `abstain*`, `unjudged`, `unchecked`,
   `inconclusive`, `cannot_*`, ...; all lower or all upper case, so the scale
   readout's `REFUSAL` counts and a prose label such as `Reliable` does not) in a VALUE position must be a known
   spelling or be listed in `NOT_OUTCOMES` with the reason it is not one. Dict keys,
   subscripts, `.get()` / `getattr()` names, `__all__` entries and docstrings are not
   value positions and are skipped (a key named `refusal` is a field, not an outcome).
2. Status fields. Every string constant given to a `status` / `state` / `verdict` /
   `outcome` / `decision` key of a dict literal, or keyword argument of that name, must
   be a known spelling or be listed in `OTHER_STATUSES` (answered or operational
   statuses such as `ok`, `computed`, `failed`). This catches a new outcome word the
   shape in scan 1 does not anticipate, when it is written in one of those positions.

What the scans cannot see: values built at run time (f-strings, concatenation, a value
read from data or config), a new word that is neither trust-shaped nor written under one
of the status names (e.g. a positional `Result("inadequate")`), JSON or YAML fixtures,
site/ and other front-end code, and whether a given literal actually reaches a client
(the scan over-approximates "served"; `Spelling.served` in the module records what was
checked by hand).

A third test keeps the module honest the other way: every spelling it lists must still be
used somewhere (as a literal, or by importing its constant).
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

from kalos.util import trust_vocabulary as tv

ROOT = Path(__file__).resolve().parents[2]
MODULE = "kalos/util/trust_vocabulary.py"
SCANNED = (ROOT / "kalos", ROOT / "packages" / "kalos-assist" / "kalos_assist")

TRUST_SHAPED = re.compile(
    r"^(not[_-][a-z_-]+|un(judged|checked|trusted|measured|measurable|assessed|verified)"
    r"|[a-z_]*refus[a-z_]*|insufficient[a-z_]*|withheld|abstain[a-z_]*|exploration_[a-z_]+"
    r"|[a-z_]*untrusted|trusted|reliable|exploratory|inconclusive|undetermined|cannot_[a-z_]+"
    r"|no_verdict)$",
    re.IGNORECASE,
)
STATUS_NAMES = frozenset({"status", "state", "verdict", "outcome", "decision"})

# Trust-shaped strings that are not trust outcomes, with why.
NOT_OUTCOMES: dict[str, str] = {
    "_refuse_newer": "function name (storage migration refusal helper)",
    "_refuse_unversioned": "function name (storage migration refusal helper)",
    "_refuse_unusable_target": "function name (analysis refusal helper)",
    "abstain": "assistant chat: name of the abstain path, the response carries a boolean `abstained`",
    "abstained": "assistant chat/swarm: boolean field name, not a status value",
    "clear_refusal": "assistant state helper name",
    "latest_refusal": "assistant state helper name",
    "record_refusal": "assistant state helper name",
    "latest_job_refusal": "storage query name",
    "from_refusal": "fault-suite signal builder name",
    "refusal": "field / signal kind name; its value carries code, reason and fix",
    "refusals": "field name: a list of refusals",
    "refusal_for": "public function name (kalos.analysis.verdict)",
    "refusal_notice": "public function name (kalos.analysis.verdict)",
    "refused_upload": "benchmark record field (kalos/bench/trust_leaks.py)",
    "upload_refused": "benchmark summary field (kalos/bench/trust_leaks.py)",
    "revision_refused": "assistant SOP error code: the model's edit was rejected, not a data outcome",
    "not_a_table": "upload rejection code (input error, reported with location)",
    "not_found": "HTTP error code",
    "not_numeric": "input validation code",
    "not_one_dimensional": "input validation code",
    "not_yet_valid": "JWT `nbf` error code",
    "not_passed": "fault-suite signal: a check that did not pass",
    "not_run": "benchmark harness: the case was not executed",
    "not_applicable": "surrogate selection: the coverage guardrail does not apply to this row",
    "unmeasured": "reason key: a gate whose metric could not be measured (its outcome is not_measurable)",
    "not_judged_reason": "field name",
    "not_judged_fix": "field name",
}

# Values written under a status name that are not trust outcomes (answered or operational).
OTHER_STATUSES: dict[str, str] = {
    "ok": "answered / healthy",
    "computed": "operating ranges: answered",
    "observed_only": "operating ranges: measured values only, no model claim",
    "applied": "setup: applied",
    "predicted": "twin: a prediction with its interval",
    "measured": "twin: a check computed on measured runs",
    "estimated": "strain screen: an estimate with its interval",
    "tested": "strain screen: a test was run",
    "passed": "promotion gate passed",
    "failed": "a check, job or benchmark run failed (an answer, not a missing one)",
    "absent": "verdict.ordering: the model's ordering is no better than chance (judged)",
    "weak": "verdict.ordering: judged, weak",
    "unsure": "verdict.ordering: judged, interval includes chance",
    "too_narrow": "verdict.range_width: judged",
    "too_wide": "verdict.range_width: judged",
    "error": "benchmark harness: the case crashed",
    "missing": "benchmark harness: no observation recorded",
    "not_run": "benchmark harness: the case was not executed",
    "cancelled": "job state",
    "unavailable": "service or provider not available (operational, not a data outcome)",
    "unsupported": "surrogate candidate cannot run on this data type (library)",
    "suggestions": "assistant setup-suggest payload kind",
    "none": "scale physics_range.decision: no concern",
    "warn": "scale physics_range.decision: a warning",
    "NUMBER": "scale readout decision: a number",
    "NUMBER_WITH_WARNING": "scale readout decision: a number with a warning",
    "clears_floor": "reliability.verdict: judged, passed",
    "below_floor": "reliability.verdict: judged, failed",
}


def _sources() -> list[tuple[str, ast.AST]]:
    out = []
    for base in SCANNED:
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel != MODULE:
                out.append((rel, ast.parse(path.read_text(encoding="utf-8"))))
    return out


SOURCES = _sources()


def _non_value_constants(tree: ast.AST) -> set[int]:
    skip: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                skip.add(id(body[0].value))
        if isinstance(node, ast.Dict):
            skip.update(id(k) for k in node.keys if k is not None)
        elif (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__"
                                                   for t in node.targets)):
            skip.update(id(c) for c in ast.walk(node.value))  # exported names, not values
        elif isinstance(node, ast.Subscript):
            skip.add(id(node.slice))
        elif isinstance(node, ast.Call):
            f = node.func
            if isinstance(f, ast.Attribute) and f.attr in ("get", "pop", "setdefault") and node.args:
                skip.add(id(node.args[0]))
            elif isinstance(f, ast.Name) and f.id in ("getattr", "hasattr", "setattr") and len(node.args) > 1:
                skip.add(id(node.args[1]))
    return skip


def trust_shaped_values(tree: ast.AST) -> list[tuple[str, int]]:
    skip = _non_value_constants(tree)
    return [(n.value, n.lineno) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip
            and TRUST_SHAPED.match(n.value) and (n.value.islower() or n.value.isupper())]


def status_values(tree: ast.AST) -> list[tuple[str, int]]:
    out: list[tuple[str, int]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):
            for k, v in zip(node.keys, node.values):
                if (isinstance(k, ast.Constant) and k.value in STATUS_NAMES
                        and isinstance(v, ast.Constant) and isinstance(v.value, str)):
                    out.append((v.value, v.lineno))
        elif (isinstance(node, ast.keyword) and node.arg in STATUS_NAMES
              and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
            out.append((node.value.value, node.value.lineno))
    return out


def test_scanners_see_what_they_claim() -> None:
    tree = ast.parse(
        'x = {"status": "cannot_tell", "refusal": {}}\n'
        'y = Result("unjudged")\n'
        'z = dict(verdict="inadequate")\n'
        '"""docstring mentioning refused"""\n'
    )
    assert {v for v, _ in trust_shaped_values(tree)} == {"cannot_tell", "unjudged"}
    assert {v for v, _ in status_values(tree)} == {"cannot_tell", "inadequate"}


def test_module_is_consistent() -> None:
    assert set(tv.TrustOutcome) == {tv.canonical(v) for v in tv.SPELLINGS}
    for outcome in tv.TrustOutcome:
        # Each canonical value is itself one of today's spellings, mapped to itself.
        assert tv.canonical(outcome.value) is outcome
    # The constants that replaced served literals are plain `str` (not the StrEnum), so a
    # served value is exactly the literal it replaced.
    assert all(type(s.value) is str for s in tv.SPELLINGS.values())
    assert not set(tv.SPELLINGS) & set(NOT_OUTCOMES)
    assert not set(tv.SPELLINGS) & set(OTHER_STATUSES)


def test_every_trust_shaped_value_is_a_known_spelling() -> None:
    unknown = sorted(f"{rel}:{line} {value!r}" for rel, tree in SOURCES
                     for value, line in trust_shaped_values(tree)
                     if value not in tv.SPELLINGS and value not in NOT_OUTCOMES)
    assert unknown == [], (
        "trust-outcome-like strings that kalos/util/trust_vocabulary.py does not know. Reuse a "
        "spelling it lists (preferably the canonical one), or add the new spelling to SPELLINGS "
        f"with its canonical outcome and to docs/TRUST_VOCABULARY.md: {unknown}"
    )


def test_every_status_value_is_classified() -> None:
    unknown = sorted(f"{rel}:{line} {value!r}" for rel, tree in SOURCES
                     for value, line in status_values(tree)
                     if value not in tv.SPELLINGS and value not in OTHER_STATUSES)
    assert unknown == [], (
        "a status/state/verdict/outcome/decision value nobody has classified. If it says the "
        "data cannot support an answer, use (or add) a spelling in kalos/util/trust_vocabulary.py; "
        f"otherwise add it to OTHER_STATUSES here with its meaning: {unknown}"
    )


def test_every_listed_spelling_is_still_used() -> None:
    """The module may not list a spelling nothing uses (as a literal, or via its constant)."""
    constants = {name: value for name, value in vars(tv).items()
                 if name.isupper() and isinstance(value, str)}
    used: set[str] = set()
    for _rel, tree in SOURCES:
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and node.value in tv.SPELLINGS:
                used.add(node.value)
            elif isinstance(node, ast.ImportFrom) and node.module == "kalos.util.trust_vocabulary":
                used.update(constants[a.name] for a in node.names if a.name in constants)
    assert sorted(set(tv.SPELLINGS) - used) == []
