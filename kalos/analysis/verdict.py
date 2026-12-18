"""One verdict on the model, so no page says "Reliable" next to a failure.

`model_verdict` is pure: it reads numbers the analysis already computed (the
held-out rank agreement, its 95% interval, how many runs and CV groups, the
interval calibration) and returns one dict. The analysis stores it as
`verdict`, and every route that describes the analysis or the campaign returns
that stored object; nothing recomputes it.

THE TABLE (docs/CAMPAIGNS_API.md, "Verdict"), checked top to bottom:

| state     | code          | rule                                                        |
|-----------|---------------|-------------------------------------------------------------|
| refused   | insufficient  | no held-out score, or fewer than MIN_GROUPS_TO_PROPOSE CV    |
|           |               | groups (the ordering cannot be checked at all)              |
| refused   | no_ordering   | upper end of the 95% interval of the held-out score <= 0    |
| reliable  | reliable      | score >= floor, lower end of the interval > 0, and at least |
|           |               | MIN_RUNS_FOR_RELIABLE runs and MIN_GROUPS_FOR_RELIABLE      |
|           |               | CV groups                                                   |
| not_yet   | not-yet       | everything else                                             |

Codes reuse the plain-words glossary (`reliable`, `not-yet`, `insufficient`,
`surrogate_spearman`, `too_few_rows`, `bands_*`); `no_ordering` and
`too_few_groups` are new and were sent to the glossary owner.

The range-width part mirrors kalos-web's `calibrationVerdict` (z_std above
1.15 too narrow, below 0.85 too wide) so both say the same thing.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from kalos.util.trust_vocabulary import (
    INSUFFICIENT,
    MODEL_REFUSED,
    NOT_YET,
    NOT_YET_CODE,
    REFUSED,
    RELIABLE,
    UNCHECKED,
)

# Why 20 runs and 8 groups before "reliable". The held-out rank agreement is a
# Spearman over the pooled out-of-fold runs. At 13 runs a score of 0.5 has a
# 95% interval of roughly -0.06 to 0.82, so one lucky fold can carry it; at 20
# the same score's interval starts near 0.07. 20 is also the run count at which
# the engine starts judging calibration (GatesConfig.min_ece_n,
# CALIBRATION_JUDGE_MIN_N), so "reliable" never rests on a range check that was
# not judged. 8 CV groups gives the 5-fold grouped CV at least one group per
# fold with some left over, and gives the group bootstrap behind the interval
# enough distinct groups that its resamples are not a handful of repeats.
MIN_RUNS_FOR_RELIABLE = 20
# Below this many runs the held-out score is not judged at all (F04, audit N3:
# at 6-8 runs a 5-fold CV still issued a verdict and cleared on 10% of noise
# sheets). Same number as analysis_parts/trust_gate.MIN_ROWS_TO_JUDGE.
MIN_RUNS_TO_JUDGE = 12
MIN_GROUPS_FOR_RELIABLE = 8
# Below 3 CV groups the group bootstrap cannot form an interval, so there is no
# way to say whether the ordering is better than chance: no proposals.
MIN_GROUPS_TO_PROPOSE = 3
# Same thresholds as kalos-web components/campaign/data/model-math.ts.
Z_STD_TOO_NARROW = 1.15
Z_STD_TOO_WIDE = 0.85

HEADLINES = {
    RELIABLE: (
        "Kalos put your past runs in the right order, with enough runs to check the "
        "ranking, so its suggestions are worth running."
    ),
    NOT_YET_CODE: (
        "Kalos cannot yet show that it puts your past runs in the right order, "
        "so its suggestions are closer to guesses."
    ),
    INSUFFICIENT: (
        "Kalos cannot suggest recipes from this sheet: there are too few groups of "
        "runs to check whether the model is any good."
    ),
    "no_ordering": (
        "Kalos cannot suggest recipes from this sheet: the model does no better than "
        "chance at putting your past runs in order."
    ),
}

HELP = {
    INSUFFICIENT: (
        "Add measured runs of at least {need} different recipes, then upload the sheet again."
    ),
    "no_ordering": (
        "Check that the target is the result you care about and that the sheet holds "
        "the settings that changed between runs. Then add runs of different recipes "
        "and upload again."
    ),
}

RULE = (
    f"Refused: no held-out score, fewer than {MIN_GROUPS_TO_PROPOSE} groups of runs, or "
    "the upper end of the score's 95% interval at or below 0. Reliable: score at or above "
    "the floor, the lower end of its 95% interval above 0, at least "
    f"{MIN_RUNS_FOR_RELIABLE} runs and {MIN_GROUPS_FOR_RELIABLE} groups of runs. "
    "Not yet: everything else."
)


def _num(x: Any) -> float | None:
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    return float(x) if x == x and abs(float(x)) != float("inf") else None


# What to do next, one plain sentence per reason code, built from the same numbers
# the reason states (tests/contract/test_refusals_carry_a_fix.py). A "group" is the
# unit the held-out check leaves out together: repeats of one recipe, and runs that
# share a batch, plate or round, count once (kalos/analysis/parts/cv_grouping.py).
_DIFFERENT = (
    "whose settings differ from every recipe already in the sheet (repeats of a recipe, "
    "or more runs in the same batch, plate or round, do not add a group)"
)


def _fix_more_groups(n_groups: int, need_total: int) -> str:
    more = max(1, need_total - n_groups)
    return (
        f"Run {more} more recipe{'' if more == 1 else 's'} {_DIFFERENT}, to reach "
        f"{need_total} groups of runs, then upload the sheet again."
    )


def _fix_refused_groups(n_groups: int) -> str:
    """Refused for groups: fewer than MIN_GROUPS_TO_PROPOSE, or (rarely) enough groups
    but the group bootstrap still formed no interval."""
    if n_groups < MIN_GROUPS_TO_PROPOSE:
        return _fix_more_groups(n_groups, MIN_GROUPS_TO_PROPOSE)
    if n_groups < MIN_GROUPS_FOR_RELIABLE:
        return _fix_more_groups(n_groups, MIN_GROUPS_FOR_RELIABLE)
    return (
        f"Kalos could not put an interval on the score from these {n_groups} groups of runs: check "
        "that the target varies within more than one group, run more recipes "
        f"{_DIFFERENT}, then upload the sheet again."
    )


def _fix_more_runs(n_runs: int, need_total: int, purpose: str) -> str:
    more = max(1, need_total - n_runs)
    return (
        f"Add {more} more measured run{'' if more == 1 else 's'} to reach {need_total}, {purpose}; "
        "until then run the suggestions as exploration."
    )


def _fix_no_score(n_groups: int) -> str:
    return (
        f"Check that the target column holds a measured, varying result across the {n_groups} "
        "groups of runs (no blank, constant or copied values); if it does, add runs of "
        "different recipes and upload the sheet again."
    )


def _fix_ordering(state: str, n_groups: int, rho: float | None, floor: float) -> str:
    if state == "unsure":
        return (
            f"The ordering may be real but {n_groups} groups of runs leave too much doubt: run "
            f"recipes {_DIFFERENT} to narrow it, then upload the sheet again."
        )
    if state == "weak" and rho is not None:
        return (
            f"The held-out ordering score is {rho:.2f}, below the {floor:g} Kalos needs: check that "
            "the sheet holds the settings that changed between runs, then run recipes spread "
            "across their ranges and upload the sheet again."
        )
    return (
        "Check that the target is the result you care about and that the sheet holds the "
        "settings that changed between runs; then run recipes spread across their ranges "
        "and upload the sheet again."
    )


def range_width(calibration: Mapping[str, Any] | None) -> dict[str, str]:
    """`{state, code, plain}` for the likely range: ok, too_narrow, too_wide or unchecked."""
    cal = calibration or {}
    z = _num(cal.get("z_std"))
    if not cal.get("available") or not cal.get("levels") or z is None:
        return {"state": UNCHECKED, "code": "bands_unchecked",
                "plain": "The likely range has not been checked on measured runs yet."}
    if z > Z_STD_TOO_NARROW:
        return {"state": "too_narrow", "code": "bands_narrow",
                "plain": "The likely range is too narrow: fewer results land inside it than it promises."}
    if z < Z_STD_TOO_WIDE:
        return {"state": "too_wide", "code": "bands_wide",
                "plain": "The likely range is wider than it needs to be."}
    return {"state": "ok", "code": "bands_ok", "plain": "The likely range is about the right width."}


def model_verdict(
    *,
    n_runs: int,
    n_groups: int,
    spearman: float | None,
    ci95: Sequence[float] | None,
    floor: float,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """The one verdict on the model (see the module docstring for the table).

    `spearman`/`ci95` are the held-out rank agreement and its 95% interval
    (`reliability.spearman` / `reliability.ci95`), `floor` the reliability floor,
    `n_runs` the runs the model learned from, `n_groups` the CV groups.
    """
    rho = _num(spearman)
    lo = _num(ci95[0]) if ci95 is not None and len(ci95) == 2 else None
    hi = _num(ci95[1]) if ci95 is not None and len(ci95) == 2 else None
    n_runs, n_groups = int(n_runs), int(n_groups)
    reasons: list[dict[str, str]] = []

    # Ordering, in plain words.
    if rho is None:
        ordering = {"state": UNCHECKED,
                    "plain": "Kalos could not check whether the model puts past runs in the right order."}
    elif lo is None or hi is None:
        ordering = {"state": UNCHECKED,
                    "plain": "There are too few groups of runs to check how sure the ordering is."}
    elif hi <= 0:
        ordering = {"state": "absent",
                    "plain": "The model does no better than chance at putting past runs in order."}
    elif rho >= floor and lo > 0:
        ordering = {"state": "ok",
                    "plain": "The model put past runs it had not seen in the right order most of the time."}
    elif rho >= floor:
        ordering = {"state": "unsure",
                    "plain": "The model put past runs in roughly the right order, but Kalos is not sure "
                             "that is better than chance."}
    else:
        ordering = {"state": "weak",
                    "plain": "The model put past runs it had not seen in the right order too rarely."}

    if rho is None or n_groups < MIN_GROUPS_TO_PROPOSE or lo is None or hi is None:
        state, code = REFUSED, INSUFFICIENT
        if rho is None and n_groups >= MIN_GROUPS_TO_PROPOSE:
            reasons.append({"code": "cv_ci_unavailable", "plain": ordering["plain"],
                            "fix": _fix_no_score(n_groups)})
        else:
            reasons.append({"code": "too_few_groups",
                            "plain": f"The sheet has {n_groups} group"
                                     f"{'' if n_groups == 1 else 's'} of runs; Kalos needs at least "
                                     f"{MIN_GROUPS_TO_PROPOSE} to check the model.",
                            "fix": _fix_refused_groups(n_groups)})
    elif hi <= 0:
        state, code = REFUSED, "no_ordering"
        reasons.append({"code": "surrogate_spearman", "plain": ordering["plain"],
                        "fix": _fix_ordering(ordering["state"], n_groups, rho, floor)})
    else:
        if ordering["state"] != "ok":
            reasons.append({"code": "surrogate_spearman", "plain": ordering["plain"],
                            "fix": _fix_ordering(ordering["state"], n_groups, rho, floor)})
        if n_runs < MIN_RUNS_TO_JUDGE:
            reasons.append({"code": "too_few_rows_to_judge",
                            "plain": f"The model learned from {n_runs} runs; Kalos does not judge the "
                                     f"model below {MIN_RUNS_TO_JUDGE} runs, so its suggestions are "
                                     "exploration.",
                            "fix": _fix_more_runs(n_runs, MIN_RUNS_TO_JUDGE, "so Kalos can judge the model")})
        elif n_runs < MIN_RUNS_FOR_RELIABLE:
            reasons.append({"code": "too_few_rows",
                            "plain": f"The model learned from {n_runs} runs; Kalos needs at least "
                                     f"{MIN_RUNS_FOR_RELIABLE} before it calls the model reliable.",
                            "fix": _fix_more_runs(n_runs, MIN_RUNS_FOR_RELIABLE,
                                                  "so Kalos can decide whether the model is reliable")})
        if n_groups < MIN_GROUPS_FOR_RELIABLE:
            reasons.append({"code": "too_few_groups",
                            "plain": f"The sheet has {n_groups} groups of runs; Kalos needs at least "
                                     f"{MIN_GROUPS_FOR_RELIABLE} before it calls the model reliable.",
                            "fix": _fix_more_groups(n_groups, MIN_GROUPS_FOR_RELIABLE)})
        state, code = (RELIABLE, RELIABLE) if not reasons else (NOT_YET, NOT_YET_CODE)

    headline = HEADLINES[code]
    if state == NOT_YET and n_runs < MIN_RUNS_TO_JUDGE:
        headline = (
            f"Kalos has not judged the model: {n_runs} runs are too few to check whether it puts "
            "past runs in the right order, so treat its suggestions as exploration."
        )
    elif state == NOT_YET and ordering["state"] == "ok":
        # Only the size of the sheet holds it back: say that, not "cannot rank".
        headline = (
            f"The model put your past runs in the right order, but {n_runs} runs in "
            f"{n_groups} groups are too few to be sure, so treat its "
            "suggestions as ideas to test."
        )
    out: dict[str, Any] = {
        "state": state,
        "code": code,
        "headline": headline,
        "reasons": reasons,
        "ordering": ordering,
        "range_width": range_width(calibration),
        "n_runs": n_runs,
        "min_runs": MIN_RUNS_FOR_RELIABLE,
        "n_groups": n_groups,
        "min_groups": MIN_GROUPS_FOR_RELIABLE,
        "rule": RULE,
    }
    return out


def refusal_for(verdict: Mapping[str, Any]) -> dict[str, str] | None:
    """`{code, plain, what_would_help}` when the verdict is `refused`, else None."""
    if verdict.get("state") != REFUSED:
        return None
    code = str(verdict["code"])
    return {
        "code": code,
        "plain": str(verdict["headline"]),
        "what_would_help": HELP[code].format(need=MIN_GROUPS_FOR_RELIABLE),
    }


def refusal_notice(refusal: Mapping[str, str], requested: int) -> dict[str, Any]:
    """The `proposal_notice` for a refused analysis: no recipes, and why."""
    return {
        "code": MODEL_REFUSED,
        "reason": refusal["code"],
        "requested": int(requested),
        "returned": 0,
        "message": f"No recipes this round. {refusal['plain']} {refusal['what_would_help']}",
    }


__all__ = [
    "MIN_GROUPS_FOR_RELIABLE", "MIN_GROUPS_TO_PROPOSE", "MIN_RUNS_FOR_RELIABLE", "MIN_RUNS_TO_JUDGE",
    "model_verdict", "range_width", "refusal_for", "refusal_notice",
]
