"""Trust gates that gate (F04, ML audit B3).

Before this, `reliability.clears_floor` and the space-filling advice were only
REPORTED: five proposals came back on every sheet, including pure noise, and
the floor passed on a point estimate alone (15.8% of pure-noise sheets at
n = 6-40). Now the verdict from the leak-free CV (F05) acts on the proposals:

| verdict (kalos/portal/verdict.py) | proposals | `proposal_trust.status` |
|---|---|---|
| `refused` (< 3 CV groups, no score, or the score's 95% interval at or below 0) | withheld: `proposals: []`, `refusal`, `proposal_notice.code: model_refused` | `withheld` |
| `not_yet` (anything short of reliable) | returned, each labelled exploration | `exploration_untrusted` |
| `reliable` (score >= 0.20 with interval above 0, >= 20 runs, >= 8 groups) | returned | `trusted` |

`clears_floor` itself now needs the lower end of the held-out score's 95%
interval above 0 (not only the point estimate), at least `MIN_ROWS_TO_JUDGE`
runs and at least 3 CV groups; below that it is `null` (not judged, not
failed) with `judged: false`, `verdict: "not_judged"` and a reason (audit N3).
The model verdict then reads `not_yet` with reason `too_few_rows_to_judge` and
the proposals are labelled exploration.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from kalos.util.trust_vocabulary import (
    EXPLORATION_UNTRUSTED,
    NOT_JUDGED,
    NOT_YET,
    REFUSED,
    RELIABLE,
    TRUSTED,
    WITHHELD,
)

# Below this many fitted runs the CV verdict is not judged (audit N3: at n=6 a
# 5-fold CV on 6 points still issued a verdict and cleared on 10% of noise sheets).
MIN_ROWS_TO_JUDGE = 12
MIN_GROUPS_TO_JUDGE = 3

STATUS = {RELIABLE: TRUSTED, NOT_YET: EXPLORATION_UNTRUSTED, REFUSED: WITHHELD}
MESSAGES = {
    TRUSTED: "The model ranked held-out past runs well enough to trust: these are model-guided recipes.",
    EXPLORATION_UNTRUSTED: (
        "Exploration, not a recommendation: the model has not yet shown it can rank held-out past runs, "
        "so a space-filling design would be expected to do about as well."
    ),
    WITHHELD: "No recipes: the model's ranking of held-out past runs is no better than chance or cannot be checked.",
}


def clears_floor(
    *, rho: float, ci95: Sequence[float] | None, floor: float, n_runs: int, n_groups: int,
) -> dict[str, Any]:
    """`{clears_floor, judged, verdict, not_judged_reason, not_judged_fix, rule}` for `reliability`.

    Not judged (too few runs or CV groups): `clears_floor` is None, not False -
    the floor was not failed, it could not be asked - and `verdict` is
    `"not_judged"`, with `not_judged_fix` saying how many more runs or groups
    of runs would let it be judged. Judged: `verdict` is `"clears_floor"` or
    `"below_floor"` and both not-judged fields are None."""
    rule = (
        f"held-out Spearman >= {floor} AND the lower end of its 95% interval > 0, "
        f"judged only with at least {MIN_ROWS_TO_JUDGE} runs and {MIN_GROUPS_TO_JUDGE} CV groups"
    )
    if n_runs < MIN_ROWS_TO_JUDGE:
        more = MIN_ROWS_TO_JUDGE - n_runs
        return {"clears_floor": None, "judged": False, "verdict": NOT_JUDGED, "rule": rule,
                "not_judged_reason": f"{n_runs} runs; the trust floor is judged from {MIN_ROWS_TO_JUDGE}",
                "not_judged_fix": (f"add {more} more measured run{'' if more == 1 else 's'} to reach "
                                   f"{MIN_ROWS_TO_JUDGE}, then upload the sheet again")}
    if n_groups < MIN_GROUPS_TO_JUDGE or ci95 is None or rho != rho:
        more = MIN_GROUPS_TO_JUDGE - n_groups
        fix = (
            f"run {more} more recipe{'' if more == 1 else 's'} whose settings differ from every "
            f"recipe in the sheet, to reach {MIN_GROUPS_TO_JUDGE} CV groups, then upload the sheet again"
            if more > 0 else
            f"no held-out score or interval came out of {n_groups} CV groups: check that the target "
            "varies between groups of runs, then add runs of different recipes and upload again"
        )
        return {"clears_floor": None, "judged": False, "verdict": NOT_JUDGED, "rule": rule,
                "not_judged_reason": (f"{n_groups} CV group(s): no held-out score with an interval "
                                      f"(needs {MIN_GROUPS_TO_JUDGE})"),
                "not_judged_fix": fix}
    ok = bool(rho >= floor and float(ci95[0]) > 0)
    return {"clears_floor": ok, "judged": True, "verdict": "clears_floor" if ok else "below_floor",
            "rule": rule, "not_judged_reason": None, "not_judged_fix": None}


def proposal_trust(verdict: Mapping[str, Any], *, n_returned: int, n_requested: int) -> dict[str, Any]:
    """The top-level `proposal_trust` block: what the verdict did to the batch."""
    state = str(verdict.get("state"))
    status = STATUS.get(state, EXPLORATION_UNTRUSTED)
    return {
        "status": status,
        "verdict": state,
        "gated": status != TRUSTED,
        "withheld": status == WITHHELD,
        "n_requested": int(n_requested),
        "n_returned": int(n_returned),
        "reasons": [r.get("code") for r in verdict.get("reasons", []) if isinstance(r, Mapping)],
        "message": MESSAGES[status],
        "rule": "refused -> proposals withheld; not_yet -> exploration_untrusted; reliable -> trusted",
    }


def label_proposals(proposals: list[dict[str, Any]], trust: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Each returned proposal carries `trust: {status, verdict, message}`."""
    tag = {"status": trust["status"], "verdict": trust["verdict"], "message": trust["message"]}
    return [{**p, "trust": dict(tag)} for p in proposals]


__all__ = ["MESSAGES", "MIN_GROUPS_TO_JUDGE", "MIN_ROWS_TO_JUDGE", "STATUS", "clears_floor",
           "label_proposals", "proposal_trust"]
