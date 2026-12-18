"""One trust vocabulary: the canonical outcomes and every spelling the engine uses for them.

When data cannot support an answer, Kalos says so (AGENTS.md: "Return `not_judged`
or an explicit refusal with a reason and actionable fix"). Different parts of the
engine grew different words for the same outcome; this module is the single source of
truth that names them. It renames nothing: each constant below holds the exact string
the engine already serves, so swapping a bare literal for the constant is a pure rename
and the JSON a client reads is byte-identical. docs/TRUST_VOCABULARY.md has the table
with every field that serves each spelling and the proposal for which spellings to
retire in a future breaking release.

The canonical outcomes, from best to worst:

- `reliable`: the answer was checked against held-out measured data and passed.
- `exploratory`: an answer is given, but the checks did not show it reliable (or could
  not yet judge it while still letting it out as exploration). Use it as an idea to test.
- `not_judged`: the data cannot support a judgement either way (too few runs or
  groups, a metric that cannot be measured on this sheet). Not a failure; it carries a
  reason and how much more data would let it be judged.
- `refused`: no answer is given. The input cannot support one or the check showed the
  answer is no better than chance; it carries a reason and a fix.

`SPELLINGS` maps every spelling to its canonical outcome. `tests/contract/
test_trust_vocabulary.py` fails when a new trust-outcome spelling appears in kalos/ or
kalos_assist/ that is not here (or in that test's explicit list of look-alike strings
that are not outcomes).

Stdlib-only, in the lowest import layer (`util`), so `core`, `analysis`, `reliability`,
`optimization`, `twins` and the assistant can all import it.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Final


class TrustOutcome(StrEnum):
    """The four canonical outcomes. Each value is also one of today's spellings."""

    RELIABLE = "reliable"
    EXPLORATORY = "exploratory"
    NOT_JUDGED = "not_judged"
    REFUSED = "refused"


# --- spellings in use today (plain `str`, so a served value is exactly the literal) ----
RELIABLE: Final = "reliable"
TRUSTED: Final = "trusted"
EXPLORATORY: Final = "exploratory"
NOT_YET: Final = "not_yet"
NOT_YET_CODE: Final = "not-yet"
EXPLORATION_UNTRUSTED: Final = "exploration_untrusted"
NOT_TRUSTED: Final = "not_trusted"
NOT_JUDGED: Final = "not_judged"
INSUFFICIENT: Final = "insufficient"
INSUFFICIENT_EVIDENCE: Final = "insufficient_evidence"
INSUFFICIENT_DATA: Final = "insufficient_data"
NOT_MEASURABLE: Final = "not_measurable"
UNCHECKED: Final = "unchecked"
REFUSED: Final = "refused"
WITHHELD: Final = "withheld"
NOT_COMPUTED: Final = "not_computed"
MODEL_REFUSED: Final = "model_refused"
FIT_REFUSED: Final = "fit_refused"
SCALE_REFUSAL: Final = "REFUSAL"
SCALE_REFUSE: Final = "refuse"


@dataclass(frozen=True)
class Spelling:
    """One spelling: its canonical outcome, where it appears, and whether a client sees it.

    `served` is True when the spelling reaches an HTTP response or an exported JSON file;
    False when it is returned only by a Python library API (`kalos.reliability`,
    `kalos.optimization`, `kalos.surrogates`: no HTTP route imports them today) or by a
    benchmark harness. `fields` names the JSON fields (or library attributes) that carry it.
    """

    value: str
    outcome: TrustOutcome
    served: bool
    fields: tuple[str, ...]


_R, _E, _N, _X = TrustOutcome.RELIABLE, TrustOutcome.EXPLORATORY, TrustOutcome.NOT_JUDGED, TrustOutcome.REFUSED

SPELLINGS: Final[dict[str, Spelling]] = {s.value: s for s in (
    # reliable
    Spelling(RELIABLE, _R, True, ("analysis verdict.state", "analysis verdict.code",
                                  "analysis proposal_trust.verdict",
                                  "library ReliabilityDecision.state")),
    Spelling(TRUSTED, _R, True, ("analysis proposal_trust.status", "analysis proposals[].trust.status")),
    # exploratory
    Spelling(EXPLORATORY, _E, False, ("library ReliabilityDecision.state",
                                      "library CampaignReport.reliability.state")),
    Spelling(NOT_YET, _E, True, ("analysis verdict.state", "analysis proposal_trust.verdict",
                                 "analysis proposals[].trust.verdict")),
    Spelling(NOT_YET_CODE, _E, True, ("analysis verdict.code",)),
    Spelling(EXPLORATION_UNTRUSTED, _E, True, ("analysis proposal_trust.status",
                                               "analysis proposals[].trust.status")),
    Spelling(NOT_TRUSTED, _E, True, ("assistant guide state",)),
    # not judged
    Spelling(NOT_JUDGED, _N, True, ("analysis reliability.verdict", "analysis promotion.not_judged (key)",
                                    "twin status (validation, scale_up, predictions, per_run rows)",
                                    "library twin rollout verdict (kalos.twins.evaluate)",
                                    "library ReliabilityDecision.gate_status")),
    Spelling(INSUFFICIENT, _N, True, ("analysis strain_summary.interaction rows/cells status",
                                      "analysis verdict.code and refusal.reason/code (under state refused)")),
    Spelling(INSUFFICIENT_EVIDENCE, _N, False, ("library ReliabilityDecision.state",
                                                "library CampaignReport.reliability.state")),
    Spelling(INSUFFICIENT_DATA, _N, False, ("library SelectionResult.status",
                                            "library RecommendationError.code")),
    Spelling(NOT_MEASURABLE, _N, True, ("analysis promotion.status",)),
    Spelling(UNCHECKED, _N, True, ("analysis verdict.ordering.state", "analysis verdict.range_width.state")),
    # refused
    Spelling(REFUSED, _X, True, ("analysis verdict.state", "analysis proposal_trust.verdict",
                                 "analysis setup.status", "fault-suite observation status (bench JSON)",
                                 "library ReliabilityDecision.state")),
    Spelling(WITHHELD, _X, True, ("analysis proposal_trust.status",)),
    Spelling(NOT_COMPUTED, _X, True, ("operating-ranges status", "export sections/operating_ranges.json status")),
    Spelling(MODEL_REFUSED, _X, True, ("analysis proposal_notice.code",)),
    Spelling(FIT_REFUSED, _X, True, ("assistant guide state",)),
    Spelling(SCALE_REFUSAL, _X, True, ("scale readout decision",)),
    Spelling(SCALE_REFUSE, _X, True, ("scale readout physics_range.decision",)),
)}


def canonical(spelling: str) -> TrustOutcome:
    """The canonical outcome of a spelling. Raises `KeyError` for a spelling this module
    does not know (an unknown word must be added here, not guessed)."""
    return SPELLINGS[spelling].outcome


def spellings_of(outcome: TrustOutcome, *, served_only: bool = False) -> tuple[str, ...]:
    """Every spelling of `outcome`, in the order above."""
    return tuple(s.value for s in SPELLINGS.values()
                 if s.outcome is outcome and (s.served or not served_only))


__all__ = [
    "EXPLORATION_UNTRUSTED",
    "EXPLORATORY",
    "FIT_REFUSED",
    "INSUFFICIENT",
    "INSUFFICIENT_DATA",
    "INSUFFICIENT_EVIDENCE",
    "MODEL_REFUSED",
    "NOT_COMPUTED",
    "NOT_JUDGED",
    "NOT_MEASURABLE",
    "NOT_TRUSTED",
    "NOT_YET",
    "NOT_YET_CODE",
    "REFUSED",
    "RELIABLE",
    "SCALE_REFUSAL",
    "SCALE_REFUSE",
    "SPELLINGS",
    "TRUSTED",
    "UNCHECKED",
    "WITHHELD",
    "Spelling",
    "TrustOutcome",
    "canonical",
    "spellings_of",
]
