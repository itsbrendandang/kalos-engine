# Trust vocabulary

When data cannot support an answer, Kalos says so instead of guessing (AGENTS.md: return
`not_judged` or an explicit refusal with a reason and a fix). Over time the engine, the
Kalos 2.0 libraries and the assistant grew different words for the same few outcomes.
`kalos/util/trust_vocabulary.py` is now the single source of truth: four canonical
outcomes, and an explicit mapping from every spelling in use to one of them.

Nothing was renamed. Each constant in the module holds the exact string the engine already
serves, so the JSON a client reads is byte-identical. This page lists the spellings and
proposes which to retire in a future breaking release.

## Canonical outcomes

| Outcome | Meaning | Carries |
|---|---|---|
| `reliable` | The answer was checked against held-out measured data and passed. | the rule it passed |
| `exploratory` | An answer is given, but the checks did not show it reliable. Use it as an idea to test. | the reasons it is not yet reliable, with fixes |
| `not_judged` | The data cannot support a judgement either way (too few runs or groups, a metric that cannot be measured on this sheet). Not a failure. | a reason and how much more data would let it be judged |
| `refused` | No answer is given: the input cannot support one, or the check showed the answer no better than chance. | a reason and a fix |

## Every spelling in use

"Served" means the value reaches an HTTP response or an exported JSON file. Library-only
spellings are returned by the Python API of `kalos.reliability`, `kalos.optimization` and
`kalos.surrogates`; no HTTP route imports those packages today (the benchmark suite does).
Line numbers are those on the review branch when this page was written.

| Spelling | Canonical | Served | Where (field: source) |
|---|---|---|---|
| `reliable` | reliable | yes | analysis `verdict.state`, `verdict.code`, `proposal_trust.verdict`: `kalos/analysis/verdict.py:271`; library `ReliabilityDecision.state`: `kalos/reliability/decision.py:44` |
| `trusted` | reliable | yes | analysis `proposal_trust.status`, `proposals[].trust.status`: `kalos/analysis/parts/trust_gate.py:41` |
| `exploratory` | exploratory | library | `ReliabilityDecision.state`, `CampaignReport.reliability.state`: `kalos/reliability/decision.py:44`, `kalos/optimization/campaign.py` |
| `not_yet` | exploratory | yes | analysis `verdict.state`, `proposal_trust.verdict`, `proposals[].trust.verdict`: `kalos/analysis/verdict.py:271` |
| `not-yet` | exploratory | yes | analysis `verdict.code` (hyphen): `kalos/analysis/verdict.py:271` |
| `exploration_untrusted` | exploratory | yes | analysis `proposal_trust.status`, `proposals[].trust.status`: `kalos/analysis/parts/trust_gate.py:41` |
| `not_trusted` | exploratory | yes | assistant `GET /api/assist/next` guide `state`: `packages/kalos-assist/kalos_assist/guide.py:72` |
| `not_judged` | not_judged | yes | analysis `reliability.verdict`: `kalos/analysis/parts/trust_gate.py:68,81`; `POST /api/twin/bioprocess` `status` of validation, scale-up check, each prediction and per-run row: `kalos/twins/bioprocess.py`, `kalos/twins/service.py:388,396`; also the analysis `promotion.not_judged` KEY (a list of gates); library `ReliabilityDecision.gate_status`, twin rollout `verdict` (`kalos/twins/evaluate.py:111`) |
| `insufficient` | not_judged | yes | analysis `strain_summary.interaction` row and cell `status`: `kalos/core/strain.py:796,839`; analysis `verdict.code`, `refusal.code` and `proposal_notice.reason`, where it sits UNDER `verdict.state = refused`: `kalos/analysis/verdict.py:236` |
| `insufficient_evidence` | not_judged | library | `ReliabilityDecision.state`, `CampaignReport.reliability.state`: `kalos/reliability/decision.py:44`, `kalos/optimization/campaign.py:569,593,597` |
| `insufficient_data` | not_judged | library | `SelectionResult.status`: `kalos/surrogates/selection.py:269`; `RecommendationError.code`: `kalos/optimization/strategies.py:132`, `kalos/optimization/campaign.py:478` |
| `not_measurable` | not_judged | yes | analysis `promotion.status` (every blocking gate unmeasured): `kalos/core/gates.py:54` |
| `unchecked` | not_judged | yes | analysis `verdict.ordering.state`, `verdict.range_width.state`: `kalos/analysis/verdict.py:182,216,219` |
| `refused` | refused | yes | analysis `verdict.state`, `proposal_trust.verdict`: `kalos/analysis/verdict.py:236,247`; analysis and `/api/campaigns/{id}/setup` `setup.status`: `kalos/analysis/setup_settings.py:796`; fault-suite observation `status` (bench JSON): `kalos/bench/faults/runner.py:66`; library `ReliabilityDecision.state` |
| `withheld` | refused | yes | analysis `proposal_trust.status` (and the boolean `proposal_trust.withheld`): `kalos/analysis/parts/trust_gate.py:41` |
| `not_computed` | refused | yes | `/api/campaigns/{id}/operating-ranges` `status`: `kalos/analysis/operating_ranges.py:88,1106,1142,1175,1186`; CMC export `sections/operating_ranges.json`: `kalos/api/routers/exports.py:1135` |
| `model_refused` | refused | yes | analysis `proposal_notice.code`: `kalos/analysis/verdict.py:317` |
| `fit_refused` | refused | yes | assistant `GET /api/assist/next` guide `state`: `packages/kalos-assist/kalos_assist/guide.py:69` |
| `REFUSAL` | refused | yes | `/api/scale/readout` and `/api/scale/readout.json` `decision`: `kalos/scale/readout.py:583` |
| `refuse` | refused | yes | the same scale readout's `physics_range.decision`: `kalos/scale/physics_range.py:164` |

### How many spellings, really

The earlier review counted "five spellings" of the cannot-answer outcome. The real count
is larger. Of the not-judged and refused outcomes alone, **11 spellings are served**
(`not_judged`, `insufficient`, `not_measurable`, `unchecked`; `refused`, `withheld`,
`not_computed`, `model_refused`, `fit_refused`, `REFUSAL`, `refuse`), and 2 more are
library-only (`insufficient_evidence`, `insufficient_data`): 13 in all. Across all four
outcomes there are 20 spellings, 17 of them served.

### Words that look like outcomes but are not

`tests/contract/test_trust_vocabulary.py` keeps two explicit lists. `NOT_OUTCOMES`: field
and function names (`refusal`, `refusals`, `abstained`, `not_judged_reason`, ...), input
error codes (`not_a_table`, `not_numeric`, `not_found`), the assistant SOP's
`revision_refused`, and benchmark-harness states (`not_run`). `OTHER_STATUSES`: answered
or operational statuses (`ok`, `computed`, `passed`, `failed`, `predicted`, `measured`,
`observed_only`, the judged ordering states `absent` / `weak` / `unsure`, the scale
readout's `NUMBER` / `NUMBER_WITH_WARNING` and `none` / `warn`, `clears_floor` /
`below_floor`, ...). A new value in either position must be classified there or added to
the module; the test says which.

## What the contract test can and cannot see

It reads source with the AST. It flags any trust-shaped string constant in a value
position, and any string under a `status` / `state` / `verdict` / `outcome` / `decision`
key or keyword, that neither the module nor the test's lists know. It cannot see values
built at run time, a new word that is neither trust-shaped nor written under one of those
names (for example a positional `Result("inadequate")`), JSON or YAML fixtures, or front-end
code under site/. It over-approximates "served": whether a spelling reaches a client was
checked by hand and is recorded as `Spelling.served`.

## Proposal: spellings to retire in a future breaking release

Not done here; each is a change to a served value and needs a version bump of the
response schema and a note for kalos-web and other clients.

1. **One word per outcome in status fields.** Serve the canonical value in the field that
   states the outcome: `trusted` -> `reliable`, `not_yet` and `exploration_untrusted` ->
   `exploratory`, `withheld` and `not_computed` -> `refused`, `not_measurable` and
   `unchecked` -> `not_judged`. Keep the extra detail in a separate `code` field, which is
   what codes are for.
2. **Drop the hyphenated `not-yet`.** `verdict.code` uses `not-yet` while `verdict.state`
   uses `not_yet` for the same thing; keep one (`exploratory` under item 1).
3. **Stop using `insufficient` for two outcomes.** In the strain screen it means not
   judged; in `verdict.code` it labels a refusal. Rename the verdict code to
   `too_few_groups` (the reason it already carries) and the strain status to `not_judged`.
4. **Align the libraries before they get a route.** `kalos.reliability` and
   `kalos.optimization` say `insufficient_evidence`, `kalos.surrogates` says
   `insufficient_data`; both mean `not_judged`. Change them while they are library-only,
   when it costs nothing on the wire.
5. **Scale readout.** `REFUSAL` (upper case) and `physics_range.decision = "refuse"` ->
   `refused`, so the scale route reads like the rest of the engine. `NUMBER` /
   `NUMBER_WITH_WARNING` can stay: they describe the shape of the answer, not its trust.
6. **Keep as is:** the assistant guide's `fit_refused` / `not_trusted` are names of steps in
   a workflow, not outcomes; renaming them buys nothing. `model_refused` is a notice code,
   which is fine under item 1's "detail goes in `code`".

Until then, new code should reuse the canonical spelling (or the constant from
`kalos/util/trust_vocabulary.py`) rather than add a word.
