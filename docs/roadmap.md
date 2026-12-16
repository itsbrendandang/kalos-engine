# Roadmap

A prioritized plan derived from `docs/competitive_audit.md` and `docs/limitations.md`. Item
identifiers such as S1 or O2 refer to rows in `docs/limitations.md`.

Rules that apply to every item:

- A change in model or proposal behaviour ships behind an opt-in flag in
  `kalos/config/settings.py`, with a before/after scoreboard from `scripts/trust_golden.py`.
- An item is done only when its validation criterion has been measured and recorded with the
  command that produced it. A result unfavourable to Kalos is recorded as such.
- Benchmarks use identical seeds, budgets, initial designs and search spaces for every framework.

Order within each horizon is priority order. Effort is S (days), M (one to two weeks) or
L (multi-week), as in the audit.

## Short term: correctness and measurement

These come first because they either fix a number a user can already see, or are needed to judge
everything after them.

| # | Item | Addresses | Effort | Validation criterion |
| --- | --- | --- | --- | --- |
| 1 | Refuse, rather than return the largest residual, when the conformal sample is too small for the requested level. | S1 | S | For every n below `min_n_for_alpha(alpha)` the helper returns a structured refusal; the trust scoreboard shows which analyses change from a number to `not_judged`. |
| 2 | Shared benchmark suite with adapters for current Kalos, BayBE, a BoTorch reference, Optuna TPE, random, Sobol and Latin hypercube. | "Not established" in limitations | M | One command regenerates every table from a manifest (seeds, versions, hardware). Two runs of the same manifest give identical results on the seeded paths. |
| 3 | Pin the GP kernel and priors in Kalos code and snapshot-test them. Correct the "Matern" docstrings. | M2, N3 | S | A test fails if prior location, scale or bounds differ from the recorded values. Golden scoreboard unchanged. |
| 4 | Contract test for the thread-local settings patch. | N1 | S | A test asserts each patched attribute exists in the pinned library versions and that two threads with different jitter settings do not interfere. |
| 5 | Apply the batch distinctness rule to multi-objective proposals. | O2 | S | Property test: every returned batch, on both paths, satisfies the separation rule or is returned short with a notice. |
| 6 | Report pending-guard status in the proposal result. | O6 | S | A malformed pending block yields an explicit notice and a count of pending rows considered. |
| 7 | Measure coverage at proposals for the current intervals. | S2 | S | Empirical coverage at selected points, per nominal level, on synthetic tasks with known noise, with confidence intervals. Reported whatever the result. |
| 8 | Surrogate protocol with the existing GP wrapped unchanged as the default member. | M1 | M | The wrapped default reproduces current posteriors exactly on fixed seeds; conformance tests pass for every registered surrogate. |

## Medium term: capability

Each of these is justified only if the benchmark suite (item 2) shows a benefit on at least one
task class without a regression elsewhere.

| # | Item | Addresses | Effort | Validation criterion |
| --- | --- | --- | --- | --- |
| 9 | Kernel choice (Matern-5/2, RBF, additive) selected by grouped-CV predictive log score. | M1, M2 | M | Held-out negative log likelihood and final regret per kernel on the suite, 30 seeds, paired tests; the selection rule beats or ties the fixed default on a held-out set of tasks not used to design it. |
| 10 | Declarative `SearchSpace`, `Objective` and `Campaign` facade, compiled to the existing array interface and serializable. | N8, audit rows on search spaces and developer experience | M | Encode/decode round-trip property tests; a campaign replayed from its serialized form gives identical proposals on seeded paths; a quick-start example runs in the test suite. |
| 11 | Typed reliability decision states with reason codes, replacing free-text reasons. | audit row on failure recovery | M | Each planted fault in `kalos/bench/faults` maps to exactly one decision state; no existing gate verdict changes. |
| 12 | Strategy registry: exploration-only (posterior variance), UCB and Thompson sampling beside qLogNEI. | O1 | M | Regret curves per strategy on the suite; an active-learning task where held-out error, not regret, is the metric. |
| 13 | Noise models: heteroscedastic and outlier-robust surrogates as zoo members. | M3, S8 | M | Empirical vs nominal coverage at four levels on synthetic heteroscedastic and contaminated tasks; no loss of coverage on homoscedastic tasks. |
| 14 | Linear equality and cardinality constraints; ordered discrete parameters. | O4, M4 | M | Property test: every proposal satisfies every constraint within tolerance; an infeasible constraint set is refused with a reason before any fit. |
| 15 | Hyperparameter uncertainty: fully Bayesian or ensemble-of-restarts posterior for small n. | S3 | M | Coverage at small n (10 to 30 rows) compared with the point estimate; fit time reported alongside. |
| 16 | Scalarized and desirability multi-objective strategies; hypervolume reporting; feasibility gate on the multi-objective path. | O2, audit row on multi-objective | M | Hypervolume against known fronts on synthetic multi-objective tasks; reported hypervolume matches an independent computation. |
| 17 | Property-based test suite for the new packages. | N9 | S | Hypothesis tests for bounds, constraints, encoding and determinism run inside the 90-second budget; shrunk counter-examples are kept as regression tests. |

## Long term: new subsystems

| # | Item | Addresses | Effort | Validation criterion |
| --- | --- | --- | --- | --- |
| 18 | Transfer learning across related campaigns: task kernel first, prior-mean transfer second, with a negative-transfer check. | M5 | L | Regret vs amount of source data on shifted and scaled synthetic sources; with an unrelated source, the check declines to transfer and performance is not worse than the single-task model beyond noise. |
| 19 | Conformal methods that remain valid under selection: weighted or adaptive variants. | S2 | L | Coverage at proposals within sampling error of nominal on the item 7 tasks, across acquisition strategies; if not achieved, intervals at proposals stay labelled as not calibrated. |
| 20 | Dynamic-system models and calibration against measured trajectories, with identifiability analysis. | product scope beyond current core | L | Parameter recovery on simulated mechanical and thermal systems with known parameters, including a non-identifiable case that is reported as such instead of returning a point estimate. |
| 21 | Hybrid models: mechanistic simulator plus a learned residual. | product scope beyond current core | L | Held-out trajectory error of hybrid vs mechanistic-only vs data-only models, including a case where the mechanistic model is already correct and the residual should be near zero. |
| 22 | Scalable surrogates (sparse or additive GPs) beyond a few thousand rows. | M9 | L | Fit time and held-out log likelihood vs n against the exact GP at sizes where both run; only adopted if a real workload needs it. |
| 23 | Seeded optimizer for large categorical spaces, replacing the unseeded alternating search. | O3 | M | Identical proposals from identical seeds on a design with more than 64 combinations; acquisition value compared with exhaustive enumeration where enumeration is feasible. |

## Explicit non-goals for now

- Claiming superiority over any framework before item 2 has produced the comparison.
- Describing proposal intervals as calibrated before item 7 or item 19 has measured coverage at
  proposals.
- Copying code from BayBE or any other framework. Ideas are reimplemented; licences are recorded
  in `docs/competitive_audit.md`.
