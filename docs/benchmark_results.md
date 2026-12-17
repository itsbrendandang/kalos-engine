# Kalos 2.0 benchmark results

Everything below was executed on one machine (Apple M4 Max, 14 cores) on SYNTHETIC test functions.
The tables are generated from the raw per-unit files in `benchmarks/results/kalos2/` by
`python -m kalos.bench.suite report`; this reading is written by hand from those tables. The
protocol is in [benchmark_methodology.md](benchmark_methodology.md).

## Reading

### Update: `turbo_matern`, now what `strategy="auto"` uses

The first round of results (next section) showed BayBE's default clearly ahead of Kalos. The
difference traced to the surrogate: BayBE fits an ARD Matern-5/2 kernel with Gamma priors, Kalos
an RBF kernel with LogNormal priors. Kalos now has that kernel as an opt-in
(`kalos.core.surrogate.Surrogate.fit(kernel="matern_dimscaled")`, strategies `qlognei_matern` and
`turbo_matern`). The prior shapes are BayBE's, adopted, not invented here.

Protocol: the two new strategies were first compared on the `dev` tier (ackley2, rosenbrock2,
beale, rastrigin4, ackley10; 15 seeds; none of these is in `main`), `turbo_matern` was chosen
there, and both were then run once on `main` (30 seeds). Nothing was adjusted after seeing `main`.

- **`kalos_turbo_matern` against the served Kalos strategy (`kalos_baseline`):** significantly
  better on 5 of 10 `main` problems (branin, hartmann6, rosenbrock4, levy4, mixed_branin_cat4),
  worse on none; 218 of 300 per-seed pairings.
- **Against BayBE's default:** no significant difference on 9 problems, **significantly worse on
  hartmann3** (median regret 0.00053 against 0.00013). Per-seed it wins 166 of 300 pairings and
  loses 134. It has the lowest median regret on 6 of the 10 problems, BayBE on 3. This is parity
  within the resolution of 30 seeds, not a win: no problem shows a significant advantage for Kalos.
- **`kalos_matern` (kernel change only, no trust region):** significantly better than
  `kalos_baseline` on hartmann6 and levy4, worse on none. Against BayBE: better on the noisy
  problem, worse on branin and hartmann3, 114 wins to 185 losses per seed. The kernel alone closes
  part of the gap; the trust region closes the rest.
- **`dev` tier (15 seeds):** when the choice was made, on five problems, `kalos_turbo_matern` was
  significantly better than BayBE on ackley2 and beale and worse on none; `kalos_matern` was not
  different from BayBE on any of the five. A sixth development problem (mixed_hartmann3_cat3) was
  added later for the fit-cost study below; with six problems in the Holm family the generated
  `dev` table now shows ackley2 only.
- **Mixed problem:** the kernel option does not apply to spaces with categorical variables, so
  `kalos_turbo_matern` and `kalos_turbo` are the same method there and give the same numbers.
- **Cost:** median ask latency 0.12 to 0.29 s on the continuous problems (BayBE 0.11 to 0.28 s)
  and 1.16 s on the mixed problem (BayBE 0.25 s); the mixed-space latency is unchanged and is the
  clearest remaining cost gap.
- **Not changed:** the served API still uses the RBF kernel. Switching it changes user-facing
  numbers and needs a settings flag and a `trust_golden` scoreboard first. The `kalos_auto`
  column in the tables is the previous `auto` rule; the current rule resolves to `turbo_matern`
  after the initial design.

**Batch and constrained tiers, re-run with the new strategies (10 seeds each, one problem each,
run once on 2026-12-16; small samples, so read these as indications):**

- **Batch (hartmann6, 8 rounds of q = 4):** `kalos_turbo_matern` is significantly better than
  `kalos_baseline` (10 of 10 seeds; median regret 0.0091 against 0.276) and not different from
  BayBE's default (median 0.0128; 7 of 10 seeds, Wilcoxon p = 0.28). `kalos_matern` is not
  significantly different from either. The earlier finding "BayBE is better in batch mode" holds
  for the served strategy and no longer for `turbo_matern`.
- **Earlier constrained run (unequal failure feedback).** On `constrained_branin` the
  runner reported failed proposals only to `kalos.optimization` and Optuna. BayBE,
  the BoTorch reference and served Kalos could retry failed points without knowing
  they had failed. Against BayBE, `kalos_turbo_matern` won 8/10, p = 0.037109375.
  Against `kalos_baseline` it won 8/10, p = 0.130859375, and `kalos_matern` won
  9/10, p = 0.01953125. The [rerun](#constrained-branin-rerun) supersedes these comparisons.
- **Multi-objective:** see the third round below. The two new strategies are single-objective and are
  recorded as `unsupported` on both multi-objective problems (40 units).

### Constrained Branin rerun

**Kalos is no longer ahead of BayBE.** BayBE had the lowest median final regret.
`kalos_turbo_matern` and BayBE each won five seeds. The paired difference was
not significant (p = 0.431640625). Ten seeds on one synthetic problem cannot establish
equivalence. BayBE beat the served strategy (`kalos_baseline`) on all ten seeds.

All nine methods completed the same six initial evaluations and 20 noiseless
single-point rounds on seeds 0–9. Once the three previously uninformed adapters
received failed proposal locations, total failed evaluations fell from
140 to 38 for BayBE, 153 to 49 for BoTorch and 148 to 37 for served Kalos.
These totals include initial failures. Counting only the 20 proposals per seed,
BayBE had 9 to 17 failures in the earlier run and 2 to 5 in the rerun.
The [methodology](benchmark_methodology.md#3-problems) explains how each method
uses failed proposals.

Medians are final simple regret (lower is better). The last two columns give
wins for the row method on paired seeds and two-sided Wilcoxon signed-rank
p-values. Holm adjustment across problems within each comparison leaves the
p-values unchanged here because there is one problem.

| Method | Earlier median | Rerun median | Rerun vs BayBE | Rerun vs served Kalos |
|---|---:|---:|---:|---:|
| `kalos_baseline` | 3.267136824656957 | 0.04812125418895352 | 0/10, p = 0.001953125 | — |
| `kalos_matern` | 0.25510494287161034 | 0.25510494287161034 | 0/10, p = 0.001953125 | 4/10, p = 0.16015625 |
| `kalos_turbo_matern` | 0.014003328411652305 | 0.014003328411652305 | 5/10, p = 0.431640625 | 6/10, p = 0.921875 |
| `baybe_default` | 1.2302300742054886 | 0.007691294639350588 | — | 10/10, p = 0.001953125 |
| `botorch_reference` | 3.159871629265496 | 0.0876936939055506 | 0/10, p = 0.001953125 | 3/10, p = 0.10546875 |
| `optuna_tpe` | 2.42361111126655 | 2.42361111126655 | 0/10, p = 0.001953125 | 0/10, p = 0.001953125 |
| `random` | 2.2281836478993755 | 2.2281836478993755 | 0/10, p = 0.001953125 | 1/10, p = 0.005859375 |
| `sobol` | 2.2643293647144316 | 2.2643293647144316 | 0/10, p = 0.001953125 | 1/10, p = 0.009765625 |
| `lhs` | 1.9812757165658352 | 1.9812757165658352 | 0/10, p = 0.001953125 | 0/10, p = 0.001953125 |

The earlier run used [extra.jsonl](../benchmarks/results/kalos2/extra.jsonl)
and [extra.part-matern.jsonl](../benchmarks/results/kalos2/extra.part-matern.jsonl)
([original summary](../benchmarks/results/kalos2/extra_summary.json)).
The rerun is separate in [constrained_rerun.jsonl](../benchmarks/results/kalos2/constrained_rerun.jsonl),
with its [summary and command](../benchmarks/results/kalos2/constrained_rerun_summary.json)
and [paired tables](../benchmarks/results/kalos2/constrained_rerun_tables.md).

### Third round (2026-12-16): multi-objective, `baybe_tuned`, mixed-space fit cost

- **Multi-objective (branin_currin, zdt1_5; 10 seeds; 20 evaluations after the shared design).**
  New adapters `kalos_pareto` (`Campaign` with a Pareto `MultiObjective`, `strategy="auto"`) and
  `baybe_pareto` (BayBE `ParetoObjective`, defaults). Median final hypervolume as a fraction of the
  maximum: branin_currin Kalos 0.873, BayBE 0.772, Sobol 0.223; zdt1_5 Kalos 0.983, BayBE 0.976,
  Sobol 0.826. Both are better than Sobol on both problems (Wilcoxon p <= 0.004 each, uncorrected).
  Kalos against BayBE: 9 of 10 seeds on branin_currin (p = 0.084) and 6 of 10 on zdt1_5
  (p = 0.16), so **no significant difference**. These paired tests were computed outside the
  report generator, which prints medians only for hypervolume. Median ask time 0.30 to 0.48 s for
  Kalos, 0.25 to 0.30 s for BayBE.
- **A failure this run exposed, and its fix.** The first run of `kalos_pareto` on zdt1_5 failed in
  all 10 seeds between rounds 6 and 16: qLogNEHVI re-proposed an already observed point and the
  campaign returned 0 of 1 points. `Campaign` now replaces a dropped multi-objective candidate
  with the best qLogNEHVI-scoring row of the seeded feasible pool, as the single-objective
  strategies already did. The numbers above are from the re-run after that fix; the failed
  records are not in the results file.
- **`baybe_tuned` (main tier, 30 seeds, run once).** The fixed non-default BayBE configuration is
  **not better than BayBE's default**: significantly worse on branin and hartmann3, no difference
  on 8. Against `kalos_baseline` it is better on hartmann6 and levy4. `kalos_turbo_matern` against
  it (computed outside the generator, Holm over the 10 problems by hand): significantly better on
  branin, hartmann6 and rosenbrock4, worse on none, 198 of 300 per-seed pairings. So BayBE's
  default remains the stronger BayBE baseline. This run shared the machine with a test run, so
  its latency column is indicative only.
- **Mixed-space fit cost (dev problem mixed_hartmann3_cat3, 15 seeds).** A profile of one ask on
  the mixed problem puts about 90 % of the time in the GP fit (three hyperparameter starts of the
  mixed kernel), not in the acquisition step. The experimental strategy `turbo_matern_fit1` uses
  one start: median ask time 1.14 s against 2.73 s, regret not significantly different from
  `turbo_matern` (7 of 15 seeds, p = 0.52), but its upper quartile is worse (0.50 against 0.25:
  more seeds settle on the wrong category level) and BayBE is still at 0.26 s. That is not
  enough to change the default, so `turbo_matern` and `auto` are **unchanged** and
  `turbo_matern_fit1` stays an explicit option. It was not run on `main`.

### First round

**Kalos's served strategy did not beat BayBE.** On the ten `main` problems (30 paired seeds each, 25 sequential
evaluations after a shared initial design, 15 on the 20-D problem):

- **BayBE's default recommender is the best method measured.** It has the lowest median final
  regret on 7 of 10 problems. Against the Kalos served strategy (`kalos_baseline`, qLogNEI) it is
  significantly better (Holm-adjusted Wilcoxon at 0.05) on 5 problems (branin, hartmann3,
  rosenbrock4, levy4, styblinski_tang4), not different on 5, worse on none. Per-seed it wins
  221 of 300 pairings, ties 1, loses 78.
- **`kalos_baseline` is statistically indistinguishable from a plain BoTorch loop**
  (`botorch_reference`): no significant difference on any of the 10 problems (136 wins, 6 ties,
  158 losses for the reference). It is significantly better than Optuna TPE on 6 problems and than
  random, Sobol and LHS on all 10.
- **`kalos_turbo` is the best Kalos strategy.** It is significantly better than `kalos_baseline` on
  branin, levy4 and mixed_branin_cat4 and worse on none (200 of 300 pairings), and it has the
  lowest median on branin and mixed_branin_cat4. Against BayBE it is significantly worse on
  hartmann3 and not different on the other 9; per-seed it loses more than it wins (132 to 168).
- **`kalos_auto` is not an improvement over `kalos_baseline`.** No significant gain on any problem,
  and a significant loss on hartmann6_embedded20: its rule keeps proposing Sobol points until
  n >= 2d, so in 20 dimensions with 35 evaluations it never fitted a model (its ask latency there,
  1 ms, shows this). The rule needs changing before `auto` is a sensible default.
- **`kalos_thompson` is worse than `kalos_baseline`** on 8 of 10 problems.
- **Noisy objective.** On hartmann6_noisy_homoscedastic `kalos_baseline` has the lowest median
  (0.287 against BayBE's 0.412); the difference is not significant.

Other tiers:

- **Batch (`batch`, q = 4, hartmann6, 10 seeds, short of the 30-seed target).** BayBE is
  significantly better than `kalos_baseline` (median regret 0.0128 against 0.276).
- **Original constrained run (`extra`, unequal failure feedback, 10 seeds).** No model-based method was
  distinguishable from random search in that first round. Median regrets were 3.27
  (`kalos_baseline`), 1.23 (BayBE) and 2.23 (random). The three GP methods each spent
  140 to 153 evaluations in the hidden failure region against 16 for random.
  See the [rerun](#constrained-branin-rerun) for results with failure feedback.
- **Multi-objective (`extra`, branin_currin, zdt1_5).** In this first round only random, Sobol and
  LHS ran; the comparison was added in the third round above.

Cost:

- **Latency** (median seconds per recommendation, measured while 5 to 8 benchmark processes and at
  times a test run shared the machine, so treat as indicative): `kalos_baseline` 0.08 to 0.56,
  BayBE 0.11 to 0.28, `botorch_reference` 0.12 to 0.81. On the mixed problem Kalos is slower than
  BayBE (0.56 against 0.25; `kalos_turbo` 1.3). The dedicated measurement in
  `benchmarks/results/kalos2/latency.json` (hartmann6, n = 20 to 200, 5 repeats, machine also
  loaded) gives 0.13 to 0.21 s for `kalos_baseline`, 0.12 to 0.25 s for BayBE. A cProfile of one
  ask at n = 100 (`kalos_baseline_ask_n100_cprofile.txt`) puts the time in L-BFGS-B acquisition
  optimisation and the GP fit. No performance optimisation was made in this work.
- **Memory.** Peak RSS per worker: about 385 MB for `kalos_baseline`, 370 MB for BayBE, 514 MB for
  the `kalos.optimization` strategies.

Not run: any real or logged dataset,
transfer or multi-fidelity problems, heteroscedastic noise, dimensions above 20, budgets above 25
evaluations. The 30-seed target was met for `main` only.

## Generated tables: tier `main`

<!-- BEGIN GENERATED:main -->
Tier `main`: 3900 units (3900 raw lines) in `benchmarks/results/kalos2/main.jsonl` (+ `main.part-*.jsonl`). **Seeds per problem shared by every method: min 30, max 30** (30-seed target met). All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=300; baybe_tuned: ok=300; botorch_reference: ok=300; kalos_auto: ok=300; kalos_baseline: ok=300; kalos_matern: ok=300; kalos_thompson: ok=300; kalos_turbo: ok=300; kalos_turbo_matern: ok=300; lhs: ok=300; optuna_tpe: ok=300; random: ok=300; sobol: ok=300.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| branin | 2 | 6 | 25 x q=1 | 30 |
| hartmann3 | 3 | 8 | 25 x q=1 | 30 |
| hartmann6 | 6 | 14 | 25 x q=1 | 30 |
| ackley5 | 5 | 12 | 25 x q=1 | 30 |
| rosenbrock4 | 4 | 10 | 25 x q=1 | 30 |
| levy4 | 4 | 10 | 25 x q=1 | 30 |
| styblinski_tang4 | 4 | 10 | 25 x q=1 | 30 |
| hartmann6_noisy_homoscedastic | 6 | 14 | 25 x q=1 | 30 |
| mixed_branin_cat4 | 3 | 8 | 25 x q=1 | 30 |
| hartmann6_embedded20 | 20 | 20 | 15 x q=1 | 30 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_auto | kalos_turbo | kalos_thompson | baybe_default | baybe_tuned | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | 0.013 [0.00574, 0.0196] | 0.00887 [0.00331, 0.0242] | 0.00445 [0.00238, 0.00774] | 0.00879 [0.00392, 0.0167] | **0.00173 [0.000978, 0.00297]** | 0.0114 [0.00494, 0.032] | 0.00249 [0.000656, 0.00493] | 0.0163 [0.0081, 0.0319] | 0.0096 [0.00281, 0.0196] | 0.374 [0.226, 0.918] | 1.75 [0.791, 2.88] | 1.19 [0.606, 2.2] | 1.48 [0.891, 2.64] |
| hartmann3 | 0.000978 [0.000424, 0.00713] | 0.000499 [0.000354, 0.000805] | 0.000532 [0.000308, 0.000829] | 0.00143 [0.000493, 0.00817] | 0.000451 [0.00031, 0.000801] | 0.00514 [0.00226, 0.0108] | **0.000133 [7.8e-05, 0.00022]** | 0.000792 [0.00053, 0.000989] | 0.000752 [0.000493, 0.00308] | 0.151 [0.0594, 0.242] | 0.579 [0.324, 0.906] | 0.463 [0.267, 0.789] | 0.45 [0.245, 0.733] |
| hartmann6 | 0.14 [0.0582, 0.261] | 0.0371 [0.0161, 0.213] | 0.0276 [0.00504, 0.181] | 0.19 [0.0575, 0.516] | 0.195 [0.0467, 0.345] | 0.542 [0.405, 0.925] | **0.0252 [0.00856, 0.217]** | 0.0283 [0.0115, 0.202] | 0.216 [0.0728, 0.285] | 0.492 [0.364, 0.633] | 1.47 [1.01, 2.16] | 1.72 [1.13, 2.16] | 1.86 [1.02, 2.08] |
| ackley5 | 4.74 [4.25, 5.76] | 3.83 [3.32, 4.37] | 3.83 [3.22, 4.78] | 4.42 [3.56, 5.5] | 5.14 [4.17, 6.13] | 9.95 [8.52, 11.3] | 4.09 [3.38, 5.42] | **3.61 [2.8, 4.64]** | 5.26 [4.33, 6.31] | 10 [8.52, 11.6] | 15.7 [15, 17.6] | 16.4 [15.2, 17.2] | 16.9 [15.6, 17.5] |
| rosenbrock4 | 8.95 [5.58, 14.9] | 6.71 [4.8, 8.8] | **4.66 [3.31, 6.48]** | 10.7 [6.64, 15.5] | 5.45 [4.42, 8.44] | 31.2 [14.4, 56.4] | 5.34 [3.75, 9.29] | 6.5 [4.93, 11.8] | 13.1 [6.82, 16.9] | 16.5 [8.64, 31.1] | 70.6 [25.9, 126] | 75.8 [36, 137] | 71 [39.2, 98.9] |
| levy4 | 0.631 [0.44, 1.34] | 0.211 [0.168, 0.434] | **0.103 [0.0337, 0.242]** | 0.681 [0.288, 1.38] | 0.212 [0.0905, 0.556] | 2.04 [1.2, 2.8] | 0.193 [0.115, 0.434] | 0.254 [0.128, 0.685] | 1.1 [0.254, 1.55] | 0.886 [0.628, 1.57] | 3.16 [2.3, 3.88] | 2.79 [1.73, 3.49] | 3.29 [2.66, 4.61] |
| styblinski_tang4 | 23.2 [15.5, 35.7] | 16 [2.91, 27.3] | **14.7 [6.48, 28.6]** | 25.1 [13.1, 32] | 22.1 [10.3, 30.2] | 43.1 [35.9, 51.4] | 15.6 [3.93, 21.2] | 18 [5.65, 31.1] | 25.9 [8.74, 33.9] | 29.5 [18.6, 40.7] | 45.4 [36, 48.8] | 44 [34.4, 52.7] | 44.2 [35.6, 53.2] |
| hartmann6_noisy_homoscedastic | 0.287 [0.156, 0.626] | 0.222 [0.089, 0.416] | **0.214 [0.112, 0.829]** | 0.323 [0.231, 0.538] | 0.292 [0.2, 0.467] | 0.881 [0.525, 1.37] | 0.412 [0.238, 0.947] | 0.265 [0.156, 0.467] | 0.492 [0.239, 0.986] | 0.518 [0.344, 0.863] | 1.7 [1.03, 2.01] | 1.73 [1.4, 2.07] | 1.82 [1.22, 2.05] |
| mixed_branin_cat4 | 1.31 [0.598, 1.64] | 1.46 [0.552, 2.41] | **0.0661 [0.0155, 2]** | 1.13 [0.434, 2.12] | **0.0661 [0.0155, 2]** | 0.997 [0.497, 2.61] | 1.1 [0.475, 1.73] | 1.34 [0.653, 1.69] | 1.48 [0.706, 2.61] | 1.39 [0.882, 2.19] | 2.91 [1.71, 5.1] | 2.52 [1.46, 3.58] | 1.94 [1.32, 3.27] |
| hartmann6_embedded20 | 0.523 [0.29, 0.745] | 0.397 [0.271, 0.7] | 0.41 [0.266, 0.689] | 1.8 [1.4, 2.06] | 0.585 [0.347, 0.907] | 1.43 [1.3, 1.74] | 0.374 [0.257, 0.52] | **0.347 [0.223, 0.631]** | 0.528 [0.373, 0.832] | 0.972 [0.605, 1.45] | 1.66 [1.35, 2.08] | 1.55 [1.23, 1.93] | 1.66 [1.3, 1.93] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_auto | kalos_turbo | kalos_thompson | baybe_default | baybe_tuned | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | 0.0173 +/- 0.0183 | 0.0166 +/- 0.0192 | 0.00563 +/- 0.0047 | 0.0118 +/- 0.00997 | 0.00243 +/- 0.00218 | 0.0227 +/- 0.0262 | 0.00344 +/- 0.00397 | 0.0265 +/- 0.0325 | 0.0189 +/- 0.0242 | 0.575 +/- 0.505 | 2.03 +/- 1.57 | 1.68 +/- 1.6 | 1.74 +/- 1.24 |
| hartmann3 | 0.00286 +/- 0.00334 | 0.000633 +/- 0.000439 | 0.000611 +/- 0.000344 | 0.00384 +/- 0.00375 | 0.0532 +/- 0.196 | 0.0338 +/- 0.144 | 0.000184 +/- 0.00022 | 0.00195 +/- 0.00643 | 0.00254 +/- 0.00316 | 0.159 +/- 0.131 | 0.607 +/- 0.367 | 0.516 +/- 0.341 | 0.5 +/- 0.337 |
| hartmann6 | 0.248 +/- 0.315 | 0.12 +/- 0.129 | 0.0955 +/- 0.141 | 0.348 +/- 0.451 | 0.28 +/- 0.384 | 0.656 +/- 0.326 | 0.129 +/- 0.151 | 0.111 +/- 0.127 | 0.267 +/- 0.298 | 0.599 +/- 0.437 | 1.54 +/- 0.65 | 1.63 +/- 0.562 | 1.65 +/- 0.589 |
| ackley5 | 5.39 +/- 2.07 | 4.48 +/- 2.33 | 4.81 +/- 3.65 | 5.19 +/- 2.78 | 5.68 +/- 2.92 | 10.1 +/- 2.27 | 4.69 +/- 2.1 | 5 +/- 3.94 | 5.52 +/- 2.14 | 10.2 +/- 2.14 | 16 +/- 1.93 | 16 +/- 1.87 | 16.6 +/- 1.47 |
| rosenbrock4 | 12.2 +/- 10.8 | 7.61 +/- 3.64 | 6.13 +/- 4.78 | 13.1 +/- 12.5 | 8.51 +/- 7.9 | 39.2 +/- 34.9 | 7.03 +/- 4.61 | 8.87 +/- 6.36 | 12.9 +/- 7.71 | 25.2 +/- 28.9 | 96.7 +/- 95.9 | 83.3 +/- 56.3 | 73.2 +/- 43.6 |
| levy4 | 1.01 +/- 0.829 | 0.329 +/- 0.283 | 0.427 +/- 0.939 | 0.955 +/- 0.834 | 0.475 +/- 0.662 | 2.18 +/- 1.35 | 0.367 +/- 0.406 | 0.444 +/- 0.419 | 1.07 +/- 0.804 | 1.58 +/- 1.64 | 3.33 +/- 1.75 | 2.97 +/- 1.6 | 3.4 +/- 1.48 |
| styblinski_tang4 | 25.8 +/- 16.1 | 17.4 +/- 13.4 | 18.4 +/- 14.2 | 24 +/- 14.1 | 20.5 +/- 12.4 | 44.1 +/- 11.3 | 16 +/- 12 | 18.4 +/- 12.9 | 22.3 +/- 13.6 | 30.6 +/- 15.1 | 45 +/- 12.4 | 42.8 +/- 13.5 | 43.6 +/- 10.9 |
| hartmann6_noisy_homoscedastic | 0.509 +/- 0.572 | 0.416 +/- 0.576 | 0.526 +/- 0.643 | 0.476 +/- 0.45 | 0.394 +/- 0.322 | 0.982 +/- 0.587 | 0.632 +/- 0.551 | 0.482 +/- 0.588 | 0.663 +/- 0.586 | 0.648 +/- 0.454 | 1.55 +/- 0.635 | 1.66 +/- 0.528 | 1.65 +/- 0.558 |
| mixed_branin_cat4 | 1.6 +/- 1.64 | 1.84 +/- 1.93 | 0.891 +/- 1.16 | 1.47 +/- 1.33 | 0.891 +/- 1.16 | 1.63 +/- 1.64 | 1.18 +/- 0.877 | 1.41 +/- 0.992 | 1.88 +/- 1.87 | 1.76 +/- 1.43 | 3.42 +/- 2.3 | 3.01 +/- 2.13 | 2.88 +/- 2.89 |
| hartmann6_embedded20 | 0.607 +/- 0.434 | 0.526 +/- 0.347 | 0.494 +/- 0.306 | 1.74 +/- 0.464 | 0.67 +/- 0.403 | 1.47 +/- 0.392 | 0.501 +/- 0.387 | 0.466 +/- 0.322 | 0.655 +/- 0.405 | 1.06 +/- 0.508 | 1.68 +/- 0.488 | 1.58 +/- 0.485 | 1.64 +/- 0.489 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_auto | kalos_turbo | kalos_thompson | baybe_default | baybe_tuned | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | -0.822 [0.263] | -0.846 [0.534] | -1.24 [0.341] | -0.771 [0.419] | **-1.41 [0.213]** | -0.486 [0.637] | -1.09 [0.518] | -0.794 [0.528] | -0.807 [0.314] | 0.0924 [0.436] | 0.385 [0.398] | 0.279 [0.415] | 0.299 [0.369] |
| hartmann3 | -1.8 [0.433] | -1.96 [0.352] | **-2.07 [0.355]** | -1.82 [0.562] | -2.02 [0.708] | -1.52 [0.435] | -2.04 [0.492] | -1.98 [0.461] | -1.81 [0.497] | -0.519 [0.223] | -0.0855 [0.44] | -0.235 [0.378] | -0.135 [0.427] |
| hartmann6 | -0.25 [0.321] | -0.388 [0.482] | -0.424 [0.517] | -0.155 [0.388] | -0.21 [0.347] | 0.0249 [0.31] | -0.437 [0.604] | **-0.451 [0.368]** | -0.201 [0.28] | -0.0461 [0.142] | 0.269 [0.253] | 0.279 [0.263] | 0.307 [0.226] |
| ackley5 | 1 [0.109] | 0.889 [0.18] | 0.893 [0.2] | 0.995 [0.112] | 1.01 [0.142] | 1.12 [0.038] | 0.902 [0.224] | **0.886 [0.217]** | 0.996 [0.0726] | 1.11 [0.0926] | 1.24 [0.0518] | 1.22 [0.0545] | 1.24 [0.0305] |
| rosenbrock4 | 1.48 [0.254] | 1.27 [0.432] | **1.23 [0.439]** | 1.53 [0.384] | 1.38 [0.413] | 1.91 [0.562] | 1.25 [0.537] | 1.3 [0.4] | 1.49 [0.341] | 1.59 [0.254] | 2.03 [0.548] | 2.09 [0.571] | 1.97 [0.396] |
| levy4 | 0.225 [0.356] | -0.136 [0.334] | -0.199 [0.445] | 0.225 [0.299] | -0.072 [0.548] | 0.456 [0.323] | **-0.223 [0.439]** | -0.0765 [0.327] | 0.211 [0.258] | 0.276 [0.389] | 0.577 [0.23] | 0.524 [0.244] | 0.624 [0.262] |
| styblinski_tang4 | 1.55 [0.234] | 1.46 [0.293] | 1.42 [0.358] | 1.57 [0.264] | 1.59 [0.345] | 1.68 [0.157] | **1.4 [0.321]** | 1.52 [0.352] | 1.55 [0.297] | 1.62 [0.196] | 1.67 [0.142] | 1.7 [0.132] | 1.67 [0.127] |
| hartmann6_noisy_homoscedastic | -0.0423 [0.299] | -0.155 [0.454] | **-0.17 [0.485]** | -0.0966 [0.368] | -0.0972 [0.373] | 0.176 [0.223] | 0.0361 [0.425] | -0.139 [0.343] | 0.0432 [0.372] | 0.0214 [0.234] | 0.285 [0.183] | 0.295 [0.135] | 0.295 [0.132] |
| mixed_branin_cat4 | 0.432 [0.431] | 0.418 [0.297] | **0.158 [0.869]** | 0.389 [0.563] | **0.158 [0.869]** | 0.435 [0.572] | 0.311 [0.374] | 0.28 [0.443] | 0.447 [0.325] | 0.454 [0.386] | 0.659 [0.334] | 0.551 [0.385] | 0.554 [0.518] |
| hartmann6_embedded20 | 0.0025 [0.216] | -0.0557 [0.323] | -0.0929 [0.272] | 0.268 [0.164] | 0.042 [0.277] | 0.232 [0.121] | -0.136 [0.307] | **-0.138 [0.436]** | 0.0294 [0.271] | 0.155 [0.24] | 0.245 [0.154] | 0.232 [0.184] | 0.254 [0.169] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_auto | kalos_turbo | kalos_thompson | baybe_default | baybe_tuned | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | 11 / 1.00 | 11 / 1.00 | 8 / 1.00 | 11 / 0.97 | 8 / 1.00 | 12.5 / 1.00 | 10 / 1.00 | 11 / 1.00 | 10 / 0.97 | 14 / 0.57 | 8 / 0.17 | 11 / 0.27 | 11 / 0.17 |
| hartmann3 | 6.5 / 1.00 | 8 / 1.00 | 8 / 1.00 | 6 / 1.00 | 5.5 / 0.93 | 8 / 0.90 | 10 / 1.00 | 9 / 1.00 | 7 / 1.00 | 19 / 0.43 | 25 / 0.03 | 18 / 0.10 | 15 / 0.13 |
| hartmann6 | 19 / 0.70 | 16 / 0.83 | 17 / 0.93 | 17 / 0.57 | 18 / 0.60 | 13 / 0.03 | 15.5 / 0.73 | 17 / 0.80 | 20 / 0.43 | 20 / 0.03 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| ackley5 | n/a / 0.00 | n/a / 0.00 | 20.5 / 0.07 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| rosenbrock4 | 14.5 / 0.67 | 12 / 0.77 | 13 / 0.77 | 17 / 0.63 | 12 / 0.67 | 20 / 0.30 | 10 / 0.77 | 10 / 0.70 | 12.5 / 0.53 | 11.5 / 0.40 | 14 / 0.17 | 23 / 0.03 | 14.5 / 0.13 |
| levy4 | 17 / 0.33 | 15 / 0.83 | 13.5 / 0.87 | 16 / 0.37 | 14 / 0.77 | 21 / 0.10 | 13 / 0.70 | 15 / 0.67 | 14 / 0.37 | 20 / 0.20 | 22 / 0.03 | n/a / 0.00 | 13 / 0.03 |
| styblinski_tang4 | 16 / 0.13 | 14.5 / 0.27 | 16 / 0.27 | 21.5 / 0.13 | 22.5 / 0.20 | n/a / 0.00 | 15 / 0.30 | 19 / 0.27 | 22 / 0.20 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| hartmann6_noisy_homoscedastic | 22 / 0.30 | 21 / 0.40 | 20 / 0.43 | 18 / 0.17 | 21 / 0.17 | 18 / 0.03 | 15 / 0.13 | 20 / 0.37 | 22 / 0.13 | 15 / 0.10 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| mixed_branin_cat4 | 15 / 0.40 | 14 / 0.37 | 13.5 / 0.60 | 16.5 / 0.47 | 13.5 / 0.60 | 12 / 0.40 | 15 / 0.50 | 14 / 0.47 | 15.5 / 0.33 | 11 / 0.33 | 9 / 0.10 | 19 / 0.23 | 8.5 / 0.13 |
| hartmann6_embedded20 | 12.5 / 0.13 | n/a / 0.00 | 14 / 0.07 | n/a / 0.00 | 12 / 0.10 | n/a / 0.00 | 11.5 / 0.07 | 12.5 / 0.13 | 12.5 / 0.07 | 13 / 0.03 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |

**Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_auto | kalos_turbo | kalos_thompson | baybe_default | baybe_tuned | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | 0.0836 / 0.156 | 0.116 / 0.175 | 0.122 / 0.163 | 0.141 / 0.24 | 0.172 / 0.39 | 0.0988 / 0.128 | 0.105 / 0.197 | 0.167 / 0.362 | 0.124 / 0.26 | 0.000434 / 0.000536 | 5.83e-06 / 1.08e-05 | 6.5e-06 / 9.64e-06 | 5.37e-06 / 8.82e-06 |
| hartmann3 | 0.225 / 0.564 | 0.202 / 0.474 | 0.199 / 0.378 | 0.322 / 0.658 | 0.275 / 0.504 | 0.132 / 0.192 | 0.169 / 0.444 | 0.28 / 1.57 | 0.277 / 0.759 | 0.000509 / 0.00066 | 6.04e-06 / 1.05e-05 | 6.75e-06 / 1.09e-05 | 5.5e-06 / 7.87e-06 |
| hartmann6 | 0.198 / 0.45 | 0.254 / 0.43 | 0.235 / 0.438 | 0.371 / 0.674 | 0.323 / 0.527 | 0.201 / 0.265 | 0.184 / 0.308 | 0.289 / 0.508 | 0.249 / 0.486 | 0.000786 / 0.000997 | 6.08e-06 / 1.08e-05 | 6.83e-06 / 1.46e-05 | 5.54e-06 / 8.63e-06 |
| ackley5 | 0.137 / 0.4 | 0.186 / 0.401 | 0.175 / 0.289 | 0.251 / 0.514 | 0.221 / 0.401 | 0.152 / 0.2 | 0.249 / 0.604 | 0.432 / 1.39 | 0.304 / 0.812 | 0.000702 / 0.00097 | 6.04e-06 / 1.43e-05 | 6.67e-06 / 1.03e-05 | 5.5e-06 / 1e-05 |
| rosenbrock4 | 0.125 / 0.211 | 0.18 / 0.267 | 0.164 / 0.263 | 0.202 / 0.314 | 0.195 / 0.3 | 0.125 / 0.166 | 0.141 / 0.25 | 0.216 / 0.351 | 0.158 / 0.264 | 0.000594 / 0.000771 | 5.92e-06 / 1.09e-05 | 6.63e-06 / 1.48e-05 | 5.58e-06 / 1.34e-05 |
| levy4 | 0.13 / 0.343 | 0.184 / 0.28 | 0.168 / 0.263 | 0.208 / 0.395 | 0.199 / 0.322 | 0.129 / 0.174 | 0.155 / 0.274 | 0.229 / 0.419 | 0.167 / 0.358 | 0.000603 / 0.000918 | 5.98e-06 / 1.4e-05 | 6.79e-06 / 1.44e-05 | 5.5e-06 / 1.33e-05 |
| styblinski_tang4 | 0.156 / 0.381 | 0.177 / 0.286 | 0.161 / 0.236 | 0.227 / 0.454 | 0.187 / 0.28 | 0.132 / 0.172 | 0.175 / 0.335 | 0.283 / 0.581 | 0.24 / 0.554 | 0.000604 / 0.00085 | 5.96e-06 / 1.25e-05 | 6.63e-06 / 1.48e-05 | 5.46e-06 / 9.34e-06 |
| hartmann6_noisy_homoscedastic | 0.247 / 0.652 | 0.231 / 0.525 | 0.206 / 0.34 | 0.362 / 0.787 | 0.303 / 0.51 | 0.196 / 0.265 | 0.282 / 0.767 | 0.483 / 1.36 | 0.39 / 0.905 | 0.00078 / 0.000953 | 6.29e-06 / 1.07e-05 | 7.04e-06 / 1.31e-05 | 5.83e-06 / 1.36e-05 |
| mixed_branin_cat4 | 0.563 / 0.987 | 1.09 / 1.87 | 1.16 / 2 | 1.23 / 2.17 | 1.3 / 2.27 | 0.876 / 1.73 | 0.251 / 0.392 | 0.434 / 0.654 | 0.813 / 1.28 | 0.000519 / 0.000706 | 7.96e-06 / 1.27e-05 | 8.79e-06 / 1.75e-05 | 7.5e-06 / 1.27e-05 |
| hartmann6_embedded20 | 0.448 / 0.84 | 0.322 / 0.586 | 0.288 / 0.517 | 0.00104 / 0.0014 | 0.838 / 1.43 | 0.628 / 0.861 | 0.24 / 0.492 | 0.359 / 0.917 | 0.605 / 1.13 | 0.00197 / 0.00238 | 6.62e-06 / 1.44e-05 | 7.52e-06 / 1.32e-05 | 6.17e-06 / 1.4e-05 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_auto | kalos_turbo | kalos_thompson | baybe_default | baybe_tuned | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | 384 | 386 | 386 | 391 | 394 | 405 | 369 | 389 | 406 | 299 | 293 | 292 | 292 |
| hartmann3 | 384 | 386 | 387 | 392 | 390 | 407 | 369 | 390 | 408 | 300 | 292 | 292 | 292 |
| hartmann6 | 385 | 386 | 387 | 392 | 389 | 415 | 370 | 390 | 407 | 300 | 292 | 292 | 293 |
| ackley5 | 384 | 386 | 386 | 390 | 390 | 411 | 370 | 391 | 407 | 300 | 292 | 292 | 292 |
| rosenbrock4 | 385 | 387 | 388 | 389 | 388 | 408 | 370 | 392 | 408 | 300 | 292 | 292 | 292 |
| levy4 | 384 | 387 | 387 | 389 | 390 | 408 | 370 | 391 | 407 | 300 | 292 | 292 | 292 |
| styblinski_tang4 | 384 | 385 | 386 | 389 | 387 | 409 | 370 | 390 | 406 | 300 | 292 | 292 | 292 |
| hartmann6_noisy_homoscedastic | 386 | 387 | 387 | 392 | 391 | 415 | 370 | 391 | 407 | 300 | 292 | 292 | 292 |
| mixed_branin_cat4 | 395 | 396 | 396 | 400 | 401 | 420 | 370 | 393 | 420 | 299 | 292 | 292 | 292 |
| hartmann6_embedded20 | 384 | 386 | 385 | 294 | 387 | 454 | 369 | 389 | 446 | 300 | 292 | 292 | 293 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | branin | 30 | 0.000193 [-0.00904, 0.0109] | 0.89 | 0.97 | +0.03 | -0.06 | 15/0/15 |
| kalos_matern | hartmann3 | 30 | -0.000143 [-0.00224, 0.000133] | 0.029 | 0.21 | -0.45 | -0.35 | 19/0/11 |
| kalos_matern | hartmann6 | 30 | -0.0364 [-0.0905, -0.0122] | 0.0028 | 0.025 | -0.61 | -0.39 | 24/0/6 |
| kalos_matern | ackley5 | 30 | -1.17 [-1.72, -0.254] | 0.0071 | 0.057 | -0.55 | -0.45 | 22/0/8 |
| kalos_matern | rosenbrock4 | 30 | -1.12 [-4.79, 0.565] | 0.062 | 0.37 | -0.40 | -0.25 | 19/1/10 |
| kalos_matern | levy4 | 30 | -0.425 [-0.667, -0.28] | 3.8e-06 | 3.8e-05 | -0.87 | -0.66 | 26/0/4 |
| kalos_matern | styblinski_tang4 | 30 | -2.62 [-10.8, 2.18] | 0.096 | 0.48 | -0.35 | -0.31 | 18/0/12 |
| kalos_matern | hartmann6_noisy_homoscedastic | 30 | -0.0563 [-0.193, 0.0569] | 0.38 | 0.97 | -0.19 | -0.22 | 18/0/12 |
| kalos_matern | mixed_branin_cat4 | 30 | 0.00646 [-0.017, 0.514] | 0.32 | 0.97 | +0.22 | +0.06 | 10/3/17 |
| kalos_matern | hartmann6_embedded20 | 30 | -0.0266 [-0.236, 0.00452] | 0.17 | 0.68 | -0.29 | -0.12 | 19/0/11 |
| kalos_turbo_matern | branin | 30 | -0.00737 [-0.0102, -0.00239] | 0.00031 | 0.0028 | -0.72 | -0.52 | 23/0/7 |
| kalos_turbo_matern | hartmann3 | 30 | -0.000134 [-0.00197, -3.58e-05] | 0.011 | 0.053 | -0.53 | -0.36 | 21/0/9 |
| kalos_turbo_matern | hartmann6 | 30 | -0.057 [-0.156, -0.0373] | 0.00019 | 0.0019 | -0.74 | -0.53 | 26/0/4 |
| kalos_turbo_matern | ackley5 | 30 | -1.18 [-1.63, -0.584] | 0.033 | 0.13 | -0.45 | -0.42 | 23/0/7 |
| kalos_turbo_matern | rosenbrock4 | 30 | -3.38 [-5.62, -0.207] | 0.0016 | 0.011 | -0.64 | -0.49 | 21/0/9 |
| kalos_turbo_matern | levy4 | 30 | -0.539 [-0.708, -0.339] | 0.00061 | 0.0049 | -0.69 | -0.72 | 26/0/4 |
| kalos_turbo_matern | styblinski_tang4 | 30 | -5.12 [-10.3, -2.04] | 0.084 | 0.25 | -0.36 | -0.28 | 21/0/9 |
| kalos_turbo_matern | hartmann6_noisy_homoscedastic | 30 | -0.0388 [-0.168, 0.072] | 0.78 | 0.78 | -0.06 | -0.11 | 17/0/13 |
| kalos_turbo_matern | mixed_branin_cat4 | 30 | -0.587 [-1.27, -0.151] | 0.0054 | 0.032 | -0.57 | -0.34 | 23/0/7 |
| kalos_turbo_matern | hartmann6_embedded20 | 30 | -0.044 [-0.29, 0.0491] | 0.11 | 0.25 | -0.34 | -0.12 | 17/0/13 |
| kalos_auto | branin | 30 | -0.000727 [-0.00736, 0.00311] | 0.48 | 1 | -0.15 | -0.14 | 16/0/14 |
| kalos_auto | hartmann3 | 30 | 0.000136 [-2.41e-05, 0.000447] | 0.052 | 0.47 | +0.41 | +0.18 | 10/0/20 |
| kalos_auto | hartmann6 | 30 | 0.000262 [-0.0186, 0.0488] | 0.53 | 1 | +0.14 | +0.07 | 15/0/15 |
| kalos_auto | ackley5 | 30 | -0.135 [-0.742, 0.858] | 0.78 | 1 | -0.06 | -0.16 | 16/0/14 |
| kalos_auto | rosenbrock4 | 30 | -0.314 [-2.67, 1.96] | 0.98 | 1 | -0.01 | +0.07 | 15/0/15 |
| kalos_auto | levy4 | 30 | -0.101 [-0.291, -0.000406] | 0.48 | 1 | -0.15 | -0.05 | 20/0/10 |
| kalos_auto | styblinski_tang4 | 30 | -1.1 [-7.28, 3.28] | 0.64 | 1 | -0.10 | -0.06 | 16/0/14 |
| kalos_auto | hartmann6_noisy_homoscedastic | 30 | 0.0485 [-0.0993, 0.143] | 0.78 | 1 | +0.06 | +0.06 | 12/0/18 |
| kalos_auto | mixed_branin_cat4 | 30 | 0.0296 [-0.336, 0.387] | 0.97 | 1 | +0.01 | -0.03 | 13/0/17 |
| kalos_auto | hartmann6_embedded20 | 30 | 1.1 [0.917, 1.23] | 1.9e-09 | 1.9e-08 | +1.00 | +0.90 | 0/0/30 |
| kalos_turbo | branin | 30 | -0.0103 [-0.0146, -0.00595] | 1e-07 | 1e-06 | -0.95 | -0.78 | 28/0/2 |
| kalos_turbo | hartmann3 | 30 | -0.000227 [-0.00059, -1.87e-05] | 0.18 | 0.89 | -0.29 | -0.23 | 20/0/10 |
| kalos_turbo | hartmann6 | 30 | -0.0148 [-0.0456, 0.017] | 0.6 | 1 | -0.11 | -0.01 | 18/0/12 |
| kalos_turbo | ackley5 | 30 | 0.00108 [-0.709, 0.925] | 0.84 | 1 | +0.05 | +0.00 | 15/0/15 |
| kalos_turbo | rosenbrock4 | 30 | -3.28 [-6.53, -0.669] | 0.025 | 0.17 | -0.47 | -0.30 | 21/0/9 |
| kalos_turbo | levy4 | 30 | -0.479 [-0.943, -0.149] | 0.00087 | 0.0078 | -0.67 | -0.55 | 26/0/4 |
| kalos_turbo | styblinski_tang4 | 30 | -5.39 [-10.5, -1.7] | 0.058 | 0.35 | -0.40 | -0.17 | 21/0/9 |
| kalos_turbo | hartmann6_noisy_homoscedastic | 30 | -0.0323 [-0.208, 0.0569] | 0.35 | 1 | -0.20 | -0.02 | 17/0/13 |
| kalos_turbo | mixed_branin_cat4 | 30 | -0.587 [-1.27, -0.151] | 0.0054 | 0.043 | -0.57 | -0.34 | 23/0/7 |
| kalos_turbo | hartmann6_embedded20 | 30 | 0.0567 [-0.0107, 0.199] | 0.23 | 0.91 | +0.26 | +0.13 | 11/0/19 |
| kalos_thompson | branin | 30 | 0.00136 [-0.00753, 0.00923] | 0.57 | 1 | +0.12 | +0.09 | 15/0/15 |
| kalos_thompson | hartmann3 | 30 | 0.00262 [0.00123, 0.00652] | 0.0035 | 0.01 | +0.60 | +0.57 | 7/0/23 |
| kalos_thompson | hartmann6 | 30 | 0.455 [0.282, 0.603] | 9.9e-05 | 0.00059 | +0.76 | +0.76 | 6/0/24 |
| kalos_thompson | ackley5 | 30 | 4.95 [3.24, 5.67] | 1.3e-08 | 1.3e-07 | +0.98 | +0.86 | 2/0/28 |
| kalos_thompson | rosenbrock4 | 30 | 18.8 [10.7, 32.8] | 1.4e-05 | 9.7e-05 | +0.84 | +0.65 | 5/1/24 |
| kalos_thompson | levy4 | 30 | 0.959 [0.208, 1.85] | 0.00014 | 0.0007 | +0.76 | +0.57 | 5/1/24 |
| kalos_thompson | styblinski_tang4 | 30 | 16.1 [13.1, 21.9] | 2.8e-06 | 2.2e-05 | +0.88 | +0.68 | 2/0/28 |
| kalos_thompson | hartmann6_noisy_homoscedastic | 30 | 0.573 [0.2, 0.69] | 0.00087 | 0.0035 | +0.67 | +0.56 | 5/0/25 |
| kalos_thompson | mixed_branin_cat4 | 30 | -0.148 [-0.412, 0.502] | 0.9 | 1 | -0.03 | -0.04 | 17/1/12 |
| kalos_thompson | hartmann6_embedded20 | 30 | 0.968 [0.772, 1.11] | 6.1e-08 | 5.5e-07 | +0.96 | +0.82 | 3/0/27 |
| baybe_default | branin | 30 | -0.00849 [-0.013, -0.00613] | 2.6e-07 | 2.3e-06 | -0.94 | -0.69 | 26/0/4 |
| baybe_default | hartmann3 | 30 | -0.000747 [-0.00231, -0.000404] | 8e-08 | 8e-07 | -0.96 | -0.83 | 28/0/2 |
| baybe_default | hartmann6 | 30 | -0.0423 [-0.0902, -0.0134] | 0.026 | 0.13 | -0.46 | -0.38 | 23/0/7 |
| baybe_default | ackley5 | 30 | -0.789 [-1.41, -0.308] | 0.026 | 0.13 | -0.46 | -0.32 | 22/0/8 |
| baybe_default | rosenbrock4 | 30 | -2.62 [-3.56, -1.11] | 0.00038 | 0.0027 | -0.71 | -0.37 | 24/0/6 |
| baybe_default | levy4 | 30 | -0.354 [-0.595, -0.272] | 3.2e-06 | 2.6e-05 | -0.88 | -0.64 | 27/0/3 |
| baybe_default | styblinski_tang4 | 30 | -7.41 [-13.4, -0.758] | 0.0062 | 0.037 | -0.56 | -0.38 | 23/0/7 |
| baybe_default | hartmann6_noisy_homoscedastic | 30 | 0.0725 [-0.0368, 0.168] | 0.18 | 0.37 | +0.28 | +0.21 | 12/0/18 |
| baybe_default | mixed_branin_cat4 | 30 | -0.29 [-0.888, 0.456] | 0.34 | 0.37 | -0.21 | -0.13 | 16/1/13 |
| baybe_default | hartmann6_embedded20 | 30 | -0.0966 [-0.289, 0.00257] | 0.073 | 0.22 | -0.38 | -0.20 | 20/0/10 |
| baybe_tuned | branin | 30 | 0.004 [-0.00608, 0.0137] | 0.24 | 0.95 | +0.25 | +0.18 | 12/0/18 |
| baybe_tuned | hartmann3 | 30 | -0.000151 [-0.00143, 0.0003] | 0.14 | 0.7 | -0.31 | -0.15 | 16/0/14 |
| baybe_tuned | hartmann6 | 30 | -0.0372 [-0.0997, -0.0185] | 0.004 | 0.036 | -0.59 | -0.44 | 24/0/6 |
| baybe_tuned | ackley5 | 30 | -1.16 [-1.59, -0.0814] | 0.04 | 0.28 | -0.43 | -0.41 | 22/0/8 |
| baybe_tuned | rosenbrock4 | 30 | -0.594 [-3.1, 1.5] | 0.3 | 0.95 | -0.22 | -0.20 | 17/1/12 |
| baybe_tuned | levy4 | 30 | -0.361 [-0.567, -0.201] | 0.00073 | 0.0073 | -0.68 | -0.52 | 24/0/6 |
| baybe_tuned | styblinski_tang4 | 30 | -3.49 [-12.1, 1.2] | 0.084 | 0.5 | -0.36 | -0.27 | 20/0/10 |
| baybe_tuned | hartmann6_noisy_homoscedastic | 30 | 0.0615 [-0.153, 0.105] | 0.95 | 1 | +0.02 | -0.02 | 13/0/17 |
| baybe_tuned | mixed_branin_cat4 | 30 | 0.0539 [-0.716, 0.867] | 0.97 | 1 | +0.01 | +0.04 | 13/2/15 |
| baybe_tuned | hartmann6_embedded20 | 30 | -0.0748 [-0.261, 0.0194] | 0.031 | 0.25 | -0.45 | -0.19 | 19/0/11 |
| botorch_reference | branin | 30 | 0.00118 [-0.00774, 0.00521] | 0.87 | 1 | -0.04 | -0.06 | 14/0/16 |
| botorch_reference | hartmann3 | 30 | 7.87e-05 [-0.000188, 0.000315] | 0.81 | 1 | +0.05 | -0.00 | 13/0/17 |
| botorch_reference | hartmann6 | 30 | 0.00166 [-0.0129, 0.0461] | 0.57 | 1 | +0.12 | +0.12 | 15/0/15 |
| botorch_reference | ackley5 | 30 | -0.00777 [-0.674, 1.43] | 0.64 | 1 | +0.10 | +0.06 | 15/0/15 |
| botorch_reference | rosenbrock4 | 30 | 0.134 [-1.75, 2.23] | 0.75 | 1 | +0.07 | +0.16 | 13/1/16 |
| botorch_reference | levy4 | 30 | -0.000392 [-0.152, 0.516] | 0.65 | 1 | +0.10 | +0.04 | 15/1/14 |
| botorch_reference | styblinski_tang4 | 30 | -1.26 [-6.67, 2.46] | 0.43 | 1 | -0.17 | -0.09 | 16/0/14 |
| botorch_reference | hartmann6_noisy_homoscedastic | 30 | 0.0993 [0.0234, 0.273] | 0.026 | 0.26 | +0.46 | +0.24 | 9/0/21 |
| botorch_reference | mixed_branin_cat4 | 30 | 0 [-0.0619, 0.243] | 0.35 | 1 | +0.21 | +0.11 | 12/4/14 |
| botorch_reference | hartmann6_embedded20 | 30 | 0.0333 [-0.079, 0.172] | 0.4 | 1 | +0.18 | +0.09 | 14/0/16 |
| optuna_tpe | branin | 30 | 0.321 [0.22, 0.621] | 1.9e-09 | 1.9e-08 | +1.00 | +0.95 | 0/0/30 |
| optuna_tpe | hartmann3 | 30 | 0.147 [0.0708, 0.19] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| optuna_tpe | hartmann6 | 30 | 0.352 [0.155, 0.48] | 6e-06 | 4.2e-05 | +0.86 | +0.70 | 7/0/23 |
| optuna_tpe | ackley5 | 30 | 3.88 [3.54, 6.26] | 3.5e-08 | 2.8e-07 | +0.97 | +0.88 | 1/0/29 |
| optuna_tpe | rosenbrock4 | 30 | 8.91 [1.66, 13] | 0.00024 | 0.0015 | +0.74 | +0.41 | 7/1/22 |
| optuna_tpe | levy4 | 30 | 0.118 [-0.216, 0.475] | 0.28 | 0.56 | +0.23 | +0.22 | 13/0/17 |
| optuna_tpe | styblinski_tang4 | 30 | 5.31 [-3.17, 14.4] | 0.13 | 0.5 | +0.32 | +0.17 | 12/1/17 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 30 | 0.266 [-0.0266, 0.363] | 0.12 | 0.5 | +0.32 | +0.33 | 11/0/19 |
| optuna_tpe | mixed_branin_cat4 | 30 | 0.248 [-0.185, 0.908] | 0.6 | 0.6 | +0.12 | +0.12 | 13/2/15 |
| optuna_tpe | hartmann6_embedded20 | 30 | 0.508 [0.243, 0.692] | 0.00026 | 0.0015 | +0.72 | +0.52 | 8/0/22 |
| random | branin | 30 | 1.72 [1.29, 2.37] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| random | hartmann3 | 30 | 0.574 [0.369, 0.75] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| random | hartmann6 | 30 | 1.21 [0.972, 1.7] | 1.9e-08 | 1.1e-07 | +0.98 | +0.95 | 2/0/28 |
| random | ackley5 | 30 | 11.2 [9.9, 12.1] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| random | rosenbrock4 | 30 | 59.3 [24.6, 100] | 1.6e-07 | 6.4e-07 | +0.95 | +0.83 | 4/1/25 |
| random | levy4 | 30 | 2.11 [1.73, 2.61] | 5.2e-08 | 2.6e-07 | +0.97 | +0.82 | 2/1/27 |
| random | styblinski_tang4 | 30 | 22.1 [13, 27.2] | 4.4e-05 | 8.8e-05 | +0.79 | +0.69 | 4/0/26 |
| random | hartmann6_noisy_homoscedastic | 30 | 1.22 [0.797, 1.62] | 5.1e-06 | 1.5e-05 | +0.86 | +0.79 | 3/0/27 |
| random | mixed_branin_cat4 | 30 | 0.957 [0.316, 2.87] | 0.0013 | 0.0013 | +0.68 | +0.59 | 5/3/22 |
| random | hartmann6_embedded20 | 30 | 1.07 [0.961, 1.23] | 1.9e-09 | 1.9e-08 | +1.00 | +0.88 | 0/0/30 |
| sobol | branin | 30 | 1.16 [0.791, 1.81] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | hartmann3 | 30 | 0.462 [0.359, 0.701] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | hartmann6 | 30 | 1.39 [1.07, 1.61] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| sobol | ackley5 | 30 | 11.1 [10.2, 11.8] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | rosenbrock4 | 30 | 57.4 [29.1, 103] | 2.6e-08 | 7.8e-08 | +0.98 | +0.89 | 2/1/27 |
| sobol | levy4 | 30 | 1.46 [1.13, 2.04] | 9.3e-09 | 4.7e-08 | +0.99 | +0.80 | 2/0/28 |
| sobol | styblinski_tang4 | 30 | 19.2 [12.4, 21.7] | 1.1e-05 | 2.1e-05 | +0.84 | +0.62 | 4/0/26 |
| sobol | hartmann6_noisy_homoscedastic | 30 | 1.37 [0.782, 1.52] | 5.6e-09 | 3.4e-08 | +0.99 | +0.83 | 1/0/29 |
| sobol | mixed_branin_cat4 | 30 | 1.11 [0.104, 1.59] | 0.0029 | 0.0029 | +0.65 | +0.50 | 5/4/21 |
| sobol | hartmann6_embedded20 | 30 | 1.03 [0.809, 1.19] | 1.3e-08 | 5.2e-08 | +0.98 | +0.84 | 1/0/29 |
| lhs | branin | 30 | 1.45 [0.994, 2.18] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | hartmann3 | 30 | 0.446 [0.318, 0.657] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | hartmann6 | 30 | 1.55 [1.04, 1.75] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| lhs | ackley5 | 30 | 11.8 [11, 12.3] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | rosenbrock4 | 30 | 54.8 [32.6, 84.3] | 7.5e-09 | 3.7e-08 | +1.00 | +0.87 | 1/1/28 |
| lhs | levy4 | 30 | 2.09 [1.61, 2.75] | 7.5e-09 | 3.7e-08 | +1.00 | +0.81 | 1/1/28 |
| lhs | styblinski_tang4 | 30 | 14.9 [8.45, 27.5] | 6.5e-06 | 1.3e-05 | +0.87 | +0.67 | 3/1/26 |
| lhs | hartmann6_noisy_homoscedastic | 30 | 1.25 [0.869, 1.53] | 9.3e-09 | 3.7e-08 | +0.99 | +0.82 | 2/0/28 |
| lhs | mixed_branin_cat4 | 30 | 0.951 [0.0691, 1.72] | 0.012 | 0.012 | +0.54 | +0.41 | 7/3/20 |
| lhs | hartmann6_embedded20 | 30 | 1.02 [0.864, 1.23] | 1.9e-09 | 1.9e-08 | +1.00 | +0.87 | 0/0/30 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | branin | 30 | -0.113 [-0.272, 0.125] | 0.5 | 1 | -0.14 | -0.03 | 17/0/13 |
| kalos_matern | hartmann3 | 30 | -0.129 [-0.292, -0.0365] | 0.047 | 0.24 | -0.42 | -0.27 | 21/0/9 |
| kalos_matern | hartmann6 | 30 | -0.178 [-0.341, -0.113] | 5e-05 | 0.0004 | -0.79 | -0.40 | 23/0/7 |
| kalos_matern | ackley5 | 30 | -0.125 [-0.164, -0.077] | 5.1e-06 | 4.6e-05 | -0.86 | -0.52 | 26/0/4 |
| kalos_matern | rosenbrock4 | 30 | -0.0775 [-0.219, -0.0264] | 0.0056 | 0.039 | -0.58 | -0.35 | 21/1/8 |
| kalos_matern | levy4 | 30 | -0.291 [-0.418, -0.156] | 3.2e-06 | 3.2e-05 | -0.88 | -0.59 | 27/0/3 |
| kalos_matern | styblinski_tang4 | 30 | -0.0746 [-0.241, -0.0305] | 0.02 | 0.12 | -0.48 | -0.33 | 21/0/9 |
| kalos_matern | hartmann6_noisy_homoscedastic | 30 | -0.112 [-0.221, 0.0186] | 0.058 | 0.24 | -0.40 | -0.22 | 18/0/12 |
| kalos_matern | mixed_branin_cat4 | 30 | 0.000386 [-0.0211, 0.089] | 0.56 | 1 | +0.13 | +0.01 | 12/3/15 |
| kalos_matern | hartmann6_embedded20 | 30 | -0.0598 [-0.148, 0.0407] | 0.17 | 0.51 | -0.29 | -0.15 | 18/0/12 |
| kalos_turbo_matern | branin | 30 | -0.414 [-0.507, -0.238] | 2.1e-05 | 0.00019 | -0.82 | -0.71 | 27/0/3 |
| kalos_turbo_matern | hartmann3 | 30 | -0.208 [-0.452, -0.123] | 0.002 | 0.01 | -0.63 | -0.38 | 23/0/7 |
| kalos_turbo_matern | hartmann6 | 30 | -0.252 [-0.383, -0.125] | 0.00014 | 0.00082 | -0.75 | -0.38 | 24/0/6 |
| kalos_turbo_matern | ackley5 | 30 | -0.0852 [-0.15, -0.0475] | 9.9e-05 | 0.00069 | -0.76 | -0.45 | 23/0/7 |
| kalos_turbo_matern | rosenbrock4 | 30 | -0.157 [-0.247, -0.0698] | 3.5e-05 | 0.00028 | -0.80 | -0.45 | 24/0/6 |
| kalos_turbo_matern | levy4 | 30 | -0.438 [-0.6, -0.286] | 6e-06 | 6e-05 | -0.86 | -0.63 | 26/0/4 |
| kalos_turbo_matern | styblinski_tang4 | 30 | -0.145 [-0.294, -0.0346] | 0.003 | 0.012 | -0.60 | -0.36 | 22/0/8 |
| kalos_turbo_matern | hartmann6_noisy_homoscedastic | 30 | -0.0506 [-0.218, 0.0126] | 0.12 | 0.18 | -0.33 | -0.16 | 19/0/11 |
| kalos_turbo_matern | mixed_branin_cat4 | 30 | -0.174 [-0.374, -0.0443] | 0.017 | 0.052 | -0.49 | -0.28 | 22/0/8 |
| kalos_turbo_matern | hartmann6_embedded20 | 30 | -0.0843 [-0.217, 0.017] | 0.088 | 0.18 | -0.36 | -0.22 | 19/0/11 |
| kalos_auto | branin | 30 | 0.0302 [-0.063, 0.177] | 0.21 | 1 | +0.27 | +0.11 | 12/0/18 |
| kalos_auto | hartmann3 | 30 | 0.00149 [-0.0198, 0.0237] | 0.7 | 1 | +0.08 | +0.01 | 15/0/15 |
| kalos_auto | hartmann6 | 30 | 0.0249 [-0.0261, 0.117] | 0.34 | 1 | +0.20 | +0.10 | 13/0/17 |
| kalos_auto | ackley5 | 30 | 0.0158 [-0.0451, 0.0331] | 0.89 | 1 | +0.03 | +0.02 | 12/0/18 |
| kalos_auto | rosenbrock4 | 30 | 0.00862 [-0.0186, 0.113] | 0.32 | 1 | +0.21 | +0.14 | 13/0/17 |
| kalos_auto | levy4 | 30 | 0.0101 [-0.0771, 0.0676] | 1 | 1 | +0.00 | -0.05 | 14/0/16 |
| kalos_auto | styblinski_tang4 | 30 | -0.0126 [-0.0652, 0.055] | 0.81 | 1 | -0.05 | -0.05 | 16/0/14 |
| kalos_auto | hartmann6_noisy_homoscedastic | 30 | -0.0125 [-0.0772, 0.0592] | 0.58 | 1 | -0.12 | -0.06 | 18/0/12 |
| kalos_auto | mixed_branin_cat4 | 30 | -0.0272 [-0.0749, 0.0886] | 0.72 | 1 | -0.08 | -0.06 | 17/0/13 |
| kalos_auto | hartmann6_embedded20 | 30 | 0.24 [0.188, 0.284] | 3.5e-08 | 3.5e-07 | +0.97 | +0.66 | 1/0/29 |
| kalos_turbo | branin | 30 | -0.545 [-0.794, -0.45] | 3.5e-08 | 3.5e-07 | -0.97 | -0.85 | 28/0/2 |
| kalos_turbo | hartmann3 | 30 | -0.229 [-0.32, -0.103] | 0.011 | 0.09 | -0.52 | -0.27 | 23/0/7 |
| kalos_turbo | hartmann6 | 30 | -0.037 [-0.0805, 0.0173] | 0.42 | 1 | -0.17 | +0.04 | 18/0/12 |
| kalos_turbo | ackley5 | 30 | 0.00392 [-0.0361, 0.0333] | 0.87 | 1 | +0.04 | +0.04 | 14/0/16 |
| kalos_turbo | rosenbrock4 | 30 | -0.064 [-0.138, -0.0171] | 0.043 | 0.26 | -0.42 | -0.18 | 21/0/9 |
| kalos_turbo | levy4 | 30 | -0.241 [-0.411, -0.116] | 5.6e-05 | 0.0005 | -0.78 | -0.43 | 24/0/6 |
| kalos_turbo | styblinski_tang4 | 30 | -0.0384 [-0.0904, 0.0146] | 0.21 | 1 | -0.26 | -0.07 | 19/0/11 |
| kalos_turbo | hartmann6_noisy_homoscedastic | 30 | -0.0623 [-0.131, 0.0348] | 0.39 | 1 | -0.18 | -0.08 | 17/0/13 |
| kalos_turbo | mixed_branin_cat4 | 30 | -0.174 [-0.374, -0.0443] | 0.017 | 0.12 | -0.49 | -0.28 | 22/0/8 |
| kalos_turbo | hartmann6_embedded20 | 30 | 0.0129 [-0.0179, 0.0395] | 0.53 | 1 | +0.14 | +0.04 | 14/0/16 |
| kalos_thompson | branin | 30 | 0.292 [0.134, 0.35] | 0.001 | 0.0021 | +0.66 | +0.42 | 4/0/26 |
| kalos_thompson | hartmann3 | 30 | 0.435 [0.198, 0.614] | 9.2e-06 | 6.5e-05 | +0.85 | +0.51 | 4/0/26 |
| kalos_thompson | hartmann6 | 30 | 0.333 [0.158, 0.431] | 1.6e-05 | 9.6e-05 | +0.83 | +0.62 | 5/0/25 |
| kalos_thompson | ackley5 | 30 | 0.116 [0.0818, 0.163] | 2e-06 | 1.8e-05 | +0.89 | +0.70 | 4/0/26 |
| kalos_thompson | rosenbrock4 | 30 | 0.435 [0.223, 0.539] | 7.6e-06 | 6.1e-05 | +0.86 | +0.52 | 3/1/26 |
| kalos_thompson | levy4 | 30 | 0.206 [0.0577, 0.396] | 0.00041 | 0.0012 | +0.71 | +0.50 | 7/1/22 |
| kalos_thompson | styblinski_tang4 | 30 | 0.087 [0.059, 0.182] | 3e-05 | 0.00015 | +0.81 | +0.48 | 6/0/24 |
| kalos_thompson | hartmann6_noisy_homoscedastic | 30 | 0.19 [0.125, 0.267] | 0.00015 | 0.00061 | +0.75 | +0.40 | 8/0/22 |
| kalos_thompson | mixed_branin_cat4 | 30 | 0.0325 [-0.0769, 0.194] | 0.78 | 0.78 | +0.06 | +0.03 | 13/1/16 |
| kalos_thompson | hartmann6_embedded20 | 30 | 0.229 [0.184, 0.281] | 1.6e-07 | 1.6e-06 | +0.94 | +0.65 | 2/0/28 |
| baybe_default | branin | 30 | -0.248 [-0.554, -0.135] | 0.00087 | 0.0052 | -0.67 | -0.52 | 24/0/6 |
| baybe_default | hartmann3 | 30 | -0.197 [-0.35, 0.0096] | 0.0028 | 0.011 | -0.61 | -0.31 | 19/0/11 |
| baybe_default | hartmann6 | 30 | -0.19 [-0.386, -0.0777] | 0.00042 | 0.0033 | -0.70 | -0.40 | 22/0/8 |
| baybe_default | ackley5 | 30 | -0.0976 [-0.143, -0.036] | 0.0019 | 0.0093 | -0.63 | -0.35 | 23/0/7 |
| baybe_default | rosenbrock4 | 30 | -0.137 [-0.312, -0.0399] | 5e-05 | 0.00045 | -0.79 | -0.45 | 24/0/6 |
| baybe_default | levy4 | 30 | -0.321 [-0.417, -0.219] | 1e-06 | 1e-05 | -0.91 | -0.54 | 26/0/4 |
| baybe_default | styblinski_tang4 | 30 | -0.141 [-0.309, -0.0505] | 0.00073 | 0.0051 | -0.68 | -0.43 | 25/0/5 |
| baybe_default | hartmann6_noisy_homoscedastic | 30 | 0.0163 [-0.0629, 0.0934] | 0.7 | 0.74 | +0.08 | +0.08 | 14/0/16 |
| baybe_default | mixed_branin_cat4 | 30 | -0.0627 [-0.196, 0.0901] | 0.37 | 0.74 | -0.20 | -0.13 | 17/1/12 |
| baybe_default | hartmann6_embedded20 | 30 | -0.0688 [-0.209, -0.0225] | 0.0071 | 0.021 | -0.55 | -0.27 | 23/0/7 |
| baybe_tuned | branin | 30 | -0.00414 [-0.177, 0.236] | 0.78 | 0.99 | +0.06 | +0.10 | 15/0/15 |
| baybe_tuned | hartmann3 | 30 | -0.0284 [-0.25, 0.0765] | 0.26 | 0.88 | -0.24 | -0.17 | 17/0/13 |
| baybe_tuned | hartmann6 | 30 | -0.231 [-0.323, -0.0929] | 5e-05 | 0.0005 | -0.79 | -0.41 | 25/0/5 |
| baybe_tuned | ackley5 | 30 | -0.109 [-0.152, -0.0498] | 0.00031 | 0.0028 | -0.72 | -0.40 | 22/0/8 |
| baybe_tuned | rosenbrock4 | 30 | -0.0884 [-0.163, -9.23e-05] | 0.0099 | 0.069 | -0.54 | -0.33 | 20/1/9 |
| baybe_tuned | levy4 | 30 | -0.186 [-0.42, -0.0996] | 0.00087 | 0.007 | -0.67 | -0.51 | 22/0/8 |
| baybe_tuned | styblinski_tang4 | 30 | -0.0316 [-0.236, -0.0031] | 0.045 | 0.26 | -0.42 | -0.26 | 20/0/10 |
| baybe_tuned | hartmann6_noisy_homoscedastic | 30 | -0.117 [-0.235, 0.0469] | 0.22 | 0.88 | -0.26 | -0.17 | 17/0/13 |
| baybe_tuned | mixed_branin_cat4 | 30 | 0 [-0.186, 0.0603] | 0.49 | 0.99 | -0.15 | -0.07 | 14/2/14 |
| baybe_tuned | hartmann6_embedded20 | 30 | -0.114 [-0.21, -0.0133] | 0.043 | 0.26 | -0.42 | -0.21 | 20/0/10 |
| botorch_reference | branin | 30 | 0.0103 [-0.0712, 0.067] | 0.72 | 1 | +0.08 | +0.08 | 14/0/16 |
| botorch_reference | hartmann3 | 30 | 0.00253 [-0.0768, 0.128] | 0.58 | 1 | +0.12 | +0.01 | 14/0/16 |
| botorch_reference | hartmann6 | 30 | 0.0305 [-0.017, 0.0697] | 0.24 | 1 | +0.25 | +0.12 | 13/0/17 |
| botorch_reference | ackley5 | 30 | 0.00984 [-0.0253, 0.0386] | 0.89 | 1 | +0.03 | +0.04 | 14/0/16 |
| botorch_reference | rosenbrock4 | 30 | 0.000172 [-0.038, 0.0828] | 0.48 | 1 | +0.15 | +0.08 | 14/1/15 |
| botorch_reference | levy4 | 30 | 0.0144 [-0.0836, 0.0509] | 0.8 | 1 | -0.06 | -0.02 | 13/1/16 |
| botorch_reference | styblinski_tang4 | 30 | -0.0243 [-0.0742, 0.056] | 0.49 | 1 | -0.15 | -0.05 | 16/0/14 |
| botorch_reference | hartmann6_noisy_homoscedastic | 30 | 0.0677 [0.0148, 0.112] | 0.015 | 0.15 | +0.50 | +0.21 | 8/0/22 |
| botorch_reference | mixed_branin_cat4 | 30 | 0.00208 [-0.0183, 0.0629] | 0.45 | 1 | +0.17 | +0.07 | 11/4/15 |
| botorch_reference | hartmann6_embedded20 | 30 | -0.00628 [-0.0421, 0.0354] | 0.98 | 1 | -0.01 | +0.02 | 16/0/14 |
| optuna_tpe | branin | 30 | 0.903 [0.608, 1] | 1.9e-09 | 1.9e-08 | +1.00 | +0.92 | 0/0/30 |
| optuna_tpe | hartmann3 | 30 | 1.32 [1.13, 1.49] | 1.9e-09 | 1.9e-08 | +1.00 | +0.96 | 0/0/30 |
| optuna_tpe | hartmann6 | 30 | 0.206 [0.0804, 0.33] | 1.8e-05 | 0.00013 | +0.82 | +0.56 | 7/0/23 |
| optuna_tpe | ackley5 | 30 | 0.0965 [0.0592, 0.158] | 1.6e-05 | 0.00013 | +0.83 | +0.62 | 5/0/25 |
| optuna_tpe | rosenbrock4 | 30 | 0.135 [0.0147, 0.231] | 0.0011 | 0.0064 | +0.67 | +0.33 | 9/1/20 |
| optuna_tpe | levy4 | 30 | 0.0721 [0.00738, 0.252] | 0.035 | 0.14 | +0.44 | +0.23 | 10/0/20 |
| optuna_tpe | styblinski_tang4 | 30 | 0.0352 [-0.0145, 0.105] | 0.36 | 0.72 | +0.20 | +0.16 | 10/1/19 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 30 | 0.121 [-0.0459, 0.223] | 0.1 | 0.3 | +0.35 | +0.19 | 11/0/19 |
| optuna_tpe | mixed_branin_cat4 | 30 | 0.0591 [-0.108, 0.181] | 0.65 | 0.72 | +0.10 | +0.08 | 13/2/15 |
| optuna_tpe | hartmann6_embedded20 | 30 | 0.126 [-0.0154, 0.229] | 0.0081 | 0.041 | +0.54 | +0.30 | 11/0/19 |
| random | branin | 30 | 1.22 [1.05, 1.39] | 3.7e-09 | 2.2e-08 | +1.00 | +0.95 | 1/0/29 |
| random | hartmann3 | 30 | 1.74 [1.41, 1.87] | 1.9e-09 | 1.9e-08 | +1.00 | +0.96 | 0/0/30 |
| random | hartmann6 | 30 | 0.518 [0.443, 0.601] | 1.9e-09 | 1.9e-08 | +1.00 | +0.90 | 0/0/30 |
| random | ackley5 | 30 | 0.218 [0.183, 0.265] | 1.9e-09 | 1.9e-08 | +1.00 | +0.92 | 0/0/30 |
| random | rosenbrock4 | 30 | 0.536 [0.234, 0.628] | 1.6e-07 | 6.4e-07 | +0.95 | +0.65 | 3/1/26 |
| random | levy4 | 30 | 0.351 [0.197, 0.463] | 3.7e-09 | 2.2e-08 | +1.00 | +0.73 | 0/1/29 |
| random | styblinski_tang4 | 30 | 0.108 [0.0486, 0.154] | 0.002 | 0.0025 | +0.63 | +0.40 | 6/0/24 |
| random | hartmann6_noisy_homoscedastic | 30 | 0.302 [0.236, 0.366] | 2.3e-06 | 7e-06 | +0.88 | +0.63 | 2/0/28 |
| random | mixed_branin_cat4 | 30 | 0.169 [0.0199, 0.384] | 0.0013 | 0.0025 | +0.68 | +0.41 | 6/3/21 |
| random | hartmann6_embedded20 | 30 | 0.229 [0.146, 0.311] | 1.9e-09 | 1.9e-08 | +1.00 | +0.69 | 0/0/30 |
| sobol | branin | 30 | 1.04 [0.86, 1.23] | 1.9e-09 | 1.9e-08 | +1.00 | +0.96 | 0/0/30 |
| sobol | hartmann3 | 30 | 1.54 [1.37, 1.73] | 1.9e-09 | 1.9e-08 | +1.00 | +0.96 | 0/0/30 |
| sobol | hartmann6 | 30 | 0.482 [0.364, 0.637] | 1.9e-09 | 1.9e-08 | +1.00 | +0.90 | 0/0/30 |
| sobol | ackley5 | 30 | 0.207 [0.185, 0.261] | 1.3e-08 | 9.1e-08 | +0.98 | +0.89 | 2/0/28 |
| sobol | rosenbrock4 | 30 | 0.571 [0.27, 0.64] | 5.2e-08 | 2.8e-07 | +0.97 | +0.72 | 1/1/28 |
| sobol | levy4 | 30 | 0.32 [0.102, 0.427] | 5.1e-06 | 1.5e-05 | +0.86 | +0.66 | 5/0/25 |
| sobol | styblinski_tang4 | 30 | 0.0936 [0.05, 0.161] | 5.6e-05 | 0.00011 | +0.78 | +0.46 | 5/0/25 |
| sobol | hartmann6_noisy_homoscedastic | 30 | 0.292 [0.197, 0.41] | 4.7e-08 | 2.8e-07 | +0.97 | +0.68 | 2/0/28 |
| sobol | mixed_branin_cat4 | 30 | 0.136 [0.0317, 0.275] | 0.00032 | 0.00032 | +0.76 | +0.38 | 4/4/22 |
| sobol | hartmann6_embedded20 | 30 | 0.249 [0.188, 0.312] | 1.4e-06 | 5.7e-06 | +0.90 | +0.61 | 4/0/26 |
| lhs | branin | 30 | 1.09 [0.911, 1.27] | 1.9e-09 | 1.9e-08 | +1.00 | +0.94 | 0/0/30 |
| lhs | hartmann3 | 30 | 1.63 [1.29, 1.78] | 1.9e-09 | 1.9e-08 | +1.00 | +0.94 | 0/0/30 |
| lhs | hartmann6 | 30 | 0.509 [0.4, 0.636] | 3.7e-09 | 3e-08 | +1.00 | +0.90 | 1/0/29 |
| lhs | ackley5 | 30 | 0.207 [0.199, 0.272] | 3.7e-09 | 3e-08 | +1.00 | +0.92 | 1/0/29 |
| lhs | rosenbrock4 | 30 | 0.467 [0.317, 0.58] | 3.7e-08 | 1.5e-07 | +0.98 | +0.68 | 2/1/27 |
| lhs | levy4 | 30 | 0.293 [0.143, 0.435] | 7.7e-07 | 2.3e-06 | +0.92 | +0.65 | 2/1/27 |
| lhs | styblinski_tang4 | 30 | 0.0734 [0.0401, 0.137] | 0.00037 | 0.00074 | +0.72 | +0.39 | 6/1/23 |
| lhs | hartmann6_noisy_homoscedastic | 30 | 0.289 [0.225, 0.333] | 2.6e-08 | 1.3e-07 | +0.97 | +0.65 | 2/0/28 |
| lhs | mixed_branin_cat4 | 30 | 0.132 [0, 0.319] | 0.03 | 0.03 | +0.48 | +0.27 | 8/3/19 |
| lhs | hartmann6_embedded20 | 30 | 0.239 [0.169, 0.297] | 1.9e-08 | 1.1e-07 | +0.98 | +0.66 | 1/0/29 |

**Paired on shared seeds: method minus `baybe_default`, final simple regret** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | branin | 30 | 0.00849 [0.00613, 0.013] | 2.6e-07 | 2.3e-06 | +0.94 | +0.69 | 4/0/26 |
| kalos_baseline | hartmann3 | 30 | 0.000747 [0.000404, 0.00231] | 8e-08 | 8e-07 | +0.96 | +0.83 | 2/0/28 |
| kalos_baseline | hartmann6 | 30 | 0.0423 [0.0134, 0.0902] | 0.026 | 0.13 | +0.46 | +0.38 | 7/0/23 |
| kalos_baseline | ackley5 | 30 | 0.789 [0.308, 1.41] | 0.026 | 0.13 | +0.46 | +0.32 | 8/0/22 |
| kalos_baseline | rosenbrock4 | 30 | 2.62 [1.11, 3.56] | 0.00038 | 0.0027 | +0.71 | +0.37 | 6/0/24 |
| kalos_baseline | levy4 | 30 | 0.354 [0.272, 0.595] | 3.2e-06 | 2.6e-05 | +0.88 | +0.64 | 3/0/27 |
| kalos_baseline | styblinski_tang4 | 30 | 7.41 [0.758, 13.4] | 0.0062 | 0.037 | +0.56 | +0.38 | 7/0/23 |
| kalos_baseline | hartmann6_noisy_homoscedastic | 30 | -0.0725 [-0.168, 0.0368] | 0.18 | 0.37 | -0.28 | -0.21 | 18/0/12 |
| kalos_baseline | mixed_branin_cat4 | 30 | 0.29 [-0.456, 0.888] | 0.34 | 0.37 | +0.21 | +0.13 | 13/1/16 |
| kalos_baseline | hartmann6_embedded20 | 30 | 0.0966 [-0.00257, 0.289] | 0.073 | 0.22 | +0.38 | +0.20 | 10/0/20 |
| kalos_matern | branin | 30 | 0.00756 [0.00439, 0.0164] | 0.00017 | 0.0015 | +0.74 | +0.58 | 6/0/24 |
| kalos_matern | hartmann3 | 30 | 0.00033 [0.000254, 0.000532] | 4.4e-06 | 4.4e-05 | +0.87 | +0.76 | 4/0/26 |
| kalos_matern | hartmann6 | 30 | 0.00458 [-0.00492, 0.0133] | 0.39 | 1 | +0.18 | +0.09 | 11/0/19 |
| kalos_matern | ackley5 | 30 | -0.0546 [-0.823, 0.553] | 0.58 | 1 | -0.12 | -0.11 | 15/0/15 |
| kalos_matern | rosenbrock4 | 30 | 1.27 [0.574, 1.82] | 0.055 | 0.38 | +0.40 | +0.19 | 8/0/22 |
| kalos_matern | levy4 | 30 | 0.0198 [-0.0328, 0.0632] | 0.67 | 1 | +0.09 | +0.10 | 13/0/17 |
| kalos_matern | styblinski_tang4 | 30 | 0.58 [-0.167, 2.69] | 0.32 | 1 | +0.21 | +0.06 | 12/0/18 |
| kalos_matern | hartmann6_noisy_homoscedastic | 30 | -0.238 [-0.362, -0.0541] | 0.0062 | 0.05 | -0.56 | -0.36 | 23/0/7 |
| kalos_matern | mixed_branin_cat4 | 30 | 0.229 [-0.619, 1.07] | 0.29 | 1 | +0.23 | +0.17 | 13/1/16 |
| kalos_matern | hartmann6_embedded20 | 30 | 0.072 [0.0102, 0.105] | 0.084 | 0.5 | +0.36 | +0.08 | 9/0/21 |
| kalos_turbo_matern | branin | 30 | 0.00155 [-0.000321, 0.00329] | 0.05 | 0.4 | +0.41 | +0.32 | 11/0/19 |
| kalos_turbo_matern | hartmann3 | 30 | 0.000415 [0.00023, 0.000646] | 5.1e-06 | 5.1e-05 | +0.86 | +0.80 | 5/0/25 |
| kalos_turbo_matern | hartmann6 | 30 | -0.008 [-0.0175, 0.00122] | 0.1 | 0.6 | -0.35 | -0.16 | 20/0/10 |
| kalos_turbo_matern | ackley5 | 30 | -0.243 [-0.739, 0.266] | 0.5 | 1 | -0.14 | -0.11 | 17/0/13 |
| kalos_turbo_matern | rosenbrock4 | 30 | -0.273 [-1.29, 0.103] | 0.17 | 0.85 | -0.29 | -0.14 | 17/0/13 |
| kalos_turbo_matern | levy4 | 30 | -0.0585 [-0.161, -0.0309] | 0.019 | 0.17 | -0.49 | -0.34 | 22/0/8 |
| kalos_turbo_matern | styblinski_tang4 | 30 | -1.1 [-1.92, -0.144] | 0.4 | 1 | -0.18 | -0.02 | 21/0/9 |
| kalos_turbo_matern | hartmann6_noisy_homoscedastic | 30 | -0.0888 [-0.273, 0.00606] | 0.055 | 0.4 | -0.40 | -0.26 | 20/0/10 |
| kalos_turbo_matern | mixed_branin_cat4 | 30 | -0.236 [-1.02, 0.115] | 0.23 | 0.91 | -0.26 | -0.35 | 20/0/10 |
| kalos_turbo_matern | hartmann6_embedded20 | 30 | 0.00791 [-0.0357, 0.0483] | 0.76 | 1 | +0.07 | +0.05 | 13/0/17 |
| kalos_auto | branin | 30 | 0.00579 [0.00323, 0.011] | 0.00023 | 0.0016 | +0.73 | +0.60 | 8/0/22 |
| kalos_auto | hartmann3 | 30 | 0.00125 [0.000477, 0.0078] | 1.9e-09 | 1.9e-08 | +1.00 | +0.92 | 0/0/30 |
| kalos_auto | hartmann6 | 30 | 0.0958 [0.021, 0.247] | 0.00042 | 0.0025 | +0.70 | +0.45 | 6/0/24 |
| kalos_auto | ackley5 | 30 | 0.633 [0.014, 1.32] | 0.18 | 0.53 | +0.29 | +0.15 | 10/0/20 |
| kalos_auto | rosenbrock4 | 30 | 3.05 [0.929, 7.21] | 0.005 | 0.025 | +0.57 | +0.42 | 9/0/21 |
| kalos_auto | levy4 | 30 | 0.416 [0.175, 0.654] | 0.00011 | 0.00088 | +0.76 | +0.55 | 6/0/24 |
| kalos_auto | styblinski_tang4 | 30 | 3.39 [1.27, 13.3] | 0.005 | 0.025 | +0.57 | +0.34 | 9/0/21 |
| kalos_auto | hartmann6_noisy_homoscedastic | 30 | -0.0194 [-0.166, 0.0244] | 0.25 | 0.53 | -0.24 | -0.16 | 15/0/15 |
| kalos_auto | mixed_branin_cat4 | 30 | 0.00953 [-0.748, 0.503] | 0.45 | 0.53 | +0.16 | +0.07 | 15/0/15 |
| kalos_auto | hartmann6_embedded20 | 30 | 1.29 [1.04, 1.43] | 1.9e-09 | 1.9e-08 | +1.00 | +0.94 | 0/0/30 |
| kalos_turbo | branin | 30 | -0.000341 [-0.00113, 0.000546] | 0.21 | 0.85 | -0.26 | -0.07 | 16/0/14 |
| kalos_turbo | hartmann3 | 30 | 0.000337 [0.000211, 0.00047] | 1.6e-07 | 1.6e-06 | +0.94 | +0.78 | 2/0/28 |
| kalos_turbo | hartmann6 | 30 | 0.0306 [-0.0017, 0.221] | 0.031 | 0.19 | +0.45 | +0.32 | 11/0/19 |
| kalos_turbo | ackley5 | 30 | 1.12 [0.252, 1.74] | 0.026 | 0.18 | +0.46 | +0.28 | 8/0/22 |
| kalos_turbo | rosenbrock4 | 30 | 0.104 [-1.39, 1.49] | 0.86 | 1 | +0.04 | +0.09 | 15/0/15 |
| kalos_turbo | levy4 | 30 | -0.00649 [-0.101, 0.175] | 0.66 | 1 | +0.10 | -0.00 | 16/0/14 |
| kalos_turbo | styblinski_tang4 | 30 | 1.42 [-1.28, 5.53] | 0.15 | 0.76 | +0.30 | +0.24 | 14/0/16 |
| kalos_turbo | hartmann6_noisy_homoscedastic | 30 | -0.0767 [-0.186, -0.0118] | 0.016 | 0.15 | -0.50 | -0.28 | 22/0/8 |
| kalos_turbo | mixed_branin_cat4 | 30 | -0.236 [-1.02, 0.115] | 0.23 | 0.85 | -0.26 | -0.35 | 20/0/10 |
| kalos_turbo | hartmann6_embedded20 | 30 | 0.17 [0.02, 0.355] | 0.021 | 0.17 | +0.48 | +0.32 | 8/0/22 |
| kalos_thompson | branin | 30 | 0.00999 [0.00658, 0.0231] | 4.4e-06 | 1.3e-05 | +0.87 | +0.68 | 4/0/26 |
| kalos_thompson | hartmann3 | 30 | 0.00502 [0.00252, 0.00951] | 1.9e-09 | 1.9e-08 | +1.00 | +0.99 | 0/0/30 |
| kalos_thompson | hartmann6 | 30 | 0.504 [0.326, 0.683] | 9.3e-09 | 5.6e-08 | +0.99 | +0.90 | 1/0/29 |
| kalos_thompson | ackley5 | 30 | 5.52 [4.16, 6.86] | 3.7e-09 | 3e-08 | +1.00 | +0.89 | 1/0/29 |
| kalos_thompson | rosenbrock4 | 30 | 25.3 [15.1, 34.9] | 1.9e-09 | 1.9e-08 | +1.00 | +0.84 | 0/0/30 |
| kalos_thompson | levy4 | 30 | 1.58 [1.12, 2.34] | 6.1e-08 | 2.5e-07 | +0.96 | +0.89 | 2/0/28 |
| kalos_thompson | styblinski_tang4 | 30 | 26.8 [21.7, 31] | 3.7e-09 | 3e-08 | +1.00 | +0.92 | 1/0/29 |
| kalos_thompson | hartmann6_noisy_homoscedastic | 30 | 0.437 [0.0617, 0.525] | 0.0037 | 0.0075 | +0.59 | +0.39 | 7/0/23 |
| kalos_thompson | mixed_branin_cat4 | 30 | 0.149 [-0.243, 0.737] | 0.28 | 0.28 | +0.23 | +0.10 | 12/1/17 |
| kalos_thompson | hartmann6_embedded20 | 30 | 1.01 [0.826, 1.13] | 9.3e-09 | 5.6e-08 | +0.99 | +0.88 | 2/0/28 |
| baybe_tuned | branin | 30 | 0.0151 [0.00826, 0.0244] | 4.7e-08 | 4.2e-07 | +0.97 | +0.74 | 2/0/28 |
| baybe_tuned | hartmann3 | 30 | 0.000556 [0.000427, 0.000784] | 1.9e-09 | 1.9e-08 | +1.00 | +0.89 | 0/0/30 |
| baybe_tuned | hartmann6 | 30 | 0.000117 [-0.0132, 0.00617] | 0.44 | 1 | -0.17 | +0.01 | 14/0/16 |
| baybe_tuned | ackley5 | 30 | -0.127 [-1.13, 0.511] | 0.63 | 1 | -0.11 | -0.15 | 16/0/14 |
| baybe_tuned | rosenbrock4 | 30 | 1.38 [0.0535, 2.23] | 0.035 | 0.24 | +0.44 | +0.17 | 10/0/20 |
| baybe_tuned | levy4 | 30 | 0.0579 [-0.0137, 0.168] | 0.19 | 0.76 | +0.28 | +0.16 | 10/0/20 |
| baybe_tuned | styblinski_tang4 | 30 | 1.1 [-0.308, 2.25] | 0.13 | 0.65 | +0.32 | +0.12 | 11/0/19 |
| baybe_tuned | hartmann6_noisy_homoscedastic | 30 | -0.093 [-0.179, 0.00416] | 0.017 | 0.14 | -0.49 | -0.26 | 18/0/12 |
| baybe_tuned | mixed_branin_cat4 | 30 | 0.102 [0.0251, 0.183] | 0.11 | 0.63 | +0.35 | +0.16 | 8/1/21 |
| baybe_tuned | hartmann6_embedded20 | 30 | -0.00707 [-0.0248, 0.0567] | 0.92 | 1 | -0.02 | -0.02 | 16/0/14 |
| botorch_reference | branin | 30 | 0.00594 [0.00248, 0.0156] | 0.00026 | 0.0021 | +0.72 | +0.59 | 8/0/22 |
| botorch_reference | hartmann3 | 30 | 0.000561 [0.000396, 0.00137] | 1.9e-09 | 1.9e-08 | +1.00 | +0.92 | 0/0/30 |
| botorch_reference | hartmann6 | 30 | 0.0442 [0.0291, 0.172] | 0.00038 | 0.0027 | +0.71 | +0.46 | 7/0/23 |
| botorch_reference | ackley5 | 30 | 0.813 [0.173, 1.5] | 0.015 | 0.044 | +0.51 | +0.36 | 8/0/22 |
| botorch_reference | rosenbrock4 | 30 | 2.52 [1.21, 8.88] | 0.00061 | 0.0037 | +0.69 | +0.54 | 7/0/23 |
| botorch_reference | levy4 | 30 | 0.593 [0.154, 1.23] | 7.1e-05 | 0.00064 | +0.78 | +0.58 | 6/0/24 |
| botorch_reference | styblinski_tang4 | 30 | 3.46 [1.26, 8.31] | 0.0022 | 0.011 | +0.62 | +0.31 | 7/0/23 |
| botorch_reference | hartmann6_noisy_homoscedastic | 30 | 0.0235 [-0.0216, 0.137] | 0.54 | 0.54 | +0.13 | +0.04 | 12/0/18 |
| botorch_reference | mixed_branin_cat4 | 30 | 0.35 [-0.19, 1.05] | 0.051 | 0.1 | +0.42 | +0.23 | 11/1/18 |
| botorch_reference | hartmann6_embedded20 | 30 | 0.187 [0.0303, 0.246] | 0.0093 | 0.037 | +0.54 | +0.28 | 10/0/20 |
| optuna_tpe | branin | 30 | 0.367 [0.241, 0.627] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| optuna_tpe | hartmann3 | 30 | 0.151 [0.0722, 0.192] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| optuna_tpe | hartmann6 | 30 | 0.359 [0.25, 0.487] | 3.7e-09 | 3e-08 | +1.00 | +0.87 | 1/0/29 |
| optuna_tpe | ackley5 | 30 | 5.65 [3.88, 6.74] | 3.7e-09 | 3e-08 | +1.00 | +0.91 | 1/0/29 |
| optuna_tpe | rosenbrock4 | 30 | 11 [3.35, 17.2] | 1.4e-05 | 5.6e-05 | +0.83 | +0.68 | 4/0/26 |
| optuna_tpe | levy4 | 30 | 0.573 [0.36, 1.02] | 3.8e-06 | 1.9e-05 | +0.87 | +0.73 | 4/0/26 |
| optuna_tpe | styblinski_tang4 | 30 | 15.2 [7.4, 18.6] | 1.4e-06 | 8.5e-06 | +0.90 | +0.54 | 4/0/26 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 30 | 0.0494 [-0.342, 0.24] | 1 | 1 | -0.00 | +0.09 | 14/0/16 |
| optuna_tpe | mixed_branin_cat4 | 30 | 0.251 [-0.0131, 0.556] | 0.051 | 0.1 | +0.42 | +0.22 | 10/1/19 |
| optuna_tpe | hartmann6_embedded20 | 30 | 0.65 [0.307, 0.923] | 9.9e-05 | 0.0003 | +0.76 | +0.66 | 6/0/24 |
| random | branin | 30 | 1.75 [1.3, 2.37] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| random | hartmann3 | 30 | 0.578 [0.373, 0.754] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| random | hartmann6 | 30 | 1.26 [1.03, 1.67] | 1.9e-09 | 1.9e-08 | +1.00 | +0.99 | 0/0/30 |
| random | ackley5 | 30 | 11.5 [10.7, 12.6] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| random | rosenbrock4 | 30 | 58.9 [33.2, 106] | 1.9e-09 | 1.9e-08 | +1.00 | +0.94 | 0/0/30 |
| random | levy4 | 30 | 2.9 [2.14, 3.41] | 9.3e-09 | 2.8e-08 | +0.99 | +0.96 | 1/0/29 |
| random | styblinski_tang4 | 30 | 26.2 [21.7, 34.1] | 3.7e-09 | 1.9e-08 | +1.00 | +0.93 | 1/0/29 |
| random | hartmann6_noisy_homoscedastic | 30 | 0.931 [0.607, 1.43] | 2.8e-06 | 2.8e-06 | +0.88 | +0.72 | 4/0/26 |
| random | mixed_branin_cat4 | 30 | 1.56 [1.04, 2.49] | 2.6e-07 | 5.2e-07 | +0.94 | +0.69 | 3/1/26 |
| random | hartmann6_embedded20 | 30 | 1.21 [0.982, 1.41] | 1.9e-09 | 1.9e-08 | +1.00 | +0.92 | 0/0/30 |
| sobol | branin | 30 | 1.19 [0.793, 1.83] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | hartmann3 | 30 | 0.463 [0.364, 0.702] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | hartmann6 | 30 | 1.52 [1.16, 1.77] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | ackley5 | 30 | 11.8 [10.6, 12.6] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| sobol | rosenbrock4 | 30 | 64 [35.1, 103] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| sobol | levy4 | 30 | 2.23 [1.65, 2.65] | 1.9e-09 | 1.9e-08 | +1.00 | +0.98 | 0/0/30 |
| sobol | styblinski_tang4 | 30 | 28 [19.8, 32.6] | 1.3e-08 | 3.9e-08 | +0.98 | +0.87 | 1/0/29 |
| sobol | hartmann6_noisy_homoscedastic | 30 | 1.12 [0.679, 1.47] | 1.6e-07 | 3.3e-07 | +0.94 | +0.81 | 1/0/29 |
| sobol | mixed_branin_cat4 | 30 | 1.57 [0.693, 2.41] | 6.3e-05 | 6.3e-05 | +0.80 | +0.64 | 4/2/24 |
| sobol | hartmann6_embedded20 | 30 | 1.1 [0.869, 1.26] | 1.9e-09 | 1.9e-08 | +1.00 | +0.90 | 0/0/30 |
| lhs | branin | 30 | 1.48 [0.997, 2.18] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | hartmann3 | 30 | 0.45 [0.318, 0.661] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | hartmann6 | 30 | 1.66 [1.16, 1.87] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | ackley5 | 30 | 12.5 [11.1, 13.4] | 1.9e-09 | 1.9e-08 | +1.00 | +1.00 | 0/0/30 |
| lhs | rosenbrock4 | 30 | 60.9 [36.2, 86.8] | 3.7e-09 | 1.9e-08 | +1.00 | +0.96 | 1/0/29 |
| lhs | levy4 | 30 | 2.83 [2.39, 4.04] | 1.9e-09 | 1.9e-08 | +1.00 | +0.96 | 0/0/30 |
| lhs | styblinski_tang4 | 30 | 27.7 [20.9, 34] | 1.9e-08 | 3.9e-08 | +0.98 | +0.91 | 1/0/29 |
| lhs | hartmann6_noisy_homoscedastic | 30 | 1.02 [0.69, 1.39] | 1.3e-08 | 3.9e-08 | +0.98 | +0.79 | 1/0/29 |
| lhs | mixed_branin_cat4 | 30 | 0.935 [0.312, 1.67] | 0.00022 | 0.00022 | +0.75 | +0.52 | 4/2/24 |
| lhs | hartmann6_embedded20 | 30 | 1.05 [0.976, 1.22] | 1.9e-09 | 1.9e-08 | +1.00 | +0.92 | 0/0/30 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | branin | 30 | 0.248 [0.135, 0.554] | 0.00087 | 0.0052 | +0.67 | +0.52 | 6/0/24 |
| kalos_baseline | hartmann3 | 30 | 0.197 [-0.0096, 0.35] | 0.0028 | 0.011 | +0.61 | +0.31 | 11/0/19 |
| kalos_baseline | hartmann6 | 30 | 0.19 [0.0777, 0.386] | 0.00042 | 0.0033 | +0.70 | +0.40 | 8/0/22 |
| kalos_baseline | ackley5 | 30 | 0.0976 [0.036, 0.143] | 0.0019 | 0.0093 | +0.63 | +0.35 | 7/0/23 |
| kalos_baseline | rosenbrock4 | 30 | 0.137 [0.0399, 0.312] | 5e-05 | 0.00045 | +0.79 | +0.45 | 6/0/24 |
| kalos_baseline | levy4 | 30 | 0.321 [0.219, 0.417] | 1e-06 | 1e-05 | +0.91 | +0.54 | 4/0/26 |
| kalos_baseline | styblinski_tang4 | 30 | 0.141 [0.0505, 0.309] | 0.00073 | 0.0051 | +0.68 | +0.43 | 5/0/25 |
| kalos_baseline | hartmann6_noisy_homoscedastic | 30 | -0.0163 [-0.0934, 0.0629] | 0.7 | 0.74 | -0.08 | -0.08 | 16/0/14 |
| kalos_baseline | mixed_branin_cat4 | 30 | 0.0627 [-0.0901, 0.196] | 0.37 | 0.74 | +0.20 | +0.13 | 12/1/17 |
| kalos_baseline | hartmann6_embedded20 | 30 | 0.0688 [0.0225, 0.209] | 0.0071 | 0.021 | +0.55 | +0.27 | 7/0/23 |
| kalos_matern | branin | 30 | 0.284 [0.147, 0.486] | 0.00095 | 0.0095 | +0.66 | +0.37 | 5/0/25 |
| kalos_matern | hartmann3 | 30 | 0.021 [-0.0777, 0.195] | 0.4 | 0.89 | +0.18 | +0.04 | 14/0/16 |
| kalos_matern | hartmann6 | 30 | -0.000253 [-0.0558, 0.0803] | 0.7 | 0.89 | +0.08 | +0.05 | 15/0/15 |
| kalos_matern | ackley5 | 30 | -0.016 [-0.0531, 0.0265] | 0.29 | 0.89 | -0.23 | -0.12 | 17/0/13 |
| kalos_matern | rosenbrock4 | 30 | 0.0544 [0.0217, 0.11] | 0.0012 | 0.011 | +0.65 | +0.12 | 8/0/22 |
| kalos_matern | levy4 | 30 | 0.0782 [0.0036, 0.134] | 0.064 | 0.35 | +0.39 | +0.10 | 10/0/20 |
| kalos_matern | styblinski_tang4 | 30 | 0.0277 [0.000624, 0.0602] | 0.058 | 0.35 | +0.40 | +0.10 | 10/0/20 |
| kalos_matern | hartmann6_noisy_homoscedastic | 30 | -0.086 [-0.185, -0.0215] | 0.016 | 0.13 | -0.50 | -0.26 | 21/0/9 |
| kalos_matern | mixed_branin_cat4 | 30 | 0.0469 [-0.0569, 0.155] | 0.22 | 0.89 | +0.26 | +0.16 | 13/1/16 |
| kalos_matern | hartmann6_embedded20 | 30 | 0.0488 [-0.00508, 0.0925] | 0.026 | 0.18 | +0.46 | +0.10 | 11/0/19 |
| kalos_turbo_matern | branin | 30 | -0.0377 [-0.244, 0.0955] | 0.46 | 1 | -0.16 | -0.14 | 16/0/14 |
| kalos_turbo_matern | hartmann3 | 30 | -0.0355 [-0.156, 0.178] | 0.82 | 1 | -0.05 | -0.09 | 17/0/13 |
| kalos_turbo_matern | hartmann6 | 30 | -0.0618 [-0.102, 0.00652] | 0.43 | 1 | -0.17 | +0.02 | 19/0/11 |
| kalos_turbo_matern | ackley5 | 30 | -0.00731 [-0.046, 0.0393] | 0.7 | 1 | -0.08 | -0.06 | 17/0/13 |
| kalos_turbo_matern | rosenbrock4 | 30 | -0.0104 [-0.0389, 0.053] | 0.87 | 1 | +0.04 | -0.01 | 16/0/14 |
| kalos_turbo_matern | levy4 | 30 | -0.0488 [-0.0944, 0.015] | 0.08 | 0.8 | -0.37 | -0.10 | 19/0/11 |
| kalos_turbo_matern | styblinski_tang4 | 30 | 0.00318 [-0.082, 0.0137] | 0.57 | 1 | -0.12 | +0.02 | 14/0/16 |
| kalos_turbo_matern | hartmann6_noisy_homoscedastic | 30 | -0.0407 [-0.198, 0.016] | 0.096 | 0.86 | -0.35 | -0.16 | 19/0/11 |
| kalos_turbo_matern | mixed_branin_cat4 | 30 | -0.115 [-0.416, 0.0543] | 0.11 | 0.91 | -0.33 | -0.19 | 18/0/12 |
| kalos_turbo_matern | hartmann6_embedded20 | 30 | 0.0097 [-0.0187, 0.0588] | 0.22 | 1 | +0.26 | +0.05 | 13/0/17 |
| kalos_auto | branin | 30 | 0.547 [0.177, 0.69] | 0.00038 | 0.0021 | +0.71 | +0.57 | 8/0/22 |
| kalos_auto | hartmann3 | 30 | 0.216 [0.0853, 0.319] | 0.00087 | 0.0035 | +0.67 | +0.32 | 7/0/23 |
| kalos_auto | hartmann6 | 30 | 0.249 [0.115, 0.373] | 6e-06 | 5.4e-05 | +0.86 | +0.44 | 4/0/26 |
| kalos_auto | ackley5 | 30 | 0.109 [0.0369, 0.142] | 0.0026 | 0.0077 | +0.61 | +0.36 | 8/0/22 |
| kalos_auto | rosenbrock4 | 30 | 0.263 [0.0649, 0.317] | 0.00015 | 0.0011 | +0.75 | +0.50 | 6/0/24 |
| kalos_auto | levy4 | 30 | 0.384 [0.162, 0.49] | 9.2e-06 | 7.4e-05 | +0.85 | +0.54 | 6/0/24 |
| kalos_auto | styblinski_tang4 | 30 | 0.11 [0.0597, 0.244] | 0.00034 | 0.0021 | +0.71 | +0.37 | 7/0/23 |
| kalos_auto | hartmann6_noisy_homoscedastic | 30 | 0.0215 [-0.143, 0.0621] | 0.6 | 1 | -0.11 | -0.09 | 13/0/17 |
| kalos_auto | mixed_branin_cat4 | 30 | -0.0152 [-0.144, 0.139] | 0.73 | 1 | +0.08 | +0.06 | 16/0/14 |
| kalos_auto | hartmann6_embedded20 | 30 | 0.361 [0.291, 0.444] | 1.9e-09 | 1.9e-08 | +1.00 | +0.84 | 0/0/30 |
| kalos_turbo | branin | 30 | -0.328 [-0.438, -0.0673] | 0.0071 | 0.043 | -0.55 | -0.35 | 23/0/7 |
| kalos_turbo | hartmann3 | 30 | 0.00721 [-0.193, 0.141] | 0.87 | 0.87 | -0.04 | -0.02 | 15/0/15 |
| kalos_turbo | hartmann6 | 30 | 0.177 [0.0701, 0.34] | 0.00014 | 0.0014 | +0.75 | +0.42 | 7/0/23 |
| kalos_turbo | ackley5 | 30 | 0.113 [0.0128, 0.133] | 0.00051 | 0.0045 | +0.69 | +0.36 | 9/0/21 |
| kalos_turbo | rosenbrock4 | 30 | 0.0929 [-0.0572, 0.272] | 0.058 | 0.29 | +0.40 | +0.27 | 11/0/19 |
| kalos_turbo | levy4 | 30 | 0.08 [-0.141, 0.332] | 0.32 | 0.87 | +0.21 | +0.10 | 14/0/16 |
| kalos_turbo | styblinski_tang4 | 30 | 0.104 [0.0272, 0.261] | 0.0011 | 0.0091 | +0.66 | +0.33 | 9/0/21 |
| kalos_turbo | hartmann6_noisy_homoscedastic | 30 | -0.0427 [-0.126, 0.0516] | 0.29 | 0.87 | -0.23 | -0.10 | 18/0/12 |
| kalos_turbo | mixed_branin_cat4 | 30 | -0.115 [-0.416, 0.0543] | 0.11 | 0.46 | -0.33 | -0.19 | 18/0/12 |
| kalos_turbo | hartmann6_embedded20 | 30 | 0.0751 [0.0324, 0.212] | 0.0011 | 0.0091 | +0.66 | +0.30 | 6/0/24 |
| kalos_thompson | branin | 30 | 0.659 [0.375, 0.866] | 3.1e-07 | 1e-06 | +0.93 | +0.70 | 3/0/27 |
| kalos_thompson | hartmann3 | 30 | 0.528 [0.453, 0.764] | 1e-07 | 6.1e-07 | +0.95 | +0.73 | 2/0/28 |
| kalos_thompson | hartmann6 | 30 | 0.569 [0.28, 0.717] | 1.3e-07 | 6.5e-07 | +0.95 | +0.84 | 3/0/27 |
| kalos_thompson | ackley5 | 30 | 0.223 [0.141, 0.248] | 2.6e-07 | 1e-06 | +0.94 | +0.72 | 3/0/27 |
| kalos_thompson | rosenbrock4 | 30 | 0.533 [0.441, 0.711] | 5.6e-09 | 5.6e-08 | +0.99 | +0.74 | 1/0/29 |
| kalos_thompson | levy4 | 30 | 0.625 [0.44, 0.753] | 8e-08 | 5.6e-07 | +0.96 | +0.82 | 3/0/27 |
| kalos_thompson | styblinski_tang4 | 30 | 0.242 [0.187, 0.365] | 9.3e-09 | 8.4e-08 | +0.99 | +0.77 | 2/0/28 |
| kalos_thompson | hartmann6_noisy_homoscedastic | 30 | 0.141 [0.0683, 0.292] | 0.002 | 0.004 | +0.63 | +0.30 | 9/0/21 |
| kalos_thompson | mixed_branin_cat4 | 30 | 0.0185 [-0.224, 0.282] | 0.69 | 0.69 | +0.09 | +0.13 | 13/1/16 |
| kalos_thompson | hartmann6_embedded20 | 30 | 0.361 [0.291, 0.444] | 9.3e-09 | 8.4e-08 | +0.99 | +0.82 | 2/0/28 |
| baybe_tuned | branin | 30 | 0.417 [0.195, 0.598] | 2.3e-06 | 2.3e-05 | +0.88 | +0.52 | 5/0/25 |
| baybe_tuned | hartmann3 | 30 | 0.0867 [-0.0116, 0.232] | 0.073 | 0.44 | +0.38 | +0.11 | 11/0/19 |
| baybe_tuned | hartmann6 | 30 | -0.0218 [-0.0459, 0.00696] | 0.61 | 1 | -0.11 | +0.01 | 19/0/11 |
| baybe_tuned | ackley5 | 30 | 0.00112 [-0.0403, 0.0235] | 0.84 | 1 | -0.05 | -0.07 | 15/0/15 |
| baybe_tuned | rosenbrock4 | 30 | 0.0545 [0.0162, 0.139] | 0.002 | 0.018 | +0.63 | +0.12 | 9/0/21 |
| baybe_tuned | levy4 | 30 | 0.172 [0.0575, 0.233] | 0.061 | 0.42 | +0.39 | +0.14 | 9/0/21 |
| baybe_tuned | styblinski_tang4 | 30 | 0.027 [0.00215, 0.0973] | 0.038 | 0.31 | +0.43 | +0.15 | 8/0/22 |
| baybe_tuned | hartmann6_noisy_homoscedastic | 30 | -0.0426 [-0.113, 0.0257] | 0.08 | 0.44 | -0.37 | -0.19 | 17/0/13 |
| baybe_tuned | mixed_branin_cat4 | 30 | 0.0312 [-0.00138, 0.0536] | 0.12 | 0.46 | +0.34 | +0.04 | 10/1/19 |
| baybe_tuned | hartmann6_embedded20 | 30 | 0.00378 [-0.0219, 0.0304] | 0.57 | 1 | +0.12 | +0.01 | 14/0/16 |
| botorch_reference | branin | 30 | 0.426 [0.065, 0.514] | 0.00028 | 0.0017 | +0.72 | +0.54 | 8/0/22 |
| botorch_reference | hartmann3 | 30 | 0.19 [0.0925, 0.286] | 0.00028 | 0.0017 | +0.72 | +0.30 | 7/0/23 |
| botorch_reference | hartmann6 | 30 | 0.221 [0.143, 0.415] | 1.7e-06 | 1.7e-05 | +0.89 | +0.48 | 5/0/25 |
| botorch_reference | ackley5 | 30 | 0.0864 [0.0335, 0.128] | 0.0019 | 0.0075 | +0.63 | +0.33 | 7/0/23 |
| botorch_reference | rosenbrock4 | 30 | 0.198 [0.0616, 0.302] | 0.00014 | 0.0011 | +0.75 | +0.49 | 4/0/26 |
| botorch_reference | levy4 | 30 | 0.33 [0.225, 0.412] | 3e-05 | 0.00027 | +0.81 | +0.54 | 5/0/25 |
| botorch_reference | styblinski_tang4 | 30 | 0.104 [0.0652, 0.202] | 0.00021 | 0.0015 | +0.73 | +0.34 | 8/0/22 |
| botorch_reference | hartmann6_noisy_homoscedastic | 30 | 0.043 [-0.00585, 0.122] | 0.1 | 0.12 | +0.35 | +0.10 | 11/0/19 |
| botorch_reference | mixed_branin_cat4 | 30 | 0.0648 [0.00616, 0.205] | 0.059 | 0.12 | +0.40 | +0.19 | 9/1/20 |
| botorch_reference | hartmann6_embedded20 | 30 | 0.13 [0.0197, 0.214] | 0.013 | 0.039 | +0.51 | +0.28 | 9/0/21 |
| optuna_tpe | branin | 30 | 1.11 [0.742, 1.4] | 3.7e-09 | 3.4e-08 | +1.00 | +0.95 | 1/0/29 |
| optuna_tpe | hartmann3 | 30 | 1.55 [1.35, 1.63] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| optuna_tpe | hartmann6 | 30 | 0.38 [0.277, 0.8] | 3.1e-07 | 1.9e-06 | +0.93 | +0.77 | 3/0/27 |
| optuna_tpe | ackley5 | 30 | 0.192 [0.157, 0.237] | 4.7e-07 | 2.4e-06 | +0.92 | +0.67 | 5/0/25 |
| optuna_tpe | rosenbrock4 | 30 | 0.31 [0.231, 0.444] | 1.3e-07 | 9.1e-07 | +0.95 | +0.65 | 4/0/26 |
| optuna_tpe | levy4 | 30 | 0.499 [0.248, 0.614] | 8e-08 | 6.4e-07 | +0.96 | +0.70 | 3/0/27 |
| optuna_tpe | styblinski_tang4 | 30 | 0.177 [0.129, 0.313] | 1.2e-06 | 4.8e-06 | +0.90 | +0.53 | 2/0/28 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 30 | 0.0729 [-0.127, 0.111] | 0.54 | 0.54 | +0.13 | +0.07 | 13/0/17 |
| optuna_tpe | mixed_branin_cat4 | 30 | 0.104 [-0.0324, 0.245] | 0.12 | 0.23 | +0.34 | +0.20 | 12/1/17 |
| optuna_tpe | hartmann6_embedded20 | 30 | 0.306 [0.133, 0.354] | 8.9e-05 | 0.00027 | +0.77 | +0.57 | 7/0/23 |
| random | branin | 30 | 1.44 [1.24, 1.72] | 3.7e-09 | 2.2e-08 | +1.00 | +0.98 | 1/0/29 |
| random | hartmann3 | 30 | 1.89 [1.66, 2.06] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| random | hartmann6 | 30 | 0.742 [0.637, 0.929] | 5.6e-09 | 2.8e-08 | +0.99 | +0.95 | 1/0/29 |
| random | ackley5 | 30 | 0.313 [0.249, 0.36] | 1.9e-09 | 1.9e-08 | +1.00 | +0.94 | 0/0/30 |
| random | rosenbrock4 | 30 | 0.748 [0.489, 0.967] | 1.3e-08 | 5.2e-08 | +0.98 | +0.82 | 1/0/29 |
| random | levy4 | 30 | 0.709 [0.535, 0.789] | 1.9e-09 | 1.9e-08 | +1.00 | +0.91 | 0/0/30 |
| random | styblinski_tang4 | 30 | 0.252 [0.197, 0.395] | 1.3e-07 | 3.9e-07 | +0.95 | +0.73 | 2/0/28 |
| random | hartmann6_noisy_homoscedastic | 30 | 0.239 [0.14, 0.406] | 1.1e-05 | 2.1e-05 | +0.84 | +0.59 | 4/0/26 |
| random | mixed_branin_cat4 | 30 | 0.218 [0.153, 0.368] | 6e-05 | 6e-05 | +0.79 | +0.51 | 3/1/26 |
| random | hartmann6_embedded20 | 30 | 0.373 [0.284, 0.437] | 1.9e-09 | 1.9e-08 | +1.00 | +0.83 | 0/0/30 |
| sobol | branin | 30 | 1.43 [1.1, 1.62] | 1.9e-09 | 1.9e-08 | +1.00 | +0.98 | 0/0/30 |
| sobol | hartmann3 | 30 | 1.76 [1.59, 2] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| sobol | hartmann6 | 30 | 0.742 [0.595, 0.901] | 1.9e-09 | 1.9e-08 | +1.00 | +0.95 | 0/0/30 |
| sobol | ackley5 | 30 | 0.309 [0.243, 0.36] | 1.9e-09 | 1.9e-08 | +1.00 | +0.93 | 0/0/30 |
| sobol | rosenbrock4 | 30 | 0.688 [0.51, 0.841] | 1.9e-09 | 1.9e-08 | +1.00 | +0.85 | 0/0/30 |
| sobol | levy4 | 30 | 0.66 [0.509, 0.804] | 2.6e-08 | 1e-07 | +0.97 | +0.88 | 2/0/28 |
| sobol | styblinski_tang4 | 30 | 0.296 [0.18, 0.395] | 6.1e-08 | 1.8e-07 | +0.96 | +0.74 | 1/0/29 |
| sobol | hartmann6_noisy_homoscedastic | 30 | 0.256 [0.147, 0.422] | 4.4e-06 | 8.8e-06 | +0.87 | +0.61 | 6/0/24 |
| sobol | mixed_branin_cat4 | 30 | 0.256 [0.112, 0.362] | 4.8e-06 | 8.8e-06 | +0.89 | +0.48 | 4/2/24 |
| sobol | hartmann6_embedded20 | 30 | 0.371 [0.286, 0.446] | 9.3e-09 | 4.7e-08 | +0.99 | +0.79 | 1/0/29 |
| lhs | branin | 30 | 1.29 [0.992, 1.45] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| lhs | hartmann3 | 30 | 1.82 [1.62, 2.01] | 1.9e-09 | 1.9e-08 | +1.00 | +0.96 | 0/0/30 |
| lhs | hartmann6 | 30 | 0.729 [0.646, 0.935] | 3.7e-09 | 1.9e-08 | +1.00 | +0.96 | 1/0/29 |
| lhs | ackley5 | 30 | 0.328 [0.232, 0.371] | 1.9e-09 | 1.9e-08 | +1.00 | +0.97 | 0/0/30 |
| lhs | rosenbrock4 | 30 | 0.617 [0.528, 0.826] | 1.9e-09 | 1.9e-08 | +1.00 | +0.83 | 0/0/30 |
| lhs | levy4 | 30 | 0.663 [0.485, 0.836] | 5.6e-09 | 2.2e-08 | +0.99 | +0.87 | 1/0/29 |
| lhs | styblinski_tang4 | 30 | 0.277 [0.188, 0.413] | 5.7e-07 | 1.7e-06 | +0.92 | +0.73 | 5/0/25 |
| lhs | hartmann6_noisy_homoscedastic | 30 | 0.219 [0.119, 0.438] | 1.7e-06 | 3.4e-06 | +0.89 | +0.60 | 4/0/26 |
| lhs | mixed_branin_cat4 | 30 | 0.206 [0.0322, 0.391] | 0.0022 | 0.0022 | +0.64 | +0.38 | 7/2/21 |
| lhs | hartmann6_embedded20 | 30 | 0.364 [0.25, 0.459] | 1.9e-09 | 1.9e-08 | +1.00 | +0.83 | 0/0/30 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| kalos_matern vs kalos_baseline | hartmann6, levy4 | - | branin, hartmann3, ackley5, rosenbrock4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| kalos_turbo_matern vs kalos_baseline | branin, hartmann6, rosenbrock4, levy4, mixed_branin_cat4 | - | hartmann3, ackley5, styblinski_tang4, hartmann6_noisy_homoscedastic, hartmann6_embedded20 |
| kalos_auto vs kalos_baseline | - | hartmann6_embedded20 | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4 |
| kalos_turbo vs kalos_baseline | branin, levy4, mixed_branin_cat4 | - | hartmann3, hartmann6, ackley5, rosenbrock4, styblinski_tang4, hartmann6_noisy_homoscedastic, hartmann6_embedded20 |
| kalos_thompson vs kalos_baseline | - | hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, hartmann6_embedded20 | branin, mixed_branin_cat4 |
| baybe_default vs kalos_baseline | branin, hartmann3, rosenbrock4, levy4, styblinski_tang4 | - | hartmann6, ackley5, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| baybe_tuned vs kalos_baseline | hartmann6, levy4 | - | branin, hartmann3, ackley5, rosenbrock4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| botorch_reference vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| optuna_tpe vs kalos_baseline | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, hartmann6_embedded20 | levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4 |
| random vs kalos_baseline | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | - |
| sobol vs kalos_baseline | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | - |
| lhs vs kalos_baseline | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | - |
| kalos_baseline vs baybe_default | - | branin, hartmann3, rosenbrock4, levy4, styblinski_tang4 | hartmann6, ackley5, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| kalos_matern vs baybe_default | hartmann6_noisy_homoscedastic | branin, hartmann3 | hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, mixed_branin_cat4, hartmann6_embedded20 |
| kalos_turbo_matern vs baybe_default | - | hartmann3 | branin, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| kalos_auto vs baybe_default | - | branin, hartmann3, hartmann6, rosenbrock4, levy4, styblinski_tang4, hartmann6_embedded20 | ackley5, hartmann6_noisy_homoscedastic, mixed_branin_cat4 |
| kalos_turbo vs baybe_default | - | hartmann3 | branin, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| kalos_thompson vs baybe_default | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, hartmann6_embedded20 | mixed_branin_cat4 |
| baybe_tuned vs baybe_default | - | branin, hartmann3 | hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| botorch_reference vs baybe_default | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_embedded20 | hartmann6_noisy_homoscedastic, mixed_branin_cat4 |
| optuna_tpe vs baybe_default | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_embedded20 | hartmann6_noisy_homoscedastic, mixed_branin_cat4 |
| random vs baybe_default | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | - |
| sobol vs baybe_default | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | - |
| lhs vs baybe_default | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 | - |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 33d8e91f05225f4b0e0ba34734fe67f4698e1111, 6ca6538eac18803a4614ab972061b5cf23a808cc, 9471ce50b3bb96c30f91074e194e009bb61d9437, 97236585f6d49c88347f417c9bd436c421995c4a, f1b2d4e6dce5f8160fb814a35713079ae0d2cc91.

![main_regret_curves](../benchmarks/results/kalos2/figures/main_regret_curves.png)

![main_latency](../benchmarks/results/kalos2/figures/main_latency.png)

![main_memory](../benchmarks/results/kalos2/figures/main_memory.png)
<!-- END GENERATED:main -->

## Generated tables: tier `batch`

<!-- BEGIN GENERATED:batch -->
Tier `batch`: 90 units (90 raw lines) in `benchmarks/results/kalos2/batch.jsonl` (+ `batch.part-*.jsonl`). **Seeds per problem shared by every method: min 10, max 10** - SHORT of the 30-seed target. All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=10; botorch_reference: ok=10; kalos_baseline: ok=10; kalos_matern: ok=10; kalos_turbo_matern: ok=10; lhs: ok=10; optuna_tpe: ok=10; random: ok=10; sobol: ok=10.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| hartmann6 | 6 | 14 | 8 x q=4 | 10 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| hartmann6 | 0.276 [0.218, 0.439] | 0.16 [0.0281, 0.258] | **0.00909 [0.00351, 0.15]** | 0.0128 [0.00423, 0.189] | 0.383 [0.259, 0.542] | 0.52 [0.361, 0.706] | 1.01 [0.921, 1.26] | 1.22 [0.921, 1.84] | 1.33 [0.921, 1.81] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| hartmann6 | 0.309 +/- 0.185 | 0.195 +/- 0.222 | 0.0799 +/- 0.104 | 0.0971 +/- 0.125 | 0.495 +/- 0.472 | 0.649 +/- 0.415 | 1.08 +/- 0.473 | 1.4 +/- 0.606 | 1.34 +/- 0.547 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| hartmann6 | -0.123 [0.074] | -0.357 [0.793] | -0.48 [0.595] | **-0.564 [0.724]** | -0.101 [0.301] | -0.137 [0.445] | 0.167 [0.236] | 0.253 [0.344] | 0.234 [0.279] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| hartmann6 | 22 / 0.20 | 24 / 0.60 | 24 / 0.90 | 22 / 0.60 | 26 / 0.20 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |

**Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| hartmann6 | 2.18 / 4.23 | 3.24 / 4.84 | 1.88 / 4.97 | 1.94 / 3.78 | 1.47 / 2.91 | 0.00317 / 0.00367 | 7.56e-06 / 1.33e-05 | 8.56e-06 / 1.58e-05 | 7.04e-06 / 8.33e-05 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| hartmann6 | 514 | 410 | 410 | 514 | 514 | 514 | 514 | 514 | 514 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | hartmann6 | 10 | -0.221 [-0.286, -0.00903] | 0.16 | 0.16 | -0.53 | -0.40 | 8/0/2 |
| kalos_turbo_matern | hartmann6 | 10 | -0.235 [-0.338, -0.0616] | 0.002 | 0.002 | -1.00 | -0.78 | 10/0/0 |
| baybe_default | hartmann6 | 10 | -0.162 [-0.397, -0.0222] | 0.0059 | 0.0059 | -0.93 | -0.74 | 9/0/1 |
| botorch_reference | hartmann6 | 10 | 0.045 [-0.176, 0.399] | 0.38 | 0.38 | +0.35 | +0.24 | 3/0/7 |
| optuna_tpe | hartmann6 | 10 | 0.272 [0.106, 0.555] | 0.014 | 0.014 | +0.85 | +0.64 | 1/0/9 |
| random | hartmann6 | 10 | 0.859 [0.313, 1.19] | 0.0098 | 0.0098 | +0.89 | +0.90 | 2/0/8 |
| sobol | hartmann6 | 10 | 1.03 [0.638, 1.52] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| lhs | hartmann6 | 10 | 0.994 [0.744, 1.39] | 0.002 | 0.002 | +1.00 | +0.94 | 0/0/10 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | hartmann6 | 10 | -0.208 [-0.657, -0.0625] | 0.049 | 0.049 | -0.71 | -0.40 | 8/0/2 |
| kalos_turbo_matern | hartmann6 | 10 | -0.448 [-0.817, -0.298] | 0.002 | 0.002 | -1.00 | -0.86 | 10/0/0 |
| baybe_default | hartmann6 | 10 | -0.421 [-0.845, -0.109] | 0.002 | 0.002 | -1.00 | -0.74 | 10/0/0 |
| botorch_reference | hartmann6 | 10 | 0.031 [-0.0449, 0.219] | 0.19 | 0.19 | +0.49 | +0.10 | 2/0/8 |
| optuna_tpe | hartmann6 | 10 | 0.0471 [-0.266, 0.208] | 0.62 | 0.62 | +0.20 | +0.04 | 3/0/7 |
| random | hartmann6 | 10 | 0.273 [0.0456, 0.431] | 0.014 | 0.014 | +0.85 | +0.72 | 1/0/9 |
| sobol | hartmann6 | 10 | 0.314 [0.122, 0.488] | 0.002 | 0.002 | +1.00 | +0.86 | 0/0/10 |
| lhs | hartmann6 | 10 | 0.383 [0.0878, 0.471] | 0.014 | 0.014 | +0.85 | +0.70 | 1/0/9 |

**Paired on shared seeds: method minus `baybe_default`, final simple regret** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | hartmann6 | 10 | 0.162 [0.0222, 0.397] | 0.0059 | 0.0059 | +0.93 | +0.74 | 1/0/9 |
| kalos_matern | hartmann6 | 10 | 0.0104 [-0.0359, 0.156] | 0.16 | 0.16 | +0.53 | +0.38 | 2/0/8 |
| kalos_turbo_matern | hartmann6 | 10 | -0.00932 [-0.058, 0.00233] | 0.28 | 0.28 | -0.42 | -0.08 | 7/0/3 |
| botorch_reference | hartmann6 | 10 | 0.336 [0.114, 0.433] | 0.002 | 0.002 | +1.00 | +0.78 | 0/0/10 |
| optuna_tpe | hartmann6 | 10 | 0.392 [0.308, 0.901] | 0.002 | 0.002 | +1.00 | +0.96 | 0/0/10 |
| random | hartmann6 | 10 | 0.993 [0.676, 1.28] | 0.002 | 0.002 | +1.00 | +0.98 | 0/0/10 |
| sobol | hartmann6 | 10 | 1.04 [0.841, 1.87] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| lhs | hartmann6 | 10 | 1.31 [0.898, 1.67] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | hartmann6 | 10 | 0.421 [0.109, 0.845] | 0.002 | 0.002 | +1.00 | +0.74 | 0/0/10 |
| kalos_matern | hartmann6 | 10 | 0.111 [-0.0798, 0.42] | 0.11 | 0.11 | +0.60 | +0.22 | 2/0/8 |
| kalos_turbo_matern | hartmann6 | 10 | -0.0099 [-0.209, 0.0727] | 0.85 | 0.85 | -0.09 | -0.04 | 5/0/5 |
| botorch_reference | hartmann6 | 10 | 0.567 [0.265, 0.824] | 0.002 | 0.002 | +1.00 | +0.76 | 0/0/10 |
| optuna_tpe | hartmann6 | 10 | 0.654 [0.191, 0.918] | 0.0059 | 0.0059 | +0.93 | +0.68 | 1/0/9 |
| random | hartmann6 | 10 | 0.757 [0.459, 1.07] | 0.002 | 0.002 | +1.00 | +0.96 | 0/0/10 |
| sobol | hartmann6 | 10 | 0.876 [0.463, 1.32] | 0.002 | 0.002 | +1.00 | +0.96 | 0/0/10 |
| lhs | hartmann6 | 10 | 0.838 [0.536, 1.25] | 0.0039 | 0.0039 | +0.96 | +0.96 | 1/0/9 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| kalos_matern vs kalos_baseline | - | - | hartmann6 |
| kalos_turbo_matern vs kalos_baseline | hartmann6 | - | - |
| baybe_default vs kalos_baseline | hartmann6 | - | - |
| botorch_reference vs kalos_baseline | - | - | hartmann6 |
| optuna_tpe vs kalos_baseline | - | hartmann6 | - |
| random vs kalos_baseline | - | hartmann6 | - |
| sobol vs kalos_baseline | - | hartmann6 | - |
| lhs vs kalos_baseline | - | hartmann6 | - |
| kalos_baseline vs baybe_default | - | hartmann6 | - |
| kalos_matern vs baybe_default | - | - | hartmann6 |
| kalos_turbo_matern vs baybe_default | - | - | hartmann6 |
| botorch_reference vs baybe_default | - | hartmann6 | - |
| optuna_tpe vs baybe_default | - | hartmann6 | - |
| random vs baybe_default | - | hartmann6 | - |
| sobol vs baybe_default | - | hartmann6 | - |
| lhs vs baybe_default | - | hartmann6 | - |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 0ceb35e2fc3efa643aa8b7fc8ca2ffc6a058a054, 437b4f4f8ddb4bc67b6f1b24c59905bac0305d17.

![batch_regret_curves](../benchmarks/results/kalos2/figures/batch_regret_curves.png)

![batch_latency](../benchmarks/results/kalos2/figures/batch_latency.png)

![batch_memory](../benchmarks/results/kalos2/figures/batch_memory.png)
<!-- END GENERATED:batch -->

## Generated tables: tier `extra`

The constrained rows below retain the earlier, unequal failure feedback.
See the [constrained Branin rerun](#constrained-branin-rerun) for the corrected comparison.

<!-- BEGIN GENERATED:extra -->
Tier `extra`: 310 units (310 raw lines) in `benchmarks/results/kalos2/extra.jsonl` (+ `extra.part-*.jsonl`). **Seeds per problem shared by every method: min 10, max 10** - SHORT of the 30-seed target. All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=10; baybe_default: unsupported=20; baybe_pareto: ok=20; botorch_reference: ok=10; botorch_reference: unsupported=20; kalos_baseline: ok=10; kalos_baseline: unsupported=20; kalos_matern: ok=10; kalos_matern: unsupported=20; kalos_pareto: ok=20; kalos_turbo_matern: ok=10; kalos_turbo_matern: unsupported=20; lhs: ok=30; optuna_tpe: ok=10; optuna_tpe: unsupported=20; random: ok=30; sobol: ok=30.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| constrained_branin | 2 | 6 | 20 x q=1 | 10 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 3.27 [1.24, 4.47] | 0.255 [0.0943, 3.33] | **0.014 [0.00317, 4.39]** | 1.23 [0.0618, 7.44] | 3.16 [0.663, 4.52] | 2.42 [1.72, 4.5] | 2.23 [1.48, 3.1] | 2.26 [1.53, 2.66] | 1.98 [1.3, 2.22] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 3.67 +/- 3.37 | 1.88 +/- 2.69 | 2.19 +/- 3.63 | 3.42 +/- 3.93 | 3.58 +/- 3.45 | 4.09 +/- 4.09 | 2.38 +/- 1.46 | 2.21 +/- 1.28 | 2.38 +/- 1.74 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 0.507 [0.562] | -0.181 [1.09] | **-0.797 [1.72]** | -0.0943 [1.54] | 0.507 [0.869] | 0.501 [0.589] | 0.479 [0.539] | 0.552 [0.409] | 0.366 [0.344] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 4 / 0.30 | 6 / 0.50 | 6 / 0.70 | 6 / 0.40 | 4 / 0.30 | 10 / 0.10 | 3 / 0.10 | 15 / 0.30 | 10 / 0.30 |

**Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 0.408 / 0.475 | 0.472 / 0.712 | 0.523 / 0.734 | 0.000346 / 0.33 | 0.603 / 0.678 | 0.000412 / 0.000551 | 1.03e-05 / 2.99e-05 | 1.14e-05 / 2.02e-05 | 1.16e-05 / 6.96e-05 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 484 | 423 | 429 | 484 | 485 | 485 | 485 | 485 | 485 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | constrained_branin | 10 | -0.33 [-2.38, -0.0256] | 0.02 | 0.02 | -0.82 | -0.36 | 9/0/1 |
| kalos_turbo_matern | constrained_branin | 10 | -2.07 [-3.84, 0.371] | 0.13 | 0.13 | -0.56 | -0.46 | 8/0/2 |
| baybe_default | constrained_branin | 10 | -0.131 [-2.39, 3.13] | 0.73 | 0.73 | -0.16 | -0.17 | 6/1/3 |
| botorch_reference | constrained_branin | 10 | 0 [-0.148, 0.00895] | 0.69 | 0.69 | -0.24 | -0.02 | 3/4/3 |
| optuna_tpe | constrained_branin | 10 | -0.959 [-1.65, 3.13] | 0.77 | 0.77 | +0.13 | +0.04 | 6/0/4 |
| random | constrained_branin | 10 | -0.51 [-1.97, 0.417] | 0.2 | 0.2 | -0.56 | -0.18 | 5/2/3 |
| sobol | constrained_branin | 10 | -0.635 [-3, 1.12] | 0.31 | 0.31 | -0.44 | -0.22 | 5/2/3 |
| lhs | constrained_branin | 10 | -1.45 [-4.7, 1.11] | 0.25 | 0.25 | -0.47 | -0.23 | 6/1/3 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | constrained_branin | 10 | -0.359 [-0.896, -0.00639] | 0.049 | 0.049 | -0.71 | -0.30 | 8/0/2 |
| kalos_turbo_matern | constrained_branin | 10 | -0.737 [-1.51, -0.105] | 0.084 | 0.084 | -0.64 | -0.36 | 8/0/2 |
| baybe_default | constrained_branin | 10 | -0.332 [-0.96, 0.17] | 0.3 | 0.3 | -0.42 | -0.11 | 6/1/3 |
| botorch_reference | constrained_branin | 10 | 0 [-0.016, 0.0268] | 1 | 1 | +0.05 | +0.00 | 3/4/3 |
| optuna_tpe | constrained_branin | 10 | 0.000435 [-0.186, 0.895] | 0.56 | 0.56 | +0.24 | +0.16 | 5/0/5 |
| random | constrained_branin | 10 | 0.0766 [-0.132, 0.692] | 0.31 | 0.31 | +0.44 | +0.08 | 3/2/5 |
| sobol | constrained_branin | 10 | 0 [-0.0897, 0.888] | 0.38 | 0.38 | +0.39 | +0.22 | 4/2/4 |
| lhs | constrained_branin | 10 | -0.0659 [-0.289, 0.819] | 0.91 | 0.91 | +0.07 | -0.05 | 5/1/4 |

**Paired on shared seeds: method minus `baybe_default`, final simple regret** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | constrained_branin | 10 | 0.131 [-3.13, 2.39] | 0.73 | 0.73 | +0.16 | +0.17 | 3/1/6 |
| kalos_matern | constrained_branin | 10 | -0.00231 [-3.16, 0.074] | 0.43 | 0.43 | -0.31 | -0.12 | 5/0/5 |
| kalos_turbo_matern | constrained_branin | 10 | -0.184 [-1.95, -0.0117] | 0.037 | 0.037 | -0.75 | -0.38 | 8/0/2 |
| botorch_reference | constrained_branin | 10 | 0.0445 [-3.36, 2.39] | 0.73 | 0.73 | +0.16 | +0.15 | 3/1/6 |
| optuna_tpe | constrained_branin | 10 | 1.18 [-4.77, 3.56] | 0.85 | 0.85 | +0.09 | +0.30 | 4/0/6 |
| random | constrained_branin | 10 | -0.471 [-4.15, 1.67] | 0.49 | 0.49 | -0.27 | +0.10 | 5/0/5 |
| sobol | constrained_branin | 10 | 0.108 [-5.64, 2.39] | 0.5 | 0.5 | -0.29 | +0.09 | 4/1/5 |
| lhs | constrained_branin | 10 | 0.476 [-5.31, 1.67] | 0.57 | 0.57 | -0.24 | +0.07 | 4/1/5 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | constrained_branin | 10 | 0.332 [-0.17, 0.96] | 0.3 | 0.3 | +0.42 | +0.11 | 3/1/6 |
| kalos_matern | constrained_branin | 10 | -0.0017 [-0.203, 0.191] | 0.85 | 0.85 | -0.09 | -0.08 | 5/0/5 |
| kalos_turbo_matern | constrained_branin | 10 | -0.136 [-0.61, 0.0377] | 0.027 | 0.027 | -0.78 | -0.24 | 7/0/3 |
| botorch_reference | constrained_branin | 10 | 0.125 [-0.164, 0.953] | 0.36 | 0.36 | +0.38 | +0.11 | 3/1/6 |
| optuna_tpe | constrained_branin | 10 | 0.41 [-0.221, 1.74] | 0.13 | 0.13 | +0.56 | +0.38 | 3/0/7 |
| random | constrained_branin | 10 | 0.598 [-0.132, 1.38] | 0.084 | 0.084 | +0.64 | +0.28 | 3/0/7 |
| sobol | constrained_branin | 10 | 0.477 [-0.193, 1.72] | 0.16 | 0.16 | +0.56 | +0.29 | 4/1/5 |
| lhs | constrained_branin | 10 | 0.411 [-0.309, 1.65] | 0.16 | 0.16 | +0.56 | +0.15 | 4/1/5 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| kalos_matern vs kalos_baseline | constrained_branin | - | - |
| kalos_turbo_matern vs kalos_baseline | - | - | constrained_branin |
| baybe_default vs kalos_baseline | - | - | constrained_branin |
| botorch_reference vs kalos_baseline | - | - | constrained_branin |
| optuna_tpe vs kalos_baseline | - | - | constrained_branin |
| random vs kalos_baseline | - | - | constrained_branin |
| sobol vs kalos_baseline | - | - | constrained_branin |
| lhs vs kalos_baseline | - | - | constrained_branin |
| kalos_baseline vs baybe_default | - | - | constrained_branin |
| kalos_matern vs baybe_default | - | - | constrained_branin |
| kalos_turbo_matern vs baybe_default | constrained_branin | - | - |
| botorch_reference vs baybe_default | - | - | constrained_branin |
| optuna_tpe vs baybe_default | - | - | constrained_branin |
| random vs baybe_default | - | - | constrained_branin |
| sobol vs baybe_default | - | - | constrained_branin |
| lhs vs baybe_default | - | - | constrained_branin |

**Multi-objective: final hypervolume against the fixed reference point (HIGHER is better); only methods that support the problem class ran**

| problem | method | seeds | median HV [q25, q75] | max HV | median HV / max HV |
|---|---|---|---|---|---|
| branin_currin | random | 10 | 15.361 [0.20021, 29.622] | 59.3601 | 0.2588 |
| branin_currin | sobol | 10 | 13.218 [6.5619, 30.565] | 59.3601 | 0.2227 |
| branin_currin | lhs | 10 | 12.353 [0, 23.437] | 59.3601 | 0.2081 |
| branin_currin | kalos_pareto | 10 | 51.822 [50.307, 52.401] | 59.3601 | 0.873 |
| branin_currin | baybe_pareto | 10 | 45.853 [44.399, 47.383] | 59.3601 | 0.7725 |
| zdt1_5 | random | 10 | 102.14 [99.719, 104.64] | 120.667 | 0.8465 |
| zdt1_5 | sobol | 10 | 99.609 [98.298, 104.25] | 120.667 | 0.8255 |
| zdt1_5 | lhs | 10 | 101.59 [99.359, 101.97] | 120.667 | 0.8419 |
| zdt1_5 | baybe_pareto | 10 | 117.83 [117.36, 118.73] | 120.667 | 0.9765 |
| zdt1_5 | kalos_pareto | 10 | 118.56 [118.19, 119.22] | 120.667 | 0.9826 |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

**Constraint violations / failed evaluations (totals over seeds; failed evaluations include those in the shared initial design)**

| problem | method | a-priori constraint violations | failed evaluations |
|---|---|---|---|
| constrained_branin | kalos_baseline | 0 | 148 |
| constrained_branin | kalos_matern | 0 | 115 |
| constrained_branin | kalos_turbo_matern | 0 | 53 |
| constrained_branin | baybe_default | 0 | 140 |
| constrained_branin | botorch_reference | 0 | 153 |
| constrained_branin | optuna_tpe | 29 | 53 |
| constrained_branin | random | 0 | 16 |
| constrained_branin | sobol | 0 | 16 |
| constrained_branin | lhs | 0 | 15 |

**Not run (status recorded in the raw file; nothing substituted)**

- `baybe_default`: unsupported - baybe_default has no multi-objective acquisition in this suite
- `botorch_reference`: unsupported - botorch_reference has no multi-objective acquisition in this suite
- `kalos_baseline`: unsupported - kalos_baseline has no multi-objective acquisition in this suite
- `kalos_matern`: unsupported - kalos_matern has no multi-objective acquisition in this suite
- `kalos_turbo_matern`: unsupported - kalos_turbo_matern has no multi-objective acquisition in this suite
- `optuna_tpe`: unsupported - optuna_tpe has no multi-objective acquisition in this suite

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 0ceb35e2fc3efa643aa8b7fc8ca2ffc6a058a054, 9bc03132531748f8969b6d08efacdbdee3e3e791, f1b2d4e6dce5f8160fb814a35713079ae0d2cc91.

![extra_regret_curves](../benchmarks/results/kalos2/figures/extra_regret_curves.png)

![extra_latency](../benchmarks/results/kalos2/figures/extra_latency.png)

![extra_memory](../benchmarks/results/kalos2/figures/extra_memory.png)
<!-- END GENERATED:extra -->

## Generated tables: tier `dev`

<!-- BEGIN GENERATED:dev -->
Tier `dev`: 435 units (435 raw lines) in `benchmarks/results/kalos2/dev.jsonl` (+ `dev.part-*.jsonl`). **Seeds per problem shared by every method: min 15, max 15** - SHORT of the 30-seed target. All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=90; kalos_baseline: ok=90; kalos_matern: ok=75; kalos_turbo: ok=75; kalos_turbo_matern: ok=90; kalos_turbo_matern_fit1: ok=15.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| ackley2 | 2 | 6 | 25 x q=1 | 15 |
| rosenbrock2 | 2 | 6 | 25 x q=1 | 15 |
| beale | 2 | 6 | 25 x q=1 | 15 |
| rastrigin4 | 4 | 10 | 25 x q=1 | 15 |
| ackley10 | 10 | 20 | 25 x q=1 | 15 |
| mixed_hartmann3_cat3 | 4 | 10 | 25 x q=1 | 15 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_turbo_matern_fit1 | kalos_turbo | baybe_default |
|---|---|---|---|---|---|---|
| ackley2 | 2.55 [1.75, 2.93] | 1.39 [0.959, 1.71] | **0.624 [0.527, 1.04]** | not run | 0.853 [0.655, 1.24] | 1.64 [1.16, 2.55] |
| rosenbrock2 | 0.142 [0.0929, 0.194] | 0.123 [0.11, 0.186] | 0.0557 [0.0275, 0.329] | not run | **0.045 [0.0216, 0.135]** | 0.113 [0.0229, 0.155] |
| beale | 0.774 [0.174, 1.52] | 0.86 [0.321, 1.8] | 0.12 [0.0584, 0.517] | not run | **0.114 [0.0466, 0.827]** | 0.86 [0.393, 1.85] |
| rastrigin4 | 22 [14.2, 27.7] | 15.6 [12.1, 16.3] | **15.2 [10.8, 18.5]** | not run | 15.8 [12, 23.9] | 22.3 [14.8, 24.1] |
| ackley10 | 15.1 [13.4, 16.3] | **9.77 [8.93, 11.5]** | 11.3 [10, 11.8] | not run | 14.5 [12.5, 15.3] | 11.7 [9.41, 13.6] |
| mixed_hartmann3_cat3 | 0.00076 [0.000303, 0.00948] | not run | **0.000428 [0.000334, 0.254]** | 0.00072 [0.000359, 0.501] | not run | 0.000993 [0.000334, 0.00381] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_turbo_matern_fit1 | kalos_turbo | baybe_default |
|---|---|---|---|---|---|---|
| ackley2 | 2.31 +/- 0.835 | 1.35 +/- 0.595 | 0.793 +/- 0.532 | not run | 1.01 +/- 0.686 | 1.76 +/- 0.839 |
| rosenbrock2 | 0.157 +/- 0.1 | 0.185 +/- 0.174 | 0.216 +/- 0.294 | not run | 0.185 +/- 0.354 | 0.136 +/- 0.15 |
| beale | 1.05 +/- 0.958 | 1.67 +/- 2.03 | 0.378 +/- 0.467 | not run | 0.501 +/- 0.621 | 1.15 +/- 0.922 |
| rastrigin4 | 21.2 +/- 9.13 | 14.9 +/- 3.57 | 16.3 +/- 7.7 | not run | 18 +/- 8.55 | 20.4 +/- 7.51 |
| ackley10 | 14.8 +/- 1.85 | 9.99 +/- 2.44 | 11.2 +/- 2.38 | not run | 14.1 +/- 2.05 | 11.4 +/- 2.74 |
| mixed_hartmann3_cat3 | 0.0723 +/- 0.183 | not run | 0.135 +/- 0.229 | 0.237 +/- 0.312 | not run | 0.0508 +/- 0.138 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_turbo_matern_fit1 | kalos_turbo | baybe_default |
|---|---|---|---|---|---|---|
| ackley2 | 0.586 [0.0972] | 0.441 [0.213] | **0.252 [0.205]** | not run | 0.431 [0.184] | 0.482 [0.203] |
| rosenbrock2 | -0.296 [0.12] | -0.212 [0.407] | **-0.403 [0.212]** | not run | -0.395 [0.593] | -0.227 [0.438] |
| beale | 0.127 [0.409] | 0.281 [0.469] | 0.0577 [0.641] | not run | **-0.0161 [0.568]** | 0.464 [0.672] |
| rastrigin4 | 1.39 [0.13] | 1.29 [0.145] | **1.28 [0.184]** | not run | 1.33 [0.175] | 1.39 [0.155] |
| ackley10 | 1.23 [0.0365] | 1.18 [0.056] | **1.18 [0.0524]** | not run | 1.22 [0.0418] | 1.2 [0.0668] |
| mixed_hartmann3_cat3 | -1.56 [1.35] | not run | **-1.88 [1.79]** | -1.78 [1.91] | not run | -1.6 [1.01] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_turbo_matern_fit1 | kalos_turbo | baybe_default |
|---|---|---|---|---|---|---|
| ackley2 | 18 / 0.20 | 13 / 0.67 | 15 / 0.93 | not run | 17.5 / 0.80 | 15 / 0.53 |
| rosenbrock2 | 10 / 0.80 | 12.5 / 0.93 | 13 / 0.73 | not run | 10 / 0.93 | 10 / 0.87 |
| beale | 10 / 0.53 | 12 / 0.47 | 12 / 0.87 | not run | 11 / 0.67 | 11 / 0.47 |
| rastrigin4 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | not run | n/a / 0.00 | n/a / 0.00 |
| ackley10 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | not run | n/a / 0.00 | n/a / 0.00 |
| mixed_hartmann3_cat3 | 9 / 0.87 | not run | 7 / 0.73 | 8 / 0.60 | not run | 8 / 0.87 |

**Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_turbo_matern_fit1 | kalos_turbo | baybe_default |
|---|---|---|---|---|---|---|
| ackley2 | 0.0744 / 0.145 | 0.113 / 0.193 | 0.118 / 0.187 | not run | 0.134 / 0.207 | 0.0968 / 0.209 |
| rosenbrock2 | 0.0816 / 0.126 | 0.123 / 0.175 | 0.113 / 0.153 | not run | 0.135 / 0.221 | 0.0865 / 0.145 |
| beale | 0.0664 / 0.109 | 0.115 / 0.188 | 0.115 / 0.176 | not run | 0.134 / 0.326 | 0.0789 / 0.141 |
| rastrigin4 | 0.189 / 0.797 | 0.464 / 1.28 | 0.208 / 0.396 | not run | 0.206 / 0.421 | 0.59 / 1.55 |
| ackley10 | 0.281 / 0.489 | 0.278 / 0.412 | 0.278 / 0.402 | not run | 0.577 / 0.832 | 0.198 / 0.391 |
| mixed_hartmann3_cat3 | 1.23 / 2.12 | not run | 2.73 / 4.36 | 1.14 / 2 | not run | 0.261 / 0.412 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | kalos_turbo_matern_fit1 | kalos_turbo | baybe_default |
|---|---|---|---|---|---|---|
| ackley2 | 382 | 386 | 387 | not run | 385 | 368 |
| rosenbrock2 | 384 | 388 | 389 | not run | 387 | 369 |
| beale | 387 | 391 | 392 | not run | 390 | 369 |
| rastrigin4 | 386 | 388 | 388 | not run | 388 | 369 |
| ackley10 | 386 | 388 | 388 | not run | 387 | 371 |
| mixed_hartmann3_cat3 | 389 | not run | 393 | 391 | not run | 369 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | ackley2 | 15 | -1.17 [-1.54, -0.331] | 0.0026 | 0.01 | -0.83 | -0.63 | 13/0/2 |
| kalos_matern | rosenbrock2 | 15 | 0.0257 [-0.0533, 0.0806] | 0.56 | 0.83 | +0.18 | +0.00 | 7/0/8 |
| kalos_matern | beale | 15 | 0.17 [-0.515, 1.42] | 0.41 | 0.83 | +0.27 | +0.12 | 5/2/8 |
| kalos_matern | rastrigin4 | 15 | -8 [-13.8, 0] | 0.017 | 0.05 | -0.71 | -0.44 | 10/1/4 |
| kalos_matern | ackley10 | 15 | -5.21 [-5.83, -2.69] | 6.1e-05 | 0.00031 | -1.00 | -0.88 | 15/0/0 |
| kalos_turbo_matern | ackley2 | 15 | -1.89 [-2.3, -0.726] | 0.00031 | 0.0018 | -0.95 | -0.83 | 14/0/1 |
| kalos_turbo_matern | rosenbrock2 | 15 | -0.0488 [-0.21, 0.319] | 0.93 | 1 | +0.03 | -0.23 | 9/0/6 |
| kalos_turbo_matern | beale | 15 | -0.504 [-0.951, -0.107] | 0.018 | 0.072 | -0.68 | -0.56 | 13/0/2 |
| kalos_turbo_matern | rastrigin4 | 15 | -5.72 [-12.8, 1.54] | 0.11 | 0.32 | -0.48 | -0.32 | 11/0/4 |
| kalos_turbo_matern | ackley10 | 15 | -4.03 [-5.16, -2.77] | 0.00031 | 0.0018 | -0.95 | -0.80 | 14/0/1 |
| kalos_turbo_matern | mixed_hartmann3_cat3 | 15 | 8.79e-05 [-0.000574, 0.00516] | 0.68 | 1 | +0.13 | -0.01 | 7/0/8 |
| kalos_turbo_matern_fit1 | mixed_hartmann3_cat3 | 15 | 7.04e-05 [-0.000378, 0.471] | 0.23 | 0.23 | +0.37 | +0.12 | 7/0/8 |
| kalos_turbo | ackley2 | 15 | -1.43 [-2.11, -0.837] | 0.0043 | 0.021 | -0.80 | -0.75 | 14/0/1 |
| kalos_turbo | rosenbrock2 | 15 | -0.0436 [-0.176, 0.00961] | 0.42 | 0.61 | -0.25 | -0.38 | 10/0/5 |
| kalos_turbo | beale | 15 | -0.284 [-1.01, -0.107] | 0.073 | 0.29 | -0.53 | -0.48 | 12/0/3 |
| kalos_turbo | rastrigin4 | 15 | -1.1 [-7.44, 0.394] | 0.19 | 0.56 | -0.40 | -0.20 | 10/0/5 |
| kalos_turbo | ackley10 | 15 | -1.25 [-1.76, 1.4] | 0.3 | 0.61 | -0.32 | -0.20 | 11/0/4 |
| baybe_default | ackley2 | 15 | -0.157 [-1.15, 0.189] | 0.12 | 0.6 | -0.47 | -0.39 | 10/0/5 |
| baybe_default | rosenbrock2 | 15 | -0.0525 [-0.108, 0.0871] | 0.68 | 1 | -0.13 | -0.25 | 9/0/6 |
| baybe_default | beale | 15 | 0 [-1.21, 1.14] | 0.79 | 1 | +0.10 | +0.08 | 7/2/6 |
| baybe_default | rastrigin4 | 15 | -3.08 [-6.87, 3.86] | 0.64 | 1 | -0.15 | -0.04 | 9/0/6 |
| baybe_default | ackley10 | 15 | -3.05 [-5.7, -1.88] | 6.1e-05 | 0.00037 | -1.00 | -0.71 | 15/0/0 |
| baybe_default | mixed_hartmann3_cat3 | 15 | 8.48e-05 [-0.00688, 0.000456] | 0.76 | 1 | +0.10 | -0.01 | 6/0/9 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | ackley2 | 15 | -0.134 [-0.285, -0.0855] | 0.048 | 0.19 | -0.58 | -0.50 | 11/0/4 |
| kalos_matern | rosenbrock2 | 15 | 0.0543 [-0.102, 0.3] | 0.6 | 0.6 | +0.17 | +0.13 | 6/0/9 |
| kalos_matern | beale | 15 | 0.025 [-0.0695, 0.523] | 0.24 | 0.49 | +0.38 | +0.23 | 5/2/8 |
| kalos_matern | rastrigin4 | 15 | -0.0924 [-0.165, -0.00868] | 0.068 | 0.2 | -0.56 | -0.33 | 12/1/2 |
| kalos_matern | ackley10 | 15 | -0.0575 [-0.0899, -0.025] | 0.00012 | 0.00061 | -0.98 | -0.74 | 14/0/1 |
| kalos_turbo_matern | ackley2 | 15 | -0.279 [-0.379, -0.145] | 0.0034 | 0.017 | -0.82 | -0.68 | 13/0/2 |
| kalos_turbo_matern | rosenbrock2 | 15 | -0.0929 [-0.197, 0.398] | 0.76 | 1 | -0.10 | -0.17 | 10/0/5 |
| kalos_turbo_matern | beale | 15 | -0.054 [-0.7, 0.158] | 0.3 | 0.91 | -0.32 | -0.24 | 10/0/5 |
| kalos_turbo_matern | rastrigin4 | 15 | -0.0682 [-0.156, -0.0381] | 0.083 | 0.33 | -0.52 | -0.31 | 12/0/3 |
| kalos_turbo_matern | ackley10 | 15 | -0.0576 [-0.068, -0.0348] | 0.00012 | 0.00073 | -0.98 | -0.75 | 14/0/1 |
| kalos_turbo_matern | mixed_hartmann3_cat3 | 15 | -0.0371 [-0.339, 0.07] | 0.56 | 1 | -0.18 | -0.13 | 9/0/6 |
| kalos_turbo_matern_fit1 | mixed_hartmann3_cat3 | 15 | -0.037 [-0.405, 0.197] | 0.68 | 0.68 | -0.13 | -0.01 | 9/0/6 |
| kalos_turbo | ackley2 | 15 | -0.108 [-0.256, -0.0328] | 0.035 | 0.18 | -0.62 | -0.53 | 13/0/2 |
| kalos_turbo | rosenbrock2 | 15 | -0.126 [-0.517, 0.148] | 0.33 | 1 | -0.30 | -0.19 | 9/0/6 |
| kalos_turbo | beale | 15 | -0.269 [-0.6, 0.423] | 0.33 | 1 | -0.30 | -0.24 | 11/0/4 |
| kalos_turbo | rastrigin4 | 15 | -0.00157 [-0.0942, 0.0135] | 0.45 | 1 | -0.23 | -0.17 | 9/0/6 |
| kalos_turbo | ackley10 | 15 | -0.0117 [-0.0285, 0.0115] | 0.28 | 1 | -0.33 | -0.17 | 10/0/5 |
| baybe_default | ackley2 | 15 | 0.02 [-0.172, 0.0977] | 0.49 | 1 | -0.22 | -0.27 | 7/0/8 |
| baybe_default | rosenbrock2 | 15 | 0.0605 [-0.0714, 0.304] | 0.6 | 1 | +0.17 | +0.09 | 6/0/9 |
| baybe_default | beale | 15 | 0 [-0.358, 0.607] | 0.54 | 1 | +0.21 | +0.16 | 6/2/7 |
| baybe_default | rastrigin4 | 15 | -0.0215 [-0.111, 0.0138] | 0.56 | 1 | -0.18 | -0.01 | 9/0/6 |
| baybe_default | ackley10 | 15 | -0.0515 [-0.0714, -0.0179] | 0.00043 | 0.0026 | -0.93 | -0.63 | 13/0/2 |
| baybe_default | mixed_hartmann3_cat3 | 15 | 0.0368 [-0.36, 0.393] | 0.85 | 1 | +0.07 | +0.00 | 7/0/8 |

**Paired on shared seeds: method minus `baybe_default`, final simple regret** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | ackley2 | 15 | 0.157 [-0.189, 1.15] | 0.12 | 0.6 | +0.47 | +0.39 | 5/0/10 |
| kalos_baseline | rosenbrock2 | 15 | 0.0525 [-0.0871, 0.108] | 0.68 | 1 | +0.13 | +0.25 | 6/0/9 |
| kalos_baseline | beale | 15 | 0 [-1.14, 1.21] | 0.79 | 1 | -0.10 | -0.08 | 6/2/7 |
| kalos_baseline | rastrigin4 | 15 | 3.08 [-3.86, 6.87] | 0.64 | 1 | +0.15 | +0.04 | 6/0/9 |
| kalos_baseline | ackley10 | 15 | 3.05 [1.88, 5.7] | 6.1e-05 | 0.00037 | +1.00 | +0.71 | 0/0/15 |
| kalos_baseline | mixed_hartmann3_cat3 | 15 | -8.48e-05 [-0.000456, 0.00688] | 0.76 | 1 | -0.10 | +0.01 | 9/0/6 |
| kalos_matern | ackley2 | 15 | -0.357 [-1.12, 0.526] | 0.14 | 0.41 | -0.45 | -0.30 | 9/0/6 |
| kalos_matern | rosenbrock2 | 15 | 0.0268 [-0.000822, 0.112] | 0.36 | 0.72 | +0.28 | +0.24 | 5/0/10 |
| kalos_matern | beale | 15 | 0.0663 [-0.209, 0.388] | 0.38 | 0.72 | +0.30 | +0.06 | 5/2/8 |
| kalos_matern | rastrigin4 | 15 | -7.68 [-8.57, 0.884] | 0.015 | 0.075 | -0.70 | -0.40 | 11/0/4 |
| kalos_matern | ackley10 | 15 | -0.453 [-3.32, 0.314] | 0.073 | 0.29 | -0.53 | -0.31 | 11/0/4 |
| kalos_turbo_matern | ackley2 | 15 | -0.969 [-1.84, 0.0668] | 0.0043 | 0.026 | -0.80 | -0.69 | 11/0/4 |
| kalos_turbo_matern | rosenbrock2 | 15 | -0.00201 [-0.132, 0.232] | 0.8 | 1 | +0.08 | +0.05 | 8/0/7 |
| kalos_turbo_matern | beale | 15 | -0.663 [-1.33, -0.0287] | 0.012 | 0.062 | -0.72 | -0.52 | 12/0/3 |
| kalos_turbo_matern | rastrigin4 | 15 | -2.64 [-11.3, 3.24] | 0.19 | 0.75 | -0.40 | -0.34 | 9/0/6 |
| kalos_turbo_matern | ackley10 | 15 | 0.26 [-1.66, 1.39] | 0.89 | 1 | -0.05 | -0.10 | 7/0/8 |
| kalos_turbo_matern | mixed_hartmann3_cat3 | 15 | 0.000133 [-0.00125, 0.000837] | 0.6 | 1 | +0.17 | +0.04 | 7/0/8 |
| kalos_turbo_matern_fit1 | mixed_hartmann3_cat3 | 15 | 0.000393 [-0.000687, 0.498] | 0.28 | 0.28 | +0.33 | +0.16 | 6/0/9 |
| kalos_turbo | ackley2 | 15 | -0.959 [-1.87, -0.409] | 0.048 | 0.14 | -0.58 | -0.52 | 11/0/4 |
| kalos_turbo | rosenbrock2 | 15 | -0.00571 [-0.131, 0.0866] | 0.85 | 0.98 | -0.07 | -0.08 | 9/0/6 |
| kalos_turbo | beale | 15 | -0.399 [-1.25, -0.0204] | 0.018 | 0.072 | -0.68 | -0.43 | 12/0/3 |
| kalos_turbo | rastrigin4 | 15 | -0.938 [-11.3, 6.01] | 0.49 | 0.98 | -0.22 | -0.18 | 8/0/7 |
| kalos_turbo | ackley10 | 15 | 2.81 [1.31, 4.34] | 0.0015 | 0.0076 | +0.87 | +0.58 | 2/0/13 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | ackley2 | 15 | -0.02 [-0.0977, 0.172] | 0.49 | 1 | +0.22 | +0.27 | 8/0/7 |
| kalos_baseline | rosenbrock2 | 15 | -0.0605 [-0.304, 0.0714] | 0.6 | 1 | -0.17 | -0.09 | 9/0/6 |
| kalos_baseline | beale | 15 | 0 [-0.607, 0.358] | 0.54 | 1 | -0.21 | -0.16 | 7/2/6 |
| kalos_baseline | rastrigin4 | 15 | 0.0215 [-0.0138, 0.111] | 0.56 | 1 | +0.18 | +0.01 | 6/0/9 |
| kalos_baseline | ackley10 | 15 | 0.0515 [0.0179, 0.0714] | 0.00043 | 0.0026 | +0.93 | +0.63 | 2/0/13 |
| kalos_baseline | mixed_hartmann3_cat3 | 15 | -0.0368 [-0.393, 0.36] | 0.85 | 1 | -0.07 | -0.00 | 8/0/7 |
| kalos_matern | ackley2 | 15 | -0.00468 [-0.239, 0.0448] | 0.3 | 0.91 | -0.32 | -0.19 | 9/0/6 |
| kalos_matern | rosenbrock2 | 15 | 0.0149 [-0.121, 0.149] | 0.76 | 0.99 | +0.10 | +0.08 | 6/0/9 |
| kalos_matern | beale | 15 | 0 [-0.0995, 0.355] | 0.5 | 0.99 | +0.23 | +0.05 | 6/2/7 |
| kalos_matern | rastrigin4 | 15 | -0.0742 [-0.12, -0.00979] | 0.064 | 0.28 | -0.55 | -0.33 | 12/0/3 |
| kalos_matern | ackley10 | 15 | -0.0138 [-0.0292, -0.00712] | 0.055 | 0.28 | -0.57 | -0.16 | 12/0/3 |
| kalos_turbo_matern | ackley2 | 15 | -0.175 [-0.26, -0.0418] | 0.0043 | 0.026 | -0.80 | -0.53 | 12/0/3 |
| kalos_turbo_matern | rosenbrock2 | 15 | -0.0256 [-0.253, 0.249] | 0.93 | 0.93 | -0.03 | -0.16 | 8/0/7 |
| kalos_turbo_matern | beale | 15 | -0.387 [-0.694, 0.028] | 0.022 | 0.11 | -0.67 | -0.32 | 11/0/4 |
| kalos_turbo_matern | rastrigin4 | 15 | -0.033 [-0.138, 0.0303] | 0.15 | 0.61 | -0.43 | -0.26 | 10/0/5 |
| kalos_turbo_matern | ackley10 | 15 | -0.0169 [-0.0282, 0.00756] | 0.33 | 0.83 | -0.30 | -0.16 | 8/0/7 |
| kalos_turbo_matern | mixed_hartmann3_cat3 | 15 | -0.0944 [-0.556, 0.0215] | 0.28 | 0.83 | -0.33 | -0.18 | 9/0/6 |
| kalos_turbo_matern_fit1 | mixed_hartmann3_cat3 | 15 | 0.0111 [-0.351, 0.411] | 0.85 | 0.85 | +0.07 | -0.08 | 7/0/8 |
| kalos_turbo | ackley2 | 15 | -0.0747 [-0.218, 0.15] | 0.42 | 0.84 | -0.25 | -0.19 | 10/0/5 |
| kalos_turbo | rosenbrock2 | 15 | -0.0965 [-0.529, 0.219] | 0.19 | 0.61 | -0.40 | -0.14 | 8/0/7 |
| kalos_turbo | beale | 15 | -0.269 [-0.634, 0.0487] | 0.15 | 0.61 | -0.43 | -0.28 | 9/0/6 |
| kalos_turbo | rastrigin4 | 15 | -0.0321 [-0.106, 0.107] | 0.56 | 0.84 | -0.18 | -0.13 | 8/0/7 |
| kalos_turbo | ackley10 | 15 | 0.0415 [-0.00256, 0.0467] | 0.0054 | 0.027 | +0.78 | +0.47 | 4/0/11 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| kalos_matern vs kalos_baseline | ackley2, rastrigin4, ackley10 | - | rosenbrock2, beale |
| kalos_turbo_matern vs kalos_baseline | ackley2, ackley10 | - | rosenbrock2, beale, rastrigin4, mixed_hartmann3_cat3 |
| kalos_turbo_matern_fit1 vs kalos_baseline | - | - | mixed_hartmann3_cat3 |
| kalos_turbo vs kalos_baseline | ackley2 | - | rosenbrock2, beale, rastrigin4, ackley10 |
| baybe_default vs kalos_baseline | ackley10 | - | ackley2, rosenbrock2, beale, rastrigin4, mixed_hartmann3_cat3 |
| kalos_baseline vs baybe_default | - | ackley10 | ackley2, rosenbrock2, beale, rastrigin4, mixed_hartmann3_cat3 |
| kalos_matern vs baybe_default | - | - | ackley2, rosenbrock2, beale, rastrigin4, ackley10 |
| kalos_turbo_matern vs baybe_default | ackley2 | - | rosenbrock2, beale, rastrigin4, ackley10, mixed_hartmann3_cat3 |
| kalos_turbo_matern_fit1 vs baybe_default | - | - | mixed_hartmann3_cat3 |
| kalos_turbo vs baybe_default | - | ackley10 | ackley2, rosenbrock2, beale, rastrigin4 |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 97236585f6d49c88347f417c9bd436c421995c4a, f1b2d4e6dce5f8160fb814a35713079ae0d2cc91.

![dev_regret_curves](../benchmarks/results/kalos2/figures/dev_regret_curves.png)

![dev_latency](../benchmarks/results/kalos2/figures/dev_latency.png)

![dev_memory](../benchmarks/results/kalos2/figures/dev_memory.png)
<!-- END GENERATED:dev -->
