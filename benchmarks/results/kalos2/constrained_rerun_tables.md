Tier `constrained_rerun`: 90 units (90 raw lines) in `benchmarks/results/kalos2/constrained_rerun.jsonl`. **Seeds per problem shared by every method: min 10, max 10** - SHORT of the 30-seed target. All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=10; botorch_reference: ok=10; kalos_baseline: ok=10; kalos_matern: ok=10; kalos_turbo_matern: ok=10; lhs: ok=10; optuna_tpe: ok=10; random: ok=10; sobol: ok=10.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| constrained_branin | 2 | 6 | 20 x q=1 | 10 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 0.0481 [0.0211, 0.073] | 0.255 [0.0943, 3.33] | 0.014 [0.00317, 4.39] | **0.00769 [0.0032, 0.0187]** | 0.0877 [0.0313, 0.131] | 2.42 [1.72, 4.5] | 2.23 [1.48, 3.1] | 2.26 [1.53, 2.66] | 1.98 [1.3, 2.22] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 0.23 +/- 0.583 | 1.88 +/- 2.69 | 2.19 +/- 3.63 | 0.0131 +/- 0.0139 | 0.454 +/- 1.16 | 4.09 +/- 4.09 | 2.38 +/- 1.46 | 2.21 +/- 1.28 | 2.38 +/- 1.74 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | -0.0632 [0.639] | -0.181 [1.09] | **-0.797 [1.72]** | -0.656 [0.679] | -0.247 [0.738] | 0.501 [0.589] | 0.479 [0.539] | 0.552 [0.409] | 0.366 [0.344] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 12 / 1.00 | 6 / 0.50 | 6 / 0.70 | 7 / 1.00 | 9 / 0.90 | 10 / 0.10 | 3 / 0.10 | 15 / 0.30 | 10 / 0.30 |

**Ask latency per recommendation, seconds: median / p90 (4 benchmark workers sharing the machine)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 0.423 / 0.875 | 0.44 / 0.485 | 0.449 / 0.558 | 0.332 / 0.508 | 0.608 / 0.69 | 0.000415 / 0.000487 | 1.04e-05 / 2.39e-05 | 1.16e-05 / 2.23e-05 | 1.03e-05 / 6.35e-05 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | kalos_matern | kalos_turbo_matern | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|---|---|
| constrained_branin | 420 | 421 | 422 | 403 | 460 | 299 | 292 | 292 | 292 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | constrained_branin | 10 | 0.162 [-0.0191, 3.84] | 0.16 | 0.16 | +0.53 | +0.52 | 4/0/6 |
| kalos_turbo_matern | constrained_branin | 10 | -0.0124 [-0.085, 5.81] | 0.92 | 0.92 | +0.05 | -0.16 | 6/0/4 |
| baybe_default | constrained_branin | 10 | -0.0263 [-0.0651, -0.0102] | 0.002 | 0.002 | -1.00 | -0.66 | 10/0/0 |
| botorch_reference | constrained_branin | 10 | 0.0292 [-0.00936, 0.13] | 0.11 | 0.11 | +0.60 | +0.32 | 3/0/7 |
| optuna_tpe | constrained_branin | 10 | 2.4 [1.51, 6.49] | 0.002 | 0.002 | +1.00 | +0.94 | 0/0/10 |
| random | constrained_branin | 10 | 2.14 [0.808, 3.32] | 0.0059 | 0.0059 | +0.93 | +0.90 | 1/0/9 |
| sobol | constrained_branin | 10 | 2.21 [1.36, 2.7] | 0.0098 | 0.0098 | +0.89 | +0.92 | 1/0/9 |
| lhs | constrained_branin | 10 | 1.83 [1.06, 2.11] | 0.002 | 0.002 | +1.00 | +0.92 | 0/0/10 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_matern | constrained_branin | 10 | 0.00498 [-0.502, 0.42] | 1 | 1 | -0.02 | +0.00 | 5/0/5 |
| kalos_turbo_matern | constrained_branin | 10 | -0.609 [-1.02, 0.469] | 0.43 | 0.43 | -0.31 | -0.20 | 7/0/3 |
| baybe_default | constrained_branin | 10 | -0.703 [-0.9, -0.409] | 0.0039 | 0.0039 | -0.96 | -0.64 | 9/0/1 |
| botorch_reference | constrained_branin | 10 | -0.0548 [-0.144, 0.112] | 0.56 | 0.56 | -0.24 | -0.06 | 6/0/4 |
| optuna_tpe | constrained_branin | 10 | 0.597 [0.302, 1.18] | 0.0039 | 0.0039 | +0.96 | +0.68 | 1/0/9 |
| random | constrained_branin | 10 | 0.847 [0.0202, 0.899] | 0.02 | 0.02 | +0.82 | +0.52 | 2/0/8 |
| sobol | constrained_branin | 10 | 0.741 [0.152, 1.2] | 0.0059 | 0.0059 | +0.93 | +0.74 | 1/0/9 |
| lhs | constrained_branin | 10 | 0.432 [0.152, 1.13] | 0.0098 | 0.0098 | +0.89 | +0.66 | 1/0/9 |

**Paired on shared seeds: method minus `baybe_default`, final simple regret** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | constrained_branin | 10 | 0.0263 [0.0102, 0.0651] | 0.002 | 0.002 | +1.00 | +0.66 | 0/0/10 |
| kalos_matern | constrained_branin | 10 | 0.239 [0.0487, 3.88] | 0.002 | 0.002 | +1.00 | +0.82 | 0/0/10 |
| kalos_turbo_matern | constrained_branin | 10 | 0.000178 [-0.00812, 5.83] | 0.43 | 0.43 | +0.31 | +0.24 | 5/0/5 |
| botorch_reference | constrained_branin | 10 | 0.0517 [0.0233, 0.16] | 0.002 | 0.002 | +1.00 | +0.80 | 0/0/10 |
| optuna_tpe | constrained_branin | 10 | 2.41 [1.52, 6.52] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| random | constrained_branin | 10 | 2.19 [1.3, 3.36] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| sobol | constrained_branin | 10 | 2.25 [1.37, 2.72] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| lhs | constrained_branin | 10 | 1.97 [1.11, 2.88] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | constrained_branin | 10 | 0.703 [0.409, 0.9] | 0.0039 | 0.0039 | +0.96 | +0.64 | 1/0/9 |
| kalos_matern | constrained_branin | 10 | 0.681 [0.517, 1.06] | 0.002 | 0.002 | +1.00 | +0.56 | 0/0/10 |
| kalos_turbo_matern | constrained_branin | 10 | 0.298 [-0.0594, 0.945] | 0.11 | 0.11 | +0.60 | +0.14 | 3/0/7 |
| botorch_reference | constrained_branin | 10 | 0.696 [0.222, 0.961] | 0.0039 | 0.0039 | +0.96 | +0.60 | 1/0/9 |
| optuna_tpe | constrained_branin | 10 | 1.43 [0.938, 2.05] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| random | constrained_branin | 10 | 1.57 [0.826, 1.68] | 0.002 | 0.002 | +1.00 | +0.94 | 0/0/10 |
| sobol | constrained_branin | 10 | 1.41 [0.954, 2.08] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| lhs | constrained_branin | 10 | 1.27 [0.595, 1.97] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| kalos_matern vs kalos_baseline | - | - | constrained_branin |
| kalos_turbo_matern vs kalos_baseline | - | - | constrained_branin |
| baybe_default vs kalos_baseline | constrained_branin | - | - |
| botorch_reference vs kalos_baseline | - | - | constrained_branin |
| optuna_tpe vs kalos_baseline | - | constrained_branin | - |
| random vs kalos_baseline | - | constrained_branin | - |
| sobol vs kalos_baseline | - | constrained_branin | - |
| lhs vs kalos_baseline | - | constrained_branin | - |
| kalos_baseline vs baybe_default | - | constrained_branin | - |
| kalos_matern vs baybe_default | - | constrained_branin | - |
| kalos_turbo_matern vs baybe_default | - | - | constrained_branin |
| botorch_reference vs baybe_default | - | constrained_branin | - |
| optuna_tpe vs baybe_default | - | constrained_branin | - |
| random vs baybe_default | - | constrained_branin | - |
| sobol vs baybe_default | - | constrained_branin | - |
| lhs vs baybe_default | - | constrained_branin | - |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

**Constraint violations / failed evaluations (totals over seeds; failed evaluations include those in the shared initial design)**

| problem | method | a-priori constraint violations | failed evaluations |
|---|---|---|---|
| constrained_branin | kalos_baseline | 0 | 37 |
| constrained_branin | kalos_matern | 0 | 115 |
| constrained_branin | kalos_turbo_matern | 0 | 53 |
| constrained_branin | baybe_default | 0 | 38 |
| constrained_branin | botorch_reference | 0 | 49 |
| constrained_branin | optuna_tpe | 29 | 53 |
| constrained_branin | random | 0 | 16 |
| constrained_branin | sobol | 0 | 16 |
| constrained_branin | lhs | 0 | 15 |

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.3-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 32f0eb6aadc71bfbbca60342e975d9f601303c92.

The recorded commit was frozen with the uncommitted adapter fix (Git blob `b068f2a16ddb9c0be59bbc7cafe6b6834ea25abb`). See the [summary](constrained_rerun_summary.json) for the command and source state.
