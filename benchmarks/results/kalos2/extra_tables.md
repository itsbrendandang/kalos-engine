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
