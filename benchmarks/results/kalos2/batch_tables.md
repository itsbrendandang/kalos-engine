Tier `batch`: 70 units (70 raw lines) in `benchmarks/results/kalos2/batch.jsonl` (+ `batch.part-*.jsonl`). **Seeds per problem shared by every method: min 10, max 10** - SHORT of the 30-seed target. All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=10; botorch_reference: ok=10; kalos_baseline: ok=10; lhs: ok=10; optuna_tpe: ok=10; random: ok=10; sobol: ok=10.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| hartmann6 | 6 | 14 | 8 x q=4 | 10 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| hartmann6 | 0.276 [0.218, 0.439] | **0.0128 [0.00423, 0.189]** | 0.383 [0.259, 0.542] | 0.52 [0.361, 0.706] | 1.01 [0.921, 1.26] | 1.22 [0.921, 1.84] | 1.33 [0.921, 1.81] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| hartmann6 | 0.309 +/- 0.185 | 0.0971 +/- 0.125 | 0.495 +/- 0.472 | 0.649 +/- 0.415 | 1.08 +/- 0.473 | 1.4 +/- 0.606 | 1.34 +/- 0.547 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| hartmann6 | -0.123 [0.074] | **-0.564 [0.724]** | -0.101 [0.301] | -0.137 [0.445] | 0.167 [0.236] | 0.253 [0.344] | 0.234 [0.279] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| hartmann6 | 22 / 0.20 | **22 / 0.60** | 26 / 0.20 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |

**Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| hartmann6 | 2.18 / 4.23 | **1.94 / 3.78** | 1.47 / 2.91 | 0.00317 / 0.00367 | 7.56e-06 / 1.33e-05 | 8.56e-06 / 1.58e-05 | 7.04e-06 / 8.33e-05 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| hartmann6 | 514 | **514** | 514 | 514 | 514 | 514 | 514 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| baybe_default | hartmann6 | 10 | -0.162 [-0.397, -0.0222] | 0.0059 | 0.0059 | -0.93 | -0.74 | 9/0/1 |
| botorch_reference | hartmann6 | 10 | 0.045 [-0.176, 0.399] | 0.38 | 0.38 | +0.35 | +0.24 | 3/0/7 |
| optuna_tpe | hartmann6 | 10 | 0.272 [0.106, 0.555] | 0.014 | 0.014 | +0.85 | +0.64 | 1/0/9 |
| random | hartmann6 | 10 | 0.859 [0.313, 1.19] | 0.0098 | 0.0098 | +0.89 | +0.90 | 2/0/8 |
| sobol | hartmann6 | 10 | 1.03 [0.638, 1.52] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| lhs | hartmann6 | 10 | 0.994 [0.744, 1.39] | 0.002 | 0.002 | +1.00 | +0.94 | 0/0/10 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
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
| botorch_reference | hartmann6 | 10 | 0.336 [0.114, 0.433] | 0.002 | 0.002 | +1.00 | +0.78 | 0/0/10 |
| optuna_tpe | hartmann6 | 10 | 0.392 [0.308, 0.901] | 0.002 | 0.002 | +1.00 | +0.96 | 0/0/10 |
| random | hartmann6 | 10 | 0.993 [0.676, 1.28] | 0.002 | 0.002 | +1.00 | +0.98 | 0/0/10 |
| sobol | hartmann6 | 10 | 1.04 [0.841, 1.87] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |
| lhs | hartmann6 | 10 | 1.31 [0.898, 1.67] | 0.002 | 0.002 | +1.00 | +1.00 | 0/0/10 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | hartmann6 | 10 | 0.421 [0.109, 0.845] | 0.002 | 0.002 | +1.00 | +0.74 | 0/0/10 |
| botorch_reference | hartmann6 | 10 | 0.567 [0.265, 0.824] | 0.002 | 0.002 | +1.00 | +0.76 | 0/0/10 |
| optuna_tpe | hartmann6 | 10 | 0.654 [0.191, 0.918] | 0.0059 | 0.0059 | +0.93 | +0.68 | 1/0/9 |
| random | hartmann6 | 10 | 0.757 [0.459, 1.07] | 0.002 | 0.002 | +1.00 | +0.96 | 0/0/10 |
| sobol | hartmann6 | 10 | 0.876 [0.463, 1.32] | 0.002 | 0.002 | +1.00 | +0.96 | 0/0/10 |
| lhs | hartmann6 | 10 | 0.838 [0.536, 1.25] | 0.0039 | 0.0039 | +0.96 | +0.96 | 1/0/9 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| baybe_default vs kalos_baseline | hartmann6 | - | - |
| botorch_reference vs kalos_baseline | - | - | hartmann6 |
| optuna_tpe vs kalos_baseline | - | hartmann6 | - |
| random vs kalos_baseline | - | hartmann6 | - |
| sobol vs kalos_baseline | - | hartmann6 | - |
| lhs vs kalos_baseline | - | hartmann6 | - |
| kalos_baseline vs baybe_default | - | hartmann6 | - |
| botorch_reference vs baybe_default | - | hartmann6 | - |
| optuna_tpe vs baybe_default | - | hartmann6 | - |
| random vs baybe_default | - | hartmann6 | - |
| sobol vs baybe_default | - | hartmann6 | - |
| lhs vs baybe_default | - | hartmann6 | - |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 437b4f4f8ddb4bc67b6f1b24c59905bac0305d17.
