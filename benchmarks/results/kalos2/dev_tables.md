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
