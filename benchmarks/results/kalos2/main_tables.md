Tier `main`: 305 units (305 raw lines) in `benchmarks/results/kalos2/main.jsonl`. **Seeds per problem shared by every method: min 4, max 5** - SHORT of the 30-seed target. All problems are SYNTHETIC test functions. Lower is better in every table.

Unit status counts (method: status=n): baybe_default: ok=43; botorch_reference: ok=43; kalos_baseline: ok=43; lhs: ok=44; optuna_tpe: ok=44; random: ok=44; sobol: ok=44.

| problem | d | n_init | BO evals | seeds |
|---|---|---|---|---|
| branin | 2 | 6 | 25 x q=1 | 5 |
| hartmann3 | 3 | 8 | 25 x q=1 | 5 |
| hartmann6 | 6 | 14 | 25 x q=1 | 5 |
| ackley5 | 5 | 12 | 25 x q=1 | 4 |
| rosenbrock4 | 4 | 10 | 25 x q=1 | 4 |
| levy4 | 4 | 10 | 25 x q=1 | 4 |
| styblinski_tang4 | 4 | 10 | 25 x q=1 | 4 |
| hartmann6_noisy_homoscedastic | 6 | 14 | 25 x q=1 | 4 |
| mixed_branin_cat4 | 3 | 8 | 25 x q=1 | 4 |
| hartmann6_embedded20 | 20 | 20 | 15 x q=1 | 4 |

**Final simple regret: median [q25, q75] (bold = lowest median in the row)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| branin | 0.0203 [0.0195, 0.0229] | **0.00535 [0.000852, 0.00748]** | 0.00626 [0.0035, 0.0108] | 0.162 [0.0865, 0.388] | 1.55 [0.333, 1.69] | 0.545 [0.229, 0.87] | 1.64 [0.791, 2.71] |
| hartmann3 | 0.000235 [0.00018, 0.00118] | **7.82e-05 [7.79e-05, 0.000179]** | 0.000411 [0.000394, 0.00175] | 0.255 [0.166, 0.284] | 0.405 [0.274, 0.566] | 0.165 [0.0816, 0.542] | 0.539 [0.405, 0.703] |
| hartmann6 | 0.14 [0.0313, 0.519] | **0.0763 [0.00837, 0.211]** | 0.198 [0.0504, 0.478] | 0.493 [0.367, 0.583] | 1.01 [0.899, 1.69] | 1.69 [1.01, 1.89] | 1.01 [0.899, 1.69] |
| ackley5 | **3.76 [3.58, 4.11]** | 5.43 [3.77, 7.42] | 5.51 [4.78, 5.66] | 11.1 [9.78, 12] | 16.6 [15.5, 17.5] | 17 [16.4, 17.2] | 16.6 [15.7, 17.4] |
| rosenbrock4 | 5.46 [4.68, 8.01] | **3.19 [2.99, 3.44]** | 8.99 [6.38, 11.7] | 24.2 [14.6, 33.7] | 31.7 [17.7, 104] | 72.6 [55.1, 105] | 49.2 [40, 68.5] |
| levy4 | 0.306 [0.162, 0.469] | **0.19 [0.165, 0.236]** | 0.587 [0.264, 0.865] | 2.35 [0.937, 3.97] | 2.93 [2.5, 3.18] | 2.2 [1.45, 3.59] | 2.72 [2.37, 3.15] |
| styblinski_tang4 | 33.8 [28.8, 39.3] | **22.1 [12.6, 29.1]** | 29.1 [21.5, 31.9] | 37.3 [27, 46.5] | 48 [45.8, 51.7] | 42.6 [39.9, 48.5] | 42.5 [40.9, 43.9] |
| hartmann6_noisy_homoscedastic | **0.192 [0.135, 0.251]** | 0.261 [0.13, 0.383] | 0.228 [0.168, 0.325] | 0.764 [0.541, 1.11] | 1.29 [0.59, 1.91] | 1.92 [1.59, 2.05] | 1.32 [0.647, 2.07] |
| mixed_branin_cat4 | **1.27 [1.18, 1.34]** | 1.61 [1.05, 2.43] | 1.68 [1.53, 2.26] | 2.33 [1.87, 2.78] | 1.8 [1.32, 2.94] | 1.71 [1.29, 3.92] | 1.64 [1.43, 1.88] |
| hartmann6_embedded20 | 0.583 [0.455, 0.858] | **0.264 [0.187, 0.501]** | 0.66 [0.47, 0.914] | 0.956 [0.853, 1.09] | 1.44 [0.927, 2.04] | 1.69 [1.33, 2.04] | 1.69 [1.33, 1.95] |

**Final simple regret: mean +/- sd**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| branin | 0.0236 +/- 0.0134 | 0.00656 +/- 0.0075 | 0.00739 +/- 0.00488 | 0.248 +/- 0.217 | 1.38 +/- 1.18 | 0.699 +/- 0.623 | 1.9 +/- 1.36 |
| hartmann3 | 0.00198 +/- 0.00355 | 0.00012 +/- 7.55e-05 | 0.00219 +/- 0.00334 | 0.294 +/- 0.206 | 0.407 +/- 0.193 | 0.306 +/- 0.297 | 0.557 +/- 0.305 |
| hartmann6 | 0.265 +/- 0.283 | 0.159 +/- 0.206 | 0.266 +/- 0.237 | 0.48 +/- 0.109 | 1.16 +/- 0.638 | 1.56 +/- 0.602 | 1.21 +/- 0.569 |
| ackley5 | 3.93 +/- 0.793 | 5.76 +/- 2.56 | 4.93 +/- 1.38 | 10.7 +/- 2.32 | 16.5 +/- 1.38 | 16.6 +/- 1.27 | 16.5 +/- 1.13 |
| rosenbrock4 | 7.22 +/- 4.67 | 3.23 +/- 0.377 | 9.07 +/- 4.45 | 24.1 +/- 14.5 | 90.5 +/- 131 | 87.3 +/- 50.2 | 59.3 +/- 28.2 |
| levy4 | 0.324 +/- 0.221 | 0.212 +/- 0.106 | 0.542 +/- 0.393 | 2.55 +/- 1.92 | 2.75 +/- 0.827 | 2.84 +/- 2.21 | 2.81 +/- 1.07 |
| styblinski_tang4 | 34.2 +/- 10.1 | 19.6 +/- 12.6 | 24.3 +/- 14 | 36.2 +/- 13.8 | 49.4 +/- 6.85 | 45.9 +/- 13.9 | 42.3 +/- 4.15 |
| hartmann6_noisy_homoscedastic | 0.194 +/- 0.0891 | 0.251 +/- 0.167 | 0.266 +/- 0.131 | 0.889 +/- 0.66 | 1.21 +/- 0.837 | 1.71 +/- 0.712 | 1.4 +/- 0.931 |
| mixed_branin_cat4 | 1.24 +/- 0.146 | 1.86 +/- 1.29 | 2.11 +/- 1.06 | 2.32 +/- 0.794 | 2.46 +/- 1.83 | 3.5 +/- 4.08 | 1.67 +/- 0.31 |
| hartmann6_embedded20 | 0.73 +/- 0.572 | 0.424 +/- 0.424 | 0.724 +/- 0.404 | 0.983 +/- 0.366 | 1.52 +/- 0.737 | 1.67 +/- 0.606 | 1.59 +/- 0.49 |

**Normalised AUC of log10 regret (mean log10 regret over the BO rounds): median [IQR width] (bold = lowest median)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| branin | -0.71 [0.0354] | **-0.87 [0.227]** | -0.802 [0.143] | 0.139 [0.484] | 0.199 [0.554] | 0.162 [0.492] | 0.218 [0.588] |
| hartmann3 | -2.03 [0.131] | **-2.11 [0.552]** | -2.04 [0.578] | -0.497 [0.337] | -0.204 [0.324] | -0.249 [0.547] | -0.212 [0.462] |
| hartmann6 | -0.156 [0.527] | **-0.401 [0.969]** | -0.113 [0.47] | -0.098 [0.171] | 0.00388 [0.275] | 0.228 [0.274] | 0.00388 [0.275] |
| ackley5 | **0.932 [0.0633]** | 0.942 [0.197] | 0.991 [0.0743] | 1.12 [0.113] | 1.24 [0.0155] | 1.24 [0.0277] | 1.25 [0.0106] |
| rosenbrock4 | 1.38 [0.242] | **0.895 [0.144]** | 1.43 [0.129] | 1.65 [0.23] | 1.99 [0.312] | 1.95 [0.411] | 1.89 [0.308] |
| levy4 | 0.00118 [0.305] | **-0.144 [0.307]** | 0.156 [0.255] | 0.403 [0.539] | 0.467 [0.12] | 0.326 [0.375] | 0.447 [0.111] |
| styblinski_tang4 | 1.56 [0.106] | **1.47 [0.166]** | 1.6 [0.11] | 1.62 [0.145] | 1.7 [0.0651] | 1.67 [0.0792] | 1.65 [0.07] |
| hartmann6_noisy_homoscedastic | **-0.143 [0.21]** | -0.198 [0.134] | 0.0027 [0.251] | 0.124 [0.323] | 0.103 [0.394] | 0.319 [0.18] | 0.0926 [0.434] |
| mixed_branin_cat4 | **0.211 [0.138]** | 0.27 [0.182] | 0.372 [0.259] | 0.382 [0.232] | 0.281 [0.373] | 0.428 [0.398] | 0.308 [0.162] |
| hartmann6_embedded20 | -0.0592 [0.213] | **-0.241 [0.341]** | 0.0384 [0.326] | 0.0703 [0.214] | 0.196 [0.234] | 0.225 [0.191] | 0.225 [0.184] |

**Evaluations to target (regret <= 0.1 x initial-design regret): median over successful seeds / success probability**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| branin | 14 / 1.00 | **12 / 1.00** | 13 / 1.00 | 16 / 0.60 | 4 / 0.20 | 15 / 0.40 | n/a / 0.00 |
| hartmann3 | 6 / 1.00 | **6 / 1.00** | 6 / 1.00 | n/a / 0.00 | n/a / 0.00 | 18 / 0.20 | n/a / 0.00 |
| hartmann6 | 19 / 0.60 | **15 / 0.60** | 18 / 0.40 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| ackley5 | **n/a / 0.00** | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| rosenbrock4 | 14 / 0.75 | **9 / 1.00** | 13.5 / 0.50 | 9 / 0.25 | 23 / 0.25 | n/a / 0.00 | 19 / 0.25 |
| levy4 | 20 / 0.75 | **16.5 / 0.50** | 15.5 / 0.50 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| styblinski_tang4 | n/a / 0.00 | **22 / 0.25** | 16 / 0.25 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| hartmann6_noisy_homoscedastic | **23 / 0.50** | 18 / 0.25 | 24 / 0.25 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| mixed_branin_cat4 | **n/a / 0.00** | 10 / 0.25 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |
| hartmann6_embedded20 | n/a / 0.00 | **n/a / 0.00** | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 | n/a / 0.00 |

**Ask latency per recommendation, seconds: median / p90 (5-6 benchmark processes sharing the machine)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| branin | 0.0855 / 0.164 | **0.092 / 0.184** | 0.124 / 0.244 | 0.000439 / 0.000487 | 5.67e-06 / 8.2e-06 | 6.62e-06 / 1.01e-05 | 5.46e-06 / 1.39e-05 |
| hartmann3 | 0.273 / 0.611 | **0.212 / 0.578** | 0.306 / 0.964 | 0.000525 / 0.000691 | 6.04e-06 / 8.54e-06 | 6.67e-06 / 1.18e-05 | 5.46e-06 / 9.05e-06 |
| hartmann6 | 0.222 / 0.545 | **0.208 / 0.377** | 0.257 / 0.424 | 0.00081 / 0.00145 | 6.46e-06 / 1.68e-05 | 7.71e-06 / 1.64e-05 | 5.54e-06 / 8.43e-06 |
| ackley5 | **0.141 / 0.417** | 0.219 / 0.528 | 0.31 / 0.757 | 0.000722 / 0.000992 | 6.67e-06 / 1.57e-05 | 6.73e-06 / 9.32e-06 | 5.5e-06 / 7.56e-06 |
| rosenbrock4 | 0.141 / 0.228 | **0.146 / 0.261** | 0.163 / 0.287 | 0.000599 / 0.00084 | 6.75e-06 / 1.68e-05 | 6.58e-06 / 9.69e-06 | 6.21e-06 / 1.35e-05 |
| levy4 | 0.136 / 0.298 | **0.149 / 0.283** | 0.18 / 0.41 | 0.000633 / 0.00135 | 6.13e-06 / 1.15e-05 | 7.27e-06 / 1.52e-05 | 6.21e-06 / 1.56e-05 |
| styblinski_tang4 | 0.288 / 0.611 | **0.174 / 0.354** | 0.252 / 0.567 | 0.000625 / 0.00136 | 6.88e-06 / 1.69e-05 | 6.94e-06 / 1.63e-05 | 5.6e-06 / 7.73e-06 |
| hartmann6_noisy_homoscedastic | 0.342 / 0.699 | **0.227 / 0.537** | 0.353 / 1.03 | 0.000798 / 0.000986 | 6.33e-06 / 1.09e-05 | 7.08e-06 / 9.86e-06 | 5.85e-06 / 1.04e-05 |
| mixed_branin_cat4 | **0.538 / 1.1** | 0.249 / 0.487 | 0.806 / 1.23 | 0.000544 / 0.000785 | 7.9e-06 / 1.19e-05 | 8.94e-06 / 2.23e-05 | 7.85e-06 / 1.05e-05 |
| hartmann6_embedded20 | 0.458 / 0.835 | **0.301 / 0.746** | 0.567 / 1.18 | 0.00216 / 0.00264 | 8.04e-06 / 1.68e-05 | 7.31e-06 / 1.26e-05 | 6.94e-06 / 1.67e-05 |

**Peak RSS of the single-unit worker process, MB (median; includes interpreter + library imports)**

| problem | kalos_baseline | baybe_default | botorch_reference | optuna_tpe | random | sobol | lhs |
|---|---|---|---|---|---|---|---|
| branin | 384 | **370** | 408 | 300 | 292 | 292 | 292 |
| hartmann3 | 385 | **368** | 413 | 300 | 291 | 293 | 292 |
| hartmann6 | 385 | **371** | 406 | 299 | 292 | 292 | 293 |
| ackley5 | **383** | 370 | 405 | 300 | 293 | 292 | 292 |
| rosenbrock4 | 385 | **369** | 409 | 300 | 292 | 292 | 292 |
| levy4 | 390 | **370** | 411 | 300 | 292 | 292 | 293 |
| styblinski_tang4 | 387 | **371** | 410 | 300 | 292 | 292 | 292 |
| hartmann6_noisy_homoscedastic | 386 | **371** | 407 | 300 | 293 | 292 | 292 |
| mixed_branin_cat4 | **395** | 371 | 423 | 300 | 292 | 293 | 292 |
| hartmann6_embedded20 | 388 | **369** | 454 | 300 | 293 | 292 | 293 |

**Paired on shared seeds: method minus `kalos_baseline`, final simple regret** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| baybe_default | branin | 5 | -0.012 [-0.0405, -0.00147] | 0.062 | 0.62 | -1.00 | -0.92 | 5/0/0 |
| baybe_default | hartmann3 | 5 | -0.000157 [-0.00824, 0.000155] | 0.19 | 1 | -0.73 | -0.52 | 4/0/1 |
| baybe_default | hartmann6 | 5 | -0.0276 [-0.443, 0.356] | 0.31 | 1 | -0.60 | -0.36 | 4/0/1 |
| baybe_default | ackley5 | 4 | 1.74 [0.1, 3.76] | 0.12 | 1 | +1.00 | +0.50 | 0/0/4 |
| baybe_default | rosenbrock4 | 4 | -2.36 [-11.1, -0.158] | 0.12 | 1 | -1.00 | -1.00 | 4/0/0 |
| baybe_default | levy4 | 4 | -0.115 [-0.397, 0.179] | 0.62 | 1 | -0.40 | -0.12 | 2/0/2 |
| baybe_default | styblinski_tang4 | 4 | -11.8 [-43, 7.96] | 0.38 | 1 | -0.60 | -0.75 | 3/0/1 |
| baybe_default | hartmann6_noisy_homoscedastic | 4 | 0.0395 [-0.0256, 0.176] | 0.38 | 1 | +0.60 | +0.25 | 1/0/3 |
| baybe_default | mixed_branin_cat4 | 4 | 0.399 [-0.586, 2.27] | 0.62 | 1 | +0.40 | +0.12 | 2/0/2 |
| baybe_default | hartmann6_embedded20 | 4 | -0.319 [-0.496, -0.0906] | 0.12 | 1 | -1.00 | -0.50 | 4/0/0 |
| botorch_reference | branin | 5 | -0.00952 [-0.0433, -0.00342] | 0.062 | 0.62 | -1.00 | -0.84 | 5/0/0 |
| botorch_reference | hartmann3 | 5 | 7.61e-05 [-0.00653, 0.00803] | 1 | 1 | +0.07 | +0.36 | 2/0/3 |
| botorch_reference | hartmann6 | 5 | 0.034 [-0.139, 0.0577] | 0.62 | 1 | +0.33 | +0.12 | 1/0/4 |
| botorch_reference | ackley5 | 4 | 1.09 [-0.276, 2.1] | 0.25 | 1 | +0.80 | +0.50 | 1/0/3 |
| botorch_reference | rosenbrock4 | 4 | 1.2 [0.147, 4.83] | 0.12 | 1 | +1.00 | +0.38 | 0/0/4 |
| botorch_reference | levy4 | 4 | 0.23 [-0.263, 0.675] | 0.62 | 1 | +0.40 | +0.25 | 2/0/2 |
| botorch_reference | styblinski_tang4 | 4 | -2.54 [-42.7, 8.2] | 0.62 | 1 | -0.40 | -0.50 | 2/0/2 |
| botorch_reference | hartmann6_noisy_homoscedastic | 4 | 0.0454 [-0.00959, 0.207] | 0.25 | 1 | +0.80 | +0.38 | 1/0/3 |
| botorch_reference | mixed_branin_cat4 | 4 | 0.55 [0, 2.36] | 0.25 | 1 | +1.00 | +0.94 | 0/1/3 |
| botorch_reference | hartmann6_embedded20 | 4 | 0.0477 [-0.29, 0.172] | 1 | 1 | +0.00 | +0.00 | 2/0/2 |
| optuna_tpe | branin | 5 | 0.143 [0.0251, 0.533] | 0.062 | 0.62 | +1.00 | +0.92 | 0/0/5 |
| optuna_tpe | hartmann3 | 5 | 0.255 [0.123, 0.637] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| optuna_tpe | hartmann6 | 5 | 0.336 [-0.152, 0.477] | 0.31 | 1 | +0.60 | +0.36 | 2/0/3 |
| optuna_tpe | ackley5 | 4 | 7.01 [3.75, 9.25] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| optuna_tpe | rosenbrock4 | 4 | 19.5 [1.83, 26.6] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| optuna_tpe | levy4 | 4 | 1.97 [0.443, 4.52] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| optuna_tpe | styblinski_tang4 | 4 | -0.98 [-17.3, 27.4] | 1 | 1 | +0.00 | +0.00 | 2/0/2 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 4 | 0.498 [0.086, 1.7] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| optuna_tpe | mixed_branin_cat4 | 4 | 1.15 [0, 2.01] | 0.25 | 1 | +1.00 | +0.94 | 0/1/3 |
| optuna_tpe | hartmann6_embedded20 | 4 | 0.336 [-0.581, 0.92] | 0.62 | 1 | +0.40 | +0.38 | 2/0/2 |
| random | branin | 5 | 1.53 [0.151, 3.08] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| random | hartmann3 | 5 | 0.405 [0.165, 0.623] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| random | hartmann6 | 5 | 0.993 [-0.211, 1.55] | 0.12 | 1 | +0.87 | +0.84 | 1/0/4 |
| random | ackley5 | 4 | 12.8 [9.92, 14.7] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| random | rosenbrock4 | 4 | 27.3 [-1.08, 280] | 0.25 | 1 | +0.80 | +0.88 | 1/0/3 |
| random | levy4 | 4 | 2.79 [1.17, 2.97] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| random | styblinski_tang4 | 4 | 11 [2.71, 36.3] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| random | hartmann6_noisy_homoscedastic | 4 | 1.1 [0.0726, 1.79] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| random | mixed_branin_cat4 | 4 | 0.545 [0, 3.79] | 0.25 | 1 | +1.00 | +0.56 | 0/1/3 |
| random | hartmann6_embedded20 | 4 | 0.775 [0.323, 1.3] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| sobol | branin | 5 | 0.499 [0.136, 1.68] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | hartmann3 | 5 | 0.165 [0.0407, 0.701] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | hartmann6 | 5 | 1.27 [0.868, 1.8] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | ackley5 | 4 | 12.9 [11.6, 13.3] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | rosenbrock4 | 4 | 67.2 [31.8, 154] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | levy4 | 4 | 1.9 [0.423, 5.85] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | styblinski_tang4 | 4 | 12.5 [2.1, 19.7] | 0.12 | 0.88 | +1.00 | +0.50 | 0/0/4 |
| sobol | hartmann6_noisy_homoscedastic | 4 | 1.72 [0.536, 2.09] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | mixed_branin_cat4 | 4 | 0.493 [-0.325, 8.36] | 0.5 | 0.88 | +0.67 | +0.44 | 1/1/2 |
| sobol | hartmann6_embedded20 | 4 | 0.865 [0.739, 1.3] | 0.12 | 0.88 | +1.00 | +0.75 | 0/0/4 |
| lhs | branin | 5 | 1.62 [0.499, 3.77] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann3 | 5 | 0.531 [0.165, 0.974] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann6 | 5 | 0.993 [0.0166, 1.55] | 0.062 | 0.62 | +1.00 | +0.92 | 0/0/5 |
| lhs | ackley5 | 4 | 12.3 [11.5, 14.2] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | rosenbrock4 | 4 | 44.8 [33.4, 85.5] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | levy4 | 4 | 2.57 [1.17, 3.62] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | styblinski_tang4 | 4 | 10.2 [-4.37, 16.3] | 0.25 | 0.88 | +0.80 | +0.62 | 1/0/3 |
| lhs | hartmann6_noisy_homoscedastic | 4 | 1.1 [0.3, 2.32] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | mixed_branin_cat4 | 4 | 0.367 [0, 0.986] | 0.25 | 0.88 | +1.00 | +0.94 | 0/1/3 |
| lhs | hartmann6_embedded20 | 4 | 0.829 [0.464, 1.3] | 0.12 | 0.88 | +1.00 | +0.75 | 0/0/4 |

**Paired on shared seeds: method minus `kalos_baseline`, log10-regret AUC** (negative difference = the method beats `kalos_baseline`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| baybe_default | branin | 5 | -0.16 [-0.615, 0.127] | 0.31 | 1 | -0.60 | -0.28 | 3/0/2 |
| baybe_default | hartmann3 | 5 | -0.316 [-0.42, 0.018] | 0.12 | 1 | -0.87 | -0.20 | 4/0/1 |
| baybe_default | hartmann6 | 5 | -0.289 [-0.777, 0.238] | 0.31 | 1 | -0.60 | -0.04 | 3/0/2 |
| baybe_default | ackley5 | 4 | 0.0153 [-0.0423, 0.211] | 0.62 | 1 | +0.40 | +0.12 | 2/0/2 |
| baybe_default | rosenbrock4 | 4 | -0.351 [-0.645, -0.129] | 0.12 | 1 | -1.00 | -0.75 | 4/0/0 |
| baybe_default | levy4 | 4 | -0.0404 [-0.176, 0.195] | 1 | 1 | +0.00 | +0.00 | 2/0/2 |
| baybe_default | styblinski_tang4 | 4 | -0.161 [-0.347, 0.15] | 0.38 | 1 | -0.60 | -0.50 | 3/0/1 |
| baybe_default | hartmann6_noisy_homoscedastic | 4 | 0.0832 [-0.136, 0.392] | 0.62 | 1 | +0.40 | +0.00 | 2/0/2 |
| baybe_default | mixed_branin_cat4 | 4 | 0.0687 [-0.145, 0.36] | 0.62 | 1 | +0.40 | +0.12 | 2/0/2 |
| baybe_default | hartmann6_embedded20 | 4 | -0.152 [-0.335, -0.0285] | 0.12 | 1 | -1.00 | -0.50 | 4/0/0 |
| botorch_reference | branin | 5 | -0.101 [-0.497, 0.0371] | 0.12 | 1 | -0.87 | -0.44 | 4/0/1 |
| botorch_reference | hartmann3 | 5 | -0.0881 [-0.251, 0.338] | 0.62 | 1 | -0.33 | -0.20 | 4/0/1 |
| botorch_reference | hartmann6 | 5 | 0.0113 [-0.0887, 0.0972] | 0.62 | 1 | +0.33 | +0.04 | 2/0/3 |
| botorch_reference | ackley5 | 4 | 0.054 [-0.0831, 0.0801] | 0.88 | 1 | +0.20 | +0.50 | 1/0/3 |
| botorch_reference | rosenbrock4 | 4 | 0.172 [-0.0544, 0.264] | 0.25 | 1 | +0.80 | +0.25 | 1/0/3 |
| botorch_reference | levy4 | 4 | 0.0574 [-0.0773, 0.203] | 0.38 | 1 | +0.60 | +0.25 | 1/0/3 |
| botorch_reference | styblinski_tang4 | 4 | 0.0636 [-0.466, 0.125] | 0.88 | 1 | +0.20 | +0.12 | 1/0/3 |
| botorch_reference | hartmann6_noisy_homoscedastic | 4 | 0.11 [0.0227, 0.208] | 0.12 | 1 | +1.00 | +0.50 | 0/0/4 |
| botorch_reference | mixed_branin_cat4 | 4 | 0.104 [0, 0.413] | 0.25 | 1 | +1.00 | +0.44 | 0/1/3 |
| botorch_reference | hartmann6_embedded20 | 4 | -0.00426 [-0.0832, 0.184] | 1 | 1 | +0.00 | +0.00 | 2/0/2 |
| optuna_tpe | branin | 5 | 0.451 [0.0857, 0.941] | 0.062 | 0.62 | +1.00 | +0.84 | 0/0/5 |
| optuna_tpe | hartmann3 | 5 | 1.51 [1.24, 1.88] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| optuna_tpe | hartmann6 | 5 | 0.194 [-0.104, 0.56] | 0.31 | 1 | +0.60 | +0.36 | 2/0/3 |
| optuna_tpe | ackley5 | 4 | 0.212 [0.0287, 0.26] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| optuna_tpe | rosenbrock4 | 4 | 0.315 [-0.148, 0.803] | 0.25 | 1 | +0.80 | +0.75 | 1/0/3 |
| optuna_tpe | levy4 | 4 | 0.252 [0.0662, 1.13] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| optuna_tpe | styblinski_tang4 | 4 | 0.0617 [-0.175, 0.297] | 0.88 | 1 | +0.20 | +0.38 | 2/0/2 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 4 | 0.274 [0.0803, 0.526] | 0.12 | 1 | +1.00 | +0.62 | 0/0/4 |
| optuna_tpe | mixed_branin_cat4 | 4 | 0.171 [0, 0.249] | 0.25 | 1 | +1.00 | +0.44 | 0/1/3 |
| optuna_tpe | hartmann6_embedded20 | 4 | 0.0523 [-0.139, 0.271] | 0.62 | 1 | +0.40 | +0.12 | 2/0/2 |
| random | branin | 5 | 0.93 [-0.0146, 1.23] | 0.12 | 1 | +0.87 | +0.84 | 1/0/4 |
| random | hartmann3 | 5 | 1.75 [1.23, 2.14] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| random | hartmann6 | 5 | 0.385 [0.0183, 0.662] | 0.062 | 0.62 | +1.00 | +0.76 | 0/0/5 |
| random | ackley5 | 4 | 0.308 [0.241, 0.422] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| random | rosenbrock4 | 4 | 0.584 [0.23, 1.02] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| random | levy4 | 4 | 0.325 [0.201, 0.921] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| random | styblinski_tang4 | 4 | 0.102 [-0.0128, 0.291] | 0.25 | 1 | +0.80 | +0.62 | 1/0/3 |
| random | hartmann6_noisy_homoscedastic | 4 | 0.397 [0.0272, 0.52] | 0.12 | 1 | +1.00 | +0.62 | 0/0/4 |
| random | mixed_branin_cat4 | 4 | 0.0225 [-0.096, 0.446] | 0.75 | 1 | +0.33 | +0.06 | 1/1/2 |
| random | hartmann6_embedded20 | 4 | 0.217 [0.0582, 0.296] | 0.12 | 1 | +1.00 | +0.50 | 0/0/4 |
| sobol | branin | 5 | 0.624 [0.285, 0.973] | 0.062 | 0.62 | +1.00 | +0.92 | 0/0/5 |
| sobol | hartmann3 | 5 | 1.45 [1.19, 1.94] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | hartmann6 | 5 | 0.472 [0.266, 0.662] | 0.062 | 0.62 | +1.00 | +0.84 | 0/0/5 |
| sobol | ackley5 | 4 | 0.314 [0.267, 0.345] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | rosenbrock4 | 4 | 0.64 [0.13, 0.916] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | levy4 | 4 | 0.325 [-0.314, 1.26] | 0.38 | 0.88 | +0.60 | +0.62 | 1/0/3 |
| sobol | styblinski_tang4 | 4 | 0.121 [0.0475, 0.163] | 0.12 | 0.88 | +1.00 | +0.62 | 0/0/4 |
| sobol | hartmann6_noisy_homoscedastic | 4 | 0.508 [0.329, 0.524] | 0.12 | 0.88 | +1.00 | +0.75 | 0/0/4 |
| sobol | mixed_branin_cat4 | 4 | 0.217 [0, 0.639] | 0.25 | 0.88 | +1.00 | +0.44 | 0/1/3 |
| sobol | hartmann6_embedded20 | 4 | 0.246 [0.0582, 0.296] | 0.12 | 0.88 | +1.00 | +0.50 | 0/0/4 |
| lhs | branin | 5 | 0.832 [0.432, 1.29] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann3 | 5 | 1.75 [1.22, 2.21] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann6 | 5 | 0.385 [-0.0214, 0.662] | 0.12 | 1 | +0.87 | +0.68 | 1/0/4 |
| lhs | ackley5 | 4 | 0.318 [0.262, 0.42] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| lhs | rosenbrock4 | 4 | 0.547 [0.383, 0.701] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| lhs | levy4 | 4 | 0.326 [0.273, 0.882] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| lhs | styblinski_tang4 | 4 | 0.069 [-0.00773, 0.144] | 0.25 | 1 | +0.80 | +0.38 | 1/0/3 |
| lhs | hartmann6_noisy_homoscedastic | 4 | 0.424 [0.00546, 0.559] | 0.12 | 1 | +1.00 | +0.62 | 0/0/4 |
| lhs | mixed_branin_cat4 | 4 | 0.0972 [0, 0.41] | 0.25 | 1 | +1.00 | +0.31 | 0/1/3 |
| lhs | hartmann6_embedded20 | 4 | 0.246 [0.0311, 0.296] | 0.12 | 1 | +1.00 | +0.50 | 0/0/4 |

**Paired on shared seeds: method minus `baybe_default`, final simple regret** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | branin | 5 | 0.012 [0.00147, 0.0405] | 0.062 | 0.62 | +1.00 | +0.92 | 0/0/5 |
| kalos_baseline | hartmann3 | 5 | 0.000157 [-0.000155, 0.00824] | 0.19 | 1 | +0.73 | +0.52 | 1/0/4 |
| kalos_baseline | hartmann6 | 5 | 0.0276 [-0.356, 0.443] | 0.31 | 1 | +0.60 | +0.36 | 1/0/4 |
| kalos_baseline | ackley5 | 4 | -1.74 [-3.76, -0.1] | 0.12 | 1 | -1.00 | -0.50 | 4/0/0 |
| kalos_baseline | rosenbrock4 | 4 | 2.36 [0.158, 11.1] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| kalos_baseline | levy4 | 4 | 0.115 [-0.179, 0.397] | 0.62 | 1 | +0.40 | +0.12 | 2/0/2 |
| kalos_baseline | styblinski_tang4 | 4 | 11.8 [-7.96, 43] | 0.38 | 1 | +0.60 | +0.75 | 1/0/3 |
| kalos_baseline | hartmann6_noisy_homoscedastic | 4 | -0.0395 [-0.176, 0.0256] | 0.38 | 1 | -0.60 | -0.25 | 3/0/1 |
| kalos_baseline | mixed_branin_cat4 | 4 | -0.399 [-2.27, 0.586] | 0.62 | 1 | -0.40 | -0.12 | 2/0/2 |
| kalos_baseline | hartmann6_embedded20 | 4 | 0.319 [0.0906, 0.496] | 0.12 | 1 | +1.00 | +0.50 | 0/0/4 |
| botorch_reference | branin | 5 | 0.0032 [-0.00805, 0.00647] | 0.81 | 1 | +0.20 | +0.20 | 2/0/3 |
| botorch_reference | hartmann3 | 5 | 0.000332 [0.000174, 0.00788] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| botorch_reference | hartmann6 | 5 | 0.0463 [-0.298, 0.477] | 0.44 | 1 | +0.47 | +0.28 | 1/0/4 |
| botorch_reference | ackley5 | 4 | -0.824 [-3.39, 1.71] | 0.62 | 1 | -0.40 | -0.25 | 3/0/1 |
| botorch_reference | rosenbrock4 | 4 | 5.89 [0.305, 11.2] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| botorch_reference | levy4 | 4 | 0.315 [-0.00624, 0.697] | 0.25 | 1 | +0.80 | +0.38 | 1/0/3 |
| botorch_reference | styblinski_tang4 | 4 | 3.42 [0.242, 11.9] | 0.12 | 1 | +1.00 | +0.38 | 0/0/4 |
| botorch_reference | hartmann6_noisy_homoscedastic | 4 | 0.0235 [-0.0869, 0.0987] | 0.62 | 1 | +0.40 | +0.25 | 1/0/3 |
| botorch_reference | mixed_branin_cat4 | 4 | 0.137 [-0.25, 0.95] | 0.62 | 1 | +0.40 | +0.25 | 1/0/3 |
| botorch_reference | hartmann6_embedded20 | 4 | 0.205 [0.2, 0.591] | 0.12 | 1 | +1.00 | +0.62 | 0/0/4 |
| optuna_tpe | branin | 5 | 0.155 [0.0266, 0.555] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| optuna_tpe | hartmann3 | 5 | 0.255 [0.123, 0.645] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| optuna_tpe | hartmann6 | 5 | 0.364 [0.0866, 0.485] | 0.062 | 0.62 | +1.00 | +0.76 | 0/0/5 |
| optuna_tpe | ackley5 | 4 | 4.83 [2.9, 7.13] | 0.12 | 0.88 | +1.00 | +0.88 | 0/0/4 |
| optuna_tpe | rosenbrock4 | 4 | 20.9 [4.45, 37] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| optuna_tpe | levy4 | 4 | 2.12 [0.598, 4.52] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| optuna_tpe | styblinski_tang4 | 4 | 18.1 [4.83, 25.7] | 0.12 | 0.88 | +1.00 | +0.62 | 0/0/4 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 4 | 0.371 [0.0843, 1.72] | 0.12 | 0.88 | +1.00 | +0.75 | 0/0/4 |
| optuna_tpe | mixed_branin_cat4 | 4 | 0.0937 [-0.964, 2.6] | 0.75 | 0.88 | +0.33 | +0.31 | 1/1/2 |
| optuna_tpe | hartmann6_embedded20 | 4 | 0.591 [-0.0851, 1.14] | 0.25 | 0.88 | +0.80 | +0.62 | 1/0/3 |
| random | branin | 5 | 1.54 [0.191, 3.1] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| random | hartmann3 | 5 | 0.405 [0.165, 0.624] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| random | hartmann6 | 5 | 1 [0.232, 1.68] | 0.062 | 0.62 | +1.00 | +0.92 | 0/0/5 |
| random | ackley5 | 4 | 11.1 [6.17, 14.5] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| random | rosenbrock4 | 4 | 28.4 [10, 282] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| random | levy4 | 4 | 2.7 [1.41, 3.36] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| random | styblinski_tang4 | 4 | 27.8 [18.2, 45.7] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| random | hartmann6_noisy_homoscedastic | 4 | 1.06 [-0.103, 1.82] | 0.25 | 0.88 | +0.80 | +0.75 | 1/0/3 |
| random | mixed_branin_cat4 | 4 | 0.855 [-0.893, 1.58] | 0.38 | 0.88 | +0.60 | +0.25 | 1/0/3 |
| random | hartmann6_embedded20 | 4 | 1.07 [0.541, 1.72] | 0.12 | 0.88 | +1.00 | +0.75 | 0/0/4 |
| sobol | branin | 5 | 0.54 [0.159, 1.69] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | hartmann3 | 5 | 0.165 [0.0408, 0.702] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | hartmann6 | 5 | 1.2 [0.896, 2.25] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | ackley5 | 4 | 10.7 [8.88, 13.2] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | rosenbrock4 | 4 | 69.5 [42.9, 154] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | levy4 | 4 | 1.93 [0.819, 5.85] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | styblinski_tang4 | 4 | 19.5 [4.36, 62] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | hartmann6_noisy_homoscedastic | 4 | 1.7 [0.534, 1.91] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | mixed_branin_cat4 | 4 | 0.0937 [-2.6, 8.95] | 0.75 | 0.88 | +0.33 | +0.19 | 1/1/2 |
| sobol | hartmann6_embedded20 | 4 | 1.22 [0.83, 1.72] | 0.12 | 0.88 | +1.00 | +0.88 | 0/0/4 |
| lhs | branin | 5 | 1.62 [0.54, 3.8] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann3 | 5 | 0.539 [0.165, 0.974] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann6 | 5 | 1 [0.46, 1.69] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | ackley5 | 4 | 10.1 [8.82, 14] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | rosenbrock4 | 4 | 45.9 [36, 96.6] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | levy4 | 4 | 2.48 [1.41, 4.01] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | styblinski_tang4 | 4 | 22.9 [6.39, 38.6] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | hartmann6_noisy_homoscedastic | 4 | 1.06 [0.124, 2.35] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| lhs | mixed_branin_cat4 | 4 | 0.0937 [-1.77, 0.821] | 1 | 1 | +0.00 | +0.06 | 1/1/2 |
| lhs | hartmann6_embedded20 | 4 | 1.05 [0.83, 1.72] | 0.12 | 0.88 | +1.00 | +0.88 | 0/0/4 |

**Paired on shared seeds: method minus `baybe_default`, log10-regret AUC** (negative difference = the method beats `baybe_default`; W/T/L counted for the method; Holm across problems within each method)

| method | problem | n | median diff [95% bootstrap CI] | Wilcoxon p | Holm p | rank-biserial | Cliff's delta | W/T/L |
|---|---|---|---|---|---|---|---|---|
| kalos_baseline | branin | 5 | 0.16 [-0.127, 0.615] | 0.31 | 1 | +0.60 | +0.28 | 2/0/3 |
| kalos_baseline | hartmann3 | 5 | 0.316 [-0.018, 0.42] | 0.12 | 1 | +0.87 | +0.20 | 1/0/4 |
| kalos_baseline | hartmann6 | 5 | 0.289 [-0.238, 0.777] | 0.31 | 1 | +0.60 | +0.04 | 2/0/3 |
| kalos_baseline | ackley5 | 4 | -0.0153 [-0.211, 0.0423] | 0.62 | 1 | -0.40 | -0.12 | 2/0/2 |
| kalos_baseline | rosenbrock4 | 4 | 0.351 [0.129, 0.645] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| kalos_baseline | levy4 | 4 | 0.0404 [-0.195, 0.176] | 1 | 1 | +0.00 | +0.00 | 2/0/2 |
| kalos_baseline | styblinski_tang4 | 4 | 0.161 [-0.15, 0.347] | 0.38 | 1 | +0.60 | +0.50 | 1/0/3 |
| kalos_baseline | hartmann6_noisy_homoscedastic | 4 | -0.0832 [-0.392, 0.136] | 0.62 | 1 | -0.40 | +0.00 | 2/0/2 |
| kalos_baseline | mixed_branin_cat4 | 4 | -0.0687 [-0.36, 0.145] | 0.62 | 1 | -0.40 | -0.12 | 2/0/2 |
| kalos_baseline | hartmann6_embedded20 | 4 | 0.152 [0.0285, 0.335] | 0.12 | 1 | +1.00 | +0.50 | 0/0/4 |
| botorch_reference | branin | 5 | -0.148 [-0.312, 0.652] | 0.81 | 1 | -0.20 | +0.12 | 3/0/2 |
| botorch_reference | hartmann3 | 5 | 0.228 [0.0642, 0.32] | 0.062 | 0.62 | +1.00 | +0.36 | 0/0/5 |
| botorch_reference | hartmann6 | 5 | 0.387 [-0.194, 0.689] | 0.31 | 1 | +0.60 | +0.04 | 2/0/3 |
| botorch_reference | ackley5 | 4 | -0.0214 [-0.175, 0.122] | 0.88 | 1 | -0.20 | -0.12 | 2/0/2 |
| botorch_reference | rosenbrock4 | 4 | 0.523 [0.0747, 0.909] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| botorch_reference | levy4 | 4 | 0.0978 [-0.272, 0.379] | 0.88 | 1 | +0.20 | +0.12 | 2/0/2 |
| botorch_reference | styblinski_tang4 | 4 | 0.0554 [-0.156, 0.351] | 0.88 | 1 | +0.20 | +0.38 | 2/0/2 |
| botorch_reference | hartmann6_noisy_homoscedastic | 4 | 0.0897 [-0.369, 0.218] | 1 | 1 | +0.00 | +0.12 | 2/0/2 |
| botorch_reference | mixed_branin_cat4 | 4 | 0.0326 [-0.0202, 0.223] | 0.38 | 1 | +0.60 | +0.25 | 1/0/3 |
| botorch_reference | hartmann6_embedded20 | 4 | 0.132 [-0.0224, 0.519] | 0.25 | 1 | +0.80 | +0.38 | 1/0/3 |
| optuna_tpe | branin | 5 | 0.701 [0.324, 1.1] | 0.062 | 0.62 | +1.00 | +0.76 | 0/0/5 |
| optuna_tpe | hartmann3 | 5 | 1.7 [1.58, 2.06] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| optuna_tpe | hartmann6 | 5 | 0.365 [-0.228, 0.971] | 0.31 | 1 | +0.60 | +0.20 | 2/0/3 |
| optuna_tpe | ackley5 | 4 | 0.118 [-0.00328, 0.281] | 0.25 | 1 | +0.80 | +0.50 | 1/0/3 |
| optuna_tpe | rosenbrock4 | 4 | 0.758 [-0.0189, 1.27] | 0.25 | 1 | +0.80 | +0.88 | 1/0/3 |
| optuna_tpe | levy4 | 4 | 0.321 [0.184, 0.933] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| optuna_tpe | styblinski_tang4 | 4 | 0.156 [0.135, 0.318] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| optuna_tpe | hartmann6_noisy_homoscedastic | 4 | 0.16 [-0.161, 0.571] | 0.38 | 1 | +0.60 | +0.38 | 1/0/3 |
| optuna_tpe | mixed_branin_cat4 | 4 | 0.00616 [-0.167, 0.395] | 0.75 | 1 | +0.33 | +0.31 | 1/1/2 |
| optuna_tpe | hartmann6_embedded20 | 4 | 0.26 [-0.0781, 0.463] | 0.25 | 1 | +0.80 | +0.50 | 1/0/3 |
| random | branin | 5 | 0.853 [-0.142, 1.59] | 0.12 | 1 | +0.87 | +0.84 | 1/0/4 |
| random | hartmann3 | 5 | 2.04 [1.65, 2.16] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| random | hartmann6 | 5 | 0.679 [-0.105, 1.36] | 0.12 | 1 | +0.87 | +0.52 | 1/0/4 |
| random | ackley5 | 4 | 0.281 [0.0748, 0.443] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| random | rosenbrock4 | 4 | 1.14 [0.47, 1.15] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| random | levy4 | 4 | 0.472 [0.164, 0.726] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| random | styblinski_tang4 | 4 | 0.233 [0.141, 0.395] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| random | hartmann6_noisy_homoscedastic | 4 | 0.297 [-0.185, 0.511] | 0.38 | 1 | +0.60 | +0.75 | 1/0/3 |
| random | mixed_branin_cat4 | 4 | 0.0489 [-0.246, 0.19] | 0.88 | 1 | +0.20 | +0.00 | 1/0/3 |
| random | hartmann6_embedded20 | 4 | 0.353 [0.119, 0.631] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |
| sobol | branin | 5 | 0.617 [0.445, 1.59] | 0.062 | 0.62 | +1.00 | +0.84 | 0/0/5 |
| sobol | hartmann3 | 5 | 1.76 [1.61, 2.01] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| sobol | hartmann6 | 5 | 0.679 [0.147, 1.36] | 0.062 | 0.62 | +1.00 | +0.68 | 0/0/5 |
| sobol | ackley5 | 4 | 0.29 [0.0865, 0.372] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | rosenbrock4 | 4 | 0.824 [0.775, 1.38] | 0.12 | 0.88 | +1.00 | +1.00 | 0/0/4 |
| sobol | levy4 | 4 | 0.472 [-0.351, 1.07] | 0.25 | 0.88 | +0.80 | +0.75 | 1/0/3 |
| sobol | styblinski_tang4 | 4 | 0.282 [0.0134, 0.395] | 0.12 | 0.88 | +1.00 | +0.88 | 0/0/4 |
| sobol | hartmann6_noisy_homoscedastic | 4 | 0.375 [0.129, 0.569] | 0.12 | 0.88 | +1.00 | +0.88 | 0/0/4 |
| sobol | mixed_branin_cat4 | 4 | 0.00616 [-0.0761, 0.785] | 0.75 | 0.88 | +0.33 | +0.31 | 1/1/2 |
| sobol | hartmann6_embedded20 | 4 | 0.382 [0.119, 0.631] | 0.12 | 0.88 | +1.00 | +0.75 | 0/0/4 |
| lhs | branin | 5 | 0.872 [0.617, 1.45] | 0.062 | 0.62 | +1.00 | +0.92 | 0/0/5 |
| lhs | hartmann3 | 5 | 2.16 [1.64, 2.19] | 0.062 | 0.62 | +1.00 | +1.00 | 0/0/5 |
| lhs | hartmann6 | 5 | 0.679 [-0.145, 1.36] | 0.12 | 1 | +0.87 | +0.52 | 1/0/4 |
| lhs | ackley5 | 4 | 0.293 [0.0917, 0.441] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| lhs | rosenbrock4 | 4 | 0.853 [0.83, 1.12] | 0.12 | 1 | +1.00 | +1.00 | 0/0/4 |
| lhs | levy4 | 4 | 0.472 [0.239, 0.686] | 0.12 | 1 | +1.00 | +0.88 | 0/0/4 |
| lhs | styblinski_tang4 | 4 | 0.229 [-0.0592, 0.395] | 0.25 | 1 | +0.80 | +0.75 | 1/0/3 |
| lhs | hartmann6_noisy_homoscedastic | 4 | 0.297 [-0.206, 0.605] | 0.38 | 1 | +0.60 | +0.75 | 1/0/3 |
| lhs | mixed_branin_cat4 | 4 | 0.00616 [-0.315, 0.555] | 0.75 | 1 | +0.33 | +0.19 | 1/1/2 |
| lhs | hartmann6_embedded20 | 4 | 0.382 [0.0919, 0.631] | 0.12 | 1 | +1.00 | +0.75 | 0/0/4 |

**Roll-up: problems where the paired difference in final regret is Holm-significant at 0.05**

| method vs reference | significantly better on | significantly worse on | no significant difference |
|---|---|---|---|
| baybe_default vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| botorch_reference vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| optuna_tpe vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| random vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| sobol vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| lhs vs kalos_baseline | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| kalos_baseline vs baybe_default | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| botorch_reference vs baybe_default | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| optuna_tpe vs baybe_default | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| random vs baybe_default | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| sobol vs baybe_default | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |
| lhs vs baybe_default | - | - | branin, hartmann3, hartmann6, ackley5, rosenbrock4, levy4, styblinski_tang4, hartmann6_noisy_homoscedastic, mixed_branin_cat4, hartmann6_embedded20 |

**Recorded failures (crashed units; exception text verbatim)**

None: no unit crashed.

Environment: Apple M4 Max, 14 logical cores, Python 3.12.15, macOS-27.2.1-arm64-arm-64bit; packages {"torch": "2.13.0", "botorch": "0.18.1", "gpytorch": "1.15.2", "numpy": "2.5.1", "scipy": "1.18.0", "pandas": "3.0.3", "baybe": "0.15.2", "optuna": "5.1.0"}; git SHA(s) at launch: 9471ce50b3bb96c30f91074e194e009bb61d9437.
