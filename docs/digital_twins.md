# Digital twins and system identification (`kalos.twins`)

> **Status and honesty statement.** Every dataset on this page is **SYNTHETIC**: trajectories are
> generated from a known reference model with seeded Gaussian noise. **No physical hardware
> validation has been done.** The numbers below are measured outputs of the commands printed next
> to them, on one machine; they describe these small synthetic problems and nothing else.

`kalos.twins` is an optional, domain-agnostic package (numpy + scipy; torch/BoTorch and BayBE are
imported lazily, only inside the two Bayesian-optimisation calibrators). It lives in the `core`
import layer and imports only `kalos.core`.

## 1. Interfaces

| Module | Public API |
|---|---|
| `systems.py` | `DynamicSystem` (ABC: `state_names`, `param_names`, `param_bounds`, `rhs(t, s, u, theta)`, `observe(s, theta)`, `physical_checks(t, states, theta, forced=)`, `validate_theta`), `DampedOscillator`, `NonlinearOscillator` (cubic stiffness + smoothed Coulomb friction, used as a synthetic truth), `Pendulum`, `ThermalRC(order=1\|2)`, `DiscreteStateSpace`; typed errors `TwinError` > `ParameterError`, `IntegrationError`, `DataError`, `BudgetError` |
| `simulate.py` | `Trajectory(t, observations, kind, states, s0, u, label, meta)`, `simulate(system, theta, s0, t_eval, u=None, method="RK45"\|"LSODA", rtol, atol)`, `add_measurement_noise`, `synthetic_reference` |
| `calibrate.py` | `CalibrationProblem(system, trajectories_measured, loss="rmse"\|"nrmse", param_bounds, theta0)`, `calibrate(problem, budget, seed, method=...) -> CalibrationResult`, `CALIBRATORS`, `initial_design` |
| `identifiability.py` | `analyze_identifiability`, `residual_jacobian`, `profile_likelihood`, `parametric_bootstrap`, `propagate_uncertainty` |
| `hybrid.py` | `HybridResidualModel`, `estimate_derivatives`, `compare_hybrid_to_physics` |
| `evaluate.py` | `rollout_rmse`, `one_step_error`, `error_vs_horizon`, `stability_check`, `physical_consistency`, `discrepancy_summary`, `evaluate_twin` |
| `design.py` | `CandidateExperiment`, `expected_fisher_information`, `information_gain`, `score_candidates`, `run_design_loop` |
| `study.py` | `StudyCase`, `run_study`, `summarise`, `paired_bootstrap` (the seeded benchmark harness used by the examples) |

### Provenance is mandatory

`Trajectory.kind` must be one of `"measured"`, `"simulated"`, `"predicted"`, `"synthetic_reference"`.
Noise added to a synthetic reference keeps it `synthetic_reference`; `Trajectory.relabel("measured")`
on anything that is not already measured raises `DataError`; `simulate()` cannot emit `measured`.
`Trajectory.to_dict()` always carries `kind` and a `synthetic` flag, `CalibrationResult.data_kinds`
records what a fit was trained on, and uncertainty bands are always `kind="predicted"`.

### Typed failures

Invalid parameters (NaN, wrong length, outside the box) raise `ParameterError` before integration.
A solver failure, non-finite state, or a state beyond `state_limit` raises `IntegrationError`;
`simulate` never returns numbers from a failed integration. Inside a calibrator a failed simulation
is counted against the budget, recorded as `inf` in the history, reported in `n_failed_sims`, and
shown to the optimiser as a large finite penalty.

## 2. Mathematics

**State-space forms.** Continuous: `ds/dt = f(t, s, u(t), theta)`, `y = h(s, theta)`. Discrete:
`s[k+1] = f(s[k], a[k], theta)`.

- Damped oscillator, `theta = (damping, stiffness) = (c/m, k/m)`: `x'' = -damping x' - stiffness x + u`.
  The alternative `(m, c, k)` parametrisation is provided because, unforced, it is structurally
  unidentifiable (only the two ratios enter).
- Pendulum: `phi'' = -damping phi' - g_over_l sin(phi) + u`.
- Thermal 1R1C: `C dT/dt = (T_amb - T)/R + u`. Thermal 2R2C:
  `C_i dT_i/dt = (T_e - T_i)/R_i + u`, `C_e dT_e/dt = (T_i - T_e)/R_i + (T_amb - T_e)/R_e`; only `T_i` is observed.

**Loss.** With experiments `e`, observations `y_e` and simulations `yhat_e(theta)`, the scaled
residual vector is `r(theta) = concat_e (yhat_e - y_e)/s` (`s = 1` for `rmse`, the pooled per-channel
standard deviation of the data for `nrmse`) and `L(theta) = sqrt(mean(r^2))`.

**Budget.** One simulator evaluation = one evaluation of `L` at one `theta` (all experiments of the
problem simulated once). Finite-difference probes of `least_squares` and `lbfgs` are counted. A
calibrator is stopped when it asks for evaluation `budget + 1`. `history[i]` is the best loss in
evaluations `0..i`.

**Calibrators** (same box, data, budget and initial design: `theta0` followed by scrambled Sobol
points from the seed): `least_squares` (scipy TRF, multi-start over the design rows), `lbfgs`
(L-BFGS-B, forward-difference gradients), `differential_evolution` (scipy, population initialised
with the design), `random_search`, `kalos_bo` (GP on `log L` via `kalos.core.surrogate.Surrogate`
and qLogNEI via `kalos.core.optimize.propose_batch`), `baybe_bo` (BayBE `Campaign`, default
recommender, target `log L` minimised). A failed GP fit stops `kalos_bo` with `converged=False`
and the reason; it is never replaced by random search. If BayBE cannot be imported `baybe_bo`
returns `available=False`, `theta_hat=None`.

**Laplace covariance and Fisher information.** At `theta_hat`, with `J = dr/dtheta` (central
differences), `n` residuals and `p` parameters:

```
sigma^2 = r'r / (n - p)        FIM = J'J / sigma^2        Cov = sigma^2 (J'J)^-1
CI_j    = theta_j +/- t_{n-p, 0.975} sqrt(Cov_jj)
```

The verdict uses the eigenvalues of the log-parameter information `J_s'J_s`, `J_s = J diag(|theta_hat|)`,
with `cond = lambda_max / lambda_min`: **not identifiable** if `cond > 1e8` or `n <= p` (no
covariance, infinite CIs, and the unidentifiable parameter combination is named); **weakly
identifiable** if `cond > 1e4` or any relative CI half-width exceeds 50 %; otherwise
**identifiable**. The thresholds are conventions. `profile_likelihood` re-optimises the other
parameters on a grid and keeps values with `n log(RSS/RSS_min) <= chi2_1(0.95)`, flagging an
interval that runs into the grid edge as open. `parametric_bootstrap` refits noisy re-simulations.
`propagate_uncertainty` samples `theta ~ N(theta_hat, Cov)`, simulates each draw and returns
pointwise quantile bands (`kind="predicted"`, with method and caveat text).

These are approximate intervals from a local linearisation that assumes i.i.d. Gaussian residuals
and a correct model structure. We do not call them calibrated; the measured coverage on the
synthetic studies is reported below.

**Hybrid residual model.** `ds/dt = f_physics(s, u, theta) + g(s, u)`, with `g` a ridge regression
on polynomial features (degree 3) of the standardised `(s, u)`, fitted to
`ds/dt_estimated - f_physics` where the derivative comes from a cubic smoothing spline (smoothing
`n sigma^2`) or central differences. It needs full-state observations (no state estimator exists
here) and is judged only on held-out trajectories. **Neural ODEs are deliberately not implemented.**

**Design acquisition.** For candidate `x`, sensitivities `S(x) = dy/dlog(theta)` at `theta_hat`:

```
F(x)  = S'S / sigma^2
IG(x) = 1/2 [ logdet(F_prior + F(x)) - logdet(F_prior) ]        (D-optimal information gain)
I(x)  = max(0, outcome(yhat(x; theta_hat)) - best_observed_outcome)
A(x)  = lambda * minmax(I)(x) + (1 - lambda) * minmax(IG)(x)     [ / cost(x) if use_cost ]
```

Both terms are min-max normalised over the candidate set. `I(x)` is a plug-in improvement (no
predictive uncertainty), not an expected improvement; `F(x)` is evaluated at the plug-in `theta_hat`.

## 3. Measured results (SYNTHETIC data only)

All commands were run from the repository root with `KALOS_NO_PAID_CALLS=1`; each writes raw
per-seed JSON and PNG plots to `benchmarks/results/twins/`. Tables show the median over seeds with
the interquartile range in brackets. "param rel. error" is `sqrt(mean(((theta_hat - theta_true)/theta_true)^2))`;
"out-of-sample RMSE" is the open-loop rollout error on unseen experiments against the noise-free
synthetic reference; "95% CI coverage" is the fraction of Laplace intervals (all parameters, all
seeds) that contain the true value, with the number of intervals in parentheses.

<!--RESULTS-BEGIN-->
### 3.1 Damped oscillator (SYNTHETIC)

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/digital_twin_oscillator.py --seeds 20 --budget 40` (wall time 104 s, 3 processes).
Reference `theta_true = [0.4, 9.0]` (hidden from calibrators), deliberately wrong initial simulator
`[2.0, 30.0]`, noise sigma 0.05, two training trajectories, three unseen
test experiments (two initial conditions, one sinusoidal input). **20 seeds, budget 40
simulator evaluations per method**, BO proposals fully sequential (q = 1).

| method | param rel. error | train RMSE | out-of-sample RMSE | evals used | runtime s | 95% CI coverage (n) |
|---|---|---|---|---|---|---|
| least_squares | 0.0111 [0.00542, 0.0192] | 0.0487 [0.0475, 0.0511] | 0.00484 [0.00313, 0.00758] | 40 [40, 40] | 0.65 [0.64, 0.66] | 0.93 (40) |
| lbfgs | 0.983 [0.296, 1.68] | 0.232 [0.212, 0.251] | 0.252 [0.225, 0.277] | 40 [40, 40] | 0.52 [0.50, 0.54] | 0.10 (40) |
| differential_evolution | 1.23 [0.33, 2.59] | 0.188 [0.122, 0.238] | 0.204 [0.115, 0.268] | 40 [40, 40] | 0.67 [0.66, 0.73] | 0.20 (40) |
| random_search | 1.6 [0.98, 2.64] | 0.219 [0.182, 0.243] | 0.234 [0.191, 0.273] | 40 [40, 40] | 0.76 [0.72, 0.79] | 0.23 (40) |
| kalos_bo | 0.318 [0.121, 0.667] | 0.105 [0.0671, 0.155] | 0.104 [0.0595, 0.166] | 40 [40, 40] | 2.89 [2.59, 3.17] | 0.20 (40) |
| baybe_bo | 0.0669 [0.0178, 0.244] | 0.0543 [0.0503, 0.0806] | 0.0298 [0.0145, 0.0673] | 40 [40, 40] | 6.86 [6.35, 7.78] | 0.38 (40) |

Median best-so-far training RMSE (noise sigma = 0.05):

| method | after 10 evals | after 20 evals | after 30 evals | after 40 evals |
|---|---|---|---|---|
| least_squares | 0.225 | 0.101 | 0.0487 | 0.0487 |
| lbfgs | 0.286 | 0.278 | 0.264 | 0.232 |
| differential_evolution | 0.271 | 0.239 | 0.223 | 0.188 |
| random_search | 0.271 | 0.263 | 0.24 | 0.219 |
| kalos_bo | 0.271 | 0.221 | 0.163 | 0.105 |
| baybe_bo | 0.271 | 0.214 | 0.109 | 0.0543 |

Paired differences versus Kalos BO over seeds (5000-resample percentile bootstrap; negative = lower than Kalos BO):

| method minus kalos_bo | param_rel_error: mean diff [95% CI] | oos_rmse: mean diff [95% CI] | runtime_s: mean diff [95% CI] |
|---|---|---|---|
| least_squares | -0.473 [-0.7, -0.269] | -0.104 [-0.134, -0.0765] | -2.27 [-2.43, -2.11] |
| lbfgs | 0.737 [0.255, 1.26] | 0.12 [0.0736, 0.163] | -2.4 [-2.56, -2.23] |
| differential_evolution | 1.09 [0.42, 1.79] | 0.0829 [0.0356, 0.129] | -2.23 [-2.39, -2.08] |
| random_search | 1.29 [0.821, 1.78] | 0.118 [0.0738, 0.161] | -2.17 [-2.33, -2.01] |
| baybe_bo | -0.262 [-0.455, -0.0746] | -0.0569 [-0.0877, -0.024] | 4.22 [3.54, 5.02] |

Identifiability verdicts at each method's `theta_hat`: `least_squares`: identifiable x20 (converged flag 20/20); `lbfgs`: identifiable x20 (converged flag 0/20); `differential_evolution`: identifiable x19, weakly identifiable x1 (converged flag 0/20, see the note on the flag below); `random_search`: identifiable x20 (converged flag 20/20); `kalos_bo`: identifiable x20 (converged flag 20/20); `baybe_bo`: identifiable x20 (converged flag 20/20).

Seed 0, `least_squares`: verdict **identifiable** (condition number 53.1; all relative 95% CI half-widths <= 3.8%); 95 % CI damping
[0.4017, 0.4334], stiffness [8.9314, 9.0253];
profile-likelihood interval for damping [0.4047, 0.4304] (grid step 0.0032, from the 17 Dec 2026 rerun; the
earlier file used a 0.02 grid on which no value fell inside the threshold, and reported the zero-width
[0.420, 0.420]);
the pointwise 95 % predicted band on the first unseen initial condition contains the noise-free reference at
49% of time points for this one seed (parameter-only band; see the
seeded Monte-Carlo test for the average over seeds).

Plots: `benchmarks/results/twins/oscillator_trajectories.png`, `oscillator_best_so_far.png`. Raw: `oscillator_calibration.json`.

**Hybrid residual model (SYNTHETIC truth `x'' = -0.3 x' - 4 x - 3 x^3 (SYNTHETIC)`).** Physics-only (linear oscillator fitted by least squares,
`theta_hat = [0.467, 6.399]`) held-out rollout RMSE [0.3735, 0.4759];
hybrid (ridge, 10 polynomial features, 471 derivative samples) held-out rollout RMSE
[0.0071, 0.0067] on 2 unseen initial conditions; `hybrid_beats_physics = True`.
This is one seed, low noise (sigma 0.005), full-state observations, and held-out states inside the training range.

### 3.2 Thermal RC network (SYNTHETIC)

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/digital_twin_thermal_rc.py --seeds 12 --budget 80 --bo-batch 3` (wall time 313 s, 3 processes -
longer than the 4-minute target for a demo; BayBE accounts for most of it).
Truth 2R2C `theta_true = [0.5, 2.0, 2.0, 20.0]` (R_i, R_e, C_i, C_e), wrong initial simulator `[2.0, 5.0, 10.0, 100.0]`,
noise sigma 0.1, only the interior temperature observed. **12 seeds, budget 80**;
both BO calibrators propose q = 3 points per model refit here (time box).

| method | param rel. error | train RMSE | out-of-sample RMSE | evals used | runtime s | 95% CI coverage (n) |
|---|---|---|---|---|---|---|
| least_squares | 0.00682 [0.00453, 0.0101] | 0.0972 [0.0927, 0.104] | 0.0111 [0.00858, 0.0148] | 80 [80, 80] | 0.44 [0.42, 0.44] | 0.94 (48) |
| lbfgs | 3.18 [3.17, 3.24] | 4.11 [4.09, 4.19] | 1.52 [1.44, 1.65] | 80 [80, 80] | 0.52 [0.45, 0.60] | 0.42 (48) |
| differential_evolution | 3.55 [2.24, 3.88] | 2.23 [2.13, 2.42] | 1.95 [1.67, 2.06] | 80 [80, 80] | 0.26 [0.24, 0.27] | 0.35 (48) |
| random_search | 2.69 [2.19, 3.54] | 2.67 [2.3, 3.8] | 1.48 [1.34, 2.24] | 80 [80, 80] | 0.22 [0.21, 0.22] | 0.35 (48) |
| kalos_bo | 3.25 [3.21, 4.35] | 1.34 [1.33, 1.64] | 1.45 [1.44, 1.51] | 80 [80, 80] | 18.71 [17.61, 22.62] | 0.35 (48) |
| baybe_bo | 3.17 [2.43, 3.2] | 1.33 [1.23, 1.35] | 1.43 [1.27, 1.44] | 80 [80, 80] | 51.44 [48.68, 54.05] | 0.31 (48) |

Median best-so-far training RMSE (noise sigma = 0.1):

| method | after 20 evals | after 40 evals | after 60 evals | after 80 evals |
|---|---|---|---|---|
| least_squares | 0.567 | 0.0988 | 0.0972 | 0.0972 |
| lbfgs | 4.22 | 4.14 | 4.11 | 4.11 |
| differential_evolution | 3.91 | 3.37 | 2.4 | 2.23 |
| random_search | 3.91 | 3.88 | 3.49 | 2.67 |
| kalos_bo | 3.53 | 1.76 | 1.39 | 1.34 |
| baybe_bo | 2.99 | 1.45 | 1.34 | 1.33 |

Paired differences versus Kalos BO:

| method minus kalos_bo | param_rel_error: mean diff [95% CI] | oos_rmse: mean diff [95% CI] | runtime_s: mean diff [95% CI] |
|---|---|---|---|
| least_squares | -3.71 [-4.13, -3.33] | -1.45 [-1.48, -1.44] | -19 [-20.9, -17.1] |
| lbfgs | -0.708 [-1.39, -0.17] | 0.154 [0.0159, 0.371] | -18.9 [-20.8, -17] |
| differential_evolution | -0.738 [-1.57, -0.00562] | 0.439 [0.264, 0.616] | -19.2 [-21, -17.2] |
| random_search | -0.767 [-1.95, 0.373] | 0.399 [-0.028, 0.895] | -19.2 [-21.1, -17.3] |
| baybe_bo | -1.14 [-1.69, -0.619] | -0.217 [-0.406, -0.0588] | 33.8 [29.7, 38.4] |

Identifiability verdicts at each method's `theta_hat`: `least_squares`: identifiable x12 (converged flag 9/12); `lbfgs`: weakly identifiable x12 (converged flag 0/12); `differential_evolution`: identifiable x1, weakly identifiable x11 (converged flag 0/12, see the note on the flag below); `random_search`: identifiable x2, weakly identifiable x10 (converged flag 12/12); `kalos_bo`: weakly identifiable x12 (converged flag 12/12); `baybe_bo`: identifiable x2, weakly identifiable x10 (converged flag 12/12).
Seed 0, 2R2C `least_squares`: **identifiable** (condition number 123; all relative 95% CI half-widths <= 3.8%).

**Misspecified 1R1C fitted to the 2R2C data** (least squares, 80 evaluations, 12 seeds): median training RMSE
1.330 and median out-of-sample RMSE 1.430 against noise sigma 0.1; identifiability verdicts
{'identifiable': 12}; discrepancy verdicts {'structured discrepancy': 12}. The 1R1C parameters are well determined by the data and
still wrong for the system: identifiability says nothing about model adequacy, the discrepancy summary does.

Plots: `benchmarks/results/twins/thermal_rc_trajectories.png`, `thermal_rc_best_so_far.png`. Raw: `thermal_rc_calibration.json`.

### 3.3 Information-driven design (SYNTHETIC)

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/active_learning_design.py --seeds 10 --rounds 5` (wall time 166 s, 3 processes).
Hidden oscillator `[0.4, 9.0]`, noise sigma 0.05, 24 candidate experiments, one weak initial
experiment, then one chosen experiment per round; **10 seeds**. Median relative parameter error and median log CI volume
(`-1/2 logdet F`, log-parameters) versus number of experiments run; paired bootstrap of the final values against random selection.

| strategy | err after 1 | err after 2 | err after 3 | err after 4 | err after 5 | err after 6 | log vol after 1 | log vol after 6 | final err minus random [95% CI] | final log vol minus random [95% CI] |
|---|---|---|---|---|---|---|---|---|---|---|
| improvement | 0.716 | 0.0283 | 0.0131 | 0.0144 | 0.0157 | 0.00919 | 6.36 | -9.47 | -0.0175 [-0.0422, 0.0025] | -1.23 [-2.03, -0.52] |
| information | 0.716 | 0.0219 | 0.0121 | 0.0094 | 0.00796 | 0.0045 | 6.36 | -11.18 | -0.0237 [-0.0487, -0.0049] | -2.89 [-3.78, -2.07] |
| mixed | 0.716 | 0.0203 | 0.0109 | 0.0103 | 0.00932 | 0.00699 | 6.36 | -11.18 | -0.0229 [-0.0489, -0.0035] | -2.90 [-3.81, -2.07] |
| random | 0.716 | 0.145 | 0.042 | 0.027 | 0.0191 | 0.0157 | 6.36 | -8.66 | - | - |

Seed 0 selections: `improvement`: ['free x0=0.5 short', 'free x0=1.0 short']; `information`: ['free x0=1.0 long']; `mixed`: ['free x0=1.0 long']; `random`: ['free x0=0.5 long', 'sine A=0.5 w=3.0 short', 'sine A=0.5 w=4.5 long', 'sine A=1.0 w=1.0 long', 'sine A=1.0 w=3.0 short'].

Plot: `benchmarks/results/twins/active_learning_design.png`. Raw: `active_learning_design.json`.
### 3.4 Reading of these results

- **A gradient-based least-squares solver is the right tool for these problems, not Bayesian
  optimisation.** Multi-start trust-region least squares reached the noise floor on both systems
  (training RMSE 0.0487 at sigma 0.05; 0.0972 at sigma 0.1), was the cheapest in wall time, and was
  the only method whose Laplace intervals covered near the nominal 95 % (0.93 and 0.94).
- **Kalos BO beat the other derivative-free baselines on the oscillator and lost to BayBE.** Against
  L-BFGS-B, differential evolution and random search the paired intervals on parameter error and
  out-of-sample RMSE exclude zero in Kalos's favour. BayBE's default recommender was better than
  Kalos BO on both metrics (parameter error -0.262 [-0.455, -0.0746]) at about 2.4x the runtime.
- **On the 2R2C network neither BO method calibrated the model.** Kalos BO and BayBE stopped at a
  training RMSE of 1.34 and 1.33, which is the error of the misspecified 1R1C fit (1.330): at 80
  evaluations in four dimensions both found the one-time-constant basin and not the true
  parameters. BayBE's parameter error was lower than Kalos BO's (-1.14 [-1.69, -0.619]); on
  parameter error Kalos BO was also worse than L-BFGS-B and differential evolution, while better
  than them on out-of-sample RMSE. BayBE took 51 s per run against 19 s.
- **Laplace intervals away from the optimum are not usable.** Coverage for every method other than
  least squares was 0.10 to 0.42. For random search and the two
  Bayesian-optimisation calibrators the `converged` flag means "budget spent without error", not
  "optimum reached", so it cannot be used to trust those intervals. Differential evolution used to
  report the same; since 17 Dec 2026 it reports `converged` only when its population converged, and
  on these budgets it never did (0/20 and 0/12). Both studies were rerun that day with the same seeds
  and settings: the flag, wall-clock times and the profile grid changed, and nothing else. The rerun
  files are in `benchmarks/results/twins/rerun_2026-12-17/`; the tables above still show the
  original run, whose non-timing numbers are identical.
- **Information-driven design worked on this toy problem.** After six experiments the `information`
  and `mixed` strategies had lower parameter error than random selection with intervals excluding
  zero; pure `improvement` did not (interval includes zero). Ten seeds, 24 candidates, one system.
<!--RESULTS-END-->

## 3.5 Bioprocess twin: predicting the next fed-batch run (`kalos.twins.bioprocess`)

**SYNTHETIC data only. Nothing in this section is wet-lab verified, and the twin is not connected
to the served API or to `Campaign`.**

Model `FedBatchBioreactor`: states biomass X, substrate S, product P [g/L] and volume V [L]; input
`u(t)` = feed rate F [L/h] of a feed at `s_feed` [g/L]; `D = F / V`:

    mu = mu_max S / (Ks + S)
    dX/dt = mu X - D X
    dS/dt = -mu X / Yxs + D (s_feed - S)
    dP/dt = (alpha mu + beta) X - D P
    dV/dt = F

X, S and P are observed. Physical checks: non-negative concentrations, volume never decreases,
biomass formed = Yxs x substrate consumed.

```python
from kalos.twins import BioprocessTwin, constant_feed, run_from_measurements

runs = [run_from_measurements(t, biomass, substrate, product, v0=2.0, kind="measured",
                              feed=constant_feed(0.02, start=10.0), label="run 1"), ...]
twin = BioprocessTwin(s_feed=400.0).fit(runs)
twin.status()        # parameters with intervals, identifiability verdict, data kinds, can_predict
twin.validate()      # leave-one-run-out error and measured band hit rate (needs >= 3 runs)
pred = twin.predict_run(s0=(0.3, 18.0, 0.0, 2.0), t_eval=t, feed=constant_feed(0.028, start=9.0))
pred.final["P"]      # {"central", "median", "lower", "upper"} for end-of-run product
twin.rank_candidates([{"label": ..., "s0": ..., "t_eval": ..., "feed": ...}, ...])
```

What it will and will not say:

- `kind` in `run_from_measurements` has no default; only data stated to be measured is measured.
  A missing value raises with the column and row; nothing is imputed.
- A prediction is `kind="predicted"`, `wet_lab_verified=False`. Its band is Monte-Carlo
  propagation of the parameter covariance (truncated to the parameter bounds) plus residual
  noise, at a nominal level. It ignores model discrepancy and is not a calibrated interval.
- **The band is cut at zero for a concentration.** The residual noise is Gaussian, so near an
  exhausted substrate the lower edge (and sometimes the median) of the sampled band falls below
  zero, which is not a possible observation. `BioprocessTwin._predict` cuts the band, its median
  and the end-of-run `median`/`lower`/`upper` at 0 g/L and says so: `floored_at_zero: true`,
  `floored_channels` (which of X, S, P), and one sentence of caveat text. The central
  (noise-free) trajectory and `final[...]["central"]` are left as computed. Because run data is
  validated non-negative, an observation is inside the cut band exactly when it was inside the
  uncut one, so no measured hit rate from `validate()` or `validate_scale_up()` changes
  (asserted in `tests/twins/test_twins_work_bound_and_floor.py`).
- `status="not_judged"` with a reason and a fix, and no numbers, when there are fewer than 3 time
  points per parameter, the fit fails, the parameters are not identifiable, or the parameter
  uncertainty does not fit inside the bounds.
- `extrapolation` lists every way a proposed run leaves the fitted runs' range (initial state,
  duration, peak feed rate).
- A parameter estimate at a bound is reported with `at_bound: true`.

### Measured on synthetic cultures

Command: `KALOS_NO_PAID_CALLS=1 .venv/bin/python examples/digital_twin_bioprocess.py` (20 seeds,
260 s with 10 workers; output `benchmarks/results/twins/bioprocess_twin.json`). Five past runs
(16 samples each, 3 % relative + 0.02 g/L noise) are fitted, then four new feed strategies are
predicted and compared with the synthetic culture. `matched`: the culture is the twin's own model.
`mismatched`: the culture also has substrate inhibition and maintenance, which the model lacks.

| | matched | mismatched |
|---|---|---|
| identifiability verdict (20 seeds) | 13 identifiable, 7 weakly | 20 weakly |
| seeds with a parameter at its bound | 1 (Ks) | 18 (Ks) |
| leave-one-run-out: median hit rate of the 90 % band | 0.88 (range 0.84 to 0.92) | 0.89 (range 0.83 to 0.93) |
| leave-one-run-out: median hit rate by channel X / S / P | 0.89 / 0.85 / 0.91 | 0.91 / 0.81 / 0.93 |
| new runs inside the fitted range (strategies A, B, C; 60 predictions): median abs. error of final P | 0.11 g/L (true 12 to 18 g/L) | 0.10 g/L (true 11 to 17 g/L) |
| same: true final P inside the band | 60 of 60 | 60 of 60 |
| strategy D, flagged as extrapolation in 20 of 20 seeds: median abs. error of final P | 0.16 g/L (true 28.0) | 1.13 g/L (true 24.3) |
| same: true final P inside the band | 20 of 20 | 16 of 20 |
| predicted order of the four strategies equals the true order | 20 of 20 | 20 of 20 |

![Predicted next run against the synthetic culture](../benchmarks/results/twins/bioprocess_twin_prediction.png)

Reading:

- On these synthetic cultures the twin predicts the end-of-run product of a new run inside the
  fitted range to about 1 % and its band contained the true value every time. The band's hit
  rate on held-out time points is slightly below the nominal 0.90, lowest for substrate.
- Where the culture differs from the model, the error appears where the twin said it would: the
  strategy outside the fitted feed range is off by about 5 % and the band misses in 4 of 20 seeds.
  The flag is a range check; it does not measure how wrong the model is.
- The ordering test is easy here (more feed gives more product), so "20 of 20" shows no more than
  that the twin gets a monotone effect right.
- With the mismatched culture the fit pushes Ks to its lower bound in 18 of 20 seeds: the
  inhibition the model lacks is absorbed into the other parameters. The parameter values are then
  not estimates of the culture's kinetics, even though the predictions inside the range are good.
- Not tested: real fermentation data, other organisms or kinetics (oxygen limitation, product
  inhibition, death, induction), pH or temperature effects, sparse or irregular sampling, offline
  assay delay, more than one feed.

### 3.6 HTTP route: `POST /api/twin/bioprocess`

The twin is served as one stateless JSON route (`kalos/api/routers/twin.py`, `write` scope, work in
`kalos.twins.service.bioprocess_twin_report`). The kalos-web "Digital twin" page calls it.

- Request: `s_feed_g_l`, 1 to 8 `runs` (each with `label`, `kind`, `v0_l`, `t_h`, `biomass_g_l`,
  `substrate_g_l`, `product_g_l` and a `feed`), up to 6 `candidates` (`x0_g_l`, `s0_g_l`, `p0_g_l`,
  `v0_l`, `duration_h`, `feed`) and `validate` (default false). A feed is `none`, `constant`,
  `exponential`, or `sampled` (a logged rate held from each sample to the next, nothing interpolated).
- `kind` has no default: the caller states `measured` or `synthetic_reference`.
- Response: `twin` (what the fit supports), `runs`, `fitted` (the fitted model on each run's own time
  points), `predictions` ordered by predicted final product, `validation` when requested, and
  `check_work` (the work metric of this request and the bounds below). Each prediction carries
  `kind: "predicted"`, `wet_lab_verified: false`, `level`, `method`, `caveat`, and
  `floored_at_zero` / `floored_channels` when a concentration band was cut at 0 g/L.
  A non-finite number is sent as `null`.
- Data the model cannot use answers 422 `invalid_runs`, naming the run by position and never echoing
  labels or values. A fit that cannot support a prediction is a 200 whose predictions are `not_judged`
  with a reason and a fix. No free analysis slot answers 503 `engine_busy`.
- Nothing is stored.

Measured on the five-run synthetic example (16 time points each, 3 proposed runs, one machine, one
run): 200 in 58.5 s with `validate: true`; fit about 8 s, ranking about 4 s and the leave-one-run-out
check about 42 s when timed separately. The check is therefore opt-in.

**Work bound on the two optional checks.** Both checks refit the model: leave-one-run-out once per
run, the scale-up check once. On the largest request the route accepts the two together dominate the
response, on a synchronous route that holds one of the few analysis slots for the whole call.
Measured on the review machine with the shipped settings (`FIT_BUDGET = 600`, `N_SAMPLES = 200`,
LSODA, one run each, synthetic runs split across two vessels; the script is in the review scratch
directory):

| runs x points per run | total points | work (runs x total points) | main fit | leave-one-run-out | scale-up check |
|---|---|---|---|---|---|
| 3 x 13 | 39 | 117 | 4.8 s | 15.2 s | (refused: one run left in the earlier vessel) |
| 4 x 15 | 60 | 240 | 10.0 s | 34.1 s | 6.6 s |
| 5 x 16 | 80 | 400 | 12.6 s | 52.9 s | 8.5 s |
| 5 x 30 | 150 | 750 | 11.0 s | 56.4 s | 8.9 s |
| 6 x 20 | 120 | 720 | 11.6 s | 84.2 s | 10.0 s |
| 8 x 60 (the largest accepted request) | 480 | 3840 | 24.2 s | 173.1 s | 16.9 s |

So the fit budget and the sample count are **not** lowered - the numbers a caller gets are the same
numbers - and instead the work of the optional checks is bounded, in runs x total time points
(`kalos.twins.service.CHECK_WORK_METRIC`):

- `validate` (leave-one-run-out, one refit per run): `MAX_WORK_VALIDATE = 150`. At the bound the fit
  plus the check was about 27 s in the first measurement; a later pass (table under "Wall-clock budget"
  below) found requests under this bound that take 32 to 72 s, because many short runs make each
  refit slow.
- `scale_up_check` (one refit, so it tracks the main fit rather than the run count):
  `MAX_WORK_SCALE_UP = 1200`. At the bound the fit plus the check is about 25 s here.

Above its bound the check that was asked for is **requested and not run**: the response still carries
the fit, the fitted curves and every prediction, and the check is `status: "not_judged"` with a reason
that states the bound and the request's size, and the fix "send fewer runs or fewer samples per run,
or run the check through the Python API", which has no bound. `*_requested` stays `true`, and
`check_work` reports the metric, the request's value and both bounds, so the caller can see why. No
number in the response stands in for a check that was not run.

Honest limit of this bound: the main fit itself is not bounded, and on the largest accepted request
(8 runs x 60 points) it alone takes 24 s here while holding an analysis slot. The route is therefore
still a slow synchronous call at the top of its size range, bound or no bound; moving the fit to the
job runner is the fix for that and has not been done.

**Wall-clock budget.** The route also gives the whole report a wall-clock budget,
`kalos.twins.service.ROUTE_TIME_BUDGET_S = 150` s. Library callers and
`scripts/export_site_twin.py` pass none and are not timed (`time_budget_s=None`, the default, never
reads the clock).

- The deadline is cooperative: no thread is killed. It is checked before every model evaluation of
  a fit (inside the counted objective, since scipy's TRF has no callback that can stop it), before
  the identifiability analysis, before each simulation of a prediction band, before each fitted
  curve and before each held-out run of a check. Time is read through an injectable clock
  (`clock=`), so the tests (`tests/twins/test_twins_r4_time_budget.py`) are deterministic and never
  sleep.
- Past the budget the work stops and the route answers **422** `{"error", "fix", "code":
  "time_budget_exceeded", "stage", "elapsed_s", "budget_s"}`. The reason states the stage it stopped
  in (`fit`, `fitted curves`, `predictions`, `validate`, `scale_up_check`), the time used and the
  request's size (runs, total time points, proposed runs). The fix names the optional check to send
  again as `false` when the stop was inside a check (with the time the fit and predictions took), and
  otherwise the checks to leave out and the runs, time points or proposed runs to cut; it always adds
  "retry when the engine is less busy, or use the Python API, which has no time budget". **Nothing
  partial is returned**: no fit or prediction from a stopped request is sent. The log line is the
  exception type only.
- A report that finishes in time is the same, bit for bit, as without the budget: the checks only
  read the clock. The fitted curves are now computed before the predictions (they use no random
  draw), which changes no number. Checked three ways: the test compares SHA-256 of the whole
  response with and without the budget; the ten requests below have the same SHA-256 before and
  after the change; and `scripts/export_site_twin.py` and `scripts/export_site_sweep.py` rewrite
  `site/bioprocess-twin.json` and `site/bioprocess-sweep.json` with no diff.
- Longest unit of work between two checks: the identifiability analysis after the main fit,
  **0.75 s** on the largest request (8 x 60); one model evaluation there takes about 0.08 s. So the
  route stops at most about a second after the budget on this machine.

Measured on the review machine (Apple M4 Max, macOS 27.3, Python 3.12.15, numpy 2.5.1, scipy 1.18.0;
`FIT_BUDGET = 600`, `N_SAMPLES = 200`, seed 0; 6 proposed runs; synthetic runs from
`tests/twins/test_twins_work_bound_and_floor.py`, split across shake flask and bench bioreactor; one
run each, before = HEAD 3a28196 without the budget, after = with it). The shapes are the largest the
route accepts for each check: 8 x 60 points, work 1200 for the scale-up check, work 150 for
`validate`.

| request (runs x points per run) | work | checks run | before | after | longest gap between checks | same output |
|---|---|---|---|---|---|---|
| 8 x 60 | 3840 | none (both over the bound) | 17.5 s | 17.3 s | 0.74 s | yes |
| 8 x 18-19 | 1200 | scale-up | 26.9 s | 26.4 s | 0.72 s | yes |
| 6 x 33-34 | 1200 | scale-up | 18.8 s | 19.2 s | 0.51 s | yes |
| 5 x 48 | 1200 | scale-up | 16.1 s | 17.1 s | 0.35 s | yes |
| 4 x 60 | 960 | scale-up | 15.2 s | 15.8 s | 0.27 s | yes |
| 3 x 16-17 | 150 | validate + scale-up | 22.7 s | 23.3 s | 0.25 s | yes |
| 5 x 6 | 150 | validate + scale-up | 35.8 s | 36.7 s | 0.29 s | yes |
| 6 x 4-5 | 150 | validate + scale-up | 65.8 s | 66.3 s | 0.57 s | yes |
| 4 x 9-10 | 148 | validate + scale-up | 32.4 s | 32.2 s | 0.23 s | yes |
| 7 x 3 | 147 | validate + scale-up | 72.2 s | 70.3 s | 0.46 s | yes |

The previous figures in this section (24.2 s for the 8 x 60 fit, about 27 s and 25 s at the bounds)
came from earlier runs on the same machine type; the 8 x 60 request measured 17.5 to 18.1 s in this
pass and the one before it.

**Why 150 s, and the trade-off.** Requests the route accepts today take up to 72 s here (7 runs x 3
points with both checks). A budget under 30 s, where many proxies cut, would refuse those requests,
which work today, and would need tighter work bounds or a smaller fit budget, which this change
does not make. So the budget is 150 s, about twice the slowest measured request, and it is **above
30 s**. Behind a 30 s proxy the slowest accepted requests still time out at the proxy while the
engine keeps computing in its analysis slot until it finishes or reaches 150 s. What the budget
guarantees is narrower: a request stops at the first check after 150 s (on this machine at most
0.75 s later; a slower host has longer units), so it does not hold an analysis slot for minutes, and
a request stopped by it gets a reason and a fix instead of a hang. These are one
machine's timings on synthetic data; a slower host, a busy engine or harder data take longer and
are then refused, not silently cut. The ways to get every request under 30 s are owner decisions:
lower `MAX_WORK_VALIDATE` (which refuses `validate` on requests that get it today), or move the twin
to the job queue (`docs/owner-patches/README.md`, "Bioprocess twin as a background job").

### 3.7 Vessel type and the plate-to-clinic progression (`kalos.twins.vessels`)

Each run and each proposed run may state the vessel it is made in. The list is a fixed, ordered
definition with no volumes or geometry in it:

1. 6-well plate (`well_plate_6`)
2. microbioreactor (`microbioreactor`)
3. shake flask (`shake_flask`)
4. bench bioreactor (`bench_bioreactor`)
5. pilot bioreactor (`pilot_bioreactor`)
6. production bioreactor (`production_bioreactor`)
7. Phase 1 clinical trial (`phase_1_clinical`): listed, never modelled.

Rules:

- The vessel is stated by the caller. It has no default and is never inferred from the volume. A run
  without one is counted as "not stated" (`progression.n_runs_unstated`).
- **The vessel does not change a prediction.** The fed-batch model has no vessel term: one set of
  kinetic parameters is fitted across every vessel, with no oxygen transfer, mixing, shear or pH term.
  Two proposed runs with the same start and the same feed per volume get the same predicted
  concentrations whatever vessel they name. What the vessel does is add a note to `extrapolation`
  when no fitted run was made in it (the starting volume and feed rate are checked as before).
- `progression.stages` lists all seven stages in order, each with the number of fitted runs, their
  labels, the smallest and largest starting volume among them, and the proposed runs placed there.
  Every count and volume is from the request.
- Each prediction carries `volume_l`, the volume of the central trajectory at each time point
  (the starting volume plus the feed; it has no band because the feed is an input).
- The last stage is `modelled: false` with a note: the twin predicts biomass, substrate and product
  in a culture. It says nothing about product quality, safety, dose or a clinical outcome, and it is
  not a GMP batch record.
- `scale_up_check: true` (`BioprocessTwin.validate_scale_up`) holds out every run in the latest
  vessel, fits the runs in earlier vessels, predicts the held-out runs and reports the measured
  fraction of held-out observations inside the nominal band. It needs every run to state a vessel and
  at least two vessel types; otherwise it answers `not_judged` with a reason and a fix, and
  `progression.scale_up_check` says so before any fit is run. Over the route's work bound
  (`MAX_WORK_SCALE_UP`, section 3.6) it is also `not_judged`, stating the bound and the size.

Measured on SYNTHETIC runs only (one run, seed 0, budget 300, 80 samples,
`tests/twins/test_twins_vessels.py` `_body`: three shake flask runs at 0.1 L and two bench bioreactor
runs at 2 L, all simulated from the same kinetic parameters with 2 % noise): fitting the three flask
runs and predicting the two bench runs put **13 of 24** held-out time points (0.54; X 0.38, S 0.79,
P 0.46) inside the nominal 90 % band, and the final product of one of the two runs inside it.

What that 0.54 is: not a scale effect (both vessels are simulated from one parameter set) and not a
band too narrow after a three-run fit. The two bench designs start feeding at 9 h, which is not one of
the 2-hourly sample times, and the fixture declares the feed as a `sampled` profile on that grid, so
the request tells the model that feeding starts at 10 h. One hour of 0.015-0.025 L/h feed is in the
data and not in the model's input; the flask runs are unaffected because their feed starts land on
sample times. Declaring the same data's feed exactly as it was generated, and changing nothing else,
puts the hit rate at **0.92** (22 of 24; X 0.96, S 0.88, P 0.92), at the nominal level. Both numbers
are pinned in `tests/twins/test_twins_vessels.py`
(`test_scale_up_check_holds_out_the_latest_vessel`, `test_the_bench_shortfall_is_the_declared_feed_not_the_band`).
The lesson is about the input a caller declares, not about scale: a feed logged on a coarser grid than
it was run on is itself a source of error, and the check reports it as a miss.

Either way this is not evidence about real scale-up in either direction: no real culture, oxygen
limitation or mixing effect has been tested.

### 3.8 Instrument named on a run (`kalos.twins.instruments`)

A run or a proposed run may name the instrument it is made on. This is reference metadata, not a
driver: Kalos sends nothing to any instrument and has tested none of the routes below.

| key | instrument | filed under (Kalos) | software access (catalogue) | evidence on hardware (catalogue) |
|---|---|---|---|---|
| `beckman_coulter_biolector_xt` | Beckman Coulter (m2p-labs) BioLector XT | microbioreactor | vendor remote API | an outcome was measured |
| `sartorius_ambr_15_cell_culture` | Sartorius ambr 15 cell culture | microbioreactor | vendor software only | vendor claim only |
| `getinge_micro_matrix` | Getinge (Applikon) micro-Matrix | microbioreactor | vendor software only | none found |
| `pioreactor_pioreactor_20ml` | Pioreactor 20ml | microbioreactor | open driver | vendor claim only |
| `sartorius_ambr_250_high_throughput` | Sartorius ambr 250 high throughput | bench bioreactor | vendor remote API | an outcome was measured |
| `eppendorf_dasbox_mini_bioreactor_system` | Eppendorf DASbox Mini Bioreactor System | bench bioreactor | vendor remote API | a command was accepted |

- The maker, model, device type, the two catalogue columns and one source link per entry are copied
  unchanged from the OpenRSI Instrument Hall inventory (MIT; `THIRD_PARTY.md` names the commit). They
  are the six entries that inventory types as a bioreactor, out of 775. **Kalos has not checked any
  of these claims.**
- The "filed under" column is Kalos's own judgement; the catalogue does not make it. It is never
  used to fill in a vessel: a run that names an instrument and no vessel stays "not stated", and a
  stated vessel that differs gets a one-sentence note (`instruments.stated[].vessel_notes`).
- **Naming an instrument changes no number** (`tests/twins/test_twins_instruments.py` compares the
  whole response with and without it).
- The response's `instruments.stated` lists only the instruments named in the request, each with
  the runs and proposed runs that named it and a `handoff_note`: either the catalogue lists a route
  another program could call (which Kalos does not use), or only the vendor's software is known and
  the run has to be entered by hand.

## 4. Limitations

- **No hardware validation.** Everything here is synthetic; real rigs bring unmodelled dynamics,
  coloured noise, sensor bias, actuator limits and timing jitter that these studies do not contain.
- **MuJoCo (or any other physics engine) is not integrated.** Only the small ODE models in
  `systems.py` and user-defined `DynamicSystem` subclasses are supported.
- **No neural ODE.** The hybrid model is ridge regression on polynomial features, requires
  full-state observations, and extrapolates poorly outside the training state region.
- **No state estimation.** There is no Kalman filter / EKF; hidden states are never estimated, so
  one-step errors and the hybrid model are refused for partially observed systems.
- **Uncertainty is local and model-conditional.** Laplace intervals assume the optimum was found,
  Gaussian i.i.d. noise and a correct model; at a non-converged `theta_hat` or under model
  discrepancy they are not meaningful, and the measured coverage for the global calibrators at
  these budgets shows exactly that.
- **Design is locally optimal.** Fisher information is evaluated at the current estimate, the
  improvement term is plug-in, and the candidate set is finite.
- **Small problems, one machine.** 2-4 parameters, 2 states, millisecond simulators. Rankings may
  differ for expensive, noisy or non-differentiable simulators; that regime was not measured here.
- Runtimes include Python overhead of `solve_ivp` and are indicative only.
