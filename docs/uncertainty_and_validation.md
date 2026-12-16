# Uncertainty and validation (`kalos.reliability`)

`kalos.reliability` is a torch-free (numpy / scipy / scikit-learn) layer that
measures whether a model's predictions and intervals can be trusted, and says so
in one of four explicit states. It sits on top of the existing trust gates
(`kalos.core.gates`, `kalos.core.conformal`, `kalos.core.splits`), which are
unchanged. It is not yet wired into the analysis pipeline or the API (see
"Not done").

Every number in this document was produced by the command printed next to it,
on **synthetic** data. None of it is wet-lab evidence.

```
.venv/bin/python -m kalos.reliability.experiments      # 137 s on this machine, 3 processes, seeds 0-19 / 0-29
.venv/bin/python examples/reliability_report.py        # a worked example, ~2 s, torch-free
```

Raw results: `benchmarks/results/reliability/*.json` (per-seed rows included);
the tables below are copied from `benchmarks/results/reliability/tables.md`.
Versions: Python 3.12.15, numpy 2.5.1, scipy 1.18.0, scikit-learn 1.9.0,
torch 2.13.0, botorch 0.18.1, gpytorch 1.15.2.

## 1. Which guarantees hold, and which do not

| Claim | Status |
|---|---|
| Split / normalised conformal intervals cover a new point with probability >= 1 - alpha | Holds **marginally** (averaged over calibration sets and test points) **if** calibration and test points are exchangeable. The library cannot check exchangeability; the caller asserts it with `exchangeable=True` and the result is labelled `guarantee="marginal_exchangeable"`. |
| CV+ / jackknife+ | Under exchangeability, >= 1 - 2 alpha (Barber et al. 2021). Recorded as `guaranteed_coverage = 1 - 2*alpha`. |
| Coverage at points proposed by Bayesian optimization (any adaptive or sequential design) | **No guarantee.** Proposals are chosen using the model, so they are not exchangeable with past runs. Default label: `guarantee="none_adaptive_sampling"` with caveat text. Measured in section 5.2: coverage at proposals fell to 0.45 (GP) and 0.70 (conformal) on Hartmann-6 against a nominal 0.90. |
| Conditional coverage (per region of x, per predicted-sd bin) | **No guarantee** from any method here. `conditional_coverage` measures it. |
| GP predictive intervals are calibrated | **Not assumed and not claimed.** They are nominal only if the GP model is correct. Measured in section 5.1: they under-covered in 7 of 9 synthetic settings when fitted on 60 rows. |
| A `reliable` verdict | An empirical statement about held-out predictions on data like the validation data. Not a guarantee. In section 5.3, 7 of 67 `reliable` synthetic campaigns still had a bad outcome on fresh data. |
| Wilson and Fisher-z intervals used by the checks | Assume independent points. Grouped folds and repeated proposals from one fit violate this, which makes the intervals too narrow. The experiment tables use a seed-level bootstrap for that reason. |

## 2. Definitions and formulas (`kalos.reliability.metrics`)

Observations `y_i`, predictive mean `mu_i`, predictive sd `sigma_i` of a **new
measurement** (latent uncertainty plus noise; `Surrogate.posterior(...,
observation_noise=True)`), interval `[l_i, u_i]` at nominal level `1 - alpha`.

| Function | Formula |
|---|---|
| `empirical_coverage` | `(1/n) sum 1[l_i <= y_i <= u_i]` |
| `wilson_interval(k, n)` | `(p + z^2/2n +/- z sqrt(p(1-p)/n + z^2/4n^2)) / (1 + z^2/n)`, `p = k/n` |
| `mean_interval_width` | `(1/n) sum (u_i - l_i)` |
| `interval_score` (Winkler; Gneiting & Raftery 2007) | `(1/n) sum [(u_i - l_i) + (2/alpha)(l_i - y_i)_+ + (2/alpha)(y_i - u_i)_+]`, lower is better |
| `gaussian_nll` | `(1/n) sum [0.5 log(2 pi sigma_i^2) + (y_i - mu_i)^2 / (2 sigma_i^2)]` (nats; depends on the target's units) |
| `gaussian_interval` | `mu_i +/- Phi^-1((1 + c)/2) sigma_i` for coverage `c` |
| `pit_values` | `Phi((y_i - mu_i)/sigma_i)`; uniform iff the Gaussian predictions are calibrated |
| `calibration_curve` | for each level `p`: fraction with `abs(y_i - mu_i)/sigma_i <= Phi^-1((1 + p)/2)`, with a Wilson interval |
| `expected_calibration_error` | `(1/L) sum_p abs(empirical(p) - p)` over `p = 0.1, ..., 0.9` |
| `ece_null_quantile(n)` | the 95th percentile of that ECE for a perfectly calibrated model on `n` points (seeded Monte Carlo, 2000 draws); see Table 4 |
| `sharpness` | `(1/n) sum sigma_i` |
| `conditional_coverage` | coverage and Wilson interval inside quantile bins of a conditioning variable |

All functions raise `ValueError` on length mismatch, non-finite values, `sigma <= 0`
or `l > u`. Nothing is imputed or dropped.

Selective prediction (`kalos.reliability.risk_coverage`): with errors sorted by
decreasing confidence, `risk_k = (1/k) sum_(j<=k) e_(j)` at `coverage_k = k/n`;
`AURC = (1/n) sum_k risk_k`. Ties in confidence are averaged, so the curve does not
depend on input order. An uninformative confidence has expected AURC equal to
the mean error.

## 3. Validation (`kalos.reliability.validation`)

* `grouped_kfold`, `leave_one_group_out`: no group on both sides of a split;
  delegate to and are asserted with `kalos.core.splits`.
* `forward_chaining`: expanding window; every training row is strictly earlier
  than every test row; equal times are never separated; with `groups`, training
  rows whose group is in the test block are dropped.
* `detect_leakage`: row indices or groups on both sides, and test rows whose
  nearest training row is at range-scaled distance 0 (exact) or <= `near_tol`.
* `cross_validate(fit_predict, X, y, splitter)`: any surrogate that returns
  `(mean, std)`. Non-finite or non-positive output raises; an exception from the
  model propagates. There is no fallback model.

## 4. The decision layer (`kalos.reliability.decision`)

`assess_predictions(y_true, mean, std, *, coverage=0.9, n_groups=None,
extrapolation=None, config=None)` and `assess(cv, ...)` return a
`ReliabilityDecision(state, reasons, metrics, actionable_fix)`.

| State | Meaning | Existing gate vocabulary (`gate_status`) |
|---|---|---|
| `refused` | Inputs invalid: length mismatch, NaN/inf, `std <= 0`, non-numeric, constant target, a row or group on both sides of a split. Nothing is judged; `actionable_fix` says what to repair. | `refused` |
| `insufficient_evidence` | Inputs valid, too few points or groups. Checks are still computed and listed with `passed = null`. | `not_judged` |
| `exploratory` | Judged, and at least one check failed. | `failed` |
| `reliable` | Judged, and every judged check passed. | `passed` |

Every check appears in `reasons` as `Reason(code, message, metric, value,
threshold, passed, kind, fix)` whether it passed, failed or was not judged.
`to_dict()` is JSON-safe (non-finite floats become `null`).
`from_promotion_result(PromotionResult)` expresses an existing gate result in the
same vocabulary without re-deciding it: `passed` -> `reliable`, `failed` ->
`exploratory`, `not_measurable` -> `insufficient_evidence`.

### Thresholds (`ReliabilityConfig`) and why

| Field | Default | Rationale |
|---|---|---|
| `min_points` | 20 | Same floor as `GatesConfig.min_ece_n`. Below it the 95th percentile ECE of a perfectly calibrated model is 0.139 or more (Table 4), so calibration cannot be told from noise. |
| `min_groups` | 5 | One group per fold of a 5-fold grouped CV. Applied only when the caller reports `n_groups`. |
| `min_spearman` | 0.20 | Equal to `GatesConfig.min_spearman`. |
| `require_spearman_ci_above_zero` | True | The Fisher-z lower bound `tanh(atanh(r) - z sqrt(1.06/(n-3)))` must exceed 0, so a 0.25 from 20 points does not pass on its own. |
| `coverage_confidence` | 0.95 | Level of the Wilson interval on empirical coverage. |
| `coverage_tolerance` | 0.03 | Coverage passes when the nominal level lies inside the Wilson interval widened by this margin. Without it, large n would fail a deviation of half a point. |
| `flag_overcoverage` | True | A "90%" band that covers 100% is not a 90% band; it overstates uncertainty. Set False to accept conservative intervals. |
| `max_ece` | 0.10 | The threshold applied is `max(max_ece, ece_null_quantile(n))`, so a calibrated model is not failed by sampling noise at small n. |
| `max_extrapolation_fraction` | 0.20 | Measured false-alarm level of the flag on i.i.d. points is about 6% on average (section 6), so 20% is well above noise. |
| `max_shift_auc` | 0.75 | Domain-classifier AUC; 0.5 means the new inputs are indistinguishable from training inputs. |
| `max_outlier_fraction` | 0.10 | Share of held-out points with robust `abs(z) > 3.5`. |

These defaults were set from the reasoning above and from the synthetic
experiments in this document. **They have not been tuned or validated on real
campaign data.**

## 5. Measured results (synthetic)

### 5.1 GP intervals vs conformal intervals on i.i.d. points

Design: Branin (2-D), Hartmann-6, Friedman-1 (10-D, 5 active); noise models:
homoscedastic (sd 0.1 S, S = sd of the function over the box), heteroscedastic
(sd from 0.02 S to 0.32 S, growing with the response), and homoscedastic plus a
N(0, S^2) shock on a random 5% of rows. 60 training rows, 40 calibration rows,
500 test rows, all i.i.d. uniform, 20 seeds. `gp_train60`, `split_conformal` and
`normalized_conformal` share one GP (`kalos.core.surrogate.Surrogate`) fitted on
the 60 rows; `gp_all100` and `cv_plus_5fold` use all 100 rows. Widths and
interval scores are divided by the sd of the test targets. CIs are a bootstrap
over seeds (the 500 test points of one seed share a model, so a pooled binomial
interval would be too narrow). No GP fit failed (0 of 180 runs).

### Table 1. 90% intervals on i.i.d. test points (synthetic)

| function | noise | method | seeds | coverage | seed-bootstrap 95% CI | 0.90 in CI | min seed | width / sd(y) | interval score / sd(y) | NLL | ECE |
|---|---|---|---|---|---|---|---|---|---|---|---|
| branin | homoscedastic | gp_train60 | 20 | 0.891 | [0.878, 0.902] | yes | 0.832 | 0.453 | 0.651 | 3.398 | 0.027 |
| branin | homoscedastic | gp_all100 | 20 | 0.890 | [0.873, 0.903] | yes | 0.770 | 0.394 | 0.536 | 3.267 | 0.025 |
| branin | homoscedastic | split_conformal | 20 | 0.933 | [0.919, 0.947] | NO | 0.848 | 0.568 | 0.762 | n/a | n/a |
| branin | homoscedastic | normalized_conformal | 20 | 0.925 | [0.911, 0.938] | NO | 0.870 | 0.517 | 0.656 | n/a | n/a |
| branin | homoscedastic | cv_plus_5fold | 20 | 0.931 | [0.912, 0.947] | NO | 0.810 | 0.473 | 0.590 | n/a | n/a |
| branin | heteroscedastic | gp_train60 | 20 | 0.858 | [0.840, 0.878] | NO | 0.788 | 0.997 | 1.486 | 4.325 | 0.053 |
| branin | heteroscedastic | gp_all100 | 20 | 0.871 | [0.853, 0.887] | NO | 0.770 | 0.942 | 1.367 | 4.237 | 0.035 |
| branin | heteroscedastic | split_conformal | 20 | 0.897 | [0.877, 0.915] | yes | 0.778 | 1.131 | 1.529 | n/a | n/a |
| branin | heteroscedastic | normalized_conformal | 20 | 0.895 | [0.877, 0.912] | yes | 0.806 | 1.106 | 1.459 | n/a | n/a |
| branin | heteroscedastic | cv_plus_5fold | 20 | 0.908 | [0.890, 0.926] | yes | 0.804 | 1.084 | 1.411 | n/a | n/a |
| branin | outliers_5pct | gp_train60 | 20 | 0.909 | [0.890, 0.928] | yes | 0.830 | 0.845 | 1.610 | 4.449 | 0.099 |
| branin | outliers_5pct | gp_all100 | 20 | 0.930 | [0.915, 0.943] | NO | 0.816 | 0.830 | 1.430 | 4.259 | 0.128 |
| branin | outliers_5pct | split_conformal | 20 | 0.909 | [0.896, 0.921] | yes | 0.848 | 0.897 | 1.664 | n/a | n/a |
| branin | outliers_5pct | normalized_conformal | 20 | 0.904 | [0.890, 0.918] | yes | 0.836 | 0.845 | 1.572 | n/a | n/a |
| branin | outliers_5pct | cv_plus_5fold | 20 | 0.924 | [0.910, 0.936] | NO | 0.848 | 0.813 | 1.448 | n/a | n/a |
| hartmann6 | homoscedastic | gp_train60 | 20 | 0.859 | [0.832, 0.884] | NO | 0.740 | 1.967 | 4.081 | 0.702 | 0.093 |
| hartmann6 | homoscedastic | gp_all100 | 20 | 0.882 | [0.860, 0.902] | yes | 0.778 | 1.784 | 3.218 | 0.210 | 0.101 |
| hartmann6 | homoscedastic | split_conformal | 20 | 0.901 | [0.876, 0.925] | yes | 0.786 | 2.561 | 4.095 | n/a | n/a |
| hartmann6 | homoscedastic | normalized_conformal | 20 | 0.898 | [0.875, 0.921] | yes | 0.778 | 2.541 | 4.094 | n/a | n/a |
| hartmann6 | homoscedastic | cv_plus_5fold | 20 | 0.943 | [0.931, 0.955] | NO | 0.872 | 2.298 | 3.225 | n/a | n/a |
| hartmann6 | heteroscedastic | gp_train60 | 20 | 0.854 | [0.832, 0.875] | NO | 0.740 | 1.970 | 4.027 | 0.529 | 0.083 |
| hartmann6 | heteroscedastic | gp_all100 | 20 | 0.886 | [0.866, 0.903] | yes | 0.750 | 1.802 | 3.164 | 0.122 | 0.113 |
| hartmann6 | heteroscedastic | split_conformal | 20 | 0.904 | [0.876, 0.930] | yes | 0.738 | 2.626 | 4.078 | n/a | n/a |
| hartmann6 | heteroscedastic | normalized_conformal | 20 | 0.899 | [0.869, 0.924] | yes | 0.738 | 2.792 | 4.255 | n/a | n/a |
| hartmann6 | heteroscedastic | cv_plus_5fold | 20 | 0.945 | [0.938, 0.952] | NO | 0.914 | 2.196 | 2.997 | n/a | n/a |
| hartmann6 | outliers_5pct | gp_train60 | 20 | 0.833 | [0.805, 0.862] | NO | 0.702 | 1.972 | 4.391 | 0.709 | 0.075 |
| hartmann6 | outliers_5pct | gp_all100 | 20 | 0.857 | [0.839, 0.875] | NO | 0.784 | 1.875 | 3.670 | 0.339 | 0.065 |
| hartmann6 | outliers_5pct | split_conformal | 20 | 0.918 | [0.901, 0.936] | NO | 0.844 | 3.011 | 4.290 | n/a | n/a |
| hartmann6 | outliers_5pct | normalized_conformal | 20 | 0.914 | [0.892, 0.936] | yes | 0.776 | 3.119 | 4.444 | n/a | n/a |
| hartmann6 | outliers_5pct | cv_plus_5fold | 20 | 0.933 | [0.916, 0.950] | NO | 0.874 | 2.554 | 3.555 | n/a | n/a |
| friedman1 | homoscedastic | gp_train60 | 20 | 0.852 | [0.822, 0.877] | NO | 0.684 | 0.689 | 1.066 | 1.569 | 0.051 |
| friedman1 | homoscedastic | gp_all100 | 20 | 0.872 | [0.852, 0.890] | NO | 0.786 | 0.515 | 0.724 | 1.219 | 0.038 |
| friedman1 | homoscedastic | split_conformal | 20 | 0.900 | [0.886, 0.913] | yes | 0.810 | 0.841 | 1.172 | n/a | n/a |
| friedman1 | homoscedastic | normalized_conformal | 20 | 0.895 | [0.870, 0.918] | yes | 0.772 | 0.793 | 1.037 | n/a | n/a |
| friedman1 | homoscedastic | cv_plus_5fold | 20 | 0.935 | [0.917, 0.950] | NO | 0.834 | 0.720 | 0.873 | n/a | n/a |
| friedman1 | heteroscedastic | gp_train60 | 20 | 0.798 | [0.764, 0.828] | NO | 0.602 | 0.854 | 1.595 | 2.037 | 0.082 |
| friedman1 | heteroscedastic | gp_all100 | 20 | 0.833 | [0.811, 0.854] | NO | 0.744 | 0.724 | 1.204 | 1.733 | 0.052 |
| friedman1 | heteroscedastic | split_conformal | 20 | 0.896 | [0.867, 0.921] | yes | 0.748 | 1.182 | 1.616 | n/a | n/a |
| friedman1 | heteroscedastic | normalized_conformal | 20 | 0.884 | [0.855, 0.910] | yes | 0.702 | 1.099 | 1.492 | n/a | n/a |
| friedman1 | heteroscedastic | cv_plus_5fold | 20 | 0.938 | [0.928, 0.948] | NO | 0.900 | 1.047 | 1.251 | n/a | n/a |
| friedman1 | outliers_5pct | gp_train60 | 20 | 0.843 | [0.813, 0.871] | NO | 0.680 | 1.142 | 2.152 | 2.372 | 0.057 |
| friedman1 | outliers_5pct | gp_all100 | 20 | 0.895 | [0.869, 0.918] | yes | 0.742 | 0.965 | 1.671 | 2.082 | 0.073 |
| friedman1 | outliers_5pct | split_conformal | 20 | 0.892 | [0.873, 0.911] | yes | 0.820 | 1.432 | 2.207 | n/a | n/a |
| friedman1 | outliers_5pct | normalized_conformal | 20 | 0.889 | [0.864, 0.913] | yes | 0.788 | 1.392 | 2.117 | n/a | n/a |
| friedman1 | outliers_5pct | cv_plus_5fold | 20 | 0.946 | [0.937, 0.954] | NO | 0.894 | 1.325 | 1.757 | n/a | n/a |

Reading it, per method over the nine settings:

| method | mean coverage | range | settings with 0.90 inside the CI | CI entirely below 0.90 | CI entirely above 0.90 | mean width / sd(y) | mean interval score / sd(y) |
|---|---|---|---|---|---|---|---|
| gp_train60 | 0.855 | 0.798 - 0.909 | 2 / 9 | 7 | 0 | 1.210 | 2.340 |
| gp_all100 | 0.880 | 0.833 - 0.930 | 4 / 9 | 4 | 1 | 1.092 | 1.887 |
| split_conformal | 0.906 | 0.892 - 0.933 | 7 / 9 | 0 | 2 | 1.583 | 2.379 |
| normalized_conformal | 0.900 | 0.884 - 0.925 | 8 / 9 | 0 | 1 | 1.578 | 2.347 |
| cv_plus_5fold | 0.934 | 0.908 - 0.946 | 1 / 9 | 0 | 8 | 1.390 | 1.901 |

(Computed from the `summary` list of `gp_vs_conformal_iid.json`.)

* The GP's own 90% interval **under-covers** on these functions: 0.855 on
  average with 60 rows, and its CI lies entirely below 0.90 in 7 of 9 settings.
  The worst is Friedman-1 with heteroscedastic noise (0.798; one seed at 0.602).
  More data helps (0.880 with 100 rows) but does not remove it.
* Split and normalised conformal bring coverage to 0.90 - 0.91, and never
  significantly below. The price: 40 rows withheld from the fit and intervals
  about 30% wider than `gp_train60` (1.58 vs 1.21). Their interval score is no
  better than the GP's (2.38 and 2.35 vs 2.34): they buy validity, not sharpness.
* Normalised conformal is narrower than split conformal in 7 of 9 settings and
  wider in 2 (Hartmann-6 with heteroscedastic noise and with outliers). It is
  not a uniform improvement.
* CV+ uses all 100 rows and has the best interval score among the conformal
  methods (1.901, level with `gp_all100` at 1.887), but it **over-covers**
  (0.934; CI above 0.90 in 8 of 9 settings). Its guarantee is only 1 - 2 alpha = 0.80.
* Two split-conformal rows and one normalised row have a CI entirely above 0.90
  (for example Branin homoscedastic, 0.933). With 40 calibration rows the
  expected coverage is `ceil(41 * 0.9)/41 = 0.902`, and 45 intervals are being
  read at once, so a few exclusions are expected; this was not investigated
  further here.

### 5.2 Coverage under adaptive sampling

Design: 20 i.i.d. initial runs, then 8 rounds of `kalos.core.optimize.propose_batch`
(qLogNEI, q = 2, maximize), homoscedastic noise (sd 0.1 S), 20 seeds. Each round
the model issues its 90% interval at the 2 proposals **before** they are
measured, and at 100 fresh i.i.d. points. "gp" is the GP predictive interval;
"cv_normalized_conformal" scales the GP sd by the conformal quantile of 4-fold
out-of-fold scores of the data collected so far. The 16 proposals of one seed
are correlated, so CIs are a bootstrap over seeds. No run failed (0 of 40).

### Table 2. 90% interval coverage at BO proposals vs i.i.d. points (synthetic)

| function | method | seeds | proposals | coverage at proposals | seed-bootstrap 95% CI | coverage at i.i.d. | seed-bootstrap 95% CI | gap (i.i.d. - proposals) | gap 95% CI |
|---|---|---|---|---|---|---|---|---|---|
| branin | gp | 20 | 320 | 0.847 | [0.812, 0.881] | 0.811 | [0.778, 0.839] | -0.036 | [-0.082, 0.008] |
| branin | cv_normalized_conformal | 20 | 320 | 0.947 | [0.925, 0.966] | 0.941 | [0.919, 0.959] | -0.006 | [-0.020, 0.009] |
| hartmann6 | gp | 20 | 320 | 0.450 | [0.403, 0.494] | 0.852 | [0.833, 0.870] | 0.402 | [0.358, 0.446] |
| hartmann6 | cv_normalized_conformal | 20 | 320 | 0.697 | [0.650, 0.741] | 0.961 | [0.950, 0.970] | 0.264 | [0.223, 0.310] |

* **Hartmann-6: the interval fails where it is used.** The same model that
  covers 0.852 of i.i.d. points covers 0.450 of its own proposals, a gap of
  0.402 (95% CI 0.358 - 0.446). The conformal band, which over-covers i.i.d.
  points (0.961), covers 0.697 of proposals: better than the GP, still far
  below 0.90.
* **Branin: no gap detected.** Coverage at proposals (0.847) is not lower than
  at i.i.d. points (0.811); the gap CI includes 0. The GP interval is below
  nominal in both places here.
* The lesson is not "conformal fixes it". Selection breaks exchangeability and
  no method in this package restores a guarantee at proposals. This is why
  every conformal result defaults to `guarantee="none_adaptive_sampling"`.
  `kalos/bench/coverage_at_proposals.py` measures the same question for the
  production analysis path.

### 5.3 The decision layer on synthetic campaigns: risk and coverage

Design: 6 kinds x 30 seeds = 180 campaigns in 4-D, surrogate = scikit-learn GP
(a second surrogate, to exercise the model-agnostic interface). `well_behaved`
(n = 60, noise 0.1 S), `high_noise` (noise 1.0 S), `pure_noise` (target
independent of the inputs), `tiny_n` (n = 8), `shifted_test` (training in
[0, 0.6]^4, used on [0.6, 1]^4), `outliers_overconfident` (15% of rows with a
2 S shock). Each campaign is judged by `assess` on 5-fold CV plus
`extrapolation_score`, `distribution_shift` and `outlier_report` for the 200
points it will be used on. Then the model is scored on those 200 fresh points.
A **bad outcome** is defined as what a `reliable` verdict promises not holding
on the fresh data: test 90% coverage < 0.8, or test Spearman < 0.2. Test nRMSE
(RMSE / sd of test targets) is reported as a second, continuous error.

### Table 3a. Decision-layer verdicts by synthetic campaign kind

| kind | campaigns | reliable | exploratory | insufficient_evidence | refused | bad-outcome rate | test nRMSE | test 90% coverage |
|---|---|---|---|---|---|---|---|---|
| well_behaved | 30 | 24 | 6 | 0 | 0 | 0.133 | 0.172 | 0.879 |
| high_noise | 30 | 21 | 9 | 0 | 0 | 0.167 | 0.865 | 0.852 |
| pure_noise | 30 | 0 | 30 | 0 | 0 | 1.000 | 1.063 | 0.842 |
| tiny_n | 30 | 0 | 0 | 30 | 0 | 0.900 | 0.867 | 0.561 |
| shifted_test | 30 | 0 | 30 | 0 | 0 | 0.767 | 2.775 | 0.640 |
| outliers_overconfident | 30 | 22 | 8 | 0 | 0 | 0.033 | 0.760 | 0.906 |

### Table 3b. Outcome on fresh test data by verdict

| verdict | campaigns | bad-outcome rate | Wilson 95% CI | test nRMSE | test 90% coverage |
|---|---|---|---|---|---|
| reliable | 67 | 0.104 | [0.052, 0.200] | 0.575 | 0.880 |
| exploratory | 83 | 0.675 | [0.568, 0.766] | 1.572 | 0.779 |
| insufficient_evidence | 30 | 0.900 | [0.744, 0.965] | 0.867 | 0.561 |
| refused | 0 | n/a | n/a | n/a | n/a |

### Table 3c. Abstention accounting (answer only `reliable`)

| error | coverage (answered) | risk answered | risk abstained | risk always-answer | random abstention 5th-95th pct | p(random as good) | AURC | AURC random | AURC oracle |
|---|---|---|---|---|---|---|---|---|---|
| bad_outcome | 0.372 | 0.104 | 0.735 | 0.500 | [0.418, 0.582] | 0.000 | 0.234 | 0.500 | 0.155 |
| test_nrmse | 0.372 | 0.575 | 1.385 | 1.083 | [0.946, 1.223] | 0.000 | 0.791 | 1.083 | 0.529 |

With "answer `reliable` or `exploratory`, abstain only on `insufficient_evidence`":
coverage 0.833, risk answered 0.420, risk abstained 0.900, always-answer 0.500
(`abstention_answer_reliable_or_exploratory` in `decision_risk_coverage.json`).

* Among `reliable` verdicts the bad-outcome rate is 0.104 (7 of 67; Wilson 95%
  0.052 - 0.200) against 0.500 if every campaign were answered. Abstaining on
  the same number of campaigns at random would leave 0.418 - 0.582 (5th - 95th
  percentile), so the gain is not an artefact of refusing.
* **The cost of abstaining:** only 37% of campaigns get a `reliable` verdict.
  6 of 30 `well_behaved` campaigns were marked `exploratory` (4 on ECE, 2 on
  under-coverage, 2 on extrapolation; some on more than one).
* The layer ranks campaigns better than chance but well short of an oracle:
  AURC 0.234 against 0.500 (random) and 0.155 (oracle) for bad outcomes.
* `reliable` does not mean accurate. 21 of 30 `high_noise` campaigns are
  `reliable` with a test nRMSE near 0.87: the model ranks runs and its wide
  intervals are honest, but it predicts little. Read `rmse` and
  `mean_interval_width` in `metrics` before acting on a verdict.
* The `outliers_overconfident` kind did not behave as intended: its bad-outcome
  rate was 0.033, because the fitted noise term absorbed the outliers and the
  intervals stayed honest (test coverage 0.906). It is therefore not evidence
  that the layer detects overconfidence; the unit tests cover that case
  (`tests/reliability/test_reliability_decision.py`).
* No campaign here is `refused`; that state is exercised only by the unit tests.
* During development the first run of this experiment passed no design box to
  `extrapolation_score`, which then used the training min/max box and flagged 8
  of 30 `well_behaved` campaigns. The experiment was corrected to pass the
  declared box (as a real campaign would) before the run reported here, and the
  bad-outcome definition was changed from an nRMSE cut to the coverage /
  Spearman definition above after a 4-seed trial. Neither `ReliabilityConfig`
  default was changed in response to results.

### Table 4. ECE of a perfectly calibrated Gaussian model: 95th percentile by n

| n | 20 | 30 | 50 | 100 | 200 | 500 | 1000 |
|---|---|---|---|---|---|---|---|
| ECE q95 | 0.139 | 0.115 | 0.091 | 0.063 | 0.044 | 0.028 | 0.020 |

## 6. Diagnostics (`kalos.reliability.diagnostics`)

| Function | What it reports |
|---|---|
| `outlier_report` | robust z-scores `(z - median)/(1.4826 MAD)` of standardized residuals; flags `abs(r) > 3.5`; unavailable when MAD = 0 |
| `residual_analysis` | bias (mean residual, t-ratio), heteroscedasticity (Spearman of `abs(resid)` vs prediction and vs sd), normality (Shapiro-Wilk, sd of z) |
| `replicate_summary` | pooled pure-error variance `sum (n_g - 1) s_g^2 / sum (n_g - 1)` from exact-duplicate rows; unavailable without replicates |
| `distribution_shift` | per-feature two-sample KS with Bonferroni, and the cross-validated AUC of a random-forest domain classifier (duplicate rows collapsed first) |
| `extrapolation_score` | out-of-box, nearest-neighbour distance relative to the training rows' own 95th-percentile NN distance, Mahalanobis distance against the training rows' 99th percentile |
| `model_disagreement` | between-model sd of means against the models' own sds |

False-alarm level of `extrapolation_score` on i.i.d. uniform query points with
the true design box (200 seeds each, 200 query points): mean flagged fraction
0.067 (n = 30, d = 3), 0.068 (n = 60, d = 4), 0.061 (n = 60, d = 2), 0.053
(n = 200, d = 3); the fraction exceeded 0.20 in 2%, 1.5%, 1% and 0% of seeds.
Reproduce:

```
.venv/bin/python -c "
import numpy as np
from kalos.reliability.diagnostics import extrapolation_score
for n, d in [(30, 3), (60, 4), (60, 2), (200, 3)]:
    fr = []
    for s in range(200):
        rng = np.random.default_rng(s); X = rng.random((n, d)); Q = rng.random((200, d))
        fr.append(extrapolation_score(X, Q, bounds=[[0] * d, [1] * d])['fraction_flagged'])
    fr = np.array(fr); print(n, d, fr.mean().round(3), (fr > 0.2).mean())
"
```

Without a declared box the training min/max box is used, and an i.i.d. point
falls outside it with probability about `1 - (1 - 2/(n + 1))^d`. Pass the design
box.

## 7. Unmet targets and limits

* **No valid interval at adaptively chosen points.** The measured coverage at
  BO proposals on Hartmann-6 is 0.45 (GP) and 0.70 (conformal) for a nominal
  0.90. Nothing here fixes that; it is only labelled and measured.
* **GP intervals under-cover on i.i.d. points** in most synthetic settings
  (mean 0.855 at 60 rows). Conformal calibration restores marginal coverage at
  the cost of held-out rows and width.
* **CV+ over-covers** (0.934) in these settings.
* **The decision layer is conservative and imperfect:** 37% of synthetic
  campaigns reach `reliable`; 10% of those are still bad; AURC is 0.234 against
  an oracle's 0.155.
* **All evidence is synthetic**, in at most 10 dimensions, with continuous
  inputs. No real campaign data, no categorical inputs, no multi-output targets.
* **Thresholds are untuned on real data.**
* Intervals on coverage (Wilson) and rank skill (Fisher-z) assume independent
  points.
* `distribution_shift` and `extrapolation_score` lose power as dimension grows
  relative to n; this was not measured beyond the settings above.

## 8. Not done

* Not wired into `kalos.analysis`, the API or any response schema; no flag in
  `kalos/config/settings.py`. Existing behaviour is unchanged.
* No conformal method designed for adaptive data (weighted / covariate-shift
  conformal, online adaptive conformal inference).
* No conformalized quantile regression; no multi-output or classification
  variants.
* `forward_chaining` has no gap/embargo option.
* The experiments do not cover the production analysis path
  (`kalos.analysis.run`); `kalos/bench/coverage_at_proposals.py` does.

## 9. Tests

```
KALOS_NO_PAID_CALLS=1 KALOS_STATE_DIR=$(mktemp -d) KALOS_TORCH_THREADS=1 \
  .venv/bin/python -m pytest tests/reliability tests/contract/test_import_layers.py -q -p no:cacheprovider
```
