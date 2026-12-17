# Surrogate models (`kalos.surrogates`)

One interface over several regression surrogates, numpy in and numpy out, with no
bioprocess assumptions. The package sits in the `core` import layer and loads torch,
BoTorch and scikit-learn only when a model is first used.

```python
from kalos.surrogates import get_surrogate, select_surrogate, load_surrogate

model = get_surrogate("gp").fit(X, y, bounds=bounds)        # bounds: (2, d) = [lower, upper]
mean, std = model.predict(X_new)                            # std = predictive (noise included)
pred = model.posterior(X_new, coverage=0.9)                 # Prediction(mean, std, lower, upper, ...)
draws = model.sample(X_new, n_samples=64, seed=0)           # (64, n) latent-function draws
scores = model.evaluate(X_test, y_test)                     # rmse, mae, spearman, nlpd, coverage, ...
clone = load_surrogate(model.serialize())                   # JSON-safe round trip

report = select_surrogate(X, y, bounds=bounds, seed=0)      # grouped-CV model choice
report.chosen, report.table, report.reasons
```

## Interface

`SurrogateModel` (`kalos/surrogates/base.py`):

| method | contract |
|---|---|
| `fit(X, y, *, bounds=None, noise=None, cat_dims=None)` | `X` is `(n, d)`, `y` is `(n,)`. NaN/inf anywhere raises `InvalidInputError` naming the first bad cell; nothing is imputed. `bounds` is the design box used for input scaling; if omitted the training envelope is used and `fit_info["bounds_source"] == "data_envelope"`. `noise` is a known noise **variance** (scalar or per row). `cat_dims` lists integer-coded categorical columns. |
| `predict(X) -> (mean, std)` | `std` is the predictive standard deviation for a new measurement (latent uncertainty plus noise) for models with a noise model. GP and linear models also expose `latent(X)` for the noise-free function. |
| `posterior(X, coverage=0.9) -> Prediction` | Adds `mean ± z·std` with `z = Φ⁻¹((1+coverage)/2)`, the model's `uncertainty_kind`, and a caveat string. The level is nominal. |
| `sample(X, n_samples, seed) -> (n_samples, n)` | Joint draws of the latent function (no observation noise), deterministic in `seed`, no global RNG. |
| `update(X_new, y_new)` | Refit from scratch on the pooled data. Every model declares `update_kind = "refit"`; there is no incremental update. |
| `evaluate(X, y) -> dict` | `rmse`, `mae`, `spearman` (`None` if undefined), Gaussian `nlpd`, `coverage` at 0.9 with `coverage_error`, `interval_width`, Gneiting–Raftery `interval_score`. |
| `serialize() -> dict` / `load(payload)` | JSON-safe: training data, config, fitted hyperparameters where the model has them, and a prediction fingerprint. `load` raises `SerializationError` if the rebuilt model does not reproduce the fingerprint. Tests check agreement to 1e-8. |

Class attributes declare capabilities: `supports_categorical`, `supports_known_noise`,
`supports_sampling`, `uncertainty_kind`. Asking a model for something it does not
support raises `CapabilityError` (a `NotImplementedError`); it never returns a stand-in.
Numerical failure raises `SurrogateFitError`.

No interval in this package is calibrated by construction. `evaluate` and
`select_surrogate` report measured coverage on held-out data; that number, not the
nominal level, is the evidence.

For [campaign evaluation](python_api.md#campaign), `Campaign.evaluate()` refits
the recommendation strategy's GP in each grouped fold. Inspect
`report.cv["kernel_class"]` and `report.cv["restarts"]` for the covariance
class and number of hyperparameter starts. A model-free design has a separate
diagnostic GP.

## Models

| registry name | class | uncertainty | categorical | known noise | sampling |
|---|---|---|---|---|---|
| `gp` | `GPSurrogate` | posterior | yes | yes | yes |
| `kernel_gp`, `gp_matern52`, `gp_matern32`, `gp_rbf`, `gp_rq`, `gp_additive`, `gp_warped` | `KernelGP` | posterior | no | yes | yes |
| `heteroscedastic_gp` | `HeteroscedasticGP` | posterior (plug-in noise) | no | no | yes |
| `bayesian_linear`, `bayesian_quadratic` | `BayesianLinearSurrogate` | posterior | no | no | yes |
| `random_forest` | `RandomForestSurrogate` | ensemble spread | integer codes | no | no |
| `extra_trees` | `ExtraTreesSurrogate` | ensemble spread | integer codes | no | no |
| `gradient_boosting` | `GradientBoostingSurrogate` | ensemble spread | integer codes | no | no |

**`GPSurrogate`** wraps `kalos.core.surrogate.Surrogate`, the production path, without
modifying it. Continuous inputs use BoTorch 0.18's `SingleTaskGP` defaults: ARD RBF
kernel, lengthscale prior `LogNormal(√2 + log(d)/2, √3)`, no output scale, noise prior
`LogNormal(-4, 1)` with a 1e-4 floor (standardized units), inputs normalized to
`bounds`, target standardized. With `cat_dims` it is a `MixedSingleTaskGP`. With known
`noise`, BoTorch adds the *mean* training noise at new points. `load` refits through
the production path to rebuild the module structure and then overwrites every
parameter with the stored values, so loading costs one fit.

**`KernelGP`** is a `SingleTaskGP` with `kernel` in `matern52 | matern32 | rbf | rq |
additive`, ARD on, the same dimension-scaled LogNormal lengthscale prior (lower bound
0.025), float64, and the core jitter ladder (1e-8, 1e-6, 1e-4) on fit and on prediction.
`additive` is `Σ_j s_j·Matérn52(x_j)` and cannot represent interactions. `warp=True`
adds a learned Kumaraswamy warp per input; a warped model refuses to predict outside
`bounds`. Hyperparameters are MAP point estimates, so intervals ignore hyperparameter
uncertainty.

**`HeteroscedasticGP`** is a two-stage plug-in: a GP on the mean, a second GP on
`log(r²) + 1.2704` of its closed-form leave-one-out residuals, then a refit with that
per-point noise. The noise model's own uncertainty is ignored, one squared residual is a
very noisy variance estimate, and a constant target is refused.

**`BayesianLinearSurrogate`** is conjugate Bayesian linear regression (scikit-learn
`BayesianRidge`, evidence-maximised precisions) on unit-box-scaled inputs, optionally
with all squares and pairwise products. Predictive variance is closed form,
`φᵀSφ + 1/α`. It cannot follow any shape outside its basis.

**Tree ensembles** report the standard deviation across members. This is a
disagreement heuristic, declared `ensemble_spread`: it has no noise term and collapses
to zero where members agree. `ExtraTreesSurrogate` has exactly zero spread at training
inputs. `GradientBoostingSurrogate` is 8 seeded, row-subsampled boosted models. `load`
refits deterministically (fixed seed, one thread) and verifies the fingerprint.

**Not implemented** (named in `registry.NOT_IMPLEMENTED`; `get_surrogate` refuses them):
multi-task GP, sparse variational GP, deep ensembles. Quantile gradient boosting was not
used because it yields quantiles rather than a mean and spread.

## Model selection

`select_surrogate(X, y, *, candidates=None, groups=None, bounds=None, cat_dims=None,
n_splits=5, seed=0, nested=False) -> SelectionReport`

Folds come from `kalos.core.splits.make_splits` (shuffled, seeded `GroupKFold`, with its
leakage assertion). Default groups are duplicate-row hashes, so replicates of one input
never straddle a fold. Each candidate is scored on pooled out-of-fold predictions. The
ranking rule, also returned verbatim in `report.rule`:

1. Candidates with `uncertainty_kind == "posterior"` are *distributional*; ensemble-spread
   models are *point* candidates.
2. Coverage guard-rail: a distributional candidate passes when
   `|coverage − 0.9| ≤ max(0.10, 2·sqrt(0.09/n))`.
3. Among passing distributional candidates (all of them, flagged, if none pass) the best
   has the lowest NLPD. Candidates within one standard error of the best NLPD are tied;
   ties go to the lowest declared complexity (linear < quadratic < GP), then NLPD.
4. Point candidates rank after every distributional one, by RMSE, and are chosen only if
   no distributional candidate was scored. A point model with RMSE more than 10% below
   the chosen model's is reported (`point_model_has_lower_rmse`), not acted on.
5. Unsupported or failed candidates stay in the table, unranked, with the reason.

Fewer than 3 distinct groups, or a training fold under 4 rows, returns
`status="insufficient_data"` with no choice. `nested=True` reruns the selection inside
each outer training fold and reports the outer-fold error of the whole pipeline plus
`optimism` (nested minus the winner's plain CV score).

Known weakness, visible below: the one-standard-error tie-break favours the linear model
whenever CV cannot separate it from a GP, which on small noiseless designs costs test
NLPD.

## Evidence (synthetic functions)

<!-- generated by kalos.surrogates.compare; do not edit by hand -->
Synthetic functions only. 10 seeds; test metrics on 500 fresh points per seed (mean ± sd over seeds). Coverage is the measured fraction of test points inside the nominal 90% interval. `chosen` = how many seeds `select_surrogate` picked the model; `oracle` = how many seeds it had the lowest test NLPD among models with a predictive distribution.

Reproduce: `KALOS_TORCH_THREADS=1 .venv/bin/python -m kalos.surrogates.compare --seeds 10 --workers 3`

### branin — Branin, d=2, n=20, noiseless

| model | kind | test RMSE | test NLPD | coverage@0.9 | width | CV NLPD | fit+predict s | chosen | oracle |
|---|---|---|---|---|---|---|---|---|---|
| gp | posterior | 17.240 ± 5.646 | 3.74 ± 0.26 | 0.89 ± 0.05 | 33.439 | 4.43 | 0.04 | 5 | 4 |
| gp_matern52 | posterior | 19.128 ± 6.152 | 3.88 ± 0.16 | 0.91 ± 0.04 | 41.930 | 4.36 | 0.04 | 1 | 1 |
| gp_matern32 | posterior | 20.749 ± 6.404 | 4.04 ± 0.14 | 0.92 ± 0.04 | 49.885 | 4.46 | 0.03 | 0 | 0 |
| gp_rq | posterior | 17.276 ± 5.750 | 3.74 ± 0.25 | 0.89 ± 0.05 | 33.472 | 4.41 | 0.09 | 1 | 2 |
| gp_additive | posterior | 56.658 ± 4.654 | 6.58 ± 1.52 | 0.76 ± 0.08 | 119.088 | 7.83 | 0.07 | 0 | 0 |
| gp_warped | posterior | 19.748 ± 8.211 | 4.33 ± 0.90 | 0.88 ± 0.08 | 32.810 | 4.90 | 0.13 | 2 | 3 |
| heteroscedastic_gp | posterior | 31.607 ± 5.134 | 4.40 ± 0.19 | 0.91 ± 0.05 | 78.326 | 4.96 | 0.08 | 0 | 0 |
| bayesian_linear | posterior | 52.903 ± 2.683 | 5.52 ± 0.26 | 0.86 ± 0.06 | 143.560 | 5.62 | 0.00 | 0 | 0 |
| bayesian_quadratic | posterior | 45.325 ± 9.340 | 5.26 ± 0.26 | 0.86 ± 0.05 | 115.529 | 5.49 | 0.00 | 1 | 0 |
| random_forest | ensemble_spread | 40.754 ± 6.178 | 6.35 ± 3.35 | 0.86 ± 0.07 | 104.597 | 7.48 | 0.09 | 0 | 0 |
| extra_trees | ensemble_spread | 28.744 ± 6.385 | 1.89e+13 ± 5.95e+13 | 0.91 ± 0.05 | 97.039 | 2.90e+13 | 0.06 | 0 | 0 |
| gradient_boosting | ensemble_spread | 39.420 ± 5.660 | 91.72 ± 40.55 | 0.23 ± 0.07 | 14.676 | 226.66 | 0.14 | 0 | 0 |

Chosen model's test NLPD minus the oracle's: mean 0.278, max 1.596 nats.

### hartmann6 — Hartmann-6, d=6, n=60, noiseless

| model | kind | test RMSE | test NLPD | coverage@0.9 | width | CV NLPD | fit+predict s | chosen | oracle |
|---|---|---|---|---|---|---|---|---|---|
| gp | posterior | 0.314 ± 0.043 | 0.43 ± 0.32 | 0.85 ± 0.05 | 0.764 | 1.16 | 0.06 | 0 | 3 |
| gp_matern52 | posterior | 0.318 ± 0.045 | 0.38 ± 0.22 | 0.87 ± 0.04 | 0.803 | 0.88 | 0.07 | 0 | 1 |
| gp_matern32 | posterior | 0.316 ± 0.047 | 0.35 ± 0.20 | 0.88 ± 0.04 | 0.825 | 0.80 | 0.07 | 0 | 3 |
| gp_rq | posterior | 0.317 ± 0.043 | 0.45 ± 0.31 | 0.85 ± 0.05 | 0.761 | 1.18 | 0.25 | 0 | 0 |
| gp_additive | posterior | 0.404 ± 0.071 | 1.43 ± 2.02 | 0.80 ± 0.13 | 0.891 | 1.50 | 0.80 | 0 | 0 |
| gp_warped | posterior | 0.359 ± 0.072 | 2.07 ± 2.10 | 0.74 ± 0.09 | 0.617 | 1.95 | 0.99 | 0 | 1 |
| heteroscedastic_gp | posterior | 0.336 ± 0.039 | 0.94 ± 0.67 | 0.85 ± 0.03 | 0.742 | 1.87 | 0.18 | 1 | 1 |
| bayesian_linear | posterior | 0.369 ± 0.036 | 0.46 ± 0.12 | 0.93 ± 0.03 | 1.163 | 0.79 | 0.00 | 4 | 0 |
| bayesian_quadratic | posterior | 0.363 ± 0.036 | 0.45 ± 0.12 | 0.93 ± 0.03 | 1.157 | 0.81 | 0.00 | 5 | 1 |
| random_forest | ensemble_spread | 0.371 ± 0.044 | 0.68 ± 0.65 | 0.91 ± 0.05 | 1.021 | 0.87 | 0.10 | 0 | 0 |
| extra_trees | ensemble_spread | 0.333 ± 0.042 | 0.22 ± 0.34 | 0.94 ± 0.03 | 1.074 | 1.12 | 0.07 | 0 | 0 |
| gradient_boosting | ensemble_spread | 0.379 ± 0.045 | 31.90 ± 16.12 | 0.33 ± 0.05 | 0.198 | 40.33 | 0.15 | 0 | 0 |

Chosen model's test NLPD minus the oracle's: mean 0.286, max 0.933 nats.

### friedman1 — Friedman-1, d=10 (5 inert inputs), n=80, Gaussian noise sd=1

| model | kind | test RMSE | test NLPD | coverage@0.9 | width | CV NLPD | fit+predict s | chosen | oracle |
|---|---|---|---|---|---|---|---|---|---|
| gp | posterior | 1.682 ± 0.155 | 1.97 ± 0.15 | 0.81 ± 0.04 | 4.271 | 2.08 | 0.28 | 2 | 1 |
| gp_matern52 | posterior | 1.701 ± 0.147 | 1.96 ± 0.12 | 0.83 ± 0.04 | 4.577 | 1.97 | 0.28 | 2 | 0 |
| gp_matern32 | posterior | 1.680 ± 0.132 | 1.90 ± 0.08 | 0.87 ± 0.03 | 4.966 | 1.97 | 0.26 | 5 | 9 |
| gp_rq | posterior | 1.686 ± 0.153 | 1.98 ± 0.15 | 0.81 ± 0.04 | 4.275 | 2.09 | 1.46 | 0 | 0 |
| gp_additive | posterior | 2.061 ± 0.259 | 2.38 ± 0.37 | 0.76 ± 0.10 | 4.731 | 2.62 | 2.86 | 0 | 0 |
| gp_warped | posterior | 1.835 ± 0.233 | 2.25 ± 0.30 | 0.76 ± 0.06 | 4.216 | 2.11 | 1.36 | 1 | 0 |
| heteroscedastic_gp | posterior | 1.914 ± 0.153 | 2.07 ± 0.09 | 0.91 ± 0.03 | 6.651 | 2.23 | 0.54 | 0 | 0 |
| bayesian_linear | posterior | 2.745 ± 0.075 | 2.44 ± 0.05 | 0.89 ± 0.05 | 8.798 | 2.45 | 0.00 | 0 | 0 |
| bayesian_quadratic | posterior | 2.659 ± 0.105 | 2.40 ± 0.06 | 0.89 ± 0.05 | 8.294 | 2.46 | 0.00 | 0 | 0 |
| random_forest | ensemble_spread | 2.822 ± 0.182 | 2.54 ± 0.04 | 0.93 ± 0.02 | 11.681 | 2.62 | 0.11 | 0 | 0 |
| extra_trees | ensemble_spread | 2.670 ± 0.168 | 2.51 ± 0.03 | 0.95 ± 0.02 | 12.008 | 2.57 | 0.08 | 0 | 0 |
| gradient_boosting | ensemble_spread | 2.324 ± 0.125 | 13.07 ± 1.88 | 0.32 ± 0.02 | 1.835 | 14.16 | 0.18 | 0 | 0 |

Chosen model's test NLPD minus the oracle's: mean 0.061, max 0.226 nats.

### mixed_categorical — 2 continuous + 1 three-level categorical (integer coded), n=40, Gaussian noise sd=0.1

| model | kind | test RMSE | test NLPD | coverage@0.9 | width | CV NLPD | fit+predict s | chosen | oracle |
|---|---|---|---|---|---|---|---|---|---|
| gp | posterior | 0.373 ± 0.151 | 0.03 ± 0.30 | 0.83 ± 0.08 | 0.727 | 0.19 | 0.95 | 10 | 10 |
| gp_matern52 | - | unsupported | | | | | | | |
| gp_matern32 | - | unsupported | | | | | | | |
| gp_rq | - | unsupported | | | | | | | |
| gp_additive | - | unsupported | | | | | | | |
| gp_warped | - | unsupported | | | | | | | |
| heteroscedastic_gp | - | unsupported | | | | | | | |
| bayesian_linear | - | unsupported | | | | | | | |
| bayesian_quadratic | - | unsupported | | | | | | | |
| random_forest | ensemble_spread | 0.861 ± 0.103 | 1.20 ± 0.15 | 0.87 ± 0.05 | 2.635 | 1.41 | 0.10 | 0 | 0 |
| extra_trees | ensemble_spread | 0.660 ± 0.163 | 7.42e+11 ± 2.35e+12 | 0.93 ± 0.05 | 2.772 | 1.26e+13 | 0.07 | 0 | 0 |
| gradient_boosting | ensemble_spread | 0.799 ± 0.131 | 31.33 ± 14.83 | 0.22 ± 0.04 | 0.375 | 45.50 | 0.17 | 0 | 0 |

Chosen model's test NLPD minus the oracle's: mean 0.000, max 0.000 nats.

### What the numbers say

All of this is simulated data from four closed-form functions; it is not evidence about
any real process.

- **The default `gp` (ARD RBF) was not beaten by a wide margin by any alternative
  kernel.** `gp_matern32` had the lowest test NLPD on Friedman-1 in 9 of 10 seeds
  (1.90 vs 1.97) and slightly lower on Hartmann-6; on Branin the RBF default was best.
- **Kernels that did not help:** `gp_rq` matched RBF to two decimals everywhere at 2-5x
  the fit time. `gp_additive` was worse on every function (Branin RMSE 56.7 vs 17.2;
  these functions have interactions). `gp_warped` was worse on Hartmann-6 and Friedman-1
  and under-covered (0.74, 0.76). `heteroscedastic_gp` never improved test NLPD; none of
  these functions has input-dependent noise, so that is the expected null result, and the
  model is untested on a case where it should help.
- **GP intervals under-covered** on Hartmann-6 (0.85) and Friedman-1 (0.81 for `gp`) and
  on the mixed function (0.83) against a nominal 0.90.
- **Tree ensembles:** spread-based intervals are unreliable as a predictive
  distribution. `gradient_boosting` covered 0.22-0.33; `extra_trees` has zero spread at
  some points, which gives the astronomically large NLPD in the table (the metric
  charging a wrong, certain prediction). `random_forest` and `extra_trees` coverage
  happened to land near 0.9 on these functions with wide intervals.
- **Selection worked on Friedman-1 and the mixed function** (mean NLPD regret 0.06 and
  0.00 nats) **and failed on Hartmann-6**, where it chose a Bayesian linear or quadratic
  model in 9 of 10 seeds although a GP had the best test NLPD in 8; mean regret 0.29
  nats, max 0.93. With n=60 in six dimensions the CV NLPD could not separate the models
  and the one-standard-error rule broke the tie toward the simpler one. On Branin it
  chose a GP variant in 9 of 10 seeds (mean regret 0.28, max 1.60 nats).
- Timings are single-thread wall-clock on a shared machine while other jobs ran; treat
  them as orders of magnitude.


## Tests

```
KALOS_NO_PAID_CALLS=1 KALOS_STATE_DIR=$(mktemp -d) KALOS_TORCH_THREADS=1 \
  .venv/bin/python -m pytest tests/surrogates -q -p no:cacheprovider
```
