# Mathematical foundations

The mathematics Kalos implements today, derived from the code. Each section names the function
that implements it. Where behaviour comes from a pinned library default rather than Kalos code,
that is said, with the library file. Versions: BoTorch 0.18.1, GPyTorch 1.15.2,
linear_operator 0.6.1.

Numbers in this document are constants read from code, or outputs of the commands shown next to
them. Nothing here is a performance claim.

Notation: $n$ training rows, $d$ input dimensions, $X \in \mathbb{R}^{n \times d}$,
$y \in \mathbb{R}^n$, design box $[l, u] \subset \mathbb{R}^d$.

## 1. Transforms

Implemented in `kalos/core/surrogate.py::Surrogate.fit`.

**Input normalization.** Continuous coordinates are mapped to the unit cube using the caller's
design box, not the data envelope:

$$\tilde{x}_j = \frac{x_j - l_j}{u_j - l_j}.$$

`sanitize_bounds` first orders each pair, replaces a non-finite bound with its finite partner (or
0), and widens a zero-width interval to $u_j = l_j + 10^{-6}\max(|l_j|, 1)$ so the division is
defined. Categorical columns hold integer level codes and are not normalized (`_build_mixed_gp`).

**Outcome standardization.** With sample mean $\bar{y}$ and sample standard deviation $s_y$,

$$\tilde{y}_i = \frac{y_i - \bar{y}}{s_y}.$$

All hyperparameters below live in this standardized space. Posteriors are mapped back:
$\mu(x) = \bar{y} + s_y\,\tilde{\mu}(x)$ and $\sigma^2(x) = s_y^2\,\tilde{\sigma}^2(x)$.

**Limitation.** $\bar{y}$ and $s_y$ are plug-in estimates; their uncertainty is not propagated.
With few rows this understates predictive variance.

## 2. Gaussian process prior and posterior

**Prior.** $f \sim \mathcal{GP}(m, k)$ with a constant mean $m(\tilde{x}) = c$ and observations
$\tilde{y}_i = f(\tilde{x}_i) + \varepsilon_i$, $\varepsilon_i \sim \mathcal{N}(0, \sigma_i^2)$.

**Posterior.** With $K = k(\tilde{X}, \tilde{X})$, $\Sigma = \mathrm{diag}(\sigma_1^2, \dots, \sigma_n^2)$
and $k_* = k(\tilde{X}, \tilde{x}_*)$:

$$\tilde{\mu}(x_*) = c + k_*^\top (K + \Sigma)^{-1} (\tilde{y} - c\mathbf{1}), \qquad
\tilde{\sigma}^2(x_*) = k(\tilde{x}_*, \tilde{x}_*) - k_*^\top (K + \Sigma)^{-1} k_*.$$

`Surrogate.posterior(X, observation_noise=False)` returns the **latent** standard deviation
$\sigma(x_*)$, which is what the acquisition uses. With `observation_noise=True` it returns the
**predictive** standard deviation $\sqrt{\sigma^2(x_*) + \sigma_\varepsilon^2}$ for a new
measurement. Only the predictive form can be compared with a held-out measurement; the
cross-validation code uses it (`kalos/core/evaluation.py::_oof`). The variance is clamped below at
$10^{-12}$ before the square root.

**Fitting.** Hyperparameters $\theta$ (lengthscales, noise, constant mean, and output scales on
the mixed path) maximize the objective GPyTorch's `ExactMarginalLogLikelihood` computes, which is
the log marginal likelihood **plus the log prior densities**, divided by $n$
(`gpytorch/mlls/exact_marginal_log_likelihood.py::_add_other_terms`):

$$\hat{\theta} = \arg\max_\theta \frac{1}{n}\Big[ -\tfrac{1}{2} r^\top (K_\theta + \Sigma_\theta)^{-1} r
- \tfrac{1}{2}\log\det(K_\theta + \Sigma_\theta) - \tfrac{n}{2}\log 2\pi + \sum_p \log p(\theta_p) \Big],
\quad r = \tilde{y} - c\mathbf{1}.$$

This is a maximum a posteriori point estimate, optimized by L-BFGS-B through `fit_gpytorch_mll`.
The code and docstrings call it "marginal likelihood"; the prior terms are included.

**Limitation.** A point estimate ignores hyperparameter uncertainty. The posterior variance is
conditional on $\hat{\theta}$ and is too narrow when $n$ is small relative to $d$.

**Multi-start (opt-in, `restarts > 1`).** `_multi_start_fit` fits once from the default
initialization and `restarts - 1` times from seeded random starts (lengthscales log-uniform on
$[0.05, 2]$, inferred noise log-uniform on $[10^{-3}, 0.3]$), and keeps the fit with the highest
objective value; a restart must exceed the incumbent by more than $10^{-6}$. Above 1000 rows one
start is used (`proposal_restarts`).

## 3. Kernels and hyperparameter priors

Kalos passes no kernel to BoTorch, so the kernels and priors are the BoTorch 0.18.1 defaults
(`botorch/models/utils/gpytorch_modules.py::get_covar_module_with_dim_scaled_prior`). They were
confirmed by instantiating a fitted model; the command and its output are in
`docs/competitive_audit.md`.

**Continuous inputs.** An RBF kernel with one lengthscale per dimension (ARD) and **no output
scale**:

$$k(\tilde{x}, \tilde{x}') = \exp\Big( -\tfrac{1}{2} \sum_{j=1}^{d} \frac{(\tilde{x}_j - \tilde{x}'_j)^2}{\ell_j^2} \Big).$$

The prior variance of $f$ is fixed at 1, which is consistent only because the outcome is
standardized. Several Kalos docstrings describe this kernel as Matern; that is incorrect for the
pinned version (see `docs/limitations.md`).

**Lengthscale prior.** $\ell_j \sim \mathrm{LogNormal}(\sqrt{2} + \tfrac{1}{2}\ln d,\ \sqrt{3})$
with the constraint $\ell_j \ge 0.025$. The location grows with $\ln d$, so the prior median
lengthscale scales as $\sqrt{d}$: in higher dimensions the prior favours smoother, more nearly
additive functions. Measured location at $d = 3$: 1.9635 (equals $\sqrt{2} + \tfrac{1}{2}\ln 3$).

**Mixed continuous and categorical inputs.** `MixedSingleTaskGP` with $x = (x_c, x_d)$:

$$k(x, x') = s_1 \big[ k_{\mathrm{RBF}}(x_c, x_c') + s_2\, k_{\mathrm{cat}}(x_d, x_d') \big]
+ s_3\, k_{\mathrm{RBF}}(x_c, x_c')\, k_{\mathrm{cat}}(x_d, x_d'),$$

with positive output scales $s_1, s_2, s_3$ and the categorical kernel
(`botorch/models/kernels/categorical.py`)

$$k_{\mathrm{cat}}(x_d, x_d') = \exp\Big( -\frac{1}{|D|} \sum_{j \in D} \frac{\mathbb{1}[x_j \ne x_j']}{\lambda_j} \Big).$$

The kernel sees only whether two levels are equal. Every pair of distinct levels of a factor is
equally dissimilar; no ordering or similarity between levels is used. The sum term models additive
effects of the categorical factors, the product term models interactions with the continuous ones.

## 4. Noise model

**Inferred (default, `noise=None`).** One homoscedastic variance $\sigma_\varepsilon^2$ in
standardized units with prior $\mathrm{LogNormal}(-4, 1)$ and constraint
$\sigma_\varepsilon^2 \ge 10^{-4}$. In original units the floor is $10^{-4} s_y^2$, that is a noise
standard deviation of at least 1% of the outcome's standard deviation.

**Fixed (`noise=` scalar or length-$n$ array).** The caller supplies variances $v_i$ in original
units; BoTorch rescales them to $\sigma_i^2 = v_i / s_y^2$ and uses a fixed-noise likelihood, so
noise is not learned. The intended source is the pooled within-replicate variance
(`kalos/core/replicates.py::estimate_noise_floor`).

**Limitations.** The inferred model cannot represent noise that varies over the design. The fixed
model treats $v_i$ as known, so an estimate from few replicates is used as if exact. Neither is
robust to outliers: the likelihood is Gaussian.

**Conditioning.** The matrix that is factored is $K + \Sigma$. The fit is attempted under a
Cholesky jitter ladder $10^{-8} \to 10^{-6} \to 10^{-4}$ (added to the diagonal in standardized
units, one attempt per rung); if all fail, `FitError` is raised
(`_fit_mll_with_retry`). With `check_conditioning=True`, the 2-norm condition number
$\kappa = \lambda_{\max}/\lambda_{\min}$ of $K + \Sigma$ is reported, flagged above $10^8$ and
refused above $10^{12}$. The code comments state these two thresholds are defaults, not validated
values.

## 5. Acquisition: qLogNEI

Implemented in `kalos/core/optimize.py::propose_batch`.

**Definition.** For a batch $X_q = \{x_1, \dots, x_q\}$, baseline points $X_b$ (the training
inputs, after pruning points unlikely to be best) and pending points $X_p$:

$$\alpha_{\mathrm{NEI}}(X_q) = \mathbb{E}\Big[ \max\Big(0,\ \max_{x \in X_q \cup X_p} g(f(x)) - \max_{x \in X_b} g(f(x)) \Big) \Big],$$

where the expectation is over the joint posterior of $f$ at $X_q \cup X_p \cup X_b$, and
$g(v) = v$ when maximizing or $g(v) = -v$ when minimizing. Kalos optimizes
$\log \alpha_{\mathrm{NEI}}$. The incumbent is a random variable (the best *latent* value among
observed points), so one noisy high reading does not become a fixed target.

**Estimator.** Quasi-Monte Carlo with a scrambled Sobol normal sampler. When `seed` is given: 512
samples for the acquisition and 2048 for baseline pruning (128 and 512 under `KALOS_FAST_ACQ`).
BoTorch replaces the inner $\max(0, \cdot)$ and the outer $\max$ with smooth, fat-tailed
approximations (temperatures `tau_relu`, `tau_max` in `botorch/acquisition/logei.py`) so that the
logarithm has usable gradients where the improvement is numerically zero. The optimized quantity
is therefore a smooth approximation of $\log \alpha_{\mathrm{NEI}}$, not the exact value.

**Pending points.** In-flight runs enter as $X_p$: their unknown outcomes are integrated over, so
proposing next to them yields little additional expected improvement.

**Optimization.** Multi-start L-BFGS-B (`optimize_acqf`), 10 restarts from 256 raw Sobol samples,
all $q$ points jointly. Results are clipped into $[l, u]$ and categorical coordinates rounded.

**Outcome constraint (opt-in).** With a second GP $f_c$ for a constrained outcome and a floor
$\tau$, the two models form a `ModelListGP` and the improvement of each sample is multiplied by a
smooth feasibility indicator of $c(x) = \tau - f_c(x) \le 0$ (BoTorch `constraints=`, sigmoid
temperature `eta = 1e-3`). The two outcomes are modelled as independent.

**Feasibility gate (opt-in).** `_FeasibilityGatedLogNEI` adds the log-probability from a logistic
classifier $p(x) = \mathrm{sigmoid}(w^\top z(x) + b)$, with $z$ the standardized continuous inputs
plus optional per-level weights:

$$\log \alpha_{\mathrm{gated}}(X_q) = \log \alpha_{\mathrm{NEI}}(X_q) + \sum_{i=1}^{q} \log p(x_i).$$

For $q = 1$ this is $\log(\alpha_{\mathrm{NEI}} \cdot p)$. For $q > 1$ it multiplies the batch
value by $\prod_i p(x_i)$, which treats the points' feasibility as independent events and
penalizes a batch for each low-probability member. The class docstring states that this is an
approximation: expected improvement does not decompose over batch members. The classifier is a
linear logit, so it can only represent a feasible region bounded by a hyperplane in the
standardized inputs.

**Linear constraints (opt-in).** Hard inequalities $\sum_k a_k x_{i_k} \ge b$ are passed to the
optimizer and re-checked on the candidate pool and the final batch.

**Batch distinctness.** Separation between two proposals is the Chebyshev distance in
range-normalized coordinates, with any categorical difference counting as distance 1
(`kalos/core/space_filling.py::proposal_separation`):

$$\mathrm{sep}(a, b) = \begin{cases} 1 & \text{if any categorical coordinate differs} \\ \max_{j \in \text{cont}} \dfrac{|a_j - b_j|}{u_j - l_j} & \text{otherwise.} \end{cases}$$

Rows with separation below 0.05 from an accepted or pending row are dropped and refilled one at a
time, each time maximizing the acquisition with the accepted rows added to $X_p$. If no candidate
clears the rule the batch is returned short with a notice.

## 6. Mixed categorical optimization

`_optimize_mixed` in `kalos/core/optimize.py`. Let $C$ be the number of free categorical level
combinations.

- $C \le 64$: for each combination the categorical coordinates are fixed and the continuous ones
  optimized (`optimize_acqf_mixed`); the best combination wins. For $q > 1$ BoTorch does this
  sequentially: one point at a time, each added to the pending set. This is exact over the
  categorical part up to the quality of each continuous solve, and greedy over the batch.
- $C > 64$: `optimize_acqf_mixed_alternating` alternates continuous gradient steps with discrete
  neighbourhood moves. It is a local search with no optimality guarantee, and in BoTorch 0.18 it
  takes no seed.

## 7. Multi-objective: hypervolume and qLogNEHVI

Implemented in `kalos/core/multiobjective.py`.

**Model.** One independent GP per objective with the transforms and kernels above, fitted jointly
by maximizing the sum of the per-objective objectives (`SumMarginalLogLikelihood`). Minimized
objectives are multiplied by $-1$ before fitting, so everything below is maximization. Correlation
between objectives is not modelled.

**Pareto dominance.** $y$ dominates $y'$ when $y_j \ge y'_j$ for all $j$ and $y_j > y'_j$ for some
$j$. `pareto()` returns the observed non-dominated rows; these are noisy measurements, not the
latent front.

**Hypervolume.** For a set $P$ and a reference point $r$ dominated by the points of interest,

$$\mathrm{HV}(P; r) = \mathrm{Vol}\Big( \bigcup_{y \in P} [r_1, y_1] \times \dots \times [r_m, y_m] \Big).$$

**Acquisition.** With $P_b$ the (random) latent Pareto set at the baseline points,

$$\alpha_{\mathrm{NEHVI}}(X_q) = \mathbb{E}\big[ \mathrm{HV}(P_b \cup f(X_q \cup X_p); r) - \mathrm{HV}(P_b; r) \big],$$

and Kalos optimizes BoTorch's smooth log version with 128 Sobol samples by default.

**Reference point.** When the caller gives none, `default_ref_point` uses, per objective in the
signed space,

$$r_j = \min_i y_{ij} - 0.1\,\big(\max_i y_{ij} - \min_i y_{ij}\big).$$

The hypervolume and therefore the proposals depend on $r$; this default is a heuristic tied to the
observed range.

**Not implemented on this path:** the feasibility gate, the outcome constraint, and the batch
distinctness repair of section 5.

## 8. Grouped cross-validation

Implemented in `kalos/core/splits.py` and `kalos/core/evaluation.py`.

**Groups.** Rows whose feature vectors agree after rounding to 6 decimals form one group
(`row_hash_groups`), unless the caller supplies group labels. `make_splits` uses `GroupKFold`
(5 folds, reduced to the number of groups if smaller), so every group lies entirely in training or
entirely in validation, and `assert_no_group_leakage` checks this. With fewer than 2 usable folds
it returns no splits; there is no fallback that validates on training rows.

**Out-of-fold predictions.** For each fold a fresh surrogate is fitted on the training rows under
the same normalization box and predicts the held-out rows: mean $\hat{\mu}_i$ and predictive
standard deviation $\hat{s}_i$ (`_oof`). Folds with fewer than 4 training rows are skipped.

**Skill.** The headline statistic is the Spearman rank correlation between pooled
$\hat{\mu}_i$ and $y_i$, with a 95% interval from a bootstrap that resamples whole groups
(`grouped_cv_report`, 1000 resamples). Spearman measures ranking only; it is invariant to any
monotone distortion of the predictions and says nothing about interval width.

**Interval coverage.** For nominal levels $p \in \{0.5, 0.8, 0.9, 0.95\}$,
`interval_calibration` computes the fraction of held-out rows with
$|y_i - \hat{\mu}_i| \le z_{(1+p)/2}\,\hat{s}_i$ and reports

$$\mathrm{ECE} = \frac{1}{4} \sum_p \big| p - \widehat{\mathrm{cov}}(p) \big|, \qquad
z_{\mathrm{std}} = \mathrm{sd}\Big( \frac{y_i - \hat{\mu}_i}{\hat{s}_i} \Big).$$

$z_{\mathrm{std}} > 1$ means intervals are too narrow. This check assumes Gaussian predictive
distributions and pools rows from different fold models; the docstring calls it a diagnostic, not
a guarantee.

## 9. Promotion gates

Implemented in `kalos/core/gates.py::check_gates`. A model is served only if every judged gate
passes. Thresholds are the defaults of `GatesConfig`:

| Gate | Rule | If the metric is missing or NaN |
| --- | --- | --- |
| Ranking skill | grouped-CV Spearman $\ge 0.20$ | fails (recorded as unmeasured) |
| Feasibility discrimination | classifier AUC $\ge 0.65$ | fails (recorded as unmeasured) |
| Calibration | ECE $\le 0.15$ | fails; **not judged** when fewer than 20 scored runs |
| Probability accuracy | Brier score $\le 0.25$ | fails (recorded as unmeasured) |
| Beats the naive floor | lower 95% bootstrap bound of [Spearman(surrogate) − Spearman(leave-one-out group mean)] $> 0$ | not judged when fewer than 3 recipes can be paired |

The three feasibility gates are reported as not judged when the caller declares them inapplicable
(for example when minimizing). The result separates `failed` (a measured metric missed its
threshold) from `not_measurable` (every blocking gate lacked a value). The thresholds are fixed
conventions in the code; the repository does not derive them from a target error rate.

## 10. Split conformal prediction

Implemented in `kalos/core/conformal.py`.

**Absolute-residual form.** With calibration residuals $R_i = |y_i - \hat{\mu}(x_i)|$,
$i = 1, \dots, n$, from points not used to fit $\hat{\mu}$, let
$k = \lceil (n + 1)(1 - \alpha) \rceil$ and $q = R_{(k)}$, the $k$-th smallest. The interval
$\hat{\mu}(x) \pm q$ satisfies

$$\mathbb{P}\big( y_{n+1} \in [\hat{\mu}(x_{n+1}) - q,\ \hat{\mu}(x_{n+1}) + q] \big) \ge 1 - \alpha.$$

**Normalized form.** With scores $S_i = R_i / \hat{s}(x_i)$ and $q = S_{(k)}$, the interval is
$\hat{\mu}(x) \pm q\,\hat{s}(x)$. The guarantee holds for any positive $\hat{s}$; a poor $\hat{s}$
makes intervals wide, not invalid. `normalized_scores` refuses when any $\hat{s}$ is non-positive,
non-finite, or below $10^{-6}$ times the median. `normalized_conformal_quantile` uses the exact
order statistic and returns `available: False` when $k > n$. The smallest usable $n$
(`min_n_for_alpha`) is 1, 4, 9 and 19 for $\alpha$ = 0.5, 0.2, 0.1 and 0.05:

```bash
KALOS_NO_PAID_CALLS=1 .venv/bin/python -c "from kalos.core.conformal import min_n_for_alpha; print({a: min_n_for_alpha(a) for a in (0.5, 0.2, 0.1, 0.05)})"
# {0.5: 1, 0.2: 4, 0.1: 9, 0.05: 19}
```

**What the guarantee is.** It is *marginal*: an average over the joint draw of calibration and
test points. It is not conditional on $x$, and not conditional on the calibration set that was
drawn. It rests on one assumption.

**Exchangeability.** The $n + 1$ scores $S_1, \dots, S_n, S_{n+1}$ must be exchangeable: their
joint distribution is unchanged by permutation. Independent draws from one distribution, scored by
a model fitted on other data, satisfy this.

**When Bayesian optimization violates it.** In a Kalos campaign the assumption fails in four
identifiable ways, each visible in the code:

1. **Selection shift.** The test point is a proposal, chosen by maximizing an acquisition that
   depends on the model's own mean and uncertainty. Calibration points came from an earlier design
   or earlier rounds. The covariate distributions differ, and the test point sits where the model
   predicted an extreme, which is where regression to the mean makes overestimation most likely.
2. **Sequential dependence.** Each round's design depends on all earlier outcomes, so rows are not
   independent and their order carries information.
3. **Different models.** Calibration scores pooled from grouped CV come from $K$ fold models, each
   fitted on a subset; the proposal is scored by the full-data model. The module comment states
   that the guarantee is therefore approximate.
4. **Replicates.** Rows within a recipe are correlated. Grouped folds prevent leakage of a
   replicate into training, but pooled scores are still not exchangeable across groups of unequal
   size.

Consequently coverage at proposals can be below $1 - \alpha$, and nothing in `conformal.py`
corrects for it. The half-width is a distribution-free summary of held-out error on past data. It
must not be described as calibrated for proposals unless coverage at proposals has been measured
(`kalos/bench/coverage_at_proposals.py` exists for that purpose). Weighted or adaptive conformal
methods that address covariate shift are not implemented.

**Two caveats in the absolute-residual helper.** `q_from_residuals` computes
`np.quantile(R, min(1, k/n))` with linear interpolation. (a) The result lies between $R_{(k)}$ and
$R_{(k+1)}$, so it is never smaller than the exact order statistic. (b) When $k > n$ the level is
capped at 1 and the function returns the largest residual, a finite number that does **not**
certify $1 - \alpha$ coverage. Both verified:

```bash
KALOS_NO_PAID_CALLS=1 .venv/bin/python -c "
from kalos.core.conformal import q_from_residuals, normalized_conformal_quantile
print(q_from_residuals([1,2,3,4,5], 0.1), normalized_conformal_quantile([1,2,3,4,5], 0.1)['available'])
print(q_from_residuals(list(range(1,21)), 0.1), normalized_conformal_quantile(list(range(1,21)), 0.1)['q'])"
# 5.0 False
# 19.05 19.0
```

## Surrogate zoo (kalos.surrogates)

Source: `kalos/surrogates/{base,gp,classical,selection}.py`; measured comparison in `docs/surrogates.md`.

Every model returns a `Prediction` with `mean`, predictive `std`, and a central interval
`mean ± z_{(1+c)/2} · std` at coverage `c`, together with an `uncertainty_kind` that says what the
standard deviation is:

- `posterior` (Gaussian-process and Bayesian linear models): the model's own predictive
  distribution. For a GP, `std² = k(x,x) − k(x,X)(K + Σ_n)⁻¹k(X,x) + σ_n²`.
  `KernelGP` selects the kernel (Matérn 5/2, Matérn 3/2, RBF, rational quadratic, or an additive sum
  of one-dimensional Matérn kernels) with ARD lengthscales. `GPSurrogate` wraps the production
  `kalos.core.surrogate.Surrogate` unchanged, which is BoTorch 0.18's default: an ARD RBF kernel,
  lengthscale prior `LogNormal(√2 + log(d)/2, √3)`, noise prior `LogNormal(−4, 1)`, no output scale.
- `ensemble_spread` (random forest, extra trees, gradient-boosting ensemble): the standard
  deviation across ensemble members. This is not a posterior. In the measured comparison its 90%
  intervals covered 0.22–0.33 for gradient boosting, and extra trees has zero spread at some
  points, so these models are ranked on point error only.
- `BayesianLinearSurrogate`: conjugate Bayesian linear regression on linear or quadratic features;
  predictive variance `σ²(1 + φ(x)ᵀ S φ(x))` in closed form.
- `HeteroscedasticGP`: two stages. A GP fits the mean; a second GP fits `log r²` of its residuals;
  the exponentiated second prediction is used as per-point noise in a refit.

Selection (`select_surrogate`) runs grouped K-fold cross-validation in which rows that are exact
duplicates share a group, so replicates never straddle a fold. Per candidate it records held-out
RMSE, Spearman correlation, negative log predictive density, `|coverage − 0.9|`, mean interval
width and fit time. Among models with a real predictive distribution the lowest NLPD wins, with a
one-standard-error rule: every candidate within one standard error of the best NLPD is tied and
the tie goes to the least complex model. `nested=True` adds an outer loop that scores the selected
pipeline on folds the selection never saw. Measured weakness: on Hartmann-6 (n = 60, 10 seeds) the
one-standard-error rule chose a linear or quadratic model in 9 seeds while a GP had the best test
NLPD in 8 (`docs/surrogates.md`).

## Strategies (kalos.optimization)

Source: `kalos/optimization/{strategies,campaign,space,constraints,pareto}.py`; API in `docs/python_api.md`.

All strategies maximize internally; a minimized objective is negated. Parameters are encoded to a
box: continuous as-is, integer / discrete / ordinal relaxed and snapped after optimization,
categorical as integer level codes handled by the mixed kernel. Every candidate is re-validated
against all constraints after snapping. A batch that cannot be filled with feasible, distinct
points is returned short with a reason; it is never padded with an infeasible or random row.

- `qlognei`: the core path (`kalos.core.optimize.propose_batch`), unchanged. A test asserts exact
  equality with the core output for the same seed.
- `turbo`: a trust region centred on the incumbent. Its side lengths are scaled by the fitted GP
  lengthscales; the region expands after consecutive successes, shrinks after consecutive
  failures, and restarts below a minimum length. The acquisition inside the box is qLogNEI.
  Unlike the original TuRBO, data is kept on restart, and with categorical parameters the region
  is isotropic.
- `thompson`: joint posterior samples on a seeded Sobol candidate set; one argmax per sample,
  deduplicated.
- `ucb`: `μ(x) + √β · σ(x)` (batch form qUCB). `logei`: analytic log expected improvement, `q = 1`.
- `matern_dimscaled` kernel (opt-in, continuous spaces; strategies `qlognei_matern`, `turbo_matern`):
  ARD Matérn-5/2 on normalized inputs, no output scale (the outcome is standardized), lengthscale
  prior `Gamma(3, 2 / (e^{√2−3} √d))` (mode `e^{√2−3} √d`), lengthscale floor 0.025, inferred-noise
  prior `Gamma(2, e^{5})` (mode `e^{−5}` in standardized units). These are the prior shapes BayBE
  0.15 uses by default, a Gamma variant of the dimension-scaled priors of Hvarfner et al. (2024).
- `auto`: fewer than `min(max(2d, 5), 20)` successful observations → Sobol design; otherwise
  `turbo_matern`. Whether that helps is an empirical question answered in
  `docs/benchmark_results.md`, not by this rule.

Failed evaluations (objective missing, or flagged `failed`) are kept out of the objective model.
From five failures on they train the core feasibility classifier, which gates `qlognei` and `turbo`.

Pareto utilities: `y` dominates `y'` when it is no worse in every objective and better in one;
hypervolume is the Lebesgue measure of the region dominated by the front and bounded by the
reference point, computed exactly by box decomposition (BoTorch). The reference point must be
dominated by at least one observation or the call raises.

## Reliability decisions (kalos.reliability)

Source: `kalos/reliability/{metrics,validation,conformal,diagnostics,decision,risk_coverage}.py`;
measured evidence in `docs/uncertainty_and_validation.md`.

For held-out pairs `(y_i, μ_i, σ_i)` and a central `1 − α` interval `[l_i, u_i]`:

- coverage `= (1/n) Σ 1[l_i ≤ y_i ≤ u_i]`, judged against nominal with a Wilson score interval,
  so a shortfall is called only when it exceeds sampling error;
- interval (Winkler) score `S_i = (u_i − l_i) + (2/α)(l_i − y_i)₊ + (2/α)(y_i − u_i)₊`;
- Gaussian negative log-likelihood `(1/n) Σ [½ log(2πσ_i²) + (y_i − μ_i)² / (2σ_i²)]`;
- calibration curve: empirical coverage of the central interval at each nominal level;
  expected calibration error is the mean absolute gap, compared with its simulated null
  distribution at the same `n` rather than a fixed cut-off.

Conformal intervals (split, standard-deviation-normalized, CV+, jackknife+) carry a `guarantee`
field. It is `marginal_exchangeable` only when the caller asserts exchangeability; otherwise it is
`none_adaptive_sampling`. Points chosen by an acquisition function are not exchangeable with the
calibration set, so no coverage guarantee is claimed for them. The measured gap is in the
evidence document: on Hartmann-6 the GP's 90% interval covered 0.45 of proposed points against
0.85 of i.i.d. points, and the conformal variant 0.70 against 0.96.

The decision has four states. `refused`: inputs are invalid (non-finite, mismatched, constant).
`insufficient_evidence`: too few points or groups to judge (default: fewer than 5 groups).
`exploratory`: judged, and at least one check fails. `reliable`: every check passes. Checks
include rank skill (Spearman ≥ 0.20 with a Fisher-z lower bound above zero), coverage within its
Wilson interval, calibration error against its null, and extrapolation fraction. Every check is
listed in `reasons` with its metric, value, threshold and pass/fail.

Abstention is scored with a risk–coverage curve: sort cases by confidence, and for each answered
fraction report the error rate among answered cases. AURC is the area under that curve. The
report always includes the always-answer risk and random abstention at equal coverage, so a
system cannot look better only by declining hard cases.

## Dynamic systems and calibration (kalos.twins)

The full derivations and the measured studies are in [digital_twins.md](digital_twins.md); this
is the summary of what `kalos.twins` computes.

**Models.** Continuous `ds/dt = f(t, s, u(t), theta)`, `y = h(s, theta)`; discrete
`s[k+1] = f(s[k], a[k], theta)`. Shipped systems: damped oscillator
`x'' = -damping x' - stiffness x + u`, pendulum, thermal 1R1C and 2R2C (interior temperature only).

**Calibration loss.** `r(theta) = concat_e (yhat_e(theta) - y_e) / s`, `L(theta) = sqrt(mean(r^2))`,
`s = 1` (`rmse`) or the pooled per-channel standard deviation (`nrmse`). One budget unit is one
evaluation of `L`; finite-difference probes count. All calibrators share box, data, budget and
initial design. `kalos_bo` fits a GP to `log L` and proposes with qLogNEI; a failed fit stops it
with a reason and is never replaced by random search.

**Local uncertainty.** With `J = dr/dtheta` at `theta_hat`, `n` residuals, `p` parameters:

```
sigma^2 = r'r / (n - p)      FIM = J'J / sigma^2      Cov = sigma^2 (J'J)^-1
CI_j    = theta_j +/- t_{n-p, 0.975} sqrt(Cov_jj)
```

Identifiability verdict from `cond(J_s'J_s)`, `J_s = J diag(|theta_hat|)`: not identifiable if
`cond > 1e8` or `n <= p`; weakly identifiable if `cond > 1e4` or a relative CI half-width exceeds
50 %; otherwise identifiable. The thresholds are conventions. These intervals come from a local
linearisation under i.i.d. Gaussian noise and a correct model; they are not called calibrated, and
they are meaningless at a non-converged `theta_hat` (measured coverage is reported in
digital_twins.md).

**Hybrid model.** `ds/dt = f_physics(s, u, theta) + g(s, u)` with `g` a ridge regression on degree-3
polynomial features, fitted to estimated derivative residuals. Requires full-state observations.

**Design.** `F(x) = S'S / sigma^2` with `S = dy/dlog(theta)` at `theta_hat`;
`IG(x) = 1/2 [logdet(F_prior + F(x)) - logdet(F_prior)]`; plug-in improvement `I(x)`;
`A(x) = lambda minmax(I) + (1 - lambda) minmax(IG)`, optionally divided by cost. `I` is not an
expected improvement and `F` is evaluated at the plug-in estimate.
