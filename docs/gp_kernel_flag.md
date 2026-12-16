# `KALOS_GP_KERNEL`: opt-in Matern kernel for the served analysis

Status: **off by default.** Setting `KALOS_GP_KERNEL=matern_dimscaled` makes every
continuous-input GP fit that does not name a kernel itself use an ARD Matern-5/2 kernel with a
dimension-scaled Gamma lengthscale prior (the prior shapes BayBE 0.15 uses by default) instead of
BoTorch's default RBF kernel. Sheets with categorical inputs are unaffected. Any other value
refuses to start. With the flag on, the surrogate cache is not used (it rebuilds the default
model).

The flag changes predictions, intervals and proposals. It does not change how intervals are
described: proposal intervals are still not calibrated.

## Scoreboard (`scripts/trust_golden.py`, eight synthetic sheets, one machine, 2026-12-16)

Both columns were recorded from the same working tree, one after the other, with
`trust_golden.py record --out`; the recordings are in
`benchmarks/results/kalos2/gp_kernel_flag/`. The committed fixture
`tests/fixtures/trust_golden.json` was **not** re-recorded, because the default is unchanged.
(That fixture already differs from this working tree with the flag off, by 113 to 173 leaf values
per sheet; the tree carries uncommitted edits unrelated to this flag, and the cause was not
investigated here.)

| sheet | verdict off -> on | CV Spearman off -> on | 95 % CI off | 95 % CI on | conformal q off -> on | first proposal std off -> on |
|---|---|---|---|---|---|---|
| batch_text (no input signal) | not-yet -> not-yet | -0.094 -> -0.021 | [-0.471, 0.254] | [-0.519, 0.387] | 1.8049 -> 1.8531 | 0.461 -> 0.381 |
| bioprocess_subset | not-yet -> not-yet | 0.268 -> 0.013 | [-0.131, 0.563] | [-0.395, 0.358] | 0.3937 -> 0.3828 | 0.103 -> 0.081 |
| campaign_rounds | not-yet -> not-yet | 0.549 -> 0.473 | [0.165, 0.818] | [0.044, 0.867] | 1.8217 -> 1.8566 | 0.238 -> 0.081 |
| jitter_reps (no input signal) | not-yet -> not-yet | -0.337 -> -0.320 | [-0.675, 0.254] | [-0.660, 0.311] | 2.3638 -> 2.3831 | 0.840 -> 0.650 |
| minimize | reliable -> reliable | 0.968 -> 0.958 | [0.858, 0.993] | [0.820, 0.990] | 1.2691 -> 1.3996 | 0.150 -> 0.171 |
| mixed_medium (categorical) | reliable -> reliable | 0.943 -> 0.943 | [0.813, 0.983] | [0.813, 0.983] | 0.2267 -> 0.2267 | 0.111 -> 0.111 |
| pure_noise (no input signal) | not-yet -> not-yet | -0.248 -> -0.322 | [-0.806, 0.178] | [-0.742, 0.089] | 2.1883 -> 2.3093 | 0.960 -> 0.929 |
| two_feature | reliable -> reliable | 0.991 -> 0.986 | [0.940, 0.999] | [0.903, 1.000] | 0.2975 -> 0.4151 | 0.101 -> 0.206 |

Leaf values changed per continuous sheet: 1420 to 1635. The categorical sheet's output with the
flag on is identical to the output with it off.

## Reading

- No verdict changes on any of the eight sheets. The three sheets with no input signal stay
  `not-yet` (no new false trust on these sheets).
- The scoreboard shows **no benefit** for the analysis pipeline. Held-out rank correlation is lower
  with the flag on for five of the seven continuous sheets and higher on two; the largest move is
  bioprocess_subset, 0.268 to 0.013. The conformal quantile is larger on six of seven. Eight
  sheets and single runs are too few to call any of these differences significant.
- The evidence for the Matern kernel is in a different setting: sequential optimisation regret on
  synthetic test functions (`docs/benchmark_results.md`), where it was significantly better than
  the RBF kernel on 2 of 10 problems alone and on 5 of 10 with a trust region. That does not
  transfer automatically to one-shot analysis of a small run sheet, and this scoreboard does not
  support turning the flag on by default.

Reproduce:

```
python scripts/trust_golden.py record --reason off --out /tmp/off.json
KALOS_GP_KERNEL=matern_dimscaled python scripts/trust_golden.py record --reason on --out /tmp/on.json
```
