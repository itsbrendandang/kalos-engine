# Explorer data (`site/explorer.json`)

The static demo's Explorer workspace draws `site/explorer.json`. The file is written by
`scripts/export_site_explorer.py`, which runs the real engine (`kalos.optimization`
`Campaign` / `SearchSpace` / `Objective`). **Every dataset is synthetic:** the
"measurements" come from an invented formula plus seeded Gaussian noise. Nothing in the
file is a lab measurement, and it carries `"synthetic": true`.

## Datasets

| id | settings | runs | objective | what it shows |
|---|---|---|---|---|
| `medium` | six continuous (glucose, glutamine, asparagine, pH, temperature, seeding density) | 24 in 4 rounds (12 Sobol, then 3 x 4 by the engine) | titre, maximise | a model-based campaign |
| `mixed` | three continuous (feed volume, temperature-shift day, pH) and two categorical (basal medium, feed mode) | 20 in 3 rounds (10 Sobol, then 2 x 5) | peak viable cell density, maximise | a mixed space (one-hot in the map) |
| `thin` | four continuous | 6 in 1 round | ammonium, minimise | too little data: the engine fits no model, so nothing is predicted and the trust outcome is `not_judged` |

Each dataset holds every measured run with its round, the engine's next proposed batch,
and 3,072 to 4,096 candidate recipes from a seeded Sobol design (`SearchSpace.sample`).
Proposed and candidate recipes are scored by the surrogate the campaign's own strategy
fits (`Surrogate.posterior(observation_noise=True)`, the 90 % Gaussian interval whose
held-out coverage `Campaign.evaluate()` reports) and by that strategy's acquisition
(qLogNEI, log scale). Measured runs carry no prediction: there it would be an in-sample
fit. The interval is not claimed to be calibrated, and the engine gives no caveat text on
this path, so `trust.interval.caveat` is `null`.

`trust` is `Campaign.evaluate()`'s reliability decision, mapped to the canonical outcome
by `kalos.util.trust_vocabulary.canonical` (the engine's own word is kept in
`engine_state`). `reasons` lists the checks that failed (with the engine's fix) or were not
judged.

The map coordinates (`coords.pca`) are PCA, by numpy SVD, of the standardised settings
(one-hot for categoricals), never of outcomes. `nearest_measured_distance` is the
Euclidean distance in the same standardised space. On a space-filling design the
components carry nearly equal variance shares, so the axes are a navigation aid only.

## Regenerate

    KALOS_NO_PAID_CALLS=1 KALOS_TORCH_THREADS=1 .venv/bin/python scripts/export_site_explorer.py
    KALOS_NO_PAID_CALLS=1 KALOS_TORCH_THREADS=1 .venv/bin/python scripts/export_site_explorer.py --check

The run is seeded and deterministic (two runs give byte-identical files). It takes a few
minutes. `--check` regenerates the file in memory and exits 1 if the committed file
differs, ignoring only `engine.commit`. The tests are in `tests/site/test_site_explorer.py`.
The checks that refit or rerun the engine are marked `slow`.
