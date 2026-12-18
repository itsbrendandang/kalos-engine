# Patches for files the review branch did not edit

The December 2026 review left these files alone because they had uncommitted work in
another checkout. The guards they need are already enforced where the data is applied
(`kalos/normalize/unit_grounding.py`), so nothing is unsafe without them; they make the
refusal happen earlier and read better.

- `validators.patch`: `kalos/normalize/harmonize_llm.py` and `kalos/normalize/llm.py`
  refuse, at validation time, a unit or time value from the model that the sheet does not support.
- `harmonize_router.patch`: `kalos/api/routers/harmonize.py` passes the detailed refusal
  text to the client, where today it becomes the generic `invalid_spec` message.

Apply with `git apply docs/owner-patches/<name>.patch` once your own edits to those files
are committed, then delete this folder.

## Development demo route seeding

- `demo_routes_seed.patch`: `kalos/api/app.py` passes `seed=r` to `propose` in
  `_single_compute` (`GET /api/single`, disabled when `KALOS_ENV=production`) and to
  `propose_multiobjective` in `_multi_compute` (`GET /api/multi`, disabled when
  `KALOS_ENV=production`), so repeated identical calls in development mode do not draw
  from global `torch` RNG and return identical results.

## One state-directory resolver

- `state_dir.patch`: `kalos/api/app.py` takes `_STATE_DIR` from
  `kalos.config.state_dir.state_dir()` instead of reading `KALOS_STATE_DIR` itself. Same
  value, still read once at import time: the helper is exactly the old expression
  `Path(os.environ.get("KALOS_STATE_DIR", Path.home() / ".kalos"))`. After applying it,
  delete the `kalos/api/app.py` line from `ALLOWED_READERS` in
  `tests/contract/test_state_dir_single_resolver.py` (that test fails until you do, so
  the allow-list cannot go stale). `kalos/jobs/runner.py` needs no patch: it only WRITES
  the variable into the worker's environment, which the test does not count as a read.
