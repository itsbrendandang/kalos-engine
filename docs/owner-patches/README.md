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

## Bioprocess twin as a background job (design note, no patch)

`POST /api/twin/bioprocess` fits inside the request. It now stops at a 150 s wall-clock budget
(`kalos.twins.service.ROUTE_TIME_BUDGET_S`, docs/digital_twins.md 3.6 "Wall-clock budget"), but
accepted requests take up to 72 s on the review machine, above the 30 s many proxies cut at. Moving
the twin to the job queue is the fix for that. **No patch is supplied**: it needs a schema migration
and changes in five files, two of which are not editable in the review checkout, and a patch that
was never applied and tested would not be worth more than this note. What it needs:

- `kalos/storage/schema.py:128-129`: `jobs.campaign_id` is `NOT NULL` and `kind` has a `CHECK` on
  `JOB_KINDS`. A twin job has no campaign: add a `'twin'` kind and allow a null `campaign_id` for it
  (a migration).
- `kalos/jobs/queue.py`: every enqueue path resolves a campaign inside its transaction
  (`_enqueue_upload_job`, around line 462; `enqueue_reanalyze`, around line 582) and the job view
  reports `result_ref` only as `campaign_generation` (around line 370); `JOB_KINDS_PUBLIC` (line 326)
  lists `analysis`, `reanalyze`, `harmonize`. Add `enqueue_twin(store, tenant, request, requested_by)`
  that stores the validated request as the job input (same size cap and queue-depth checks, no
  campaign) and a result blob path in `result_ref`.
- `kalos/jobs/worker.py:153-176`: `run_job` reads `str(row["campaign_id"])` and dispatches only
  re-analysis vs upload. Add a `twin` branch that loads the input, calls
  `bioprocess_twin_report(request, time_budget_s=None)` with the twin's `tick` hook wired to the
  worker's `progress` (which raises `JobCancelled` / `JobStopped`; the hook added for the route budget
  is the same one), and writes the report as the result blob. `classify` needs `DataError` and
  `TwinError` mapped to a code.
- `kalos/jobs/runner.py:507-510` (forbidden here): `_notify_done` passes `row.get("campaign_id")` to
  the post-job hook; check every hook accepts `None`.
- `kalos/api/routers/jobs.py:459-469` (forbidden here): `GET /api/jobs/{job_id}` returns the job view
  only. Add `GET /api/jobs/{job_id}/result` (READ scope, tenant from the principal, 404 for another
  tenant's job) that serves a succeeded twin job's report.
- `kalos/api/routers/twin.py`: `POST /api/twin/bioprocess/jobs` (WRITE scope) validates the same
  `_TwinBody` and answers 202 with the job. Keep the synchronous route for small requests.
- Regenerate the three manifests (`scripts/export_scope_manifest.py`, `scripts/export_openapi.py`,
  `scripts/export_routes.py`).
