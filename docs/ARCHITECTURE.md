# Architecture

How the engine is layered and where code lives.
The modules once in `kalos/portal/` now live in their layer packages (`util/`,
`config/`, `runtime/`, `ingest/`, `storage/`, `analysis/`, `campaigns/`,
`jobs/`, `api/`) behind two-line `kalos._moved` aliases at their old paths.

## Request path

```
kalos-web (Next.js, server-side proxy)
  └─ per-request EdDSA engine token (docs/ENGINE_TOKEN.md) or a static service token
       └─ api      verify token, resolve tenant + scopes (route scopes: docs/route-scopes.json)
            ├─ campaigns  campaign rules, runs, results, gates      ─┐
            ├─ jobs       long fits in a local worker process        ├─ analysis ─ core (GP, CV, conformal)
            └─ assist     grounded assistant (no numbers of its own) ─┘     │
                                                                      ingest (upload parsing)
       storage: <KALOS_STATE_DIR>/portal.db (SQLite, schema v8 on main; migrations: docs/MIGRATIONS.md)
```

## Layers (lowest first)

A layer may import only itself and the layers above it in this list. `api`
is the only exception: it may import every layer below it. Nothing imports
`api` or `bench`.

| Layer | Owns | Package | Compatibility shims |
|---|---|---|---|
| util | ids, JSON helpers, small numeric helpers | `kalos/util/` | `portal/{tenancy,serialization}.py` |
| data | anonymizer | `kalos/data/` | — |
| config | every `KALOS_*` read, deploy posture | `kalos/config/` (+ `envconfig.py`, `paid.py`) | `portal/config.py` |
| core | **the ML layer**: surrogate, optimizer, CV, conformal, gates, strain statistics | `kalos/core/` (+ `features/`, `versions.py`) | — (**not moved or renamed**) |
| libs | domain libraries | `normalize/`, `domains/`, `validation/`, `scale/`, `providers/` | — |
| runtime | heavy-work admission, body caps, the state-dir lock | `kalos/runtime/` | `portal/{busy,limits,engine_lock}.py` |
| ingest | upload parsing and its guards, cell typing | `kalos/ingest/` | `portal/{uploads,cells}.py` |
| storage | SQLite connection, migrations, SQL repositories | `kalos/storage/` | `portal/migrate.py` |
| analysis | one analysis of one sheet, no HTTP and no SQL | `kalos/analysis/` (`run.py`, `stages/`, `parts/`, `pipeline.py`, `setup_settings.py`, ...) | `portal/analysis.py`, `portal/analysis_parts/`, ... |
| campaigns | campaign rules: start, record, correct, fold, reanalyze, stages and gates, clones, history | `kalos/campaigns/` (`campaign.py`, `stages.py`, `clone_registry.py`, `records/`, ...) | `portal/campaign*.py`, `stages.py`, `clone_registry.py`, ... |
| jobs | background job queue, runner, reanalysis job | `kalos/jobs/` (`queue.py`, `runner.py`, `reanalyze.py`) | `portal/{jobs,job_runner,reanalyze_job}.py`; `portal/job_worker.py` stays real |
| assist | the grounded assistant, SOP drafts, retrieval, shared `embeddings.sqlite` cache | `kalos/assist/` | `assist/{routes,sop_routes}.py` |
| api | app factory, middleware, error envelope, routers, auth, response schemas | `kalos/api/` (`app.py`, `routers/`, `auth.py`, `jwt_auth.py`, `route_scopes.py`) | `portal/{app,auth*,*_api,*_routes}.py` |
| bench | benchmarks, planted-fault suite | `kalos/bench/` | — |
| kit | torch-free public facade | `kalos/kit/` | — |

`kalos/portal/` now serves as the compatibility package and process entrypoints:
two-line `kalos._moved` shims, `python -m kalos.portal` (`__main__.py`), and
`python -m kalos.portal.job_worker` (`job_worker.py`).

## Where new code goes

- **A new statistic or model behaviour:** `kalos/core/`. It has no HTTP, no SQL and no campaign concepts. It is a flagged change with a golden diff.
- **A new block in the analysis response:** `kalos/analysis/parts/`, as a function called by `kalos/analysis/stages/`.
  - Keep every random-number consumer in its existing call order.
- **New campaign behaviour or a new per-campaign record:** `kalos/campaigns/`.
  - Its SQL goes in `kalos/storage/` (a repository function).
  - A schema change goes in `kalos/storage/migrations/vN.py`, plus `docs/MIGRATIONS.md`.
- **A new route:** a router module under `kalos/api/routers/<resource>.py`.
  - The router parses, authorizes (`require_scope`), calls one service function and returns its result. It holds no domain logic.
  - Regenerate the contract files in the same commit: `scripts/export_scope_manifest.py`, `scripts/export_openapi.py`, `scripts/export_routes.py`.
- **A new `KALOS_*` setting:** read it through `kalos/config` (`kalos/envconfig.py` and `kalos/config/settings.py`), never with a bare `os.environ` lookup in domain code. Document it in `docs/HARDENING.md` or the relevant page.
- **Tests:** at the root of `tests/` (testing backwards-compatible `kalos.portal.*` imports through `kalos._moved`). Contract tests live in `tests/contract/`.

## Guards (tests/contract/)

| Guard | Fails when |
|---|---|
| `test_openapi_drift.py` (`docs/openapi.json`) | a route, parameter or schema changed without regenerating the file |
| `test_route_inventory.py` (`docs/routes.json`) | a route changed, disagrees with `docs/route-scopes.json`, or lives outside a router module |
| `test_import_layers.py` (`scripts/import_layers.py`) | **enforced (`ENFORCE = True`)**: a module is unplaced, or an import breaks the layer rules above |
| `test_module_aliases.py` (`kalos/_moved.py`) | a moved module's old path is not the very same module object |
| golden oracle (`scripts/golden.py`, `scripts/trust_golden.py`) | any analysis output differs from the golden baseline |

## Moving code

Every move is behaviour-preserving:
- `git mv`, with only import and asset-path adjustments in the moved file;
- an entry in `kalos._moved.MOVED`;
- a two-line shim left at the old path (`from kalos._moved import alias` / `alias(__name__)`). This makes the old path the same module object, so `monkeypatch.setattr(old_module, ...)` keeps working.
