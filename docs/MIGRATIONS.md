# portal.db schema migrations

`<KALOS_STATE_DIR>/portal.db` (default `~/.kalos/portal.db`) holds the campaign
loop: campaigns, their published analyses, the tenant's default campaign, and
an audit log. Its schema is versioned in `schema_migrations`. The code is
`kalos/portal/migrate.py`; the tests are `tests/test_campaign_schema_v2.py` and,
for v6, `tests/test_schema_v6.py`, for v7, `tests/test_schema_v7.py`, and for v8,
`tests/test_schema_v8.py` (run on a copy of a real v7 database).

| Version | Shape | Code |
| --- | --- | --- |
| v1 | `campaigns(tenant PRIMARY KEY, state, updated_at)`, one campaign per tenant; analyses in memory plus `latest/*.json` | before `feat/campaign-schema-v2` |
| v2 | `schema_migrations`, `campaigns`, `analyses`, `tenant_defaults`, `audit_log` (below) | `feat/campaign-schema-v2` |
| v3 | adds the `jobs` table (background jobs, `docs/JOBS.md`) | `feat/background-jobs` |
| v4 | adds two triggers on `audit_log` that reject UPDATE and DELETE (append-only; below) | `SCHEMA_VERSION = 4` |
| v5 | adds `run_results` (append-only result history) with UPDATE/DELETE triggers | `SCHEMA_VERSION = 5` |
| v6 | adds `campaign_settings` and `gate_decisions` (append-only stage gate decisions; below) | `SCHEMA_VERSION = 6` |
| v7 | adds `campaign_clones` (label-only clone registry) and `clone_titer_history` (append-only; below) | `SCHEMA_VERSION = 7` |
| v8 | adds `analysis_snapshots`, `run_predictions` and `run_folds` (append-only prediction history, BRE-32; below) | current (`SCHEMA_VERSION = 8`) |

Schema v8 carries the prediction history and track record (BRE-32, Crux Rank 2).
The remaining Crux items (result check, decision ledger) take v9 or later.

A v1 database has no `schema_migrations` table.

## Schema v2

- `schema_migrations(version PK, name, applied_at)`.
- `campaigns(id PK, tenant, name, state, generation, created_by, created_at, updated_at, archived_at, UNIQUE(id, tenant))`.
  `id` is `cmp_` plus 32 lowercase hex characters (a uuid4). `state` is the v1
  JSON blob, unchanged, including its `generation` token. The `generation`
  column mirrors that token so the store's compare-and-swap is plain SQL. A
  NULL `state` is a campaign that exists but has never been seeded.
- `analyses(campaign_id PK, tenant, state, dataset, campaign_generation, updated_at)`,
  `FOREIGN KEY (campaign_id, tenant) REFERENCES campaigns(id, tenant)`. This is
  what `/api/latest` serves. It replaces the in-memory map and the
  `latest/*.json` files.
- `tenant_defaults(tenant PK, campaign_id)`, with the same composite FK. The
  legacy single-campaign routes (`/api/run`, `/api/latest`, `/api/campaign`,
  `/api/campaign/start|result|reanalyze`) act on this campaign. The first
  upload creates it.
- `audit_log(id, ts, tenant, subject, auth_method, action, campaign_id, job_id, outcome, request_id, detail)`.
  It holds identifiers and short codes, never tokens, uploaded data or file
  names.

Every connection sets `PRAGMA foreign_keys = ON` and `busy_timeout = 5000`.
The file is in WAL mode. The composite foreign keys mean an analysis or a
default can only point at a campaign of the same tenant.

## Schema v3: background jobs

Schema v3 adds one table, `jobs`, for the background-job queue (docs/JOBS.md).
The change is additive: no v2 table is altered, and no data moves.

- `python -m kalos.portal.migrate up` brings a v2 database to v3. It takes an
  online backup first, named `portal.db.pre-v3-<UTC timestamp>` (a v1 database
  gets `pre-v2-...` and goes through v2 to v3 in the same transaction), then
  creates the table and its two indexes in one `BEGIN IMMEDIATE` transaction.
- A v3 database is a no-op for `up`. The engine runs the same check at startup.
- `python -m kalos.portal.migrate down` steps back ONE version (v3 -> v2). It
  renames `jobs` to `jobs_v3_rolledback` rather than dropping it, so the queue
  history is kept. `down --to 1` steps all the way back.
- Job input files are NOT in the database: they live under
  `<KALOS_STATE_DIR>/jobs/`. A rollback leaves them in place; the next engine
  start with jobs enabled sweeps any that no live job refers to.
- `down` is for running OLDER code, which does not know the `jobs` table. An
  engine started on a v2 database migrates it back to v3 (with a fresh
  `pre-v3` backup), so do not start the new engine after a rollback you did not
  intend to undo.

Restoring the `pre-v3` backup gives the exact pre-upgrade state, as for v2.

## Refusals that come before any change

The version row is not the only evidence of a schema. Three shapes are refused
with `SchemaError`, and the refusal happens before a backup is taken or any table
is renamed. `up`, `up --dry-run`, `down` and the engine's startup all refuse them:

- **v2 tables but no version row.** `analyses`, `tenant_defaults` or `jobs` exist,
  and `schema_migrations` is missing or empty. Reading it as v1 would rename
  `campaigns` and break the foreign keys that name it, so the migration does not
  guess the version.
- **A recorded version whose tables do not match it** (for example, version 3 with a
  v1-shaped `campaigns`, or version 4 without the audit triggers). `dry-run` checks
  the shape too, so it no longer reports "nothing to do" for a database the engine
  refuses to start on.
- **A version newer than this code.**

The rename-based repair of an incompatible `campaigns` table (`campaigns_backup_N`)
runs only on a database read as v1 or v0. It is not run on any v2+ database.
`status` runs the same checks read-only. When one fails it prints
`SHAPE CHECK FAILED: the engine would refuse to start on this database.`, the
reason, and exits with code 2 (0 when the shape check passes). Repair of a refused
database is a manual step on a copy, with the engine stopped.

### Stuck shape

The specific shape `schema_migrations` = v2 or later, a live `campaigns` table
without the v2 columns (usually the v1 shape), and a `campaigns_backup_N` table
that has the v2 columns (foreign keys in `analyses` / `tenant_defaults` may name
it) is reported as `STUCK SHAPE` by `status`, `up --dry-run`, `up` and the
engine's startup (`StuckShapeError`, a `SchemaError`). The message names the
backup table, the tables whose foreign keys point at it, and the recommended
recovery. Nothing is repaired automatically. Recovery, with the engine stopped:

1. **Repair a copy.** `sqlite3 portal.db ".backup /scratch/portal.db"`, repair the
   copy by hand, check it with
   `python -m kalos.portal.migrate status --db /scratch/portal.db` (exit 0), and
   only then put it in place. Keep the original file.
2. **Or start from a fresh state directory** (`KALOS_STATE_DIR` set to a new empty
   directory) and import the campaign data. There is no import command yet: read
   the rows from the `campaigns_backup_N` table with `sqlite3` and re-enter them.

## Schema v8: prediction history

Before v8 a started run's recorded prediction lived only in the campaign state
blob, and a fold (`commit_fold`) drops measured runs from `pending`: the run lost
its prediction, its band and its run id, and `analyses` kept only the newest
analysis. Schema v8 adds three append-only tables, each with the same
two-trigger guard as `gate_decisions` (`<table> is append-only: UPDATE is
rejected`, and DELETE), and each with `FOREIGN KEY (campaign_id, tenant)` to
`campaigns (id, tenant)`. Code: `kalos/portal/prediction_history.py`; routes:
`kalos/portal/history_api.py` (docs/CAMPAIGNS_API.md, "Prediction history and
track record").

- `analysis_snapshots(id, tenant, campaign_id, round, kind, campaign_generation,
  analysis_sha256, provenance_sha256, input_sha256, engine_version, dataset,
  n_rows, n_proposals, analysis_bytes, analysis, created_at)`: every published
  analysis, its text stored byte for byte with its sha256. `kind IN ('upload',
  'reanalyze', 'publish', 'migrated_v7')`. Written in the transaction that
  publishes the analysis (`CampaignStore._write_analysis`), so a rolled-back
  publish leaves no snapshot. Index `analysis_snapshots_campaign_idx (tenant,
  campaign_id, id)`.
- `run_predictions(id, tenant, campaign_id, run_id, round, seed_id, source,
  pred_source, recipe, available, unavailable_reason, pred, std, lo_90, hi_90,
  method_90, basis_90, caveat_code_90, caveat_90, lo_95, hi_95, method_95,
  basis_95, caveat_code_95, caveat_95, band_lo, band_hi, band_coverage,
  band_method, band_basis, band_caveat_code, band_caveat, model_version, provenance_sha256,
  analysis_generation, proposal_index, analysis_sha256, analysis_snapshot_id,
  recorded_at)`: one row per started run (`UNIQUE (tenant, campaign_id,
  run_id)`), written in the transaction that starts it. The mean and sd, the
  per-proposal 90% and 95% intervals with their method, coverage basis and the
  caveat the engine served with each (code + message, copied verbatim), the
  global conformal band with its coverage basis and caveat (the analysis's
  `conformal_caveat`), the engine version, the round, the upload it belongs
  to (`seed_id`, a random id each upload writes into the campaign state; a
  re-upload restarts the round count) and the sha256 and snapshot id of the
  analysis it was read from. CHECKs: an `available` row has a mean; an
  unavailable row (the recipe is not a published proposal, or the run predates
  predictions at start) has a non-blank reason; an interval has both ends or
  neither. `source IN ('start', 'migrated_v7_state')`. Index
  `run_predictions_campaign_idx (tenant, campaign_id, round, id)`.
- `run_folds(id, tenant, campaign_id, run_id, round_started, folded_in_round,
  result_version, value, measured_at, analysis_snapshot_id, folded_at)`: one
  row per run a fold wrote into `base_rows`: the value, and the `run_results`
  version it came from (`UNIQUE (tenant, campaign_id, run_id)`).
- Result versions and corrections stay in `run_results` (v5): append-only, a
  correction needs a reason. v8 does not copy them; `run_predictions` and
  `run_folds` tie each version to its run, round and prediction after the fold.

`up` from v7 takes a `pre-v8-<ts>` backup and, in one `BEGIN IMMEDIATE`
transaction, creates the tables, indexes and triggers and then COPIES what v7
still holds. Rows are read; none is changed:

- each campaign's published analysis becomes one snapshot (`kind =
  'migrated_v7'`), with the round of the in-flight runs that record they were
  started from it (else round NULL);
- each in-flight run (`pending`) becomes one `run_predictions` row (`source =
  'migrated_v7_state'`) carrying the block v7 recorded at start. Its
  `recorded_at` is the block's own `recorded_at`, else the run's `created_at`
  (the block is written when the run starts); only a run with neither gets the
  migration time, which is later than any result it already has, so it is never
  scored. A run started before predictions were recorded gets `available = 0`
  with the reason. Caveats come from the block's interval copy, or from the
  analysis the run records it was started from;
- runs v7 already folded lost their predictions: nothing is invented for them.
  The track record lists those rounds under `rounds_without_record`;
- a campaign state that is not valid JSON is skipped with a warning.

The copy uses its own frozen extraction and INSERT statements inside
`migrate.py` (not the live write path in `prediction_history.py`), so later
changes to the live code never change what this step does.

`down` (v8 -> v7) takes a `pre-down-<ts>` backup, drops the six triggers and two
indexes, and renames the tables to `<name>_v8_rolledback` with every row kept. A
v7 engine runs on the result (the `seed_id` key in the campaign state is
ignored by v7), and drops predictions again at its next fold. A later `up`
creates fresh tables and copies the then in-flight runs again; a second `down`
renames to `<name>_v8_rolledback_2`, and so on.

The v7 -> v8 step is tested on a copy of a real v7 database
(`tests/fixtures/portal_v7.db`, produced by running the v7 engine over HTTP;
`tests/fixtures/make_portal_v7_db.py`): backup verified, every v7 row unchanged,
the copied rows match the state blobs, down/up/down, and the engine keeping a
migrated run's prediction through its next fold.

## Schema v7: clone registry and clone titer history

Schema v7 adds two tables (docs/CLONES.md). Both carry
`FOREIGN KEY (campaign_id, tenant)` to `campaigns (id, tenant)`.

- `campaign_clones(tenant, campaign_id, label, fields, status, updated_at,
  updated_by)`, `PRIMARY KEY (tenant, campaign_id, label)`. `label` is 1..64
  characters (CHECK); `status IN ('lead', 'backup', 'retired', 'candidate')`;
  `fields` is a JSON object of allowlisted LABELS only (host, parent cell bank,
  construct id, phenotype, product, passage at banking, note). Like
  `campaign_settings`, it lives outside the campaign state blob, so an edit never
  mints a campaign generation. Accessor: `kalos/portal/clone_registry.py`.
- `clone_titer_history(id, tenant, campaign_id, label, recorded_at, measured_on,
  basis, value, unit, scale_label, age_kind, age_value, source_note, actor,
  previous_id, reason)`: append-only measured values per clone. `basis IN
  ('harvest_titer', 'qP', 'space_time_yield')`, `age_kind IN ('passage',
  'generation', 'pdl')`; a row with `previous_id` (a correction) must carry a
  non-blank `reason` (CHECK). The same two-trigger guard as `run_results` rejects
  UPDATE and DELETE (`clone_titer_history is append-only: ...`). Index
  `clone_titer_history_label_idx (tenant, campaign_id, label, id)`.
- `up` from v6 takes a `pre-v7-<ts>` backup and creates both tables, the index and
  the triggers in one transaction. No existing row is read or changed.
- `down` (v7 -> v6) takes a `pre-down-<ts>` backup, drops the two triggers and the
  index, and renames the tables to `campaign_clones_v7_rolledback` and
  `clone_titer_history_v7_rolledback` with every row kept. A v6 engine runs on the
  result. A later `up` creates fresh, empty v7 tables (rows are not merged back); a
  second `down` renames to `<name>_v7_rolledback_2`, and so on.

## Schema v6: campaign settings and stage gate decisions

Schema v6 adds two tables. Both carry `FOREIGN KEY (campaign_id, tenant)` to
`campaigns (id, tenant)`, so a row can only point at a campaign of its own tenant.

- `campaign_settings(campaign_id, tenant, kind, value, updated_at, updated_by)`,
  `PRIMARY KEY (campaign_id, tenant, kind)`, `kind IN ('setup', 'stages')`. One JSON
  document per campaign and kind (goal and boundaries; editable stage definitions).
  It lives outside the campaign state blob, so editing it never mints a new campaign
  generation. Accessor: `kalos/portal/campaign_settings.py` (tenant-scoped; a
  foreign or missing campaign is `CampaignNotFound`, an archived one refuses writes,
  a document over 64 KiB of JSON is refused).
- `gate_decisions(id, tenant, campaign_id, gate, decision, note, evidence,
  decided_by, auth_method, decided_at)`: the append-only record of HUMAN go/no-go
  decisions. `decision IN ('go', 'no_go', 'pending')`; `note` is NOT NULL and must
  not be blank (CHECK). The same two-trigger guard as `audit_log` rejects UPDATE and
  DELETE (`gate_decisions is append-only: ...`); a gate's current decision is its
  newest row. Index `gate_decisions_campaign_idx (tenant, campaign_id, gate, id)`.
- `up` from v5 takes a `pre-v6-<ts>` backup and creates both tables, the index and
  the triggers in one transaction. No existing row is read or changed.
- `down` (v6 -> v5) takes a `pre-down-<ts>` backup, drops the two triggers and the
  index, and renames the tables to `campaign_settings_v6_rolledback` and
  `gate_decisions_v6_rolledback` with every row kept (the dry-run plan prints the
  row counts). A v5 engine runs on the result; nothing it reads changed.
- A later `up` creates fresh, empty v6 tables; the rolled-back rows are not merged
  back (copy them by hand if needed). A second `down` never reuses a name: it
  renames to `<name>_v6_rolledback_2`, `_3`, and so on, as the plan shows.

## Schema v5: append-only result history

Schema v5 adds one table, `run_results`, with the same two-trigger guard as
`audit_log` (`run_results is append-only: UPDATE is rejected`, and DELETE).

- One row per submitted value of a pending run: `(tenant, campaign_id, run_id,
  version, value, previous_value, reason, actor, auth_method, recorded_at)`,
  `UNIQUE (campaign_id, tenant, run_id, version)`, and `FOREIGN KEY (campaign_id,
  tenant)` to `campaigns`.
- A CHECK refuses a version above 1 with no reason, so the rule holds even for a
  statement that bypasses the store.
- Nothing is copied or rewritten. The campaign state blobs keep each run's current
  value, so the fold and the v4 code read it as before.
- `up` from v4 takes a `pre-v5-<ts>` backup and creates the table in one
  transaction. A v4 campaign whose run was measured before v5 has a value and no
  history rows. Its next submission is version 1, it records the value it replaces
  in `previous_value`, and it needs a reason (the store rule, since a value exists).
- `down` (v5 -> v4) drops the triggers and renames `run_results` to
  `run_results_v5_rolledback`. The history is kept, and the v4 engine still reads the
  current values from the blobs.
  A later `up` creates an empty `run_results`: numbering restarts at version 1, and
  the earlier history stays in `run_results_v5_rolledback` (not merged back).

## Schema v4: append-only audit log

Schema v4 adds no table and changes no row. It adds two triggers on
`audit_log`:

- `audit_log_no_update` (BEFORE UPDATE) and `audit_log_no_delete` (BEFORE DELETE)
  both `RAISE(ABORT, ...)`. The engine sees `sqlite3.IntegrityError` with the
  message `audit_log is append-only: UPDATE is rejected` (or `DELETE`). The row is
  unchanged.
- A statement that matches no row (for example, a DELETE with a WHERE clause that
  selects nothing) runs without error, as in any SQLite trigger.
- The engine has no delete path for audit rows. The retention setting archives
  rows and never deletes them (docs/HARDENING.md, "Audit retention").
- Do not use SQLite's `REPLACE` conflict resolution on `audit_log`. With
  `recursive_triggers` off, a REPLACE removes a row without firing the DELETE
  trigger. The engine does not use it.

`up` from v3 takes a verified backup named `portal.db.pre-v4-<UTC timestamp>` and
creates the triggers in one `BEGIN IMMEDIATE` transaction. A v3 database that is
already at v4 is a no-op.

`down` (v4 -> v3) drops the two triggers and forgets version 4. No row is touched.
Rolling back past v4 removes the append-only guard, so it is a decision for the
operator, with the `pre-down-<ts>` backup in hand. `down --to 3` stops at v3.

The v3 -> v4 migration is tested on a copy of a v3 database (up, down, up again,
audit rows unchanged, the source file never opened for writing):
`tests/test_audit_append_only.py`.

## What the v1 -> v2 migration does

It runs on its own when the engine first opens a v1 database
(`CampaignStore.__init__` calls `ensure_schema`). An operator can also run it
ahead of time with the CLI. Either way it does the following:

1. Reads the version, without writing. A v2 database is a no-op, which makes
   the migration idempotent. A version newer than the code makes it refuse to
   start (`SchemaError`).
2. Takes an online SQLite backup (the backup API, safe while other connections
   are open) to `portal.db.pre-v2-<UTC timestamp>` next to the database. The
   copy is written under a `.tmp` name, checked with `PRAGMA quick_check` and
   a table-set comparison, given the database's file mode, and only then
   renamed. **If the backup fails, the migration aborts and the database is
   left exactly as it was** (`MigrationError`, and the engine does not start).
3. Runs one `BEGIN IMMEDIATE` transaction:
   - It re-checks the version, in case another process migrated in the
     meantime.
   - A `campaigns` table of the wrong shape (for example, the composite-key
     table from an unmerged multi-campaign branch) is renamed to
     `campaigns_backup_N`. Its newest row per tenant is carried over, the same
     repair the v1 store did.
   - `campaigns` is renamed to `campaigns_v1`, or `campaigns_v1_2` and so on
     if that name is taken. **It is kept, not dropped.**
   - The v2 tables are created.
   - Each v1 row becomes one campaign named `Imported campaign`, with
     `created_by = 'migration:v2'` and `created_at = updated_at = the v1
     updated_at`. The state blob is copied byte for byte, corrupt JSON
     included, and the campaign becomes that tenant's default.
   - A tenant id that fails `^[A-Za-z0-9_-]{1,64}$` is imported **unchanged**,
     with a warning. It is never renamed, merged or overwritten. Auth refuses
     such ids, so the campaign can't be reached through the API until an
     operator deals with it, but no data is lost.
   - `latest/*.json` files are imported into `analyses`, but only when the
     filename maps to exactly one tenant (see the table below).
   - It records `schema_migrations(2, ...)`.

   Any error rolls the whole transaction back.
4. Switches the file to WAL, after the commit. The pragma rewrites the file
   header, so it waits until the migration has succeeded.

Every warning (repairs, corrupt rows, odd tenant ids, skipped files) is logged
at WARNING on the `kalos.portal` logger.

### `latest/*.json` import rules

The files are read, never moved, renamed or deleted.

| File | Result |
| --- | --- |
| `t-<hex>.json` (the PR #86 name: hex of the tenant's UTF-8 bytes) | Imported for the decoded tenant. |
| `t-<hex>.json` whose stem is also a v1 tenant id | Skipped as ambiguous. |
| `<name>.json` from before PR #86, `<name>` without `_` | Imported for tenant `<name>`. The old sanitiser only ever wrote `_`, so such a name was never rewritten. |
| `<name>.json` from before PR #86, `<name>` containing `_` | Skipped as ambiguous: `acme_bio.json` may belong to `acme_bio` or to `acme/bio`. |
| Both a `t-<hex>` file and an old-style file for one tenant | The `t-<hex>` file is imported (it is the one the code was serving). The other is skipped. |
| Corrupt JSON, or not a JSON object | Skipped. |
| A tenant with an analysis file but no v1 campaign | An unseeded default campaign is created to own the analysis. `/api/latest` keeps serving it, and `/api/campaign` still reports `has_campaign: false`, as it did on v1. |

## Runbook

The examples assume the compose layout (`KALOS_STATE_DIR=/home/kalos/.kalos`).
Add `--state-dir DIR` or `--db PATH` to target another location.

### Before upgrading

1. Make sure the regular backup sidecar has a recent `portal.db` backup
   (deploy/RUNBOOK.md).
2. Preview the migration. This writes nothing and takes no backup:

   ```sh
   python -m kalos.portal.migrate status
   python -m kalos.portal.migrate up --dry-run
   ```

   Check the tenant count and any `warn:` or `skip:` lines.
3. Make sure the state directory has room for one more copy of `portal.db`.

### Upgrade

Either deploy the new engine and let it migrate on first start, or migrate
explicitly with the engine stopped:

```sh
python -m kalos.portal.migrate up
python -m kalos.portal.migrate status    # expect: schema version: v8; journal_mode=wal
```

Keep the `portal.db.pre-v2-<ts>` ... `pre-v8-<ts>` copy (whichever apply) until the release is accepted.

### Verify

- `/readyz` returns `{"status": "ok"}`.
- Each tenant's `GET /api/campaign` shows the same `round`, `n_base` and
  pending runs as before.
- `GET /api/latest` shows the same dataset, except for files the migration
  reported as skipped.

### Roll back, option A: `down` (keeps work done on v2)

Stop the engine first. A running v2 process would see its tables vanish.

```sh
python -m kalos.portal.migrate down --dry-run   # the plan
python -m kalos.portal.migrate down
```

`down` does the following:

- Takes a `portal.db.pre-down-<ts>` backup.
- Rebuilds the v1 `campaigns(tenant PK, state, updated_at)` from each tenant's
  default campaign. A tenant whose default is unseeded gets its newest seeded,
  non-archived campaign instead, and a tenant with none gets no row.
- Renames every v2 table to `<name>_v2_rolledback` (nothing is dropped, so
  non-default campaigns stay recoverable) and drops only the v2 indexes.
- Writes each tenant's default analysis to `latest/t-<hex>.json`, moving any
  existing file aside to `<name>.pre-down-<ts>`.

The database stays in WAL mode, which the v1 code handles transparently. Then
deploy the previous engine.

Starting a v2 engine again later re-runs the migration. It takes a fresh
backup, and the second v1 copy becomes `campaigns_v1_2`.

#### Caveat: a rollback past v3 leaves `jobs_v3_rolledback` pointing at a renamed table

This applies when `down` goes from v3 all the way to v1 (`down --to 1`, or two
`down` steps). The v3 -> v2 step renames `jobs` to `jobs_v3_rolledback`. Its
foreign key still names the live parent, `campaigns (id, tenant)`, at that
point. The v2 -> v1 step then renames that parent to `campaigns_v2_rolledback`.
SQLite rewrites foreign-key references inside other tables on a rename, so the
rolled-back copy now reads `REFERENCES "campaigns_v2_rolledback" (id, tenant)`.

- The data is intact. Every job row is still in `jobs_v3_rolledback`, and
  `PRAGMA foreign_key_check` passes, because the parent it names exists.
- The copy is not self-consistent. Its foreign key names a table whose name
  says it was rolled back, not the live `campaigns`. Nothing in the v1 engine
  reads that table, so this has no effect on the running service. It matters
  only if someone restores the copy or inspects it by hand.
- The fix is optional. To remove the dangling reference, rebuild the copy
  without its foreign-key constraints (create a table with the same columns and
  no `FOREIGN KEY` clauses, copy the rows, drop the old copy, rename the new
  one), with the engine stopped and a backup taken first. Or leave the copy as
  it is. Do not bring the copy back by renaming it to `jobs`: the foreign key
  would still name the wrong table. A later `up` creates an empty `jobs` table
  and does not move the history; if the history must be live again, restore
  the `pre-v3` backup.

### Roll back, option B: restore the pre-v2 backup (exact pre-upgrade state)

Use this if `down` is not an option. It loses every write made since the
upgrade.

```sh
# engine stopped
mv portal.db portal.db.failed-v2
# keep the WAL with its database (SQLite pairs them by name)
[ -f portal.db-wal ] && mv portal.db-wal portal.db.failed-v2-wal
rm -f portal.db-shm
cp portal.db.pre-v2-<ts> portal.db
chown 10001:10001 portal.db             # compose layout
```

Then deploy the previous engine. The `latest/` files were never touched, so the
v1 code serves them as before.

### Failure modes

| Symptom | Meaning | Action |
| --- | --- | --- |
| `MigrationError: backup ... failed` at startup | The backup could not be written or verified (disk full, permissions). Nothing was changed. | Fix the disk or permissions and restart. |
| `SchemaError: ... newer than this code` | An older engine was started on a newer database. | Deploy the newer engine, or run `down` with the newer code. |
| `SchemaError: ... does not have the v2 shape` | Tables were changed by hand after the migration. | Restore the pre-v2 backup, or repair by hand. |
| `database is locked` during `up`/`down` | Another process holds the write lock for longer than `busy_timeout`. | Stop the engine and retry. |

## Operational notes

- **WAL and the backup sidecar.** `deploy/backup/backup.sh` uses
  `sqlite3 .backup`, which is correct for WAL too. Its comments still describe
  rollback-journal mode. The sidecar mounts the state volume read-only, and
  SQLite can read a WAL database from a read-only mount only while the
  `-wal`/`-shm` files exist. This has **not been verified** on the compose
  stack yet (see the PR).
- Backups and `.pre-*` copies contain tenant data. They get the database's
  file mode, so keep the state directory `0700`.
- `audit_log` grows without bound. The engine never deletes it (schema v4). The optional archive copies old rows to `<state dir>/audit-archive/`; it does not free space in `portal.db`. Physical removal is a separate decision and needs its own reviewed migration.

## PostgreSQL schema parity and migration alignment

SQLite is the only storage backend the engine uses. `get_campaign_store` always returns the SQLite `CampaignStore`, and the job runner always uses the SQLite queue; setting `KALOS_DB_BACKEND` or `KALOS_JOB_BACKEND` has no effect on a running engine. Schema v8 parity for PostgreSQL is provided by [`kalos/storage/postgres_store.py`](../kalos/storage/postgres_store.py) (`PG_SCHEMA_STATEMENTS` / `PostgresCampaignStore.ensure_schema()`) and [`kalos/jobs/pg_queue.py`](../kalos/jobs/pg_queue.py) (`PostgresJobQueue.ensure_schema()`), which are constructed only by `create_campaign_store_from_env` / `create_job_queue` (`KALOS_DB_BACKEND=postgres` / `KALOS_JOB_BACKEND=postgres` with `KALOS_PG_DSN` or `DATABASE_URL`). Nothing in the app calls those factories yet; only the tests do.

Testing: the store and queue tests run in CI against an in-memory stand-in (`_InMemoryPGDB`) that matches the module's own SQL, so they do not prove the SQL is valid PostgreSQL. The one real-instance test, `tests/test_audit_verify_and_pg.py::test_postgres_real_instance_append_only_triggers_and_chain` (append-only triggers reject UPDATE/DELETE, hash-chain verification), runs only when `KALOS_TEST_PG_DSN` points at a disposable PostgreSQL database and is skipped otherwise. CI does not provision PostgreSQL or set `KALOS_TEST_PG_DSN`, so that test is skipped in CI.

### SQLite v8 -> PostgreSQL DDL mapping

- **Identity primary keys:** SQLite `INTEGER PRIMARY KEY AUTOINCREMENT` maps to PostgreSQL `BIGINT GENERATED BY DEFAULT AS IDENTITY PRIMARY KEY` on `audit_log`, `run_results`, `gate_decisions`, `clone_titer_history`, `analysis_snapshots`, `run_predictions`, and `run_folds`.
- **Timestamps and floating-point metrics:** SQLite `REAL` maps to `DOUBLE PRECISION`.
- **Append-only enforcement:** SQLite `BEFORE UPDATE` / `BEFORE DELETE` `RAISE(ABORT, ...)` triggers map to the shared PL/pgSQL trigger function `kalos_reject_append_only()` attached via `BEFORE UPDATE OR DELETE` triggers (`audit_log_no_mutate`, `run_results_no_mutate`, `clone_titer_history_no_mutate`, `analysis_snapshots_no_mutate`, `run_predictions_no_mutate`, `run_folds_no_mutate`).
- **Audit hash-chain concurrency:** SQLite relies on single-writer `BEGIN IMMEDIATE` serialization. PostgreSQL `PostgresCampaignRepo.insert_audit_row` acquires a transaction-scoped, tenant-hashed advisory lock (`SELECT pg_advisory_xact_lock(...)`) before reading the latest tenant row (`ORDER BY id DESC LIMIT 1 FOR UPDATE`), preventing concurrent per-tenant `audit_log` hash-chain forks without locking across unrelated tenants.
- **Settings and gate parity:** `PostgresCampaignStore.put_setting` emits `campaign.{kind}.delta` audit entries using canonical compact JSON SHA-256 hashes (`sort_keys=True, separators=(",", ":")`), and `PostgresCampaignStore.record_gate_decision` enforces stage-key membership, `MAX_DECISIONS_PER_CAMPAIGN`, and `critical` blocker checks (`override=True` + non-empty `override_reason`) before inserting.

### Running PostgreSQL migrations

`PostgresCampaignStore.ensure_schema()` and `PostgresJobQueue.ensure_schema()` are idempotent (`CREATE TABLE IF NOT EXISTS`, `CREATE INDEX IF NOT EXISTS`, `CREATE OR REPLACE FUNCTION`, `DROP TRIGGER IF EXISTS ... CREATE TRIGGER`, `ON CONFLICT (version) DO NOTHING` on `schema_migrations` version `8`). When adopting PostgreSQL or upgrading from an earlier PostgreSQL schema revision, run `ensure_schema()` once under a role with DDL privileges in the target database before starting multi-replica workers, and verify append-only triggers against a live PostgreSQL instance (e.g., via `KALOS_TEST_PG_DSN`).
