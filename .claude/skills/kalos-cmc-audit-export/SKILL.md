---
name: kalos-cmc-audit-export
description: Work on Kalos Stage-6 ICH Q8/Q9/Q11 CMC dossiers, multi-CQA NOR/PAR operating ranges, SHA-256 audit-chain verification, append-only settings deltas, Postgres parity, and HTTP manifest exports. Not for GP acquisition internals.
---

# Kalos CMC packages, audit verification, and storage

Read `AGENTS.md` and `docs/MIGRATIONS.md` before modifying exports, audit logs, or database schemas.

## Core modules

- Joint multi-CQA NOR vs PAR operating range computation lives in `kalos/analysis/operating_ranges.py` (`calibrate_uncertainty` defaults OFF; multi-CQA joint feasibility labels `joint_method: "product_of_independent_marginals"` with an explicit independence caveat).
- Stage-6 CMC package export (`POST /api/campaigns/{id}/export/cmc-package` and download) and `GET /api/audit/verify` live in `kalos/api/routers/exports.py`, backed by `kalos/storage/blob_store.py`.
- Append-only `setup` and `stages` audit deltas (`compute_setting_delta`) live in `kalos/campaigns/campaign_settings.py` using canonical JSON (`sort_keys=True, separators=(",", ":")`).
- Tenant audit-chain verification lives in `kalos/storage/campaign_repo.py` and `kalos/storage/audit_chain.py`.
- Postgres queue and repository parity live in `kalos/jobs/pg_queue.py` and `kalos/storage/postgres_store.py` (advisory xact lock on audit append, canonical JSON hashes, full gate blocker checks).

## Provenance and contract rules

- **Verified vs caller-supplied provenance:** Read verified engine provenance strictly from stored analysis (`analysis["harmonize"]["provenance"]["source_hashes"]` and stored `harmonize_spec`). Keep any caller-supplied provenance in separate fields tagged `caller_supplied: True, unverified: True`, and preserve anonymization when `anonymized=True`.
- **Regenerate all 3 HTTP manifests** whenever routes, request schemas, response models, or auth scopes change:

```sh
/Users/brendandang/kalos/kalos-engine/.venv/bin/python scripts/export_scope_manifest.py
/Users/brendandang/kalos/kalos-engine/.venv/bin/python scripts/export_openapi.py
/Users/brendandang/kalos/kalos-engine/.venv/bin/python scripts/export_routes.py
```

## Verification

```sh
/Users/brendandang/kalos/kalos-engine/.venv/bin/pytest -q \
  tests/test_cmc_package_export.py tests/test_audit_verify_and_pg.py \
  tests/contract/test_import_layers.py tests/test_route_scopes.py \
  tests/test_web_contract.py
```
