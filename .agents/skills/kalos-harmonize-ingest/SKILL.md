---
name: kalos-harmonize-ingest
description: Work on Kalos biomanufacturing packet harmonization, Top-3 CHO instrument parsers, time-series feature extraction, feed-mode resolution, LLM governance, anonymization redaction, and async harmonize jobs. Not for GP modeling or UI work.
---

# Kalos harmonize and instrument ingest

Read `AGENTS.md` and `docs/MIGRATIONS.md` before changing schema or ingest contracts.

## Core modules and ownership

- Multi-file packet bundling and size caps live in `kalos/ingest/packet.py`.
- Top-3 CHO instrument adapters live in `kalos/ingest/cho_parsers.py`:
  - Sartorius Ambr 15 / 250 multi-header and event exports
  - Eppendorf DASGIP / Sartorius MFCS `[Header]` / `[Data]` and `;`-delimited exports
  - Nova BioProfile FLEX2 / Beckman Vi-CELL BLU sample logs
- Generic upload parsing (`kalos/ingest/uploads.py`) invokes explicit-marker CHO detection only on `_parse_text`, keeping generic CSV/TSV uploads unchanged. Broad heuristics run on explicit CHO parser calls and packet ingestion (`kalos/ingest/packet.py`).
- Any truncated trailing extra cells must be reported with row/column locations in warnings rather than silently dropped, and `_drop_trailing_summary_rows` must stay restricted to the trailing summary block.
- Time-series extraction and feed aggregation live in `kalos/normalize/timeseries.py`.
- Declarative table join specs, wide-to-long unpivoting, and longitudinal assay summarization live in `kalos/normalize/harmonize_spec.py`.
- Local/remote LLM planning lives in `kalos/normalize/harmonize_llm.py`, `kalos/normalize/config.py`, and `kalos/providers/ollama_provider.py` (`seed: 0` default determinism).

## Critical contracts and safety rules

- **Layer boundaries:** `kalos/normalize` is in `libs` (cannot import `ingest`, `storage`, `analysis`, `campaigns`, `jobs`, `api`, or top-level `torch`/`pydantic`). Check with `scripts/import_layers.py` and `tests/test_core_torch_contract.py`.
- **Feed mode:** Under `feed_mode="auto"`, only auto-classify when the column header carries an unambiguous cumulative or bolus hint. Refuse ambiguous monotonic or reset-like series with a clear error naming the column and requiring explicit `feed_mode` (`"cumulative"` or `"bolus"`), mapped to HTTP `400` in `kalos/api/routers/harmonize.py`.
- **LLM governance:** Enforce `TenantGovernance.check_external_llm_allowed` before drafting specs with external providers (`kalos/api/routers/harmonize.py`).
- **Setup forwarding and provenance:** Never mutate stored campaign setup before sync analysis or async job enqueue succeeds (`kalos/jobs/queue.py`, `kalos/portal/job_worker.py`). Persist engine-computed `provenance.source_hashes` and `harmonize_spec` on both sync and async paths, and redact/alias raw identifiers whenever `anonymize=true`.

## Verification

```sh
/Users/brendandang/kalos/kalos-engine/.venv/bin/pytest -q \
  tests/test_harmonize_timeseries.py tests/test_harmonize_spec.py \
  tests/test_harmonize_llm.py tests/test_harmonize_api.py \
  tests/test_harmonize_hardening.py tests/test_cho_parsers.py
/Users/brendandang/kalos/kalos-engine/.venv/bin/python scripts/import_layers.py
```
