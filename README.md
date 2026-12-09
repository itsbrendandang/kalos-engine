# Kalos engine

[![CI](https://github.com/itsbrendandang/kalos-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/itsbrendandang/kalos-engine/actions/workflows/ci.yml?query=branch%3Amain)

Closed-loop Bayesian optimization for bioprocess development. Upload a sheet of past runs, receive the next batch of recipes, record measured results, and iterate:

- **Harmonize:** Parse CSV/TSV/Excel run sheets, convert known units, classify every cell, and report unusable or censored (`<LOD`/`BLQ`) rows explicitly. Nothing is imputed.
- **Predict:** Fit a mixed continuous/categorical Gaussian process (BoTorch) and propose batches via noisy expected improvement accounting for in-flight runs, setup bounds, and linear/CQA constraints.
- **Validate:** Run leak-free grouped cross-validation across batch/plate/replicate structures, emit explicit `reliable` / `not_yet` / `refused` verdicts, and attach selection-aware 90%/95% conformal intervals with measured simulation caveats.

This repository is the headless Python package and FastAPI service (no UI; see [kalos-web](https://github.com/itsbrendandang/kalos-web)). **Early self-hosted software — not validated in a live wet lab.**

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12:

```bash
uv sync --python 3.11 --extra ml --extra portal
uv run python -m kalos.portal   # http://127.0.0.1:8050, OpenAPI at /docs
```

Analyze the bundled synthetic dataset in a second shell:

```bash
curl -F file=@examples/synthetic_bioprocess/synthetic_bioprocess.csv \
     -F target=titer_g_L http://127.0.0.1:8050/api/run
curl http://127.0.0.1:8050/api/latest
```

Without credentials configured, the server runs open on loopback only (`default` tenant). Off loopback, `KALOS_ENV=production` requires EdDSA JWKS or static bearer auth, `KALOS_CORS_ORIGINS`, and `KALOS_ANON_SALT`. See [`.env.example`](.env.example) and [`docs/HARDENING.md`](docs/HARDENING.md) for all configuration variables.

## Architecture

```text
kalos-web (Next.js proxy) ──EdDSA JWT──▶ kalos.api (FastAPI, tenant-scoped auth)
                                            ├── kalos.analysis + kalos.core (BoTorch GP, CV, conformal)
                                            ├── kalos.campaigns + kalos.jobs (loops, gates, worker)
                                            ├── kalos.ingest + kalos.validation + kalos.normalize
                                            └── kalos.storage (SQLite, schema v9, SHA-256 audit chain)
```

- `kalos/core/` & `kalos/analysis/`: GP surrogate, acquisition, grouped CV, conformal intervals, operating ranges, trust policy.
- `kalos/api/`, `kalos/campaigns/`, `kalos/jobs/`, `kalos/storage/`: FastAPI routers, campaign loop, stage gates, background worker, SQLite v9 migrations (`kalos/storage/migrations/`).
- `kalos/ingest/`, `kalos/validation/`, `kalos/normalize/`, `kalos/scale/`: Upload parsing, CHO instrument parsers, validation gate, packet harmonization, scale-up readout.
- `kalos/kit/`: Torch-free public helpers (`pip install -e .` has no `torch` dependency).
- `kalos/bench/`: Benchmark harness and blinded planted-fault suite (`kalos/bench/faults/`).
- `packages/kalos-assist/`: Optional grounded assistant & SOP drafting package, mounted automatically when installed.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for enforced import-layer rules (`scripts/import_layers.py`).

## Documentation

| Topic | Reference |
| --- | --- |
| Campaigns, loop, setup, gates, exports, track record | [`docs/CAMPAIGNS_API.md`](docs/CAMPAIGNS_API.md), [`docs/route-scopes.json`](docs/route-scopes.json) |
| Background jobs & worker | [`docs/JOBS.md`](docs/JOBS.md) |
| Clone registry & scale-up readout | [`docs/CLONES.md`](docs/CLONES.md), [`docs/SCALE_READOUT.md`](docs/SCALE_READOUT.md) |
| Auth (EdDSA JWT), hardening & uploads | [`docs/ENGINE_TOKEN.md`](docs/ENGINE_TOKEN.md), [`docs/HARDENING.md`](docs/HARDENING.md), [`docs/UPLOADS.md`](docs/UPLOADS.md) |
| Schema migrations & deployment | [`docs/MIGRATIONS.md`](docs/MIGRATIONS.md), [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md) |
| Validation evidence, benchmarks & planted faults | [`VALIDATION.md`](VALIDATION.md), [`BENCHMARK.md`](BENCHMARK.md), [`docs/PLANTED_FAULTS.md`](docs/PLANTED_FAULTS.md) |
| Optional assistant & local LLMs (Ollama / OpenAI-compatible) | [`docs/ASSISTANT.md`](docs/ASSISTANT.md) |

## Development

```bash
uv sync --python 3.11 --extra ml --extra portal --extra bench --extra dev --extra assist
uv pip install --no-deps -e packages/kalos-assist
uv run ruff check kalos/ tests/ examples/ packages/kalos-assist/
uv run mypy && uv run mypy packages/kalos-assist/kalos_assist
uv run pytest -n auto -m "not slow and not serial"   # fast PR suite
uv run pytest -m serial                              # determinism tests (never under xdist)
uv run python -m kalos.bench.faults all --tier fast --out /tmp/faults
```

PR CI runs `ruff`, `mypy`, `tests` + `packages/kalos-assist/tests` (`not slow and not serial` across 6 shards), and `serial` determinism tests; `main` runs the full suite including `@pytest.mark.slow`.

## Related repositories

- **[kalos-web](https://github.com/itsbrendandang/kalos-web)** — Next.js scientist-facing workbench talking to `kalos-engine` over an authenticated proxy.
- **[research-agent](https://github.com/itsbrendandang/research-agent)** — Literature synthesis worker exporting `kalos-literature/1` packs.

## License

Apache-2.0. See [`LICENSE`](LICENSE).
