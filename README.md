# Kalos Engine

[![CI](https://github.com/itsbrendandang/kalos-engine/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/itsbrendandang/kalos-engine/actions/workflows/ci.yml?query=branch%3Amain)
[![Python 3.11–3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue.svg)](pyproject.toml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green.svg)](LICENSE)
[![Citation](https://img.shields.io/badge/citation-CITATION.cff-lightgrey.svg)](CITATION.cff)

**Open-source closed-loop Bayesian optimization and epistemic trust engine for bioprocess development.**

Kalos is a headless Python package and FastAPI service (no UI; paired with [kalos-web](https://github.com/itsbrendandang/kalos-web)). Upload a run sheet, get the next batch of candidate recipes with honest uncertainty intervals and reliability verdicts, record wet-lab results, and iterate.

> [!NOTE]
> **Status:** Early self-hosted open-source software. Validated on synthetic benchmarks, retrospective public datasets ([`VALIDATION.md`](VALIDATION.md)), and a blinded 36-fault honesty suite ([`docs/PLANTED_FAULTS.md`](docs/PLANTED_FAULTS.md)) — **not yet validated in a live wet lab**.

---

## How It Works

```mermaid
flowchart LR
    A["1. Harmonize\nCSV / TSV / XLSX / CHO parsers\nNo silent imputation"] --> B["2. Fit & Propose\nMixed GP (BoTorch)\nIn-flight & CQA-aware qLogNEI"]
    B --> C["3. Validate & Gate\nLeak-free grouped CV\nSelection-aware 90/95% bands"]
    C --> D["4. Wet-Lab Runs\nExecute proposed batch\nRecord measured outcomes"]
    D --> A
```

### Design Principles

- **Zero silent imputation:** Every `<LOD`, `BLQ`, missing, or malformed cell is classified and reported with its column and reason — never filled with `0` or `LOD/2`.
- **Leak-free trust & first-class refusals:** Runs sharing a batch, plate, scale, or near-duplicate recipe are held out together in grouped CV. The worst evaluable grouping drives an explicit `reliable`, `not_yet`, or `refused` verdict and selection-aware 90%/95% conformal intervals.
- **Audit-grade campaign state:** Tenant-scoped SQLite (schema v9), SHA-256 hash-chained append-only audit log, EdDSA (Ed25519) JWT authentication, and ICH Q8/Q9/Q11 CMC dossier exports.
- **Deterministic & fast to boot:** Seeded lock-free execution, torch-free FastAPI startup (`kalos.api` and `kalos.kit`), and enforced acyclic package layering (`scripts/import_layers.py`).

---

## Quick Start

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or 3.12:

```bash
uv sync --python 3.11 --extra ml --extra portal
uv run python -m kalos.api      # http://127.0.0.1:8050  (OpenAPI docs at /docs)
```

*(Legacy `python -m kalos.portal` also delegates to `kalos.api`.)*

Run an analysis against the bundled synthetic bioprocess sheet in a second terminal:

```bash
curl -F file=@examples/synthetic_bioprocess/synthetic_bioprocess.csv \
     -F target=titer_g_L http://127.0.0.1:8050/api/run
curl http://127.0.0.1:8050/api/latest
```

The response includes `verdict` (`reliable` / `not_yet` / `refused`), `proposals` (with 90%/95% intervals and caveats), `validation` findings, `data_drops`, and 1D/2D response surfaces.

- **Local dev:** With no credentials set, the API runs open on loopback only (`default` tenant).
- **Production / Docker:** `KALOS_ENV=production` fails closed off loopback unless EdDSA JWKS or static bearer auth, `KALOS_CORS_ORIGINS`, and `KALOS_ANON_SALT` are configured. See [`.env.example`](.env.example), [`deploy/compose.yaml`](deploy/compose.yaml), and [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md).
- **Torch-free core:** `pip install -e .` installs `kalos.kit` without `torch`.

---

## Kalos 2.0: Python framework (preview)

Branch `feat/kalos-2.0` adds a domain-agnostic Python layer next to the bioprocess service. It is
additive: nothing in the served API changes. [Live demo](https://itsbrendandang.github.io/kalos-engine/)
(a static page; small in-browser re-implementations on synthetic data, not the engine).

```python
from kalos import Campaign, SearchSpace, Objective

space = SearchSpace(continuous={"damping": (0.1, 2.0), "stiffness": (1.0, 20.0)})
campaign = Campaign(search_space=space, objective=Objective.minimize("trajectory_error"), seed=0)

recommendations = campaign.recommend(batch_size=4)       # DataFrame of valid rows
recommendations["trajectory_error"] = run(recommendations)  # your experiment or simulator
campaign.add_observations(recommendations)
```

See [`docs/python_api.md`](docs/python_api.md) for the exact signatures and
[`examples/quickstart_campaign.py`](examples/quickstart_campaign.py) for a runnable loop.

| Package | What it is | Doc |
|---|---|---|
| `kalos.optimization` | Search spaces, constraints, objectives, campaign loop, strategies | [`python_api.md`](docs/python_api.md) |
| `kalos.surrogates` | One interface over GP variants and classical models, selection | [`surrogates.md`](docs/surrogates.md) |
| `kalos.reliability` | Calibration metrics, conformal intervals, decision states | [`uncertainty_and_validation.md`](docs/uncertainty_and_validation.md) |
| `kalos.twins` | ODE models, calibration, identifiability, experiment design | [`digital_twins.md`](docs/digital_twins.md) |
| `kalos.bench.suite` | Paired benchmark against BayBE, BoTorch, Optuna, random, Sobol, LHS | [`benchmark_methodology.md`](docs/benchmark_methodology.md) |

**Measured, on synthetic problems, one machine** ([`docs/benchmark_results.md`](docs/benchmark_results.md)):

- BayBE's default recommender beat the Kalos served strategy: over 10 problems and 30 paired
  seeds it was significantly better on 5 problems and worse on none.
- The new default of the Python API (`strategy="auto"`, a trust region with a Matern kernel) is
  significantly better than the served strategy on 5 of 10 problems and worse on none, and is
  not significantly different from BayBE on 9 problems (no equivalence test was run) and significantly worse on 1. It is opt-in: the served API still
  uses the previous kernel.
- The Kalos served strategy matched a plain BoTorch loop on all 10 problems and beat Optuna TPE on
  6 and random, Sobol and LHS on all 10.
- In batch mode (one problem, 10 seeds) the new default is significantly better than the served
  strategy and not different from BayBE. On [constrained Branin](docs/benchmark_results.md#constrained-branin-rerun),
  BayBE had the lowest median regret after the adapters received failed proposal locations.
  The new Kalos default won 5 of 10 paired seeds against BayBE (p = 0.431640625), a nonsignificant difference.
- Multi-objective (two problems, 10 seeds): Kalos and BayBE both reach far more hypervolume than
  random designs, with no significant difference between them.
- A bioprocess twin (`kalos.twins.BioprocessTwin`) fits a fed-batch model to past runs and predicts a
  proposed run with a band; tested on synthetic cultures only (`docs/digital_twins.md`, 3.5).
- For calibrating small ODE models, least squares was far better than Bayesian optimisation
  (Kalos or BayBE).

Not built: transfer learning, multi-fidelity, a CLI, notebooks. Status and gaps:
[`docs/implementation_status.md`](docs/implementation_status.md), [`docs/limitations.md`](docs/limitations.md),
[`docs/competitive_audit.md`](docs/competitive_audit.md), [`docs/roadmap.md`](docs/roadmap.md).

---

## Open-Source Data, Models & Provenance

Kalos separates open-source code, synthetic fixtures, and external benchmark datasets cleanly:

- **Bundled data (Apache-2.0, 100% synthetic):** Only code-generated fixtures ship in this repository ([`examples/synthetic_bioprocess/`](examples/synthetic_bioprocess/synthetic_bioprocess.csv), [`examples/synthetic_scaleup/`](examples/synthetic_scaleup/README.md)). Synthetic data is always labelled `wet_lab_verified: false` and never mixed with measured user data.
- **Public & third-party datasets (never redistributed):** Retrospective benchmarks use public open-access datasets (Amii cell-culture sets, Zenodo/Olympus CC-BY-4.0/MIT benchmarks) loaded externally via `KALOS_EXTERNAL_DATA`, `KALOS_AMII_DATA`, or `KALOS_DATASETS_DIR`. Every dataset's provenance, rights, and terms are recorded in [`docs/DATA_RIGHTS.md`](docs/DATA_RIGHTS.md) and [`examples/datasets/README.md`](examples/datasets/README.md).
- **Open-source stack & protein models:** Built on BoTorch (MIT), GPyTorch (MIT), PyTorch (BSD-3-Clause), and optional ESMC / ESM-2 protein embeddings (MIT via Hugging Face Transformers). Full license inventory: [`docs/OPEN_SOURCE.md`](docs/OPEN_SOURCE.md) and [`NOTICE`](NOTICE).

---

## Architecture

```text
kalos-web (Next.js proxy) ──EdDSA JWT──▶ kalos.api (FastAPI, tenant-scoped auth)
                                            ├── kalos.analysis + kalos.core (BoTorch GP, CV, conformal)
                                            ├── kalos.campaigns + kalos.jobs (loops, gates, worker)
                                            ├── kalos.ingest + kalos.validation + kalos.normalize
                                            └── kalos.storage (SQLite v9, SHA-256 audit chain)
```

| Package | Responsibility |
| --- | --- |
| `kalos/core/` & `kalos/analysis/` | GP surrogate, qLogNEI acquisition, grouped CV, conformal bands, operating ranges, trust policy |
| `kalos/api/`, `kalos/campaigns/`, `kalos/jobs/`, `kalos/storage/` | FastAPI routers, campaign loop, stage gates, background job worker, SQLite v9 migrations |
| `kalos/ingest/`, `kalos/validation/`, `kalos/normalize/`, `kalos/scale/` | Upload & CHO instrument parsers, validation gate, packet harmonization, scale-up readout |
| `kalos/kit/` & `kalos/bench/` | Torch-free public helpers; benchmark harness and blinded planted-fault suite (`kalos/bench/faults/`) |
| `packages/kalos-assist/` | Optional grounded assistant & SOP drafting package (auto-mounted when installed) |

Import boundaries are enforced in CI via [`scripts/import_layers.py`](scripts/import_layers.py) and [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

---

## API & Documentation

Every route's required scope (`read` / `write` / `admin`) is contract-tested against [`docs/route-scopes.json`](docs/route-scopes.json) and [`docs/openapi.json`](docs/openapi.json).

| Topic | Docs |
| --- | --- |
| Campaigns, loop, setup, gates, exports, CMC packages, track record | [`docs/CAMPAIGNS_API.md`](docs/CAMPAIGNS_API.md), [`docs/CAMPAIGN_LOOP.md`](docs/CAMPAIGN_LOOP.md) |
| Background jobs & worker | [`docs/JOBS.md`](docs/JOBS.md) |
| Clone registry & scale-up readout | [`docs/CLONES.md`](docs/CLONES.md), [`docs/SCALE_READOUT.md`](docs/SCALE_READOUT.md) |
| Auth (EdDSA JWT), hardening & upload limits | [`docs/ENGINE_TOKEN.md`](docs/ENGINE_TOKEN.md), [`docs/HARDENING.md`](docs/HARDENING.md), [`docs/UPLOADS.md`](docs/UPLOADS.md) |
| Schema migrations & self-hosted deployment | [`docs/MIGRATIONS.md`](docs/MIGRATIONS.md), [`deploy/RUNBOOK.md`](deploy/RUNBOOK.md) |
| Benchmarks, validation & planted-fault suite | [`VALIDATION.md`](VALIDATION.md), [`BENCHMARK.md`](BENCHMARK.md), [`docs/PLANTED_FAULTS.md`](docs/PLANTED_FAULTS.md) |
| Data rights & open-source models/libraries | [`docs/DATA_RIGHTS.md`](docs/DATA_RIGHTS.md), [`docs/OPEN_SOURCE.md`](docs/OPEN_SOURCE.md) |
| Optional assistant & local LLMs (Ollama / OpenAI-compatible) | [`docs/ASSISTANT.md`](docs/ASSISTANT.md) |

---

## Development

```bash
uv sync --python 3.11 --extra ml --extra portal --extra bench --extra dev --extra assist
uv pip install --no-deps -e packages/kalos-assist

uv run ruff check kalos/ tests/ examples/ packages/kalos-assist/
uv run mypy && uv run mypy packages/kalos-assist/kalos_assist
uv run python scripts/import_layers.py

uv run pytest -n auto -m "not slow and not serial"                       # fast PR suite
uv run pytest -m serial                                                  # determinism tests (no xdist)
uv run python -m kalos.bench.faults all --tier fast --out /tmp/faults    # planted-fault fast tier (~5s)
```

PR CI runs `ruff`, `mypy`, `tests/` + `packages/kalos-assist/tests/` (`not slow and not serial` across 6 shards), and `serial` determinism tests; `main` runs the full suite including `@pytest.mark.slow`.

## Contributing, Security & Citation

- **Contributing:** See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`AGENTS.md`](AGENTS.md). Add release notes under `changes/` (never edit `CHANGELOG.md` directly) and never commit datasets without rights recorded in [`docs/DATA_RIGHTS.md`](docs/DATA_RIGHTS.md).
- **Security:** Report vulnerabilities privately per [`SECURITY.md`](SECURITY.md).
- **Citation:** If you use Kalos or its planted-fault benchmarks, cite [`CITATION.cff`](CITATION.cff):

```bibtex
@software{kalos_engine,
  author  = {Dang, Brendan},
  title   = {Kalos engine: closed-loop Bayesian optimization for bioprocess development},
  version = {0.1.0},
  license = {Apache-2.0},
  url     = {https://github.com/itsbrendandang/kalos-engine}
}
```

## Related Repositories

- **[kalos-web](https://github.com/itsbrendandang/kalos-web)** — Next.js scientist-facing workbench talking to `kalos-engine` over an authenticated proxy.
- **[research-agent](https://github.com/itsbrendandang/research-agent)** — Literature synthesis worker exporting `kalos-literature/1` packs.

## License

Apache-2.0 — see [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
