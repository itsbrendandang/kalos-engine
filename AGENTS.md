# Kalos Engine — Domain & Safety Rules

Kalos is a Bayesian-optimization and trust engine for bioprocess campaigns (FastAPI + BoTorch). Mechanically enforceable rules live in `tests/contract/`, `ruff`, and `mypy`; this file covers only judgment calls automated checks cannot catch.

## Scientific honesty
- Compute every user-facing number from user data in code. Never invent, fill defaults, or silently impute (`<LOD`/`BLQ`/missing cells are reported with location and reason, never `LOD/2`).
- Measured data outranks predicted data. Synthetic/simulated runs keep `wet_lab_verified = False`.
- Predictions carry coverage, method, and caveat text; never call proposal intervals "calibrated".
- Return `not_judged` or an explicit refusal with a reason and actionable fix whenever data cannot support an answer.
- LLMs never supply unchecked numbers, intervals, proposals, units, or verdicts; code validates all outputs and refuses failures.

## ML changes & data
- Gate any ML behavior change behind an opt-in flag in `kalos/config/settings.py` with a before/after scoreboard (`scripts/trust_golden.py`). Seed everything for determinism. Never edit `kalos/bench/faults/PROTOCOL.md` to fit results.
- Never commit customer/partner data without written rights in `docs/DATA_RIGHTS.md`. Never log prompts, replies, customer records, or credentials.

## Tenancy, layers & contracts
- Resolve tenant exclusively from the verified auth principal, never request body or query params. Bound all list/detail responses.
- Place code in its layer (`core`, `analysis`, `campaigns`, `storage`, `api`, `jobs`, `assist`, `config`; routers stay thin).
- After route, schema, or scope changes, regenerate all three manifests: `scripts/export_scope_manifest.py`, `scripts/export_openapi.py`, `scripts/export_routes.py`.

## Workflow & checks
- Set `KALOS_NO_PAID_CALLS=1` and use a temporary `KALOS_STATE_DIR` for tests.
- Run `scripts/check.sh` (`ruff` + `mypy`), `KALOS_TORCH_THREADS=1 pytest -n 8 -m "not serial"`, and `pytest -m serial` (no xdist).
- Do not commit, push, amend, rebase published history, or use `--no-verify` unless explicitly asked.
