### Added - One command starts the engine and web together in Docker

- `./scripts/kalos-up.sh` generates any missing local configuration, signing keys and tenant map without replacing existing values, clones a pinned kalos-web when no sibling checkout exists, and starts engine, web and backups with `docker compose up --wait`. `--engine-only` runs without a web checkout. No ML outputs change.
- Google OAuth keys are optional: blank entries get labelled inert values and the script prints that kalos-web's Google-only sign-in is unavailable until real keys are added. Health endpoints and engine calls with the generated static token work without them; no sign-in is bypassed.
- Generated localhost origins follow `KALOS_WEB_PORT` (default 3000), also when it changes between runs; custom origins are kept.
