### Added - One command starts the engine and web together in Docker

- `./scripts/kalos-up.sh` generates any missing local configuration, signing keys and tenant map without replacing existing values, clones a pinned kalos-web when no sibling checkout exists, and starts engine, web and backups with `docker compose up --wait`. `--engine-only` runs without a web checkout or Google keys. No ML outputs change.
