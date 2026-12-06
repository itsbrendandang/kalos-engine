### Added - First-party local Kalos agent skills across the engine

- Added four original Kalos workflow skills under `.agents/skills/` (`kalos-harmonize-ingest`, `kalos-scale-clone-gating`, `kalos-cmc-audit-export`, `kalos-bioprocess-benchmarks`) alongside cleaned `kalos-assist-review`, with zero external skill references and Apache-2.0 Kalos attribution.
- Added `scripts/sync_skills.py` (with `--check`) to mirror `.agents/skills/` into `.claude/skills/` byte-identically and regenerate `skills-lock.json` (`sourceType: "local"`).
- Expanded `tests/test_agent_skills.py` to verify all five skills, mirrors, hashes, cited paths, and `sync_skills.py --check`.
