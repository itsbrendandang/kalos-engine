# Kalos Agent Skills

Canonical project skills live in `.agents/skills/<name>/SKILL.md`.
Byte-identical copies live in `.claude/skills/<name>/SKILL.md`, tracked by
SHA-256 checksums in `skills-lock.json`.

## Authoring workflow

1. Create or update `.agents/skills/<name>/SKILL.md` with YAML frontmatter:
   - `name`: must match the `<name>` directory slug.
   - `description`: concise trigger summary stating scope and exclusions.
2. Reference only verified repository paths and commands.
3. Keep all skill text 100% original Kalos documentation under the repository's
   `Apache-2.0` license. Never copy third-party skill packages or unverified
   external text into these directories.
4. Sync the `.claude/skills/` mirrors and regenerate `skills-lock.json`:

```sh
.venv/bin/python scripts/sync_skills.py
```

5. Verify synchronization, frontmatter, hashes, and cited paths:

```sh
.venv/bin/python scripts/sync_skills.py --check
.venv/bin/pytest -q tests/test_agent_skills.py
```
