#!/usr/bin/env python3
"""Synchronize canonical `.agents/skills/` into `.claude/skills/` and `skills-lock.json`."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CANONICAL_DIR = ROOT / ".agents" / "skills"
MIRROR_DIR = ROOT / ".claude" / "skills"
LOCK_FILE = ROOT / "skills-lock.json"
CITED_PATH_RE = re.compile(
    r"`((?:kalos|packages|tests|scripts|changes|docs)/[A-Za-z0-9_./-]+)`"
)


def _validate_skill(skill_dir: Path) -> tuple[str, bytes, list[str]]:
    name = skill_dir.name
    skill_md = skill_dir / "SKILL.md"
    if not skill_md.is_file():
        return name, b"", [f"Missing SKILL.md in {skill_dir}"]
    raw = skill_md.read_bytes()
    text = raw.decode("utf-8")
    errors: list[str] = []
    if not text.endswith("\n"):
        errors.append(f"{skill_md}: must end with newline")
    parts = text.split("---", 2)
    if len(parts) < 3 or parts[0] != "":
        errors.append(f"{skill_md}: missing YAML frontmatter")
    else:
        fm = parts[1]
        if f"name: {name}" not in fm.splitlines():
            errors.append(f"{skill_md}: frontmatter missing 'name: {name}'")
        if not re.search(r"^description: \S.+$", fm, re.MULTILINE):
            errors.append(f"{skill_md}: frontmatter missing non-empty description")
    for cited in sorted(set(CITED_PATH_RE.findall(text))):
        if not (ROOT / cited).exists():
            errors.append(f"{skill_md}: cited path does not exist: {cited}")
    return name, raw, errors


def _build_lock(entries: dict[str, bytes]) -> dict[str, object]:
    skills: dict[str, dict[str, str]] = {}
    for name in sorted(entries):
        raw = entries[name]
        skills[name] = {
            "source": "kalos-engine",
            "sourceType": "local",
            "skillPath": f".agents/skills/{name}/SKILL.md",
            "computedHash": hashlib.sha256(raw).hexdigest(),
            "installMode": "copy",
            "attribution": "Kalos contributors; Apache-2.0.",
        }
    return {"version": 2, "skills": skills}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify mirrors and skills-lock.json match `.agents/skills/` without writing.",
    )
    args = parser.parse_args(argv)

    if not CANONICAL_DIR.is_dir():
        print(f"error: missing canonical skills directory: {CANONICAL_DIR}", file=sys.stderr)
        return 1

    skill_dirs = sorted(p for p in CANONICAL_DIR.iterdir() if p.is_dir())
    all_errors: list[str] = []
    entries: dict[str, bytes] = {}
    for skill_dir in skill_dirs:
        name, raw, errors = _validate_skill(skill_dir)
        all_errors.extend(errors)
        if not errors:
            entries[name] = raw

    if all_errors:
        for err in all_errors:
            print(f"error: {err}", file=sys.stderr)
        return 1

    expected_lock = json.dumps(_build_lock(entries), indent=2) + "\n"

    if args.check:
        drift: list[str] = []
        if MIRROR_DIR.is_dir():
            for existing in sorted(MIRROR_DIR.iterdir()):
                if existing.is_dir() and existing.name not in entries:
                    drift.append(f"stale mirror directory: {existing}")
        else:
            drift.append(f"missing mirror directory: {MIRROR_DIR}")
        for name, raw in entries.items():
            mirror = MIRROR_DIR / name / "SKILL.md"
            if not mirror.is_file() or mirror.read_bytes() != raw:
                drift.append(f"mirror out of sync: {mirror}")
        if not LOCK_FILE.is_file() or LOCK_FILE.read_text(encoding="utf-8") != expected_lock:
            drift.append(f"lockfile out of sync: {LOCK_FILE}")
        if drift:
            for item in drift:
                print(f"error: {item}", file=sys.stderr)
            return 1
        print(f"ok: {len(entries)} kalos-engine skills verified in sync")
        return 0

    MIRROR_DIR.mkdir(parents=True, exist_ok=True)
    for existing in list(MIRROR_DIR.iterdir()):
        if existing.is_dir() and existing.name not in entries:
            shutil.rmtree(existing)
    for name, raw in entries.items():
        target_dir = MIRROR_DIR / name
        target_dir.mkdir(parents=True, exist_ok=True)
        (target_dir / "SKILL.md").write_bytes(raw)

    LOCK_FILE.write_text(expected_lock, encoding="utf-8")
    print(f"synced {len(entries)} kalos-engine skills to {MIRROR_DIR} and {LOCK_FILE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
