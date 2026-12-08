"""Verify local Kalos skills, mirrors, lockfile hashes, cited paths, and sync CLI."""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXPECTED_SKILLS = {
    "kalos-assist-review",
    "kalos-bioprocess-benchmarks",
    "kalos-cmc-audit-export",
    "kalos-harmonize-ingest",
    "kalos-scale-clone-gating",
}


def test_skill_sources_mirrors_and_hashes() -> None:
    lock = json.loads((ROOT / "skills-lock.json").read_text(encoding="utf-8"))
    assert lock["version"] == 2
    assert set(lock["skills"]) == EXPECTED_SKILLS
    for name, entry in lock["skills"].items():
        assert entry["source"] == "kalos-engine"
        assert entry["sourceType"] == "local"
        assert entry["installMode"] == "copy"
        assert entry["attribution"]
        assert entry["skillPath"] == f".agents/skills/{name}/SKILL.md"
        source = (ROOT / entry["skillPath"]).read_bytes()
        assert source == (ROOT / ".claude/skills" / name / "SKILL.md").read_bytes()
        assert hashlib.sha256(source).hexdigest() == entry["computedHash"]
        frontmatter = source.decode("utf-8").split("---", 2)
        assert frontmatter[0] == ""
        assert f"name: {name}" in frontmatter[1].splitlines()
        assert re.search(r"^description: \S.+$", frontmatter[1], re.MULTILINE)


def test_skills_cite_existing_repo_paths() -> None:
    for name in sorted(EXPECTED_SKILLS):
        text = (ROOT / ".agents/skills" / name / "SKILL.md").read_text(encoding="utf-8")
        paths = re.findall(
            r"`((?:kalos|packages|tests|scripts|changes|docs)/[A-Za-z0-9_./-]+)`", text
        )
        assert paths, f"expected cited paths in {name}"
        for path in paths:
            assert (ROOT / path).exists(), f"{name}: missing {path}"
    for path in (
        "AGENTS.md",
        "docs/ASSISTANT.md",
        "scripts/check.sh",
        "scripts/sync_skills.py",
        "tests/test_web_contract.py",
        "tests/test_agents_md.py",
        "tests/test_agent_skills.py",
    ):
        assert (ROOT / path).is_file(), path


def test_sync_skills_check_succeeds() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts/sync_skills.py"), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "verified in sync" in proc.stdout
