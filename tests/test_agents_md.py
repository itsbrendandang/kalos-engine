"""Minimal hygiene guard for AGENTS.md and CLAUDE.md."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_claude_md_imports_agents_md() -> None:
    assert (ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip() == "@AGENTS.md"


def test_agents_md_exists_and_has_no_private_paths() -> None:
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    assert text.strip()
    assert ".kalos-dev" not in text
    assert "/Users/" not in text
