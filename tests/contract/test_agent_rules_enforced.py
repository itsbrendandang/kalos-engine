"""Executable contract tests replacing prose-only rules from AGENTS.md and skills.

Each test here enforces a mechanical invariant that previously existed only as
unstructured markdown prose:
- Pydantic boundary models in `kalos/api/` must set `extra="forbid"`.
- No TLS verification disables (`verify=False`), symmetric JWT HS* algorithms,
  or auth-bypass env flags in committed `kalos/` code.
- Opt-in ML modeling flags default OFF until backed by before/after scoreboards.
- No new bare `os.environ`/`os.getenv` reads of `KALOS_*` outside `kalos/config/`.
- No tracked secret/credential files (`.env`, `*.pem`, `*.key`, `credentials*`).
- No hardcoded machine-local home paths (`/Users/`, `.kalos-dev`, `.gstack`)
  in `AGENTS.md`, `CLAUDE.md`, or `docs/`.
- No new raw SQL `.execute()` calls outside `kalos/storage/` (ratchet).
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import subprocess
from pathlib import Path

import pytest

from kalos.analysis import operating_ranges
from kalos.config import settings

ROOT = Path(__file__).resolve().parents[2]
KALOS_DIR = ROOT / "kalos"

_EXTRA_FORBID_ALLOWLIST: set[tuple[str, str]] = {
    ("kalos/api/routers/campaign_routes.py", "_Proposal"),
}

_ENV_READ_EXEMPT_PREFIXES = (
    "kalos/config/",
    "kalos/envconfig.py",
    "kalos/paid.py",
)

_FORBIDDEN_AUTH_FLAGS = (
    "KALOS_AUTH_BYPASS",
    "DISABLE_AUTH",
    "SKIP_AUTH",
)

_FORBIDDEN_JWT_ALGS = {"HS256", "HS384", "HS512"}


def test_api_pydantic_models_forbid_extra() -> None:
    """Every Pydantic BaseModel in kalos/api/ must set extra='forbid' unless allowlisted."""
    violations: list[str] = []
    for path in sorted((KALOS_DIR / "api").rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
        for node in ast.walk(tree):
            if not isinstance(node, ast.ClassDef):
                continue
            bases = [ast.unparse(b) for b in node.bases]
            if not any("BaseModel" in b for b in bases):
                continue
            if (rel, node.name) in _EXTRA_FORBID_ALLOWLIST:
                continue
            class_src = ast.unparse(node)
            if 'extra="forbid"' not in class_src and "extra='forbid'" not in class_src:
                violations.append(f"{rel}:{node.lineno} class {node.name}")
    assert not violations, (
        "Pydantic API boundary models missing ConfigDict(extra='forbid'): "
        + ", ".join(violations)
    )


def test_no_tls_disable_hs256_or_auth_bypass_flags() -> None:
    """No verify=False, HS256/384/512 JWT calls, or auth-bypass env flags in kalos/."""
    violations: list[str] = []
    for path in sorted(KALOS_DIR.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        for flag in _FORBIDDEN_AUTH_FLAGS:
            if flag in source:
                violations.append(f"{rel}: forbidden auth bypass flag {flag}")
        tree = ast.parse(source, filename=rel)
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg == "verify"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                    ):
                        violations.append(f"{rel}:{node.lineno} verify=False")
                call_src = ast.unparse(node)
                if "jwt" in call_src.lower():
                    for arg in ast.walk(node):
                        if (
                            isinstance(arg, ast.Constant)
                            and isinstance(arg.value, str)
                            and arg.value in _FORBIDDEN_JWT_ALGS
                        ):
                            violations.append(
                                f"{rel}:{node.lineno} forbidden JWT algorithm {arg.value}"
                            )
    assert not violations, "Security contract violations:\n" + "\n".join(violations)


def test_opt_in_ml_flags_default_off(monkeypatch: pytest.MonkeyPatch) -> None:
    """Opt-in ML flags must stay OFF by default unless promoted with a scoreboard."""
    for var in (
        settings.SPACE_FILLING_SMALL_N_VAR,
        settings.CALIBRATION_MODE_VAR,
    ):
        monkeypatch.delenv(var, raising=False)

    assert settings.space_filling_small_n_setting() is False
    assert settings.calibration_mode_setting() == "selection_aware"

    sig = inspect.signature(operating_ranges.build_plan)
    assert sig.parameters["calibrate_uncertainty"].default is False


def test_no_new_bare_kalos_env_reads_outside_config() -> None:
    """Ratchet: new KALOS_* env reads must live in kalos/config/, not domain modules."""
    baseline_path = ROOT / "tests/contract/env_reads_baseline.json"
    baseline: dict[str, int] = json.loads(baseline_path.read_text(encoding="utf-8"))[
        "legacy_bare_kalos_env_reads"
    ]
    env_re = re.compile(r"os\.(?:environ|getenv)")
    kalos_re = re.compile(r"KALOS_[A-Z0-9_]+")

    regressions: list[str] = []
    for path in sorted(KALOS_DIR.rglob("*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith(_ENV_READ_EXEMPT_PREFIXES):
            continue
        count = sum(
            1
            for line in path.read_text(encoding="utf-8").splitlines()
            if env_re.search(line) and kalos_re.search(line)
        )
        allowed = baseline.get(rel, 0)
        if count > allowed:
            regressions.append(f"{rel}: {count} bare KALOS_* env reads (baseline {allowed})")
    assert not regressions, (
        "New bare KALOS_* env reads outside kalos/config/ (add a helper in kalos/config/ instead):\n"
        + "\n".join(regressions)
    )


def test_no_tracked_secret_or_credential_files() -> None:
    """Tracked git files must never include .env files, private keys, or credential dumps."""
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "ls-files"],
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    forbidden: list[str] = []
    for rel in tracked:
        name = Path(rel).name
        lower = name.lower()
        if (lower.startswith(".env") and lower != ".env.example") or lower.endswith(
            (".pem", ".key")
        ) or lower.startswith("credentials"):
            forbidden.append(rel)
    assert not forbidden, f"Forbidden secret/credential files tracked in git: {forbidden}"


def test_no_machine_local_paths_in_root_docs() -> None:
    """Root instructions and docs/ must not hardcode developer home or private paths."""
    forbidden_patterns = ("/Users/", ".kalos-dev", ".gstack")
    targets = [ROOT / "AGENTS.md", ROOT / "CLAUDE.md", *sorted((ROOT / "docs").glob("*.md"))]
    violations: list[str] = []
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for pat in forbidden_patterns:
            if pat in text:
                violations.append(f"{path.relative_to(ROOT).as_posix()}: contains {pat!r}")
    assert not violations, "Machine-local/private paths found:\n" + "\n".join(violations)


def test_no_new_raw_sql_outside_storage() -> None:
    """Ratchet: new SQL belongs in kalos/storage/, not campaigns/ or api/."""
    baseline_path = ROOT / "tests/contract/sql_outside_storage_baseline.json"
    baseline: dict[str, int] = json.loads(baseline_path.read_text(encoding="utf-8"))[
        "legacy_raw_sql_calls"
    ]
    regressions: list[str] = []
    for layer in ("campaigns", "api"):
        for path in sorted((KALOS_DIR / layer).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=rel)
            count = sum(
                1
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in {"execute", "executemany"}
            )
            allowed = baseline.get(rel, 0)
            if count > allowed:
                regressions.append(
                    f"{rel}: {count} raw .execute() calls (baseline {allowed}); "
                    "move new SQL helpers into kalos/storage/"
                )
    assert not regressions, "New raw SQL outside kalos/storage/:\n" + "\n".join(regressions)
