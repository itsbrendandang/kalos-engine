"""Contract: `KALOS_STATE_DIR` is read from the environment in one place.

`kalos/config/state_dir.py` is the only module in `kalos/` (and in the assistant
package, `packages/kalos-assist/kalos_assist/`) that may read the variable. The
scan reads every source file with the AST (nothing is imported) and flags:

- the exact string constant `"KALOS_STATE_DIR"` anywhere EXCEPT as a dict-literal
  key (`kalos/jobs/runner.py` builds the worker's environment that way: a write)
  or as the target of an assignment (`os.environ["KALOS_STATE_DIR"] = ...`: a write).
  This covers `os.environ.get(...)`, `os.getenv(...)`, `os.environ[...]`,
  `"KALOS_STATE_DIR" in os.environ`, `.pop(...)`, `.setdefault(...)` and a module
  constant holding the name;
- any use of the helper's `STATE_DIR_ENV` constant outside the helper (it would be
  the same read spelled indirectly).

What the scan cannot see: a name built at run time (`f"KALOS_{x}"`,
`"KALOS_" + "STATE_DIR"`), a read of the whole environment that is filtered later
(`dict(os.environ)`, `os.environ.items()`), reads in shell scripts, compose files,
tests or site/ code, and a subprocess that inherits the variable. Docstrings and
messages that mention the variable inside longer text are not reads and are not
flagged.

`ALLOWED_READERS` names the files that still read it and why. They are files the
review branch may not edit (the owner has uncommitted work there); the patch is in
docs/owner-patches/state_dir.patch. An entry that no longer reads the variable
fails the test, so the list can only shrink.

The behaviour tests below pin each call site's exact rule, which differs between
sites and is kept on purpose (see kalos/config/state_dir.py).
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

from kalos.config import state_dir as sd

ROOT = Path(__file__).resolve().parents[2]
HELPER = "kalos/config/state_dir.py"
VAR = "KALOS_STATE_DIR"
SCANNED = (ROOT / "kalos", ROOT / "packages" / "kalos-assist" / "kalos_assist")

ALLOWED_READERS: dict[str, str] = {
    "kalos/api/app.py": (
        "owner has uncommitted work on this file; `_STATE_DIR` is still read inline at import "
        "time. docs/owner-patches/state_dir.patch moves it onto state_dir() with the same value"
    ),
}


def _docstring_nodes(tree: ast.AST) -> set[int]:
    out: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                out.add(id(body[0].value))
    return out


def reads_in_source(source: str, rel: str) -> list[str]:
    """`rel:line what` for every read of the variable the scan can see in `source`."""
    tree = ast.parse(source)
    allowed_constants: set[int] = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if isinstance(node, ast.Dict):  # {"KALOS_STATE_DIR": ...}: building an env, a write
            allowed_constants.update(id(k) for k in node.keys if isinstance(k, ast.Constant))
        elif isinstance(node, ast.Subscript) and isinstance(node.ctx, (ast.Store, ast.Del)):
            allowed_constants.add(id(node.slice))  # os.environ["KALOS_STATE_DIR"] = ...
    hits: list[str] = []
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and node.value == VAR
                and id(node) not in allowed_constants):
            hits.append(f"{rel}:{node.lineno} the string {VAR!r}")
        elif isinstance(node, ast.Name) and node.id == "STATE_DIR_ENV":
            hits.append(f"{rel}:{node.lineno} STATE_DIR_ENV")
        elif isinstance(node, ast.Attribute) and node.attr == "STATE_DIR_ENV":
            hits.append(f"{rel}:{node.lineno} .STATE_DIR_ENV")
        elif isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name == "STATE_DIR_ENV":
                    hits.append(f"{rel}:{node.lineno} imports STATE_DIR_ENV")
    return hits


def _all_reads() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for base in SCANNED:
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel == HELPER:
                continue
            hits = reads_in_source(path.read_text(encoding="utf-8"), rel)
            if hits:
                out[rel] = hits
    return out


def test_scan_sees_the_read_forms_it_claims_to_see() -> None:
    """The scanner flags each read form, and not the writes or the prose."""
    reads = [
        'import os\nx = os.environ.get("KALOS_STATE_DIR", "~")\n',
        'import os\nx = os.getenv("KALOS_STATE_DIR")\n',
        'import os\nx = os.environ["KALOS_STATE_DIR"]\n',
        'import os\nx = "KALOS_STATE_DIR" in os.environ\n',
        'NAME = "KALOS_STATE_DIR"\n',
        "from kalos.config.state_dir import STATE_DIR_ENV\n",
    ]
    for src in reads:
        assert reads_in_source(src, "x.py"), src
    not_reads = [
        '"""Uses KALOS_STATE_DIR."""\n',
        'import os\nenv = {**os.environ, "KALOS_STATE_DIR": "/tmp/x"}\n',
        'import os\nos.environ["KALOS_STATE_DIR"] = "/tmp/x"\n',
        'msg = "point it at a different KALOS_STATE_DIR"\n',
    ]
    for src in not_reads:
        assert reads_in_source(src, "x.py") == [], src


def test_kalos_state_dir_is_read_only_in_the_helper() -> None:
    reads = _all_reads()
    unexpected = {rel: hits for rel, hits in reads.items() if rel not in ALLOWED_READERS}
    assert unexpected == {}, (
        "KALOS_STATE_DIR read outside kalos/config/state_dir.py; call state_dir() "
        f"(or state_dir_env() for a different rule, kept explicit at the call site): {unexpected}"
    )


def test_allow_list_is_not_stale() -> None:
    reads = _all_reads()
    stale = sorted(rel for rel in ALLOWED_READERS if rel not in reads)
    assert stale == [], f"no longer read KALOS_STATE_DIR: delete from ALLOWED_READERS: {stale}"


def test_the_helper_itself_reads_the_variable() -> None:
    """Guards the scan from passing because the variable was renamed everywhere."""
    assert sd.STATE_DIR_ENV == VAR
    assert VAR in (ROOT / HELPER).read_text(encoding="utf-8")


# --- behaviour: each site keeps its exact rule --------------------------------------


def test_state_dir_is_the_historical_expression(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(VAR, raising=False)
    assert sd.state_dir() == Path.home() / ".kalos"
    monkeypatch.setenv(VAR, str(tmp_path))
    assert sd.state_dir() == tmp_path
    # Not stripped, not expanded, and set-but-empty is Path("") (the current
    # directory): exactly what Path(os.environ.get(VAR, home/.kalos)) gave.
    monkeypatch.setenv(VAR, f"  {tmp_path}  ")
    assert sd.state_dir() == Path(f"  {tmp_path}  ")
    monkeypatch.setenv(VAR, "~/x")
    assert sd.state_dir() == Path("~/x")
    monkeypatch.setenv(VAR, "")
    assert sd.state_dir() == Path("")
    assert sd.state_dir_env() == ""
    monkeypatch.delenv(VAR)
    assert sd.state_dir_env() is None


def test_lock_migrate_and_store_follow_the_variable_at_call_time(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    from kalos.campaigns.campaign import CampaignStore
    from kalos.runtime.engine_lock import default_state_dir
    from kalos.storage import migrate

    for sub in ("a", "b"):  # set per test, after import: read at call time
        target = tmp_path / sub
        monkeypatch.setenv(VAR, str(target))
        assert default_state_dir() == target
        assert migrate._default_state_dir() == target
        store = CampaignStore()
        try:
            assert store._dir == target
        finally:
            store.close()


def test_surrogate_cache_keeps_its_own_rule(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """trust.py strips the value, treats blank as unset and falls back to a temp dir."""
    import tempfile

    from kalos.analysis.stages import trust

    monkeypatch.setenv("KALOS_SURROGATE_CACHE", "1")
    monkeypatch.delenv("KALOS_SURROGATE_CACHE_DIR", raising=False)
    monkeypatch.delenv("KALOS_GP_KERNEL", raising=False)
    monkeypatch.setenv(VAR, f"  {tmp_path}  ")
    cache = trust.get_surrogate_cache()
    assert cache is not None and cache.cache_dir == tmp_path / "models"
    for blank in ("", "   "):
        monkeypatch.setenv(VAR, blank)
        cache = trust.get_surrogate_cache()
        assert cache is not None and cache.cache_dir.parent == Path(tempfile.gettempdir())
