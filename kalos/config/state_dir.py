"""The one place `KALOS_STATE_DIR` is read from the environment.

`KALOS_STATE_DIR` names the engine's state directory (portal.db, the engine
lock, the per-tenant `latest/` legacy files, the surrogate model cache). Before
this module it was resolved separately in five files with the same expression
copied by hand; `tests/contract/test_state_dir_single_resolver.py` now fails on
any read of the variable in `kalos/` outside this file (with an explicit
allow-list for the files whose owner has not applied the patch yet).

Both functions read the environment on every call, never at import time, so a
test that sets the variable per test (monkeypatch.setenv) is seen. A caller that
wants an import-time value (kalos/api/app.py's `_STATE_DIR`) calls `state_dir()`
at module level itself; that choice stays visible at the call site.

Stdlib-only and import-light: every layer from `runtime` up imports it.
"""
from __future__ import annotations

import os
from pathlib import Path

STATE_DIR_ENV = "KALOS_STATE_DIR"


def default_state_dir_path() -> Path:
    """`~/.kalos`: the state directory when `KALOS_STATE_DIR` is unset."""
    return Path.home() / ".kalos"


def state_dir() -> Path:
    """The state directory: `Path($KALOS_STATE_DIR)` when the variable is set,
    `~/.kalos` when it is unset.

    Exactly the expression the engine has always used,
    `Path(os.environ.get("KALOS_STATE_DIR", Path.home() / ".kalos"))`: the value is
    NOT stripped or `~`-expanded, and a variable that is set but empty gives
    `Path("")`, i.e. the current directory. Changing either would move where an
    existing install keeps portal.db, so it is preserved byte for byte.
    """
    return Path(os.environ.get(STATE_DIR_ENV, default_state_dir_path()))


def state_dir_env() -> str | None:
    """The raw value of `KALOS_STATE_DIR`, or None when it is unset.

    For a caller whose rule differs from `state_dir()` and must keep that
    difference visible where it is applied (the surrogate cache in
    kalos/analysis/stages/trust.py strips the value, treats blank as unset and
    falls back to a temp directory rather than `~/.kalos`)."""
    return os.environ.get(STATE_DIR_ENV)


__all__ = ["STATE_DIR_ENV", "default_state_dir_path", "state_dir", "state_dir_env"]
