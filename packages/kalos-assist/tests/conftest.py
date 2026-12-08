"""Test isolation for standalone `kalos-assist` test runs."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator

import pytest


def pytest_configure() -> None:
    os.environ["KALOS_STATE_DIR"] = tempfile.mkdtemp(prefix="kalos-assist-session-")
    os.environ["KALOS_NO_PAID_CALLS"] = "1"


@pytest.fixture(autouse=True)
def _isolate_assist_state(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KALOS_NO_PAID_CALLS", "1")
    monkeypatch.setenv("KALOS_STATE_DIR", str(tmp_path_factory.mktemp("assist-state")))
    try:
        from kalos.campaigns import campaign
    except ImportError:
        yield
        return
    prev = campaign._STORE
    campaign._STORE = None
    try:
        yield
    finally:
        if campaign._STORE is not None and campaign._STORE is not prev:
            campaign._STORE.close()
        campaign._STORE = prev
