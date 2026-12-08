"""Contract checks ensuring legacy reorg shims are gone and canonical entrypoints work."""
from __future__ import annotations

import importlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KALOS = ROOT / "kalos"


def test_legacy_reorg_shims_removed() -> None:
    assert not (KALOS / "_moved.py").exists()
    portal_py = {p.name for p in (KALOS / "portal").glob("*.py")}
    assert portal_py == {"__init__.py", "__main__.py"}
    assert not (KALOS / "envconfig.py").exists()
    assert not (KALOS / "paid.py").exists()


def test_portal_delegator_and_worker_entrypoints() -> None:
    api_main = importlib.import_module("kalos.api.__main__")
    portal_main = importlib.import_module("kalos.portal.__main__")
    assert portal_main.main is api_main.main

    worker = importlib.import_module("kalos.jobs.worker")
    assert callable(getattr(worker, "run_job", None))
