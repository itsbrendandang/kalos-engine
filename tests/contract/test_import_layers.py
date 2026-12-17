"""Reorg guard R03: the import-layer contract (scripts/import_layers.py).

`ENFORCE = True`: every module under `kalos/` and `packages/kalos-assist/kalos_assist/`
must belong to a layer in `PLACEMENT`, every import edge must respect `ALLOWED`, and
the checked-in baseline (`tests/contract/import_layers_baseline.json`) must stay
empty/exact. Cross-package imports of `_private` names must match
`PRIVATE_IMPORT_BASELINE` exactly: no new one, and none listed that is gone.
"""
from __future__ import annotations

import importlib.util
import json
import warnings
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[2]
ENFORCE = True


def _layers() -> ModuleType:
    spec = importlib.util.spec_from_file_location("import_layers", ROOT / "scripts" / "import_layers.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def layers() -> ModuleType:
    return _layers()


@pytest.fixture(scope="module")
def result(layers: ModuleType) -> dict:
    return dict(layers.scan())


def test_every_module_is_placed_in_a_layer(layers: ModuleType, result: dict) -> None:
    """Report-only too: a new top-level package (from a branch in the merge train)
    is reported, not failed, until ENFORCE."""
    unplaced = sorted(m for m, layer in result["modules"].items() if layer is None)
    assert set(layers.PLACEMENT.values()) <= set(layers.LAYER_ORDER)
    if ENFORCE:
        assert unplaced == [], f"add these modules to PLACEMENT in scripts/import_layers.py: {unplaced}"
    elif unplaced:
        warnings.warn(f"modules in no layer (add them to PLACEMENT): {unplaced}", stacklevel=1)


def test_rules_are_layered(layers: ModuleType) -> None:
    """Each layer may import only itself and layers listed before it, except the
    two top-level consumers (`compat` and `api`), so the rules cannot hide a cycle."""
    order = list(layers.LAYER_ORDER)
    assert set(layers.ALLOWED) == set(order)
    for layer, allowed in layers.ALLOWED.items():
        assert layer in allowed, layer
        if layer == "compat":
            continue
        above = {a for a in allowed if order.index(a) > order.index(layer)}
        assert above == set(), f"{layer} may import higher layers {sorted(above)}"
    for layer, allowed in layers.ALLOWED.items():
        if layer not in ("api", "compat"):
            assert "api" not in allowed, f"{layer} may import api"
        if layer not in ("bench", "compat"):
            assert "bench" not in allowed, f"{layer} may import bench"
    assert layers.ALLOWED["core"] <= {"util", "data", "config", "core"}


@pytest.mark.parametrize("module,layer", [
    ("kalos.core.surrogate", "core"),
    ("kalos.analysis.run", "analysis"),
    ("kalos.analysis.parts.columns", "analysis"),
    ("kalos.analysis.stages.trust", "analysis"),
    ("kalos.campaigns.campaign", "campaigns"),
    ("kalos.records.lineage", "campaigns"),
    ("kalos.storage.records_repo", "storage"),
    ("kalos.campaigns.service", "campaigns"),
    ("kalos.storage.migrate", "storage"),
    ("kalos.storage.migrations.v8", "storage"),
    ("kalos.storage.migrations.v9", "storage"),
    ("kalos.jobs.queue", "jobs"),
    ("kalos.api.app", "api"),
    ("kalos.api.optional_assist", "api"),
    ("kalos.api.routers.health", "api"),
    ("kalos.ingest.uploads", "ingest"),
    ("kalos.runtime.busy", "runtime"),
    ("kalos.bench.faults.runner", "bench"),
    ("kalos", "compat"),
    ("kalos_assist", "assist"),
    ("kalos_assist.chat", "assist"),
    ("kalos_assist.setup_suggest", "assist"),
    ("kalos_assist.routers", "api"),
    ("kalos_assist.routers.assist", "api"),
    ("kalos.nonexistent_pkg", None),
    ("kalos_assistant", None),
])
def test_today_and_target_paths_share_a_layer(layers: ModuleType, module: str, layer: str | None) -> None:
    assert layers.layer_of(module) == layer


def test_baseline_is_well_formed(layers: ModuleType) -> None:
    data = json.loads(layers.BASELINE.read_text(encoding="utf-8"))
    keys = data["violations"]
    assert keys == sorted(set(keys)), "the baseline is sorted and unique"
    for k in keys:
        src, dst = k.split(" -> ")
        assert src.startswith("kalos.") and dst.startswith("kalos"), k


def test_import_layer_report(layers: ModuleType, result: dict) -> None:
    """Report-only: prints the layer report; warns on new or fixed edges."""
    baseline = layers.load_baseline()
    text = layers.report(result, baseline)
    print(text)
    keys = layers.violation_keys(result["violations"])
    new = sorted(set(keys) - set(baseline))
    fixed = sorted(set(baseline) - set(keys))
    if ENFORCE:
        assert new == [], f"new import-layer violations:\n{text}"
        assert fixed == [], "fixed violations: shrink the baseline (scripts/import_layers.py --write-baseline)"
    elif new or fixed:
        warnings.warn(f"import layers (report-only): {len(new)} new, {len(fixed)} fixed vs baseline; "
                      "run scripts/import_layers.py for the report", stacklevel=1)


def test_the_assistant_package_is_scanned(result: dict) -> None:
    """The assist layer is read, not skipped: its modules are placed and its imports counted."""
    assist = {m for m in result["modules"] if m == "kalos_assist" or m.startswith("kalos_assist.")}
    assert {"kalos_assist", "kalos_assist.chat", "kalos_assist.routers.sop"} <= assist
    assert any(e["src"].startswith("kalos_assist.") and e["dst"].startswith("kalos.") for e in result["edges"])


def test_assist_sits_below_api_and_above_jobs(layers: ModuleType) -> None:
    """docs/ARCHITECTURE.md: assist may import every layer listed before it (util..jobs),
    never api, bench or kit; api may import assist."""
    order = list(layers.LAYER_ORDER)
    assert order.index("jobs") < order.index("assist") < order.index("api")
    assert layers.ALLOWED["assist"] == frozenset({*order[: order.index("assist") + 1]} - {"compat"})
    assert "assist" in layers.ALLOWED["api"]
    assert all("assist" not in layers.ALLOWED[x] for x in order if x not in ("assist", "api", "compat"))


def test_private_imports_match_the_baseline(layers: ModuleType, result: dict) -> None:
    new, stale = layers.private_import_drift(result)
    assert new == [], ("new cross-package import of a private name: make it public in its own module "
                       f"instead: {new}")
    assert stale == [], f"no longer true: delete from PRIVATE_IMPORT_BASELINE in scripts/import_layers.py: {stale}"


def test_private_import_baseline_entries_are_well_formed(layers: ModuleType) -> None:
    for file, name in layers.PRIVATE_IMPORT_BASELINE:
        assert (ROOT / file).is_file(), file
        assert any(layers._private(p) for p in name.split(".")), name


def test_private_import_rule_catches_a_planted_import(layers: ModuleType, tmp_path: Path,
                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """End to end: a new file importing a private engine name is NEW; dropping a
    baseline entry's file makes that entry stale; a same-package private import and a
    dunder import are not flagged."""
    pkg = tmp_path / "kalos_assist"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "planted.py").write_text(
        "from kalos.api.routers.campaigns import _audit\n"
        "from kalos import __version__\n"
        "from kalos_assist import _local_helper\n"
        "def f():\n    from kalos.normalize.payload import _is_identity_header\n"
    )
    monkeypatch.setitem(layers.SOURCES, "kalos_assist", tmp_path)
    planted = layers.scan()
    new, stale = layers.private_import_drift(planted)
    names = sorted(n for _, n in new)
    assert names == ["kalos.api.routers.campaigns._audit", "kalos.normalize.payload._is_identity_header"], new
    assert {f for f, _ in new} == {(pkg / "planted.py").as_posix()}
    # The real kalos_assist files were not scanned, so their entries are reported stale.
    assert {f for f, _ in stale} == {f for f, _ in layers.PRIVATE_IMPORT_BASELINE
                                     if f.startswith("packages/kalos-assist/")}
