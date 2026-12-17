#!/usr/bin/env python3
"""Import-layer contract for the engine (reorg guard R03).

    .venv/bin/python scripts/import_layers.py                    # report
    .venv/bin/python scripts/import_layers.py --write-baseline   # re-seed the baseline

Every module under kalos/ and under packages/kalos-assist/kalos_assist/ (the
optional assistant, `SOURCES`) is placed in one LAYER (by longest module-prefix
match in `PLACEMENT`, which lists today's paths and the target paths of
~/.kalos-dev/REORG_PLAN.md section 2.1 side by side, so the same rules hold
before, during and after the Phase 2 moves). `ALLOWED` says which layers each
layer may import. Every `import kalos...` / `from kalos... import` statement (and
the same for `kalos_assist`) is
read with the AST (module level, inside functions and under TYPE_CHECKING
alike; nothing is imported or executed), and an edge from layer A to layer B
not in `ALLOWED[A]` is a violation.

The layers, lowest first:

    util      ids, JSON helpers                 (kalos.util; today portal.tenancy, portal.serialization)
    data      anonymizer                        (kalos.data)
    config    env readers, flags, deploy config (kalos.config; today envconfig, portal.config)
    core      the ML layer, unchanged           (kalos.core, kalos.features, kalos.versions)
    libs      domain libraries                  (normalize, domains, validation, scale, providers)
    runtime   heavy-work admission, body caps, the state-dir lock   (kalos.runtime; today portal.busy/limits/engine_lock)
    ingest    upload parsing and cell typing    (kalos.ingest; today portal.uploads, portal.cells)
    storage   SQLite connection and migrations  (kalos.storage; today portal.migrate)
    analysis  the analysis pipeline, no HTTP    (kalos.analysis; today portal.analysis*, setup_settings, ...)
    campaigns campaign rules and records        (kalos.campaigns; today portal.campaign*, stages, clone_registry)
    jobs      background jobs                   (kalos.jobs)
    assist    the optional grounded assistant   (kalos_assist; may import every layer
                                                 above, i.e. util..jobs, never api)
    api       HTTP only: app, routers, auth     (kalos.api; also kalos_assist.routers,
                                                 the assistant's FastAPI routers that the
                                                 api mounts)
    bench     benchmarks and the fault suite    (kalos.bench)
    kit       torch-free public facade          (kalos.kit)
    compat    the kalos.portal shim package (after the moves) and the kalos root

Imports of the bare root package (`from kalos import __version__`) are allowed
from every layer: any `import kalos.x` executes it anyway.

Rules: nothing imports `api` except `api` (and compat); nothing imports `bench`;
`core` imports nothing above config; `assist` imports nothing above `jobs`.

Private names: a `from X import _name` (or an import of a module whose dotted path
has an `_`-prefixed part) is a violation when X lies in a different PACKAGE than the
importing file, a package being `kalos.<sub>` or `kalos_assist`. Dunder names
(`__version__`) are public. Today's violations are listed by (file, imported name)
in `PRIVATE_IMPORT_BASELINE` below; the test fails on any new one and on any listed
one that is no longer true, so the list can only shrink.

Not seen: `importlib.import_module(...)` / `__import__(...)` calls
(kalos/api/optional_assist.py, kalos/bench/suite/adapters.py) are not import
statements and are not read. The test (tests/contract/test_import_layers.py)
enforces these rules (`ENFORCE = True`): any unplaced module or new/unlisted
violation fails, and `tests/contract/import_layers_baseline.json` is empty.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "kalos"
ASSIST_ROOT = ROOT / "packages" / "kalos-assist"
# Top-level import name -> the directory that holds it (its sys.path entry).
SOURCES: dict[str, Path] = {"kalos": ROOT, "kalos_assist": ASSIST_ROOT}
BASELINE = ROOT / "tests" / "contract" / "import_layers_baseline.json"

LAYER_ORDER = (
    "util", "data", "config", "core", "libs", "runtime", "ingest", "storage", "analysis",
    "campaigns", "jobs", "assist", "api", "bench", "kit", "compat",
)

# Longest prefix wins. Today's paths first, then the REORG_PLAN 2.1 target paths.
PLACEMENT: dict[str, str] = {
    "kalos": "compat",  # the root package __init__ (re-exports core + data)
    "kalos.util": "util",
    "kalos.data": "data",
    "kalos.config": "config",
    "kalos.core": "core",
    "kalos.features": "core",
    "kalos.versions": "core",
    # Kalos 2.0 numerical packages: HTTP-, storage- and LLM-free, same rules as core.
    "kalos.surrogates": "core",
    "kalos.optimization": "core",
    "kalos.reliability": "core",
    "kalos.twins": "core",
    "kalos.normalize": "libs",
    "kalos.domains": "libs",
    "kalos.validation": "libs",
    "kalos.scale": "libs",
    "kalos.providers": "libs",
    "kalos.runtime": "runtime",
    "kalos.ingest": "ingest",
    "kalos.storage": "storage",
    "kalos.analysis": "analysis",
    "kalos.campaigns": "campaigns",
    "kalos.records": "campaigns",
    "kalos.jobs": "jobs",
    "kalos.api": "api",
    "kalos.portal": "api",  # minimal `python -m kalos.portal` delegator to kalos.api.__main__
    "kalos.bench": "bench",
    "kalos.kit": "kit",
    # The optional assistant package (packages/kalos-assist), docs/ARCHITECTURE.md.
    "kalos_assist": "assist",
    # Its FastAPI routers are HTTP code that kalos/api/optional_assist.py mounts:
    # same rules as kalos.api (they read the verified principal through kalos.api.auth).
    "kalos_assist.routers": "api",
}

_BELOW_API = ("util", "data", "config", "core", "libs", "runtime", "ingest", "storage", "analysis",
              "campaigns", "jobs")
ALLOWED: dict[str, frozenset[str]] = {
    "util": frozenset({"util"}),
    "data": frozenset({"util", "data"}),
    "config": frozenset({"util", "data", "config"}),
    "core": frozenset({"util", "data", "config", "core"}),
    "libs": frozenset({"util", "data", "config", "core", "libs"}),
    "runtime": frozenset({"util", "data", "config", "runtime"}),
    "ingest": frozenset({"util", "data", "config", "core", "libs", "runtime", "ingest"}),
    "storage": frozenset({"util", "data", "config", "storage"}),
    "analysis": frozenset({"util", "data", "config", "core", "libs", "ingest", "analysis"}),
    "campaigns": frozenset({"util", "data", "config", "core", "libs", "ingest", "storage", "analysis",
                            "campaigns"}),
    "jobs": frozenset({"util", "data", "config", "core", "libs", "runtime", "ingest", "storage", "analysis",
                       "campaigns", "jobs"}),
    "assist": frozenset({*_BELOW_API, "assist"}),
    "api": frozenset({*_BELOW_API, "assist", "api"}),
    "bench": frozenset({"util", "data", "config", "core", "libs", "ingest", "storage", "analysis",
                        "campaigns", "bench"}),
    "kit": frozenset({"util", "data", "config", "core", "kit"}),
    "compat": frozenset(LAYER_ORDER),
}


# Cross-package imports of private names that exist today, as (file, "module.name").
# Do not add to this list: make the name public in its own module (drop the leading
# underscore, export it) or move the helper, then delete the line here. The test
# fails on a new entry and on a listed one that is no longer true.
PRIVATE_IMPORT_BASELINE: frozenset[tuple[str, str]] = frozenset({
    # The assistant package (packages/kalos-assist) reaching into the engine.
    ("packages/kalos-assist/kalos_assist/llm.py", "kalos.providers.info._ANTHROPIC_MODEL_ENV"),
    ("packages/kalos-assist/kalos_assist/llm.py", "kalos.providers.info._DEFAULT_ANTHROPIC_MODEL"),
    ("packages/kalos-assist/kalos_assist/routers/assist.py", "kalos.api.routers.campaigns._audit"),
    ("packages/kalos-assist/kalos_assist/routers/assist.py", "kalos.api.routers.campaigns._valid_campaign_id"),
    ("packages/kalos-assist/kalos_assist/routers/sop.py", "kalos.api.routers.campaigns._audit"),
    ("packages/kalos-assist/kalos_assist/routers/sop.py", "kalos.api.routers.campaigns._valid_campaign_id"),
    ("packages/kalos-assist/kalos_assist/semantic.py", "kalos.normalize.payload._is_identity_header"),
    ("packages/kalos-assist/kalos_assist/setup_suggest.py", "kalos.normalize.payload._is_identity_header"),
    # Inside the engine, across kalos.<sub> packages.
    ("kalos/analysis/parts/anonymize.py", "kalos.data.anonymizer._hash"),
    ("kalos/analysis/run.py", "kalos.data.anonymizer._hash"),
    ("kalos/analysis/stages/prepare.py", "kalos.ingest.uploads._ERR_TOO_MANY_FIT_ROWS"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._FeasibilityGate"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._FeasibilityGatedLogNEI"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._fewer_notice"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._is_distinct"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._linear_ok"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._optimize_mixed"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._resolve_cardinalities"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._sanitize_pending"),
    ("kalos/analysis/stages/propose.py", "kalos.core.optimize._validate_linear_constraints"),
    ("kalos/analysis/stages/propose.py", "kalos.core.space_filling._fewer_notice"),
    ("kalos/api/app.py", "kalos.analysis.run._analyze"),
    ("kalos/api/app.py", "kalos.analysis.run._annotate"),
    ("kalos/api/app.py", "kalos.ingest.uploads._ERR_FIT"),
    ("kalos/api/app.py", "kalos.ingest.uploads._ERR_PARSE"),
    ("kalos/api/app.py", "kalos.ingest.uploads._ERR_TOO_MANY_FIT_ROWS"),
    ("kalos/api/app.py", "kalos.ingest.uploads._parse_upload"),
    ("kalos/api/routers/exports.py", "kalos.analysis.parts.anonymize._is_identifier_name"),
    ("kalos/api/routers/exports.py", "kalos.data.anonymizer._hash"),
    ("kalos/api/routers/scale.py", "kalos.ingest.uploads._ERR_PARSE"),
    ("kalos/api/routers/scale.py", "kalos.ingest.uploads._parse_upload"),
    ("kalos/bench/coverage_at_proposals.py", "kalos.analysis.run._analyze"),
    ("kalos/bench/faults/runner.py", "kalos.analysis.parts.columns._dedupe_columns"),
    ("kalos/bench/faults/runner.py", "kalos.analysis.run._analyze"),
    ("kalos/bench/saas_experiment.py", "kalos.core.surrogate._fit_mll_with_retry"),
    ("kalos/bench/trust_leaks.py", "kalos.analysis.run._analyze"),
    ("kalos/campaigns/campaign.py", "kalos.storage.campaign_repo._clip"),
    ("kalos/campaigns/campaign.py", "kalos.util.serialization._json_safe_records"),
    ("kalos/campaigns/setup.py", "kalos.analysis.run._analyze"),
    ("kalos/ingest/uploads.py", "kalos.data.anonymizer._hash"),
    ("kalos/jobs/reanalyze.py", "kalos.analysis.run._analyze"),
    ("kalos/jobs/worker.py", "kalos.analysis.run._analyze"),
    ("kalos/kit/__init__.py", "kalos.data.anonymizer._hash"),
    ("kalos/normalize/apply.py", "kalos.data.anonymizer._hash"),
    ("kalos/normalize/config.py", "kalos.providers.openai_compatible_provider._remote_allowed"),
    ("kalos/normalize/harmonize_spec.py", "kalos.data.anonymizer._hash"),
    ("kalos/surrogates/gp.py", "kalos.core.surrogate._fit_mll_with_retry"),
})


def layer_of(module: str) -> str | None:
    if module == "kalos":
        return PLACEMENT["kalos"]
    parts = module.split(".")
    for i in range(len(parts), 0, -1):
        prefix = ".".join(parts[:i])
        if prefix == "kalos":
            return None  # the bare kalos root matches only itself
        hit = PLACEMENT.get(prefix)
        if hit is not None:
            return hit
    return None


def _source_root(path: Path) -> Path:
    for root in sorted(SOURCES.values(), key=lambda r: -len(r.parts)):
        if path.is_relative_to(root):
            return root
    raise ValueError(f"{path} is under no source root")


def _is_ours(name: str) -> bool:
    return any(name == top or name.startswith(top + ".") for top in SOURCES)


def _module_exists(name: str) -> bool:
    top = name.split(".")[0]
    root = SOURCES.get(top)
    if root is None:
        return False
    base = root / Path(*name.split("."))
    return base.with_suffix(".py").exists() or (base / "__init__.py").exists()


def module_name(path: Path) -> str:
    rel = path.relative_to(_source_root(path)).with_suffix("")
    parts = list(rel.parts)
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _resolve_relative(module: str, is_package: bool, level: int, target: str | None) -> str:
    base = module.split(".") if is_package else module.split(".")[:-1]
    if level > 1:
        base = base[: len(base) - (level - 1)]
    return ".".join([*base, *([target] if target else [])])


def imports_of(path: Path) -> list[dict[str, Any]]:
    """Every kalos / kalos_assist import in one file: target module, line, the names
    imported (`from X import a, b`), and whether it runs at import time (module level)
    or lazily (inside a function)."""
    module = module_name(path)
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[dict[str, Any]] = []

    def visit(node: ast.AST, lazy: bool) -> None:
        for child in ast.iter_child_nodes(node):
            inner = lazy or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda))
            if isinstance(child, ast.Import):
                out.extend({"target": a.name, "line": child.lineno, "lazy": lazy, "name": None,
                            "from": a.name}
                           for a in child.names if _is_ours(a.name))
            elif isinstance(child, ast.ImportFrom):
                if child.level:
                    base = _resolve_relative(module, path.name == "__init__.py", child.level, child.module)
                else:
                    base = child.module or ""
                if _is_ours(base):
                    # `from kalos.portal import jobs` imports the submodule kalos.portal.jobs.
                    for a in child.names:
                        sub = f"{base}.{a.name}"
                        out.append({"target": sub if _module_exists(sub) else base, "line": child.lineno,
                                    "lazy": lazy, "name": a.name, "from": base})
            visit(child, inner)

    visit(tree, False)
    return out


def source_files() -> list[Path]:
    out: list[Path] = []
    for top, root in SOURCES.items():
        out.extend(p for p in sorted((root / top).rglob("*.py")) if "__pycache__" not in p.parts)
    return out


def package_of(module: str) -> str:
    """`kalos.<sub>` for the engine (the bare root is `kalos`), the top name otherwise."""
    parts = module.split(".")
    return ".".join(parts[:2]) if parts[0] == "kalos" and len(parts) > 1 else parts[0]


def _private(part: str) -> bool:
    return part.startswith("_") and not (part.startswith("__") and part.endswith("__"))


def scan() -> dict[str, Any]:
    modules: dict[str, str | None] = {}
    edges: list[dict[str, Any]] = []
    private: list[dict[str, Any]] = []
    for path in source_files():
        mod = module_name(path)
        modules[mod] = layer_of(mod)
        rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
        for imp in imports_of(path):
            edges.append({"src": mod, "dst": imp["target"], "line": imp["line"], "lazy": imp["lazy"],
                          "file": rel})
            if package_of(imp["from"]) == package_of(mod):
                continue
            hidden = [p for p in imp["from"].split(".") if _private(p)]
            if imp["name"] is not None and _private(imp["name"]):
                hidden.append(imp["name"])
            private.extend({"file": rel, "line": imp["line"], "src": mod, "from": imp["from"], "name": n}
                           for n in hidden)
    violations = []
    for e in edges:
        src_layer, dst_layer = layer_of(e["src"]), layer_of(e["dst"])
        if src_layer is None or dst_layer is None:
            continue
        if e["dst"] == "kalos":
            # The bare root (`from kalos import __version__`) adds no layer coupling.
            continue
        if dst_layer not in ALLOWED[src_layer]:
            violations.append({**e, "src_layer": src_layer, "dst_layer": dst_layer})
    return {"modules": modules, "edges": edges, "violations": violations, "private_imports": private}


def private_import_keys(private: list[dict[str, Any]]) -> set[tuple[str, str]]:
    """Baseline keys for private imports: (file, "module.name"), no line numbers."""
    return {(x["file"], f"{x['from']}.{x['name']}") for x in private}


def private_import_drift(
    result: dict[str, Any], baseline: frozenset[tuple[str, str]] | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """(new, no longer true) private imports against `PRIVATE_IMPORT_BASELINE`."""
    base = PRIVATE_IMPORT_BASELINE if baseline is None else baseline
    found = private_import_keys(result.get("private_imports", []))
    return sorted(found - base), sorted(base - found)


def violation_keys(violations: list[dict[str, Any]]) -> list[str]:
    """Baseline keys: module-to-module, without line numbers (so an unrelated edit
    above an import does not churn the baseline)."""
    return sorted({f"{v['src']} -> {v['dst']}" for v in violations})


def package_cycles(edges: list[dict[str, Any]]) -> list[tuple[str, str]]:
    def pkg(m: str) -> str:
        parts = m.split(".")
        return ".".join(parts[:2]) if len(parts) > 1 else m

    pairs = {(pkg(e["src"]), pkg(e["dst"])) for e in edges if pkg(e["src"]) != pkg(e["dst"])}
    return sorted((a, b) for a, b in pairs if (b, a) in pairs and a < b)


def report(result: dict[str, Any], baseline: list[str] | None) -> str:
    v = result["violations"]
    keys = violation_keys(v)
    by_pair = Counter(f"{x['src_layer']} -> {x['dst_layer']}" for x in v)
    lines = [f"import-layer report: {len(result['modules'])} modules, {len(result['edges'])} kalos imports, "
             f"{len(v)} violating import statements ({len(keys)} module edges)"]
    unplaced = sorted(m for m, layer in result["modules"].items() if layer is None)
    if unplaced:
        lines.append(f"  UNPLACED modules (add them to PLACEMENT): {unplaced}")
    for pair, n in sorted(by_pair.items(), key=lambda kv: (-kv[1], kv[0])):
        lines.append(f"  {n:4d}  {pair}")
    cycles = package_cycles(result["edges"])
    lines.append(f"  package cycles: {['<->'.join(c) for c in cycles] or 'none'}")
    if baseline is not None:
        new = sorted(set(keys) - set(baseline))
        fixed = sorted(set(baseline) - set(keys))
        lines.append(f"  vs baseline ({len(baseline)} edges): {len(new)} new, {len(fixed)} fixed")
        lines.extend(f"    NEW   {k}" for k in new)
        lines.extend(f"    FIXED {k} (remove it from the baseline)" for k in fixed)
    priv = private_import_keys(result.get("private_imports", []))
    new_priv, stale_priv = private_import_drift(result)
    lines.append(f"  cross-package private imports: {len(priv)} (baseline {len(PRIVATE_IMPORT_BASELINE)}): "
                 f"{len(new_priv)} new, {len(stale_priv)} no longer true")
    lines.extend(f"    NEW   {f}: {n}" for f, n in new_priv)
    lines.extend(f"    GONE  {f}: {n} (delete it from PRIVATE_IMPORT_BASELINE)" for f, n in stale_priv)
    by_src: dict[str, list[str]] = defaultdict(list)
    for x in v:
        lazy = " (lazy)" if x["lazy"] else ""
        by_src[x["src_layer"]].append(f"{x['file']}:{x['line']} {x['src']} -> {x['dst']} [{x['dst_layer']}]{lazy}")
    for layer in LAYER_ORDER:
        if by_src.get(layer):
            lines.append(f"  [{layer}]")
            lines.extend(f"    {s}" for s in sorted(by_src[layer]))
    return "\n".join(lines)


def load_baseline() -> list[str]:
    if not BASELINE.exists():
        return []
    data = json.loads(BASELINE.read_text(encoding="utf-8"))
    return list(data["violations"])


def write_baseline(result: dict[str, Any]) -> None:
    payload = {
        "about": "Known import-layer violations (module edges), seeded from main. Report-only until R14; "
                 "may only shrink after that. Regenerate: scripts/import_layers.py --write-baseline",
        "violations": violation_keys(result["violations"]),
    }
    BASELINE.write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--write-baseline", action="store_true")
    args = parser.parse_args(argv)
    result = scan()
    if args.write_baseline:
        write_baseline(result)
        print(f"wrote {BASELINE.relative_to(ROOT)}")
    print(report(result, load_baseline()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
