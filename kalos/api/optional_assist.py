"""Optional runtime bridge to the external `kalos-assist` (`kalos_assist`) package."""

from __future__ import annotations

import importlib
from typing import Any

_UNSET = object()
_MODULE_CACHE: dict[str, Any] = {}


def _load(module_path: str) -> Any | None:
    cached = _MODULE_CACHE.get(module_path, _UNSET)
    if cached is not _UNSET:
        return cached
    try:
        mod = importlib.import_module(module_path)
    except ModuleNotFoundError as exc:
        if exc.name == "kalos_assist" or (exc.name or "").startswith("kalos_assist."):
            _MODULE_CACHE[module_path] = None
            return None
        raise
    _MODULE_CACHE[module_path] = mod
    return mod


def mount_assist_routers(app: Any) -> None:
    """Mount `/api/assist/*` routers if `kalos_assist` is installed."""
    for mod_path in ("kalos_assist.routers.assist", "kalos_assist.routers.sop"):
        mod = _load(mod_path)
        if mod is not None:
            app.include_router(mod.router)


def after_write(store: Any, tenant: str, campaign_id: str | None, response: Any, *, kind: str) -> None:
    """Forward campaign write events to `kalos_assist.hooks.after_write` when installed."""
    mod = _load("kalos_assist.hooks")
    if mod is not None:
        mod.after_write(store, tenant, campaign_id, response, kind=kind)


def after_job(store: Any, tenant: str, campaign_id: str | None, *, kind: str, state: str) -> None:
    """Forward job completion events to `kalos_assist.hooks.after_job` when installed."""
    mod = _load("kalos_assist.hooks")
    if mod is not None:
        mod.after_job(store, tenant, campaign_id, kind=kind, state=state)
