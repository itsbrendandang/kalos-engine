"""Kalos portal — the campaign store: closed optimization loops, several per tenant.

See docs/CAMPAIGN_LOOP.md for the loop contract this module implements. Business
rules and transaction boundaries live here; SQL statements live in
`kalos.storage.campaign_repo`.
"""
from __future__ import annotations

import contextlib
import json
import logging
import math
import os
import sqlite3
import threading
import time
import uuid
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from typing import Any

import pandas as pd

from kalos.campaigns.prediction_history import (
    record_fold,
    record_prediction,
    record_snapshot,
    sha256_text,
    snapshot_id_for,
)
from kalos.storage import campaign_repo
from kalos.storage.campaign_repo import (
    AUDIT_ARCHIVE_DIRNAME,
    MAX_AUDIT_FIELD_CHARS,
    _clip,
)
from kalos.storage.campaign_repo import (
    CampaignRow as _Row,
)
from kalos.storage.campaign_repo import (
    append_archive as _append_archive,
)
from kalos.storage.campaign_repo import (
    archive_path as _archive_path,
)
from kalos.storage.campaign_repo import (
    archive_watermark as _archive_watermark,
)
from kalos.storage.campaign_repo import (
    ends_mid_line as _ends_mid_line,
)
from kalos.storage.migrate import (
    CAMPAIGN_ID_PATTERN,
    DB_FILENAME,
    connect,
    ensure_schema,
)
from kalos.storage.migrate import (
    campaigns_table_is_v1_compatible as _campaigns_table_is_compatible,
)
from kalos.util.tenancy import validate_tenant_id

log = logging.getLogger("kalos.portal")

DEFAULT_CAMPAIGN_NAME = "Default campaign"
LEGACY_CREATOR = "legacy-route"
MAX_CAMPAIGN_NAME_CHARS = 200
MAX_RESULT_REASON_CHARS = 256
MAX_AUDIT_DETAIL_JSON_CHARS = 4096
_UNCHECKED: Any = object()

__all__ = [
    "AUDIT_ARCHIVE_DIRNAME",
    "MAX_AUDIT_FIELD_CHARS",
    "CampaignArchived",
    "CampaignConflict",
    "CampaignError",
    "CampaignNotFound",
    "CampaignReasonRequired",
    "CampaignStore",
    "TenantCampaigns",
    "_Row",
    "_append_archive",
    "_archive_path",
    "_archive_watermark",
    "_campaigns_table_is_compatible",
    "_ends_mid_line",
    "get_campaign_store",
    "validate_campaign_id",
]


class CampaignError(ValueError):
    """A client-facing campaign operation error (safe for HTTP responses)."""


class CampaignNotFound(CampaignError):
    """No such campaign FOR THIS TENANT (malformed/missing/foreign all identical)."""

    def __init__(self) -> None:
        super().__init__("campaign not found")


class CampaignArchived(CampaignError):
    """The campaign is archived and refuses writes (HTTP 409)."""

    def __init__(self) -> None:
        super().__init__("the campaign is archived; it can be read but not changed")


class CampaignReasonRequired(CampaignError):
    """A correction (a second or later value for a run) was submitted without a reason."""

    def __init__(self) -> None:
        super().__init__(
            "a correction to a recorded result needs a reason: say why the value changed"
        )


class CampaignConflict(CampaignError):
    """The compare-and-swap failed: the campaign changed since it was read."""


def validate_campaign_id(campaign_id: object) -> str:
    """Return `campaign_id` if it is `cmp_` + 32 lowercase hex, else raise CampaignNotFound."""
    if not isinstance(campaign_id, str) or CAMPAIGN_ID_PATTERN.fullmatch(campaign_id) is None:
        raise CampaignNotFound()
    return campaign_id


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    v = float(value)
    return v if math.isfinite(v) else None


def base_row_rounds(state: Mapping[str, Any]) -> list[int] | None:
    """The round in which each of `state["base_rows"]` entered the campaign."""
    rows = state.get("base_rows")
    history = state.get("history")
    if not isinstance(rows, list) or not isinstance(history, list) or not history:
        return None
    sizes: list[int] = []
    for k, h in enumerate(history):
        if not isinstance(h, dict):
            return None
        r, n = h.get("round"), h.get("n_base")
        if not (isinstance(r, int) and isinstance(n, int)) or isinstance(r, bool) or isinstance(n, bool):
            return None
        if r != k or n < 0 or (sizes and n < sizes[-1]):
            return None
        sizes.append(n)
    if sizes[-1] != len(rows):
        return None
    out = [0] * sizes[0]
    for k in range(1, len(sizes)):
        out += [k] * (sizes[k] - sizes[k - 1])
    return out


def _best_measured(
    base_rows: list[dict[str, Any]], target: str, *, minimize: bool = False
) -> float | None:
    values = [v for row in base_rows if (v := _finite_number(row.get(target))) is not None]
    if not values:
        return None
    return min(values) if minimize else max(values)


def _goal_minimize(store: CampaignStore, tenant: str, campaign_id: str | None) -> bool:
    from kalos.campaigns.campaign_settings import get_setting

    cid = campaign_id or store.default_campaign_id(tenant=tenant)
    if cid is None:
        return False
    try:
        row = get_setting(store, tenant=tenant, campaign_id=cid, kind="setup")
    except CampaignNotFound:
        return False
    value = row.get("value") if row else None
    return isinstance(value, dict) and value.get("goal") == "minimize"


def _close_sqlite_conn(conn: sqlite3.Connection) -> None:
    with contextlib.suppress(sqlite3.Error):
        conn.close()


class _ReadConnHandle:
    """Thread-local wrapper that closes its SQLite read connection on thread exit or store close."""

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn
        self._finalizer = weakref.finalize(self, _close_sqlite_conn, conn)

    @property
    def alive(self) -> bool:
        return self._finalizer.alive

    def close(self) -> None:
        self._finalizer()


class CampaignStore:
    """Persists campaigns, their analyses, and the tenant default in `<state_dir>/portal.db`."""

    def __init__(self, state_dir: Path | None = None) -> None:
        self._dir = Path(state_dir) if state_dir is not None else Path(
            os.environ.get("KALOS_STATE_DIR", Path.home() / ".kalos")
        )
        self._dir.mkdir(parents=True, exist_ok=True)
        self._path = self._dir / DB_FILENAME
        ensure_schema(self._path, latest_dir=self._dir / "latest")
        self._lock = threading.Lock()
        self._conn = connect(self._path, check_same_thread=False)
        self._read_local = threading.local()
        self._read_conns: weakref.WeakSet[_ReadConnHandle] = weakref.WeakSet()
        self._read_conns_lock = threading.Lock()
        self._closed = False
        self._trace_callback: Callable[[str], None] | None = None

    @property
    def state_dir(self) -> Path:
        return self._dir

    def _read_conn(self) -> sqlite3.Connection:
        handle: _ReadConnHandle | None = getattr(self._read_local, "handle", None)
        if handle is not None and handle.alive and not self._closed:
            return handle.conn
        with self._read_conns_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
            trace_cb = self._trace_callback
        conn = connect(self._path, check_same_thread=False)
        conn.execute("PRAGMA query_only = ON")
        if trace_cb is not None:
            conn.set_trace_callback(trace_cb)
        handle = _ReadConnHandle(conn)
        with self._read_conns_lock:
            if self._closed:
                handle.close()
                raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
            self._read_conns.add(handle)
            self._read_local.handle = handle
        return conn

    def _set_trace_callback(self, callback: Callable[[str], None] | None) -> None:
        with self._lock:
            self._conn.set_trace_callback(callback)
        with self._read_conns_lock:
            self._trace_callback = callback
            for handle in list(self._read_conns):
                if handle.alive:
                    handle.conn.set_trace_callback(callback)

    def close(self) -> None:
        with self._read_conns_lock:
            self._closed = True
            handles = list(self._read_conns)
            self._read_conns.clear()
            self._read_local = threading.local()
        for handle in handles:
            handle.close()
        with self._lock:
            self._conn.close()

    @contextmanager
    def _txn(self, *, write: bool) -> Iterator[sqlite3.Connection]:
        if write:
            with self._lock:
                conn = self._conn
                conn.execute("BEGIN IMMEDIATE")
                try:
                    yield conn
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
                try:
                    conn.execute("COMMIT")
                except BaseException:
                    if conn.in_transaction:
                        conn.execute("ROLLBACK")
                    raise
            return

        conn = self._read_conn()
        conn.execute("BEGIN")
        try:
            yield conn
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise
        try:
            conn.execute("COMMIT")
        except BaseException:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

    @staticmethod
    def _default_id(conn: sqlite3.Connection, tenant: str) -> str | None:
        return campaign_repo.default_campaign_id(conn, tenant)

    @staticmethod
    def _row(conn: sqlite3.Connection, tenant: str, campaign_id: str) -> _Row | None:
        return campaign_repo.fetch_campaign_row(conn, tenant, campaign_id)

    @staticmethod
    def _insert_campaign(
        conn: sqlite3.Connection, tenant: str, name: str, created_by: str | None,
        *, make_default: bool,
    ) -> str:
        return campaign_repo.insert_campaign_row(
            conn, tenant, name, created_by, make_default=make_default, now=time.time()
        )

    def _resolve(
        self, conn: sqlite3.Connection, tenant: str, campaign_id: str | None, *, create: bool
    ) -> _Row | None:
        if campaign_id is not None:
            row = self._row(conn, tenant, campaign_id)
            if row is None:
                raise CampaignNotFound()
            return row
        cid = self._default_id(conn, tenant)
        if cid is None:
            if not create:
                return None
            cid = self._insert_campaign(
                conn, tenant, DEFAULT_CAMPAIGN_NAME, LEGACY_CREATOR, make_default=True
            )
        return self._row(conn, tenant, cid)

    @staticmethod
    def _cas_write(
        conn: sqlite3.Connection, tenant: str, row: _Row, state: dict[str, Any],
        expected_generation: str | None,
    ) -> str:
        new_generation = uuid.uuid4().hex
        state["generation"] = new_generation
        updated = campaign_repo.cas_write_campaign_state(
            conn, tenant, row.id, json.dumps(state), expected_generation, new_generation, time.time()
        )
        if updated != 1:
            raise CampaignConflict(
                "the campaign changed during this operation; nothing was written, please retry"
            )
        return new_generation

    @staticmethod
    def _write_analysis(
        conn: sqlite3.Connection, tenant: str, campaign_id: str, blob: str,
        dataset: str | None, campaign_generation: str | None, now: float,
        *, analysis: Mapping[str, Any] | None = None, kind: str = "publish",
        round_: int | None = None,
    ) -> int:
        campaign_repo.upsert_analysis_row(
            conn, tenant, campaign_id, blob, dataset, campaign_generation, now
        )
        return record_snapshot(
            conn, tenant=tenant, campaign_id=campaign_id, blob=blob, analysis=analysis,
            kind=kind, round_=round_, campaign_generation=campaign_generation,
            dataset=dataset, created_at=now,
        )

    @staticmethod
    def _analysis_blob(
        result: dict[str, Any], dataset: str, campaign_generation: str | None, now: float
    ) -> str | None:
        state = {**result, "dataset": dataset, "updated": now,
                 "campaign_generation": campaign_generation}
        try:
            return json.dumps(state)
        except (TypeError, ValueError):
            log.exception("analysis could not be serialized; not published")
            return None

    @staticmethod
    def _check(tenant: str, campaign_id: str | None) -> None:
        validate_tenant_id(tenant)
        if campaign_id is not None:
            validate_campaign_id(campaign_id)

    def create_campaign(
        self, *, tenant: str, name: str, created_by: str | None = None,
        make_default: bool = False,
    ) -> dict[str, Any]:
        validate_tenant_id(tenant)
        if not isinstance(name, str) or not name.strip():
            raise CampaignError("campaign name must be a non-empty string")
        name = name.strip()[:MAX_CAMPAIGN_NAME_CHARS]
        with self._txn(write=True) as conn:
            cid = self._insert_campaign(
                conn, tenant, name, _clip(created_by), make_default=make_default
            )
            row = self._row(conn, tenant, cid)
            assert row is not None
            return row.info(is_default=self._default_id(conn, tenant) == cid)

    def campaign_info(self, *, tenant: str, campaign_id: str) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            assert row is not None
            return row.info(is_default=self._default_id(conn, tenant) == row.id)

    def list_campaigns(
        self, *, tenant: str, include_archived: bool = False
    ) -> list[dict[str, Any]]:
        validate_tenant_id(tenant)
        with self._txn(write=False) as conn:
            default = self._default_id(conn, tenant)
            rows = campaign_repo.list_campaign_rows(
                conn, tenant, include_archived=include_archived
            )
            return [_Row(r).info(is_default=r[0] == default) for r in rows]

    def generation_of(self, *, tenant: str, campaign_id: str) -> str | None:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            assert row is not None
            return row.generation

    def default_campaign_id(self, *, tenant: str) -> str | None:
        validate_tenant_id(tenant)
        with self._txn(write=False) as conn:
            return self._default_id(conn, tenant)

    def archive_campaign(self, *, tenant: str, campaign_id: str) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        with self._txn(write=True) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            assert row is not None
            if row.archived_at is None:
                campaign_repo.archive_campaign_row(conn, tenant, campaign_id, time.time())
                campaign_repo.clear_tenant_default(conn, tenant, campaign_id)
            row = self._row(conn, tenant, campaign_id)
            assert row is not None
            return row.info(is_default=False)

    def update_campaign(
        self, *, tenant: str, campaign_id: str, name: str | None = None,
        archived: bool | None = None,
    ) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        if name is not None:
            if not isinstance(name, str) or not name.strip():
                raise CampaignError("campaign name must be a non-empty string")
            name = name.strip()[:MAX_CAMPAIGN_NAME_CHARS]
        with self._txn(write=True) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            assert row is not None
            now = time.time()
            if archived is False and row.archived_at is not None:
                campaign_repo.clear_campaign_archived(conn, tenant, campaign_id, now)
                row.archived_at = None
            if name is not None:
                if row.archived_at is not None:
                    raise CampaignArchived()
                campaign_repo.update_campaign_name(conn, tenant, campaign_id, name, now)
            if archived is True and row.archived_at is None:
                campaign_repo.archive_campaign_row(conn, tenant, campaign_id, now)
                campaign_repo.clear_tenant_default(conn, tenant, campaign_id)
            row = self._row(conn, tenant, campaign_id)
            assert row is not None
            return row.info(is_default=self._default_id(conn, tenant) == campaign_id)

    def for_tenant(self, tenant: str) -> TenantCampaigns:
        return TenantCampaigns(self, tenant)

    def seed(
        self, df: pd.DataFrame | None, target: str, features: list[str], *, tenant: str,
        campaign_id: str | None = None, analysis: dict[str, Any] | None = None,
        dataset: str | None = None, base_rows: list[dict[str, Any]] | None = None,
        expected_generation: Any = _UNCHECKED,
        on_commit: Callable[[sqlite3.Connection, str], None] | None = None,
    ) -> str:
        from kalos.util.serialization import _json_safe_records

        self._check(tenant, campaign_id)
        if base_rows is None:
            if df is None:
                raise TypeError("seed() needs df or base_rows")
            base_rows = _json_safe_records(df)
        now = time.time()
        state: dict[str, Any] = {
            "target": target,
            "features": list(features),
            "base_rows": base_rows,
            "pending": [],
            "round": 0,
            "seed_id": uuid.uuid4().hex,
            "history": [{"round": 0, "best": _best_measured(base_rows, target), "n_base": len(base_rows)}],
            "updated_at": now,
        }
        with self._txn(write=True) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=True)
            assert row is not None
            if row.archived_at is not None:
                raise CampaignArchived()
            expected = row.generation if expected_generation is _UNCHECKED else expected_generation
            generation = self._cas_write(conn, tenant, row, state, expected)
            if analysis is not None:
                blob = self._analysis_blob(analysis, dataset or "uploaded dataset", generation, now)
                if blob is not None:
                    self._write_analysis(
                        conn, tenant, row.id, blob, dataset, generation, now,
                        analysis=analysis, kind="upload", round_=0,
                    )
            if on_commit is not None:
                on_commit(conn, generation)
            return generation

    def ping(self) -> None:
        with self._lock:
            campaign_repo.ping_schema_migrations(self._conn)

    def get(self, *, tenant: str, campaign_id: str | None = None) -> dict[str, Any] | None:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            return row.state() if row is not None else None

    def summary(
        self, *, tenant: str, campaign_id: str | None = None,
        analysis_generation: str | None = None,
    ) -> dict[str, Any]:
        state = self.get(tenant=tenant, campaign_id=campaign_id)
        if state is None:
            return {"has_campaign": False}

        target = state["target"]
        base_rows: list[dict[str, Any]] = state["base_rows"]
        minimize = _goal_minimize(self, tenant, campaign_id)
        best = _best_measured(base_rows, target, minimize=minimize)
        history = state.get("history")
        if minimize and history:
            history = [
                {**p, "best": _best_measured(base_rows[: p["n_base"]], target, minimize=True)}
                if isinstance(p.get("n_base"), int) else p
                for p in history
            ]

        from kalos.analysis.run_prediction import run_view

        pending = [
            {**run_view(run), "round": run.get("round"), "awaiting": run["result"] is None}
            for run in state["pending"]
        ]
        n_awaiting = sum(1 for run in pending if run["awaiting"])
        return {
            "has_campaign": True,
            "target": target,
            "features": state["features"],
            "n_base": len(base_rows),
            "best": best,
            "goal": "minimize" if minimize else "maximize",
            "round": state["round"],
            "history": history
            or [{"round": state["round"], "best": best, "n_base": len(base_rows)}],
            "pending": pending,
            "n_awaiting": n_awaiting,
            "n_measured": len(pending) - n_awaiting,
            "analysis_in_sync": (
                analysis_generation is not None
                and analysis_generation == state.get("generation")
            ),
        }

    def _writable_state(
        self, conn: sqlite3.Connection, tenant: str, campaign_id: str | None, missing: str
    ) -> tuple[_Row, dict[str, Any]]:
        row = self._resolve(conn, tenant, campaign_id, create=False)
        if row is not None and row.archived_at is not None:
            raise CampaignArchived()
        state = row.state() if row is not None else None
        if row is None or state is None:
            raise CampaignError(missing)
        return row, state

    @staticmethod
    def _published_analysis(
        conn: sqlite3.Connection, tenant: str, campaign_id: str
    ) -> tuple[dict[str, Any] | None, str | None]:
        blob = campaign_repo.fetch_analysis_blob(conn, tenant, campaign_id)
        if blob is None:
            return None, None
        digest = sha256_text(blob)
        try:
            data = json.loads(blob)
        except ValueError:
            return None, digest
        return (data if isinstance(data, dict) else None), digest

    def start(
        self, recipes: list[dict[str, Any]], *, tenant: str, campaign_id: str | None = None
    ) -> list[dict[str, Any]]:
        self._check(tenant, campaign_id)
        with self._txn(write=True) as conn:
            row, state = self._writable_state(
                conn, tenant, campaign_id, "no active campaign; upload a run sheet first"
            )
            target = state["target"]
            allowed = set(state.get("features") or [])
            for base in state.get("base_rows") or []:
                allowed.update(base.keys())
            allowed.discard(target)
            now = time.time()
            appended: list[dict[str, Any]] = []
            from kalos.analysis.recipe_values import (
                check_recipe_values,
                column_kinds,
                pending_capacity_problem,
            )

            capacity = pending_capacity_problem(len(state["pending"]), len(recipes))
            if capacity:
                raise CampaignError(capacity)
            kinds = column_kinds(state.get("base_rows") or [], allowed)
            from kalos.analysis.run_prediction import prediction_at_start, run_view
            from kalos.analysis.run_record import provenance_ref

            published, published_sha = self._published_analysis(conn, tenant, row.id)
            analysis_ref = provenance_ref(published)
            snapshot_id = (
                snapshot_id_for(conn, tenant=tenant, campaign_id=row.id, analysis_sha256=published_sha)
                if published_sha is not None else None
            )
            for recipe in recipes:
                recipe_map = recipe.get("recipe")
                if not isinstance(recipe_map, dict) or not recipe_map:
                    raise CampaignError(
                        "each recipe must include a non-empty 'recipe' mapping of feature -> value"
                    )
                unknown = [k for k in recipe_map if k not in allowed]
                if unknown:
                    raise CampaignError(
                        f"recipe has {len(unknown)} key(s) that are not feature columns of "
                        "this campaign's dataset (the target column is not a feature)"
                    )
                recipe_map, problem = check_recipe_values(recipe_map, kinds)
                if problem:
                    raise CampaignError(problem)
                prediction = prediction_at_start(
                    recipe_map, published, kinds, analysis_ref=analysis_ref, now=now
                )
                engine = bool(prediction.get("available"))
                run = {
                    "id": uuid.uuid4().hex,
                    "recipe": recipe_map,
                    "pred": prediction["pred"] if engine else recipe.get("pred"),
                    "std": prediction["std"] if engine else recipe.get("std"),
                    "pred_source": "engine" if engine else "caller",
                    "prediction_at_start": prediction,
                    "mode": recipe.get("mode"),
                    "reason": recipe.get("reason"),
                    "result": None,
                    "round": state["round"],
                    "created_at": now,
                    "measured_at": None,
                    "analysis_provenance": dict(analysis_ref) if analysis_ref else None,
                }
                state["pending"].append(run)
                appended.append(run)
                index = prediction.get("proposal_index") if engine else None
                proposals = (published or {}).get("proposals")
                proposal = (
                    proposals[index]
                    if isinstance(index, int) and isinstance(proposals, list)
                    and 0 <= index < len(proposals) and isinstance(proposals[index], dict)
                    else None
                )
                record_prediction(
                    conn, tenant=tenant, campaign_id=row.id, run_id=run["id"],
                    round_=state["round"], seed_id=state.get("seed_id"), recipe=recipe_map,
                    block=prediction, proposal=proposal, pred_source=run["pred_source"],
                    analysis_sha256=published_sha if engine else None,
                    analysis_snapshot_id=snapshot_id if engine else None,
                    source="start", recorded_at=now, analysis=published if engine else None,
                )
            state["updated_at"] = now
            self._cas_write(conn, tenant, row, state, row.generation)
            return [run_view(run) for run in appended]

    def set_result(
        self, run_id: str, value: float, *, tenant: str, campaign_id: str | None = None,
        reason: str | None = None, actor: str | None = None, auth_method: str | None = None,
        audit: bool = False,
    ) -> dict[str, Any]:
        if not math.isfinite(value):
            raise CampaignError(f"result value must be a finite number; got {value!r}")
        reason_text = reason.strip()[:MAX_RESULT_REASON_CHARS] if isinstance(reason, str) else ""
        self._check(tenant, campaign_id)
        with self._txn(write=True) as conn:
            row, state = self._writable_state(
                conn, tenant, campaign_id, f"no active campaign; unknown run id {run_id!r}"
            )
            for run in state["pending"]:
                if run["id"] == run_id:
                    prior = run["result"]
                    if prior is not None and not reason_text:
                        raise CampaignReasonRequired()
                    now = time.time()
                    version = campaign_repo.count_run_results(conn, tenant, row.id, run_id) + 1
                    campaign_repo.insert_run_result_row(
                        conn,
                        tenant=tenant,
                        campaign_id=row.id,
                        run_id=run_id,
                        version=version,
                        value=value,
                        previous_value=prior,
                        reason=reason_text or None,
                        actor=_clip(actor),
                        auth_method=_clip(auth_method),
                        recorded_at=now,
                    )
                    from kalos.campaigns.result_referee import judge_run

                    entry_check = judge_run(value, run, state)
                    run["result"] = value
                    run["measured_at"] = now
                    run["result_version"] = version
                    run["entry_check"] = entry_check
                    state["updated_at"] = now
                    self._cas_write(conn, tenant, row, state, row.generation)
                    if audit:
                        detail = json.dumps({
                            "run_id": run_id, "version": version, "old_value": prior,
                            "new_value": value, "reason": reason_text or None,
                            "actor": _clip(actor, 128),
                        }, ensure_ascii=False, sort_keys=True)
                        self._insert_audit(
                            conn, tenant=tenant, action="campaign.result", outcome="ok",
                            subject=actor, auth_method=auth_method, campaign_id=row.id,
                            detail=detail, now=now, structured_detail=True,
                        )
                    from kalos.analysis.run_prediction import run_view

                    return {
                        **run_view(run),
                        "verdict": entry_check,
                        "held": False,
                        "previous_result": prior,
                        "result_reason": reason_text or None,
                        "result_actor": _clip(actor),
                        "result_recorded_at": now,
                    }
            raise CampaignError(f"unknown pending run id {run_id!r}")

    def result_history(
        self, run_id: str, *, tenant: str, campaign_id: str | None = None
    ) -> list[dict[str, Any]]:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            if row is None:
                return []
            return campaign_repo.fetch_run_result_history(conn, tenant, row.id, run_id)

    def plan_fold(
        self, *, tenant: str, campaign_id: str | None = None
    ) -> tuple[pd.DataFrame, str, str | None]:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as conn:
            _row, state = self._writable_state(
                conn, tenant, campaign_id, "no active campaign; upload a run sheet first"
            )
        target = state["target"]
        folded = list(state["base_rows"])
        measured = 0
        for run in state["pending"]:
            if run["result"] is not None:
                folded.append({**run["recipe"], target: run["result"]})
                measured += 1
        if measured == 0:
            raise CampaignError("no measured runs to fold; log at least one result first")
        frame = pd.DataFrame(folded)
        rounds = base_row_rounds(state)
        if rounds is not None:
            frame.attrs["kalos_round_index"] = [*rounds, *([int(state["round"]) + 1] * measured)]
        return frame, target, state.get("generation")

    def awaiting_recipes(
        self, *, tenant: str, campaign_id: str | None = None
    ) -> list[dict[str, Any]]:
        state = self.get(tenant=tenant, campaign_id=campaign_id)
        if state is None:
            return []
        return [
            dict(run["recipe"])
            for run in state["pending"]
            if run["result"] is None and isinstance(run.get("recipe"), dict)
        ]

    def commit_fold(
        self, generation: str | None, *, tenant: str, campaign_id: str | None = None,
        analysis: dict[str, Any] | None = None, dataset: str | None = None,
        on_commit: Callable[[sqlite3.Connection, str], None] | None = None,
    ) -> dict[str, Any]:
        self._check(tenant, campaign_id)
        changed = (
            "the campaign changed during re-analysis (a new upload or result "
            "landed); nothing was committed — please re-analyze again"
        )
        with self._txn(write=True) as conn:
            row, state = self._writable_state(
                conn, tenant, campaign_id, "no active campaign; nothing to commit"
            )
            if row.generation != generation:
                raise CampaignConflict(changed)
            target = state["target"]
            still_pending: list[dict[str, Any]] = []
            folded_runs: list[dict[str, Any]] = []
            for run in state["pending"]:
                if run["result"] is not None:
                    state["base_rows"].append({**run["recipe"], target: run["result"]})
                    folded_runs.append(run)
                else:
                    still_pending.append(run)
            state["pending"] = still_pending
            state["round"] += 1
            history = state.setdefault("history", [])
            history.append(
                {
                    "round": state["round"],
                    "best": _best_measured(state["base_rows"], target),
                    "n_base": len(state["base_rows"]),
                }
            )
            now = time.time()
            state["updated_at"] = now
            try:
                new_generation = self._cas_write(conn, tenant, row, state, generation)
            except CampaignConflict:
                raise CampaignConflict(changed) from None
            snapshot_id: int | None = None
            if analysis is not None:
                label = dataset or f"campaign round {state['round']}"
                blob = self._analysis_blob(analysis, label, new_generation, now)
                if blob is not None:
                    snapshot_id = self._write_analysis(
                        conn, tenant, row.id, blob, label, new_generation, now,
                        analysis=analysis, kind="reanalyze", round_=state["round"],
                    )
            for run in folded_runs:
                record_fold(
                    conn, tenant=tenant, campaign_id=row.id, run=run,
                    folded_in_round=state["round"], analysis_snapshot_id=snapshot_id,
                    folded_at=now,
                )
            if on_commit is not None:
                on_commit(conn, new_generation)
            return state

    def save_analysis(
        self, result: dict[str, Any], dataset: str, *, tenant: str,
        campaign_id: str | None = None, campaign_generation: str | None = None,
    ) -> None:
        self._check(tenant, campaign_id)
        now = time.time()
        blob = self._analysis_blob(result, dataset, campaign_generation, now)
        if blob is None:
            return
        with self._txn(write=True) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=True)
            assert row is not None
            if row.archived_at is not None:
                raise CampaignArchived()
            current = row.state()
            in_sync = campaign_generation is not None and campaign_generation == row.generation
            rnd = current.get("round") if (in_sync and current is not None) else None
            self._write_analysis(
                conn, tenant, row.id, blob, dataset, campaign_generation, now, analysis=result,
                kind="publish",
                round_=rnd if isinstance(rnd, int) and not isinstance(rnd, bool) else None,
            )

    def load_analysis(
        self, *, tenant: str, campaign_id: str | None = None
    ) -> dict[str, Any] | None:
        self._check(tenant, campaign_id)
        with self._txn(write=False) as conn:
            row = self._resolve(conn, tenant, campaign_id, create=False)
            if row is None:
                return None
            blob = campaign_repo.fetch_analysis_blob(conn, tenant, row.id)
        if blob is None:
            return None
        try:
            data = json.loads(blob)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    def record_audit(
        self, *, tenant: str, action: str, outcome: str, subject: str | None = None,
        auth_method: str | None = None, campaign_id: str | None = None,
        job_id: str | None = None, request_id: str | None = None, detail: str | None = None,
    ) -> None:
        validate_tenant_id(tenant)
        with self._txn(write=True) as conn:
            self._insert_audit(
                conn, tenant=tenant, action=action, outcome=outcome, subject=subject,
                auth_method=auth_method, campaign_id=campaign_id, job_id=job_id,
                request_id=request_id, detail=detail, now=time.time(),
            )

    @staticmethod
    def _insert_audit(
        conn: sqlite3.Connection, *, tenant: str, action: str, outcome: str,
        subject: str | None = None, auth_method: str | None = None,
        campaign_id: str | None = None, job_id: str | None = None,
        request_id: str | None = None, detail: str | None = None, now: float,
        structured_detail: bool = False,
    ) -> None:
        if structured_detail and detail is not None:
            if len(detail) > MAX_AUDIT_DETAIL_JSON_CHARS:
                raise ValueError("structured audit detail exceeds its bound; not recorded")
            stored_detail: str | None = detail
        else:
            stored_detail = _clip(detail)
        campaign_repo.insert_audit_row(
            conn,
            tenant=tenant,
            action=action,
            outcome=outcome,
            subject=subject,
            auth_method=auth_method,
            campaign_id=campaign_id,
            job_id=job_id,
            request_id=request_id,
            detail=stored_detail,
            now=now,
        )

    def archive_audit_log(self, retention_days: int, *, now: float | None = None) -> int:
        if retention_days < 1:
            raise ValueError("retention_days must be at least 1")
        cutoff = (time.time() if now is None else now) - retention_days * 86_400.0
        archive_dir = self._dir / AUDIT_ARCHIVE_DIRNAME
        pending: list[tuple[str, list[tuple[Any, ...]]]] = []
        with self._txn(write=False) as conn:
            for tenant in campaign_repo.fetch_distinct_audit_tenants(conn):
                watermark = _archive_watermark(_archive_path(archive_dir, tenant))
                rows = campaign_repo.fetch_audit_rows_since(conn, tenant, cutoff, watermark)
                if rows:
                    pending.append((tenant, rows))
        archived = 0
        for tenant, rows in pending:
            _append_archive(_archive_path(archive_dir, tenant), rows)
            archived += len(rows)
        return archived

    def audit_entries(self, *, tenant: str, limit: int = 100) -> list[dict[str, Any]]:
        validate_tenant_id(tenant)
        with self._txn(write=False) as conn:
            return campaign_repo.fetch_audit_entries(conn, tenant, limit)


_TENANT_METHODS = frozenset({
    "create_campaign", "campaign_info", "list_campaigns", "default_campaign_id",
    "archive_campaign", "update_campaign", "seed", "get", "summary", "start", "set_result", "plan_fold",
    "awaiting_recipes", "commit_fold", "save_analysis", "load_analysis",
    "record_audit", "audit_entries", "result_history",
})


class TenantCampaigns:
    """`store.for_tenant(t)`: every tenant-scoped store method with `tenant=` pre-bound."""

    def __init__(self, store: CampaignStore, tenant: str) -> None:
        self._store = store
        self.tenant = validate_tenant_id(tenant)

    def __getattr__(self, name: str) -> Any:
        if name not in _TENANT_METHODS:
            raise AttributeError(name)
        return partial(getattr(self._store, name), tenant=self.tenant)


_STORE: CampaignStore | None = None


def get_campaign_store() -> CampaignStore:
    """The module-level `CampaignStore` at `$KALOS_STATE_DIR` (or `~/.kalos/portal.db`)."""
    global _STORE
    if _STORE is None:
        _STORE = CampaignStore()
    return _STORE
