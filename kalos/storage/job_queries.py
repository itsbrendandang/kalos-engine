"""Read-only SQL queries and metadata helpers on the `jobs` table (storage layer).

Placed in `kalos.storage` so `campaigns`, `assist`, and `jobs` can all read job
metadata without importing upward into `kalos.jobs`.
"""
from __future__ import annotations

import json
import sqlite3
from typing import Any

REANALYZE_MODE = "reanalyze"


def job_kind_from_params(params_text: Any) -> str:
    """`'reanalyze'` or `'analysis'`, from the serialized `params.mode` JSON."""
    try:
        data = json.loads(params_text or "{}")
    except (TypeError, ValueError):
        return "analysis"
    if isinstance(data, dict) and data.get("mode") == REANALYZE_MODE:
        return REANALYZE_MODE
    return "analysis"


def latest_job_refusal(store: Any, *, tenant: str, campaign_id: str) -> dict[str, Any] | None:
    """Return the newest job's refusal unless a newer analysis was published."""
    try:
        with store._txn(write=False) as conn:
            row = conn.execute(
                "SELECT j.state, j.error_code, j.finished_at, a.updated_at > j.finished_at "
                "FROM jobs j LEFT JOIN analyses a "
                "ON a.tenant = j.tenant AND a.campaign_id = j.campaign_id "
                "WHERE j.tenant = ? AND j.campaign_id = ? "
                "ORDER BY j.created_at DESC, j.id DESC LIMIT 1",
                (tenant, campaign_id),
            ).fetchone()
    except sqlite3.Error:
        return None
    if not row:
        return None
    state, error_code, finished_at, superseded = row
    if state != "failed" or not error_code or superseded:
        return None
    return {
        "code": error_code,
        "context": {},
        "at": float(finished_at) if isinstance(finished_at, (int, float)) else None,
    }


__all__ = ["REANALYZE_MODE", "job_kind_from_params", "latest_job_refusal"]
