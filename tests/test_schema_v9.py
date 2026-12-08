"""Schema v9: covering `(tenant, id)` index on `audit_log`."""
from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from kalos.campaigns.campaign import CampaignStore
from kalos.storage import migrate

_V9_INDEX = "audit_log_tenant_id_idx"


def _q(db: Path, sql: str, params: tuple = ()) -> list[tuple]:
    conn = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    try:
        return conn.execute(sql, params).fetchall()
    finally:
        conn.close()


def _names(db: Path, kind: str) -> set[str]:
    return {
        r[0]
        for r in _q(
            db,
            "SELECT name FROM sqlite_master WHERE type = ? AND name NOT LIKE 'sqlite_%'",
            (kind,),
        )
    }


def _snapshot(db: Path) -> dict[str, list[tuple]]:
    return {
        t: sorted(_q(db, f'SELECT * FROM "{t}"'), key=repr)  # noqa: S608
        for t in sorted(_names(db, "table"))
    }


def test_fresh_store_creates_v9_index(tmp_path: Path) -> None:
    CampaignStore(tmp_path).close()
    db = tmp_path / "portal.db"
    assert migrate.SCHEMA_VERSION == 9
    assert _q(db, "SELECT version, name FROM schema_migrations WHERE version = 9") == [
        (9, migrate.V9_NAME)
    ]
    assert _V9_INDEX in _names(db, "index")
    cols = [r[2] for r in _q(db, f"PRAGMA index_info({_V9_INDEX})")]
    assert cols == ["tenant", "id"]

    conn = migrate.connect(db)
    try:
        plan = "\n".join(
            str(r[3])
            for r in conn.execute(
                "EXPLAIN QUERY PLAN SELECT id, tenant, ts FROM audit_log "
                "WHERE tenant = 'acme' ORDER BY id ASC"
            ).fetchall()
        )
    finally:
        conn.close()
    assert _V9_INDEX in plan


def test_v8_to_v9_upgrade_and_v9_to_v8_rollback_keep_all_rows(tmp_path: Path) -> None:
    store = CampaignStore(tmp_path)
    cid = store.create_campaign(tenant="acme", name="c1")["id"]
    store.record_audit(tenant="acme", action="campaign.create", outcome="ok", campaign_id=cid)
    store.close()
    db = tmp_path / "portal.db"

    assert migrate.migrate_down(db, target=migrate.V8).action == "rolled_back"
    assert _q(db, "SELECT MAX(version) FROM schema_migrations") == [(8,)]
    assert _V9_INDEX not in _names(db, "index")

    v8_snapshot = _snapshot(db)
    v8_snapshot.pop("schema_migrations")

    plan = migrate.migrate_up(db, dry_run=True).plan_text
    assert f"schema v8 -> v{migrate.SCHEMA_VERSION}" in plan and _V9_INDEX in plan

    up = migrate.migrate_up(db)
    assert up.action == "migrated"
    assert _q(db, "SELECT MAX(version) FROM schema_migrations") == [(9,)]
    assert _V9_INDEX in _names(db, "index")

    after = _snapshot(db)
    after.pop("schema_migrations")
    assert after == v8_snapshot

    down_plan = migrate.migrate_down(db, target=migrate.V8, dry_run=True).plan_text
    assert f"schema v{migrate.SCHEMA_VERSION} -> v8" in down_plan and _V9_INDEX in down_plan

    down = migrate.migrate_down(db, target=migrate.V8)
    assert down.action == "rolled_back"
    assert _q(db, "SELECT MAX(version) FROM schema_migrations") == [(8,)]
    assert _V9_INDEX not in _names(db, "index")
    conn = migrate.connect(db)
    try:
        migrate._assert_v2_shape(conn)
    finally:
        conn.close()


def test_shape_check_catches_missing_v9_index(tmp_path: Path) -> None:
    CampaignStore(tmp_path).close()
    db = tmp_path / "portal.db"
    conn = sqlite3.connect(str(db))
    conn.execute(f"DROP INDEX {_V9_INDEX}")
    conn.commit()
    conn.close()

    with pytest.raises(migrate.SchemaError, match=_V9_INDEX):
        CampaignStore(tmp_path)
    report, healthy = migrate.status_report(db)
    assert not healthy and _V9_INDEX in report
