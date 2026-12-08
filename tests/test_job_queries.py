"""Unit tests for `kalos.storage.job_queries`."""
from __future__ import annotations

from pathlib import Path

from kalos.campaigns.campaign import CampaignStore
from kalos.storage.job_queries import latest_job_refusal


def test_latest_job_refusal_reads_failed_job_and_respects_tenant(tmp_path: Path) -> None:
    store = CampaignStore(tmp_path)
    try:
        cid_acme = store.create_campaign(tenant="acme", name="c1")["id"]
        cid_globex = store.create_campaign(tenant="globex", name="c2")["id"]
        assert latest_job_refusal(store, tenant="acme", campaign_id=cid_acme) is None

        with store._txn(write=True) as conn:
            conn.execute(
                "INSERT INTO jobs (id, tenant, campaign_id, kind, state, created_at, updated_at, finished_at, error_code) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("job-1", "acme", cid_acme, "analysis", "failed", 100.0, 101.0, 102.0, "insufficient_rows"),
            )
            conn.execute(
                "INSERT INTO jobs (id, tenant, campaign_id, kind, state, created_at, updated_at, finished_at, error_code) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("job-other", "globex", cid_globex, "analysis", "failed", 200.0, 201.0, 202.0, "other_err"),
            )

        assert latest_job_refusal(store, tenant="acme", campaign_id=cid_acme) == {
            "code": "insufficient_rows",
            "context": {},
            "at": 102.0,
        }
        # Tenant mismatch must never leak the other tenant's failed job.
        assert latest_job_refusal(store, tenant="acme", campaign_id=cid_globex) is None
        assert latest_job_refusal(store, tenant="globex", campaign_id=cid_acme) is None

        # A newer succeeded job clears the latest refusal.
        with store._txn(write=True) as conn:
            conn.execute(
                "INSERT INTO jobs (id, tenant, campaign_id, kind, state, created_at, updated_at, finished_at, error_code) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                ("job-2", "acme", cid_acme, "analysis", "succeeded", 150.0, 151.0, 152.0, None),
            )
        assert latest_job_refusal(store, tenant="acme", campaign_id=cid_acme) is None
    finally:
        store.close()
