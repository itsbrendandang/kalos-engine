"""Unit tests for kalos.api.governance."""
from __future__ import annotations

import json

import pytest

from kalos.api.governance import (
    GENESIS_HASH,
    AuditChainRecord,
    QuotaExceededError,
    TenantGovernance,
    TenantQuota,
    append_audit_hash,
    compute_entry_hash,
    verify_audit_chain,
)


def test_tenant_quota_validation() -> None:
    q = TenantQuota()
    assert q.max_campaigns == 50
    assert q.allow_external_llm is True

    with pytest.raises(ValueError, match="max_campaigns"):
        TenantQuota(max_campaigns=-1)
    with pytest.raises(ValueError, match="max_concurrent_jobs"):
        TenantQuota(max_concurrent_jobs=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="allow_external_llm"):
        TenantQuota(allow_external_llm="no")  # type: ignore[arg-type]


def test_governance_defaults_and_overrides() -> None:
    default = TenantQuota(max_campaigns=10, max_rows_per_campaign=500, max_concurrent_jobs=2)
    gov = TenantGovernance(default_quota=default)
    assert gov.get_quota("acme") == default

    enterprise = TenantQuota(
        max_campaigns=100,
        max_rows_per_campaign=50_000,
        max_concurrent_jobs=16,
        max_blob_bytes=1024 * 1024 * 500,
        allow_external_llm=False,
    )
    gov.set_quota("bigpharma", enterprise)
    assert gov.get_quota("bigpharma") == enterprise
    assert gov.get_quota("acme") == default

    with pytest.raises(ValueError, match="invalid tenant id"):
        gov.get_quota("../bad")


def test_governance_from_policy_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    policy = {
        "default": {
            "max_campaigns": 20,
            "max_rows_per_campaign": 2000,
            "allow_external_llm": True,
        },
        "tenants": {
            "regulated": {
                "max_campaigns": 5,
                "allow_external_llm": False,
            }
        },
    }
    monkeypatch.setenv("KALOS_TENANT_QUOTAS_JSON", json.dumps(policy))
    gov = TenantGovernance.from_env()

    assert gov.get_quota("other").max_campaigns == 20
    assert gov.get_quota("other").max_rows_per_campaign == 2000
    assert gov.get_quota("other").allow_external_llm is True

    # Partial tenant override inherits default's max_rows_per_campaign
    reg = gov.get_quota("regulated")
    assert reg.max_campaigns == 5
    assert reg.max_rows_per_campaign == 2000
    assert reg.allow_external_llm is False

    monkeypatch.setenv("KALOS_TENANT_QUOTAS_JSON", "{not-json")
    with pytest.raises(ValueError, match="not valid JSON"):
        TenantGovernance.from_env()

    monkeypatch.delenv("KALOS_TENANT_QUOTAS_JSON", raising=False)
    assert TenantGovernance.from_env().default_quota == TenantQuota()

    with pytest.raises(ValueError, match="unknown quota field"):
        TenantGovernance.from_policy({"default": {"bogus_limit": 1}})


def test_all_quota_checks_and_structured_errors() -> None:
    gov = TenantGovernance(
        default_quota=TenantQuota(
            max_campaigns=2,
            max_rows_per_campaign=100,
            max_concurrent_jobs=3,
            max_blob_bytes=1000,
            allow_external_llm=False,
        )
    )

    # Campaign quota
    gov.check_campaign_quota("acme", 1)
    with pytest.raises(QuotaExceededError) as exc_cmp:
        gov.check_campaign_quota("acme", 2)
    assert exc_cmp.value.code == "campaign_quota_exceeded"
    assert exc_cmp.value.tenant == "acme"
    assert exc_cmp.value.resource == "campaigns"
    assert exc_cmp.value.limit == 2
    assert exc_cmp.value.current == 2
    assert exc_cmp.value.to_dict()["code"] == "campaign_quota_exceeded"

    # Row quota
    gov.check_row_quota("acme", 100)
    with pytest.raises(QuotaExceededError) as exc_row:
        gov.check_row_quota("acme", 101)
    assert exc_row.value.code == "row_quota_exceeded"
    assert exc_row.value.resource == "rows_per_campaign"

    # Job quota
    gov.check_job_quota("acme", 2)
    with pytest.raises(QuotaExceededError) as exc_job:
        gov.check_job_quota("acme", 3)
    assert exc_job.value.code == "job_quota_exceeded"
    assert exc_job.value.resource == "concurrent_jobs"

    # Blob quota
    gov.check_blob_quota("acme", 600, 400)
    with pytest.raises(QuotaExceededError) as exc_blob:
        gov.check_blob_quota("acme", 600, 401)
    assert exc_blob.value.code == "blob_quota_exceeded"
    assert exc_blob.value.current == 1001
    assert exc_blob.value.limit == 1000

    # External LLM policy
    with pytest.raises(QuotaExceededError) as exc_llm:
        gov.check_external_llm_allowed("acme")
    assert exc_llm.value.code == "external_llm_denied"
    assert exc_llm.value.resource == "external_llm"

    gov.set_quota("open_tenant", TenantQuota(allow_external_llm=True))
    gov.check_external_llm_allowed("open_tenant")


def test_audit_chain_valid_and_canonical_hashing() -> None:
    h1 = compute_entry_hash({"b": 2, "a": 1}, GENESIS_HASH)
    h2 = compute_entry_hash({"a": 1, "b": 2}, GENESIS_HASH)
    assert h1 == h2

    assert verify_audit_chain([]).valid is True

    chain: list[AuditChainRecord] = []
    for i in range(4):
        rec = append_audit_hash(
            chain,
            {"action": "campaign.create", "tenant": "acme", "seq": i},
        )
        chain.append(rec)

    res = verify_audit_chain(chain)
    assert res.valid is True
    assert res.checked == 4
    assert res.failed_index is None
    assert res.reason is None

    # Dict representation also verifies
    as_dicts = [
        {
            "index": r.index,
            "payload": r.payload,
            "prev_hash": r.prev_hash,
            "entry_hash": r.entry_hash,
        }
        for r in chain
    ]
    assert verify_audit_chain(as_dicts).valid is True


def test_audit_chain_detects_tampering_deletion_and_reordering() -> None:
    chain: list[AuditChainRecord] = []
    for i in range(4):
        chain.append(append_audit_hash(chain, {"action": f"evt-{i}", "tenant": "acme"}))

    # 1. Tampered payload at index 2
    tampered_payload = list(chain)
    tampered_payload[2] = AuditChainRecord(
        index=chain[2].index,
        payload={"action": "evt-2-tampered", "tenant": "acme"},
        prev_hash=chain[2].prev_hash,
        entry_hash=chain[2].entry_hash,
    )
    res_payload = verify_audit_chain(tampered_payload)
    assert res_payload.valid is False
    assert res_payload.failed_index == 2
    assert res_payload.reason is not None and "entry_hash" in res_payload.reason

    # 2. Tampered entry_hash at index 1
    tampered_hash = list(chain)
    tampered_hash[1] = AuditChainRecord(
        index=chain[1].index,
        payload=chain[1].payload,
        prev_hash=chain[1].prev_hash,
        entry_hash="f" * 64,
    )
    res_hash = verify_audit_chain(tampered_hash)
    assert res_hash.valid is False
    assert res_hash.failed_index == 1
    assert res_hash.reason is not None and "entry_hash" in res_hash.reason

    # 3. Deleted entry (index 1 removed) -> index mismatch at position 1
    deleted = [chain[0], chain[2], chain[3]]
    res_del = verify_audit_chain(deleted)
    assert res_del.valid is False
    assert res_del.failed_index == 1
    assert res_del.reason is not None and "index mismatch" in res_del.reason

    # 4. Deleted entry with renumbered indices -> prev_hash mismatch at position 1
    renumbered = [
        chain[0],
        AuditChainRecord(
            index=1,
            payload=chain[2].payload,
            prev_hash=chain[2].prev_hash,
            entry_hash=chain[2].entry_hash,
        ),
    ]
    res_renum = verify_audit_chain(renumbered)
    assert res_renum.valid is False
    assert res_renum.failed_index == 1
    assert res_renum.reason is not None and "prev_hash" in res_renum.reason

    # 5. Reordered entries -> detected at index 1
    reordered = [chain[0], chain[2], chain[1], chain[3]]
    res_reord = verify_audit_chain(reordered)
    assert res_reord.valid is False
    assert res_reord.failed_index == 1
