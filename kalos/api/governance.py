"""Enterprise tenant governance: quotas, external LLM policy, and audit chains.

Provides:
- `TenantQuota` and `TenantGovernance` for per-tenant limits (campaigns, rows,
  concurrent jobs, blob storage bytes, and external LLM egress policy),
  loadable from a JSON policy dict or `KALOS_TENANT_QUOTAS_JSON`.
- Tamper-evident SHA-256 hash chaining (`AuditChainRecord`, `compute_entry_hash`,
  `append_audit_hash`, `verify_audit_chain`) for append-only audit logs.
"""
from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from kalos.config.settings import TENANT_QUOTAS_JSON_VAR, tenant_quotas_json_setting
from kalos.storage.audit_chain import (
    GENESIS_HASH,
    AuditChainRecord,
    AuditVerificationResult,
    append_audit_hash,
    compute_entry_hash,
    verify_audit_chain,
)
from kalos.util.tenancy import validate_tenant_id

QUOTAS_ENV_VAR = TENANT_QUOTAS_JSON_VAR

_QUOTA_INT_FIELDS = (
    "max_campaigns",
    "max_rows_per_campaign",
    "max_concurrent_jobs",
    "max_blob_bytes",
)


def _check_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer; got {value!r}")
    return value


@dataclass(frozen=True)
class TenantQuota:
    """Per-tenant resource limits and policy flags."""

    max_campaigns: int = 50
    max_rows_per_campaign: int = 10_000
    max_concurrent_jobs: int = 8
    max_blob_bytes: int = 100 * 1024 * 1024
    allow_external_llm: bool = True

    def __post_init__(self) -> None:
        for field_name in _QUOTA_INT_FIELDS:
            _check_non_negative_int(field_name, getattr(self, field_name))
        if not isinstance(self.allow_external_llm, bool):
            raise ValueError(
                f"allow_external_llm must be a bool; got {self.allow_external_llm!r}"
            )


class QuotaExceededError(ValueError):
    """Structured error raised when a tenant exceeds a configured quota or policy."""

    def __init__(
        self,
        *,
        code: str,
        tenant: str,
        resource: str,
        limit: int,
        current: int,
        message: str | None = None,
    ) -> None:
        self.code = code
        self.tenant = tenant
        self.resource = resource
        self.limit = limit
        self.current = current
        detail = message or (
            f"tenant '{tenant}' exceeded quota for {resource}: "
            f"current={current}, limit={limit}"
        )
        super().__init__(detail)

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "tenant": self.tenant,
            "resource": self.resource,
            "limit": self.limit,
            "current": self.current,
            "message": str(self),
        }


def _quota_from_mapping(data: Mapping[str, Any], base: TenantQuota) -> TenantQuota:
    allowed_keys = frozenset({*_QUOTA_INT_FIELDS, "allow_external_llm"})
    unknown = sorted(set(data.keys()) - allowed_keys)
    if unknown:
        raise ValueError(f"unknown quota field(s): {', '.join(unknown)}")
    updates: dict[str, Any] = {}
    for field_name in _QUOTA_INT_FIELDS:
        if field_name in data:
            updates[field_name] = _check_non_negative_int(field_name, data[field_name])
    if "allow_external_llm" in data:
        val = data["allow_external_llm"]
        if not isinstance(val, bool):
            raise ValueError(f"allow_external_llm must be a bool; got {val!r}")
        updates["allow_external_llm"] = val
    return replace(base, **updates)


class TenantGovernance:
    """Evaluates resource quotas and policy controls per tenant."""

    def __init__(
        self,
        *,
        default_quota: TenantQuota | None = None,
        overrides: Mapping[str, TenantQuota] | None = None,
    ) -> None:
        self._default = default_quota if default_quota is not None else TenantQuota()
        self._overrides: dict[str, TenantQuota] = {}
        if overrides:
            for tenant, quota in overrides.items():
                self.set_quota(tenant, quota)

    @property
    def default_quota(self) -> TenantQuota:
        return self._default

    def set_quota(self, tenant: str, quota: TenantQuota) -> None:
        validate_tenant_id(tenant)
        if not isinstance(quota, TenantQuota):
            raise TypeError("quota must be a TenantQuota instance")
        self._overrides[tenant] = quota

    def get_quota(self, tenant: str) -> TenantQuota:
        validate_tenant_id(tenant)
        return self._overrides.get(tenant, self._default)

    def check_campaign_quota(self, tenant: str, current_campaigns: int) -> None:
        quota = self.get_quota(tenant)
        _check_non_negative_int("current_campaigns", current_campaigns)
        if current_campaigns >= quota.max_campaigns:
            raise QuotaExceededError(
                code="campaign_quota_exceeded",
                tenant=tenant,
                resource="campaigns",
                limit=quota.max_campaigns,
                current=current_campaigns,
            )

    def check_row_quota(self, tenant: str, row_count: int) -> None:
        quota = self.get_quota(tenant)
        _check_non_negative_int("row_count", row_count)
        if row_count > quota.max_rows_per_campaign:
            raise QuotaExceededError(
                code="row_quota_exceeded",
                tenant=tenant,
                resource="rows_per_campaign",
                limit=quota.max_rows_per_campaign,
                current=row_count,
            )

    def check_job_quota(self, tenant: str, active_jobs: int) -> None:
        quota = self.get_quota(tenant)
        _check_non_negative_int("active_jobs", active_jobs)
        if active_jobs >= quota.max_concurrent_jobs:
            raise QuotaExceededError(
                code="job_quota_exceeded",
                tenant=tenant,
                resource="concurrent_jobs",
                limit=quota.max_concurrent_jobs,
                current=active_jobs,
            )

    def check_blob_quota(
        self,
        tenant: str,
        current_bytes: int,
        additional_bytes: int = 0,
    ) -> None:
        quota = self.get_quota(tenant)
        _check_non_negative_int("current_bytes", current_bytes)
        _check_non_negative_int("additional_bytes", additional_bytes)
        projected = current_bytes + additional_bytes
        if projected > quota.max_blob_bytes:
            raise QuotaExceededError(
                code="blob_quota_exceeded",
                tenant=tenant,
                resource="blob_bytes",
                limit=quota.max_blob_bytes,
                current=projected,
            )

    def check_external_llm_allowed(self, tenant: str) -> None:
        quota = self.get_quota(tenant)
        if not quota.allow_external_llm:
            raise QuotaExceededError(
                code="external_llm_denied",
                tenant=tenant,
                resource="external_llm",
                limit=0,
                current=1,
                message=f"tenant '{tenant}' is not permitted to call external LLM providers",
            )

    @classmethod
    def from_policy(cls, policy: Mapping[str, Any]) -> TenantGovernance:
        """Build governance rules from `{"default": {...}, "tenants": {"acme": {...}}}`."""
        if not isinstance(policy, Mapping):
            raise ValueError("governance policy must be a JSON object")
        unknown_top = sorted(set(policy.keys()) - {"default", "tenants"})
        if unknown_top:
            raise ValueError(f"unknown top-level policy key(s): {', '.join(unknown_top)}")
        base = TenantQuota()
        if "default" in policy:
            default_raw = policy["default"]
            if not isinstance(default_raw, Mapping):
                raise ValueError("policy 'default' must be an object")
            base = _quota_from_mapping(default_raw, base)
        overrides: dict[str, TenantQuota] = {}
        if "tenants" in policy:
            tenants_raw = policy["tenants"]
            if not isinstance(tenants_raw, Mapping):
                raise ValueError("policy 'tenants' must be an object")
            for tenant, raw_quota in tenants_raw.items():
                validate_tenant_id(tenant)
                if not isinstance(raw_quota, Mapping):
                    raise ValueError(f"policy for tenant '{tenant}' must be an object")
                overrides[tenant] = _quota_from_mapping(raw_quota, base)
        return cls(default_quota=base, overrides=overrides)

    @classmethod
    def from_env(cls, env_var: str = QUOTAS_ENV_VAR) -> TenantGovernance:
        """Load tenant governance policy from `KALOS_TENANT_QUOTAS_JSON` (or defaults)."""
        raw = (
            tenant_quotas_json_setting()
            if env_var == QUOTAS_ENV_VAR
            else os.environ.get(env_var, "").strip()
        )
        if not raw:
            return cls()
        try:
            parsed = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"{env_var} is not valid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError(f"{env_var} must be a JSON object")
        return cls.from_policy(parsed)


__all__ = [
    "GENESIS_HASH",
    "QUOTAS_ENV_VAR",
    "AuditChainRecord",
    "AuditVerificationResult",
    "QuotaExceededError",
    "TenantGovernance",
    "TenantQuota",
    "append_audit_hash",
    "compute_entry_hash",
    "verify_audit_chain",
]
