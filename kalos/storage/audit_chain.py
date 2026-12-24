"""Tamper-evident SHA-256 hash-chaining primitives for append-only audit logs.

Lives in `kalos.storage` so both SQLite persistence (`campaign_repo.py`) and
API-layer governance (`kalos.api.governance`) share one canonical implementation
with zero upward import-layer violations.
"""
from __future__ import annotations

import copy
import hashlib
import hmac
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

GENESIS_HASH = "0" * 64


@dataclass(frozen=True)
class AuditChainRecord:
    """An audit entry linked to its predecessor via SHA-256."""

    index: int
    payload: dict[str, Any]
    prev_hash: str
    entry_hash: str


@dataclass(frozen=True)
class AuditVerificationResult:
    """Outcome of verifying a tamper-evident audit chain."""

    valid: bool
    checked: int
    failed_index: int | None = None
    reason: str | None = None


def compute_entry_hash(payload: Mapping[str, Any], prev_hash: str) -> str:
    """Compute canonical SHA-256 hex digest over `(prev_hash, payload)`."""
    if not isinstance(prev_hash, str) or not prev_hash:
        raise ValueError("prev_hash must be a non-empty string")
    canonical = json.dumps(
        {"prev_hash": prev_hash, "payload": payload},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def append_audit_hash(
    chain: Sequence[AuditChainRecord],
    payload: Mapping[str, Any],
    *,
    genesis_hash: str = GENESIS_HASH,
) -> AuditChainRecord:
    """Create the next `AuditChainRecord` chained onto `chain`."""
    if chain:
        prev = chain[-1]
        prev_hash = prev.entry_hash
        index = prev.index + 1
    else:
        prev_hash = genesis_hash
        index = 0
    payload_copy = copy.deepcopy(dict(payload))
    entry_hash = compute_entry_hash(payload_copy, prev_hash)
    return AuditChainRecord(
        index=index,
        payload=payload_copy,
        prev_hash=prev_hash,
        entry_hash=entry_hash,
    )


def _coerce_record(entry: AuditChainRecord | Mapping[str, Any]) -> AuditChainRecord:
    if isinstance(entry, AuditChainRecord):
        return entry
    return AuditChainRecord(
        index=int(entry["index"]),
        payload=copy.deepcopy(dict(entry["payload"])),
        prev_hash=str(entry["prev_hash"]),
        entry_hash=str(entry["entry_hash"]),
    )


def verify_audit_chain(
    records: Sequence[AuditChainRecord | Mapping[str, Any]],
    *,
    genesis_hash: str = GENESIS_HASH,
    expected_length: int | None = None,
    expected_head_hash: str | None = None,
) -> AuditVerificationResult:
    """Verify sequential indices, `prev_hash` linkage, and SHA-256 digests."""
    expected_prev = genesis_hash
    for i, raw in enumerate(records):
        try:
            rec = _coerce_record(raw)
        except (KeyError, TypeError, ValueError) as exc:
            return AuditVerificationResult(
                valid=False,
                checked=i,
                failed_index=i,
                reason=f"malformed audit record: {exc}",
            )
        if rec.index != i:
            return AuditVerificationResult(
                valid=False,
                checked=i,
                failed_index=i,
                reason=f"index mismatch: expected {i}, got {rec.index}",
            )
        if not hmac.compare_digest(rec.prev_hash, expected_prev):
            return AuditVerificationResult(
                valid=False,
                checked=i,
                failed_index=i,
                reason=f"prev_hash mismatch at index {i}",
            )
        try:
            expected_hash = compute_entry_hash(rec.payload, rec.prev_hash)
        except (TypeError, ValueError) as exc:
            return AuditVerificationResult(
                valid=False,
                checked=i,
                failed_index=i,
                reason=f"unhashable audit payload: {exc}",
            )
        if not hmac.compare_digest(rec.entry_hash, expected_hash):
            return AuditVerificationResult(
                valid=False,
                checked=i,
                failed_index=i,
                reason=f"entry_hash mismatch at index {i}",
            )
        expected_prev = rec.entry_hash
    if expected_length is not None and len(records) != expected_length:
        return AuditVerificationResult(
            valid=False,
            checked=len(records),
            reason=f"chain length mismatch: expected {expected_length}, got {len(records)}",
        )
    if expected_head_hash is not None:
        head_ok = (
            hmac.compare_digest(genesis_hash, expected_head_hash)
            if not records
            else hmac.compare_digest(expected_prev, expected_head_hash)
        )
        if not head_ok:
            return AuditVerificationResult(
                valid=False,
                checked=len(records),
                reason="head_hash mismatch (possible tail truncation)",
            )
    return AuditVerificationResult(valid=True, checked=len(records))


__all__ = [
    "GENESIS_HASH",
    "AuditChainRecord",
    "AuditVerificationResult",
    "append_audit_hash",
    "compute_entry_hash",
    "verify_audit_chain",
]
