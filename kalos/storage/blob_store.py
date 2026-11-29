"""Tenant-scoped binary blob storage abstraction (local filesystem, memory, S3).

Supports multi-node deployments where job inputs, analysis snapshots, and
artifacts live in shared object storage instead of a single local directory.
`LocalBlobStore` is the zero-dependency default; `S3BlobStore` lazily imports
`boto3` only when instantiated without an injected client.
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from kalos.util.tenancy import validate_tenant_id

MAX_BLOB_KEY_LENGTH = 512
_META_HASH_HEADER = "kalos-sha256"
_META_TENANT_HEADER = "kalos-tenant"


class BlobError(RuntimeError):
    """Base error for blob storage operations."""


class BlobNotFoundError(BlobError):
    """The requested blob does not exist for this tenant."""


class BlobIntegrityError(BlobError):
    """A stored blob failed SHA-256 or metadata integrity verification."""


class BlobValidationError(BlobError, ValueError):
    """A tenant id or blob key failed validation."""


@dataclass(frozen=True)
class BlobMeta:
    """Immutable metadata for a stored blob."""

    tenant: str
    key: str
    sha256: str
    size_bytes: int
    content_type: str = "application/octet-stream"


def validate_blob_key(key: object) -> str:
    """Validate a relative blob key, rejecting path traversal and control chars."""
    if not isinstance(key, str) or not key:
        raise BlobValidationError("blob key must be a non-empty string")
    if len(key) > MAX_BLOB_KEY_LENGTH:
        raise BlobValidationError(f"blob key exceeds {MAX_BLOB_KEY_LENGTH} characters")
    if "\x00" in key or "\\" in key:
        raise BlobValidationError("blob key contains forbidden characters")
    if key.startswith("/") or key.endswith("/"):
        raise BlobValidationError("blob key must not start or end with '/'")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in key):
        raise BlobValidationError("blob key contains control characters")
    segments = key.split("/")
    for seg in segments:
        if not seg or seg in (".", ".."):
            raise BlobValidationError("blob key contains invalid path segment")
    return key


def _validate_prefix(prefix: object) -> str:
    if not isinstance(prefix, str):
        raise BlobValidationError("blob prefix must be a string")
    if not prefix:
        return ""
    if "\x00" in prefix or "\\" in prefix or prefix.startswith("/"):
        raise BlobValidationError("blob prefix contains forbidden characters")
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in prefix):
        raise BlobValidationError("blob prefix contains control characters")
    for seg in prefix.rstrip("/").split("/"):
        if not seg or seg in (".", ".."):
            raise BlobValidationError("blob prefix contains invalid path segment")
    return prefix


def _validate_tenant(tenant: object) -> str:
    try:
        return validate_tenant_id(tenant)
    except ValueError as exc:
        raise BlobValidationError(str(exc)) from None


@runtime_checkable
class BlobStore(Protocol):
    """Tenant-namespaced binary object store."""

    def put(
        self,
        tenant: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> BlobMeta: ...

    def get(self, tenant: str, key: str) -> bytes: ...

    def head(self, tenant: str, key: str) -> BlobMeta | None: ...

    def exists(self, tenant: str, key: str) -> bool: ...

    def delete(self, tenant: str, key: str) -> bool: ...

    def list_keys(self, tenant: str, prefix: str = "") -> list[str]: ...


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".tmp-", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


class LocalBlobStore:
    """Filesystem-backed blob store with atomic writes and SHA-256 verification."""

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root).resolve()
        self._data_root = self.root / "data"
        self._meta_root = self.root / "meta"

    def _resolve_paths(self, tenant: str, key: str) -> tuple[Path, Path]:
        t = _validate_tenant(tenant)
        k = validate_blob_key(key)
        tenant_data_root = (self._data_root / t).resolve()
        tenant_meta_root = (self._meta_root / t).resolve()
        data_path = (tenant_data_root / k).resolve()
        meta_path = (tenant_meta_root / f"{k}.json").resolve()
        if not data_path.is_relative_to(tenant_data_root):
            raise BlobValidationError("blob path escapes tenant data directory")
        if not meta_path.is_relative_to(tenant_meta_root):
            raise BlobValidationError("blob metadata path escapes tenant metadata directory")
        return data_path, meta_path

    def _read_meta(self, meta_path: Path, tenant: str, key: str) -> BlobMeta:
        try:
            raw = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                raise BlobIntegrityError(f"corrupt metadata for {tenant}/{key}")
            return BlobMeta(
                tenant=str(raw["tenant"]),
                key=str(raw["key"]),
                sha256=str(raw["sha256"]),
                size_bytes=int(raw["size_bytes"]),
                content_type=str(raw.get("content_type", "application/octet-stream")),
            )
        except BlobIntegrityError:
            raise
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise BlobIntegrityError(f"corrupt or missing metadata for {tenant}/{key}") from exc

    def put(
        self,
        tenant: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> BlobMeta:
        if not isinstance(data, bytes):
            raise TypeError("blob data must be bytes")
        data_path, meta_path = self._resolve_paths(tenant, key)
        digest = hashlib.sha256(data).hexdigest()
        meta = BlobMeta(
            tenant=tenant,
            key=key,
            sha256=digest,
            size_bytes=len(data),
            content_type=content_type,
        )
        meta_bytes = json.dumps(
            {
                "tenant": meta.tenant,
                "key": meta.key,
                "sha256": meta.sha256,
                "size_bytes": meta.size_bytes,
                "content_type": meta.content_type,
            },
            sort_keys=True,
        ).encode("utf-8")
        _atomic_write(data_path, data)
        _atomic_write(meta_path, meta_bytes)
        return meta

    def get(self, tenant: str, key: str) -> bytes:
        data_path, meta_path = self._resolve_paths(tenant, key)
        if not data_path.is_file():
            raise BlobNotFoundError(f"blob not found: {tenant}/{key}")
        meta = self._read_meta(meta_path, tenant, key)
        data = data_path.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if len(data) != meta.size_bytes or actual != meta.sha256:
            raise BlobIntegrityError(
                f"blob integrity check failed for {tenant}/{key}: "
                f"expected sha256={meta.sha256} ({meta.size_bytes}B), "
                f"got sha256={actual} ({len(data)}B)"
            )
        return data

    def head(self, tenant: str, key: str) -> BlobMeta | None:
        data_path, meta_path = self._resolve_paths(tenant, key)
        if not data_path.is_file() or not meta_path.is_file():
            return None
        return self._read_meta(meta_path, tenant, key)

    def exists(self, tenant: str, key: str) -> bool:
        data_path, meta_path = self._resolve_paths(tenant, key)
        return data_path.is_file() and meta_path.is_file()

    def delete(self, tenant: str, key: str) -> bool:
        data_path, meta_path = self._resolve_paths(tenant, key)
        existed = data_path.is_file()
        data_path.unlink(missing_ok=True)
        meta_path.unlink(missing_ok=True)
        return existed

    def list_keys(self, tenant: str, prefix: str = "") -> list[str]:
        t = _validate_tenant(tenant)
        p = _validate_prefix(prefix)
        tenant_dir = (self._data_root / t).resolve()
        if not tenant_dir.is_dir():
            return []
        keys: list[str] = []
        for path in tenant_dir.rglob("*"):
            if not path.is_file() or path.name.startswith(".tmp-"):
                continue
            rel = path.relative_to(tenant_dir).as_posix()
            if rel.startswith(p):
                keys.append(rel)
        return sorted(keys)


class MemoryBlobStore:
    """Thread-safe in-memory blob store for fast unit tests."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._items: dict[tuple[str, str], tuple[bytes, BlobMeta]] = {}

    def put(
        self,
        tenant: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> BlobMeta:
        if not isinstance(data, bytes):
            raise TypeError("blob data must be bytes")
        t = _validate_tenant(tenant)
        k = validate_blob_key(key)
        meta = BlobMeta(
            tenant=t,
            key=k,
            sha256=hashlib.sha256(data).hexdigest(),
            size_bytes=len(data),
            content_type=content_type,
        )
        with self._lock:
            self._items[(t, k)] = (data, meta)
        return meta

    def get(self, tenant: str, key: str) -> bytes:
        t = _validate_tenant(tenant)
        k = validate_blob_key(key)
        with self._lock:
            entry = self._items.get((t, k))
        if entry is None:
            raise BlobNotFoundError(f"blob not found: {t}/{k}")
        data, meta = entry
        actual = hashlib.sha256(data).hexdigest()
        if len(data) != meta.size_bytes or actual != meta.sha256:
            raise BlobIntegrityError(f"blob integrity check failed for {t}/{k}")
        return data

    def head(self, tenant: str, key: str) -> BlobMeta | None:
        t = _validate_tenant(tenant)
        k = validate_blob_key(key)
        with self._lock:
            entry = self._items.get((t, k))
        return entry[1] if entry is not None else None

    def exists(self, tenant: str, key: str) -> bool:
        t = _validate_tenant(tenant)
        k = validate_blob_key(key)
        with self._lock:
            return (t, k) in self._items

    def delete(self, tenant: str, key: str) -> bool:
        t = _validate_tenant(tenant)
        k = validate_blob_key(key)
        with self._lock:
            return self._items.pop((t, k), None) is not None

    def list_keys(self, tenant: str, prefix: str = "") -> list[str]:
        t = _validate_tenant(tenant)
        p = _validate_prefix(prefix)
        with self._lock:
            keys = [k for (item_t, k) in self._items if item_t == t and k.startswith(p)]
        return sorted(keys)


def _is_s3_not_found(exc: Exception) -> bool:
    response = getattr(exc, "response", None)
    if isinstance(response, dict):
        code = str(response.get("Error", {}).get("Code", ""))
        if code in ("404", "NoSuchKey", "NotFound"):
            return True
        status = response.get("ResponseMetadata", {}).get("HTTPStatusCode")
        if status == 404:
            return True
    return isinstance(exc, (KeyError, FileNotFoundError))


class S3BlobStore:
    """Thin S3 adapter with lazy `boto3` import and SHA-256 metadata verification."""

    def __init__(
        self,
        bucket: str,
        *,
        prefix: str = "",
        client: Any | None = None,
        region_name: str | None = None,
        endpoint_url: str | None = None,
    ) -> None:
        clean_bucket = bucket.strip()
        if not clean_bucket:
            raise ValueError("S3 bucket name must be non-empty")
        self.bucket = clean_bucket
        clean_prefix = prefix.strip("/")
        if clean_prefix:
            _validate_prefix(clean_prefix)
        self.prefix = clean_prefix
        if client is not None:
            self._client = client
        else:
            try:
                import boto3  # type: ignore[import-not-found]
            except ImportError as exc:
                raise ImportError(
                    "boto3 is required for S3BlobStore when no client is injected"
                ) from exc
            kwargs: dict[str, Any] = {}
            if region_name:
                kwargs["region_name"] = region_name
            if endpoint_url:
                kwargs["endpoint_url"] = endpoint_url
            self._client = boto3.client("s3", **kwargs)

    def _tenant_prefix(self, tenant: str) -> str:
        t = _validate_tenant(tenant)
        return f"{self.prefix}/{t}/" if self.prefix else f"{t}/"

    def _object_key(self, tenant: str, key: str) -> str:
        k = validate_blob_key(key)
        return f"{self._tenant_prefix(tenant)}{k}"

    def put(
        self,
        tenant: str,
        key: str,
        data: bytes,
        *,
        content_type: str = "application/octet-stream",
    ) -> BlobMeta:
        if not isinstance(data, bytes):
            raise TypeError("blob data must be bytes")
        obj_key = self._object_key(tenant, key)
        digest = hashlib.sha256(data).hexdigest()
        self._client.put_object(
            Bucket=self.bucket,
            Key=obj_key,
            Body=data,
            ContentType=content_type,
            Metadata={
                _META_HASH_HEADER: digest,
                _META_TENANT_HEADER: tenant,
            },
        )
        return BlobMeta(
            tenant=tenant,
            key=key,
            sha256=digest,
            size_bytes=len(data),
            content_type=content_type,
        )

    def get(self, tenant: str, key: str) -> bytes:
        obj_key = self._object_key(tenant, key)
        try:
            resp = self._client.get_object(Bucket=self.bucket, Key=obj_key)
        except Exception as exc:
            if _is_s3_not_found(exc):
                raise BlobNotFoundError(f"blob not found: {tenant}/{key}") from None
            raise
        body = resp["Body"]
        data: bytes = body.read() if hasattr(body, "read") else bytes(body)
        metadata = resp.get("Metadata") or {}
        expected_sha = metadata.get(_META_HASH_HEADER)
        if expected_sha is not None:
            actual_sha = hashlib.sha256(data).hexdigest()
            if actual_sha != expected_sha:
                raise BlobIntegrityError(
                    f"S3 blob integrity check failed for {tenant}/{key}: "
                    f"expected sha256={expected_sha}, got sha256={actual_sha}"
                )
        return data

    def head(self, tenant: str, key: str) -> BlobMeta | None:
        obj_key = self._object_key(tenant, key)
        try:
            resp = self._client.head_object(Bucket=self.bucket, Key=obj_key)
        except Exception as exc:
            if _is_s3_not_found(exc):
                return None
            raise
        metadata = resp.get("Metadata") or {}
        return BlobMeta(
            tenant=tenant,
            key=key,
            sha256=str(metadata.get(_META_HASH_HEADER, "")),
            size_bytes=int(resp.get("ContentLength", 0)),
            content_type=str(resp.get("ContentType", "application/octet-stream")),
        )

    def exists(self, tenant: str, key: str) -> bool:
        return self.head(tenant, key) is not None

    def delete(self, tenant: str, key: str) -> bool:
        obj_key = self._object_key(tenant, key)
        if not self.exists(tenant, key):
            return False
        self._client.delete_object(Bucket=self.bucket, Key=obj_key)
        return True

    def list_keys(self, tenant: str, prefix: str = "") -> list[str]:
        base = self._tenant_prefix(tenant)
        p = _validate_prefix(prefix)
        full_prefix = f"{base}{p}"
        keys: list[str] = []
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": full_prefix}
            if token is not None:
                kwargs["ContinuationToken"] = token
            resp = self._client.list_objects_v2(**kwargs)
            for item in resp.get("Contents") or ():
                obj_key = str(item["Key"])
                if obj_key.startswith(base):
                    keys.append(obj_key[len(base) :])
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
            if not token:
                break
        return sorted(keys)


def blob_store_from_env(state_dir: Path) -> BlobStore:
    """Build a `BlobStore` from `KALOS_BLOB_STORE` (`local` default, `memory`, `s3`)."""
    backend = os.environ.get("KALOS_BLOB_STORE", "local").strip().lower() or "local"
    if backend == "local":
        return LocalBlobStore(Path(state_dir) / "blobs")
    if backend == "memory":
        return MemoryBlobStore()
    if backend == "s3":
        bucket = os.environ.get("KALOS_S3_BUCKET", "").strip()
        if not bucket:
            raise ValueError("KALOS_S3_BUCKET must be set when KALOS_BLOB_STORE=s3")
        prefix = os.environ.get("KALOS_S3_PREFIX", "").strip()
        region = os.environ.get("KALOS_S3_REGION", "").strip() or None
        endpoint = os.environ.get("KALOS_S3_ENDPOINT_URL", "").strip() or None
        return S3BlobStore(bucket, prefix=prefix, region_name=region, endpoint_url=endpoint)
    raise ValueError(
        f"unsupported KALOS_BLOB_STORE={backend!r}; expected 'local', 'memory', or 's3'"
    )


__all__ = [
    "BlobError",
    "BlobIntegrityError",
    "BlobMeta",
    "BlobNotFoundError",
    "BlobStore",
    "BlobValidationError",
    "LocalBlobStore",
    "MemoryBlobStore",
    "S3BlobStore",
    "blob_store_from_env",
    "validate_blob_key",
]
