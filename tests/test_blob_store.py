"""Unit tests for kalos.storage.blob_store."""
from __future__ import annotations

import hashlib
import io
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from kalos.storage.blob_store import (
    BlobIntegrityError,
    BlobMeta,
    BlobNotFoundError,
    BlobStore,
    BlobValidationError,
    LocalBlobStore,
    MemoryBlobStore,
    S3BlobStore,
    blob_store_from_env,
)


class _FakeS3Error(Exception):
    def __init__(self, code: str, status: int = 404) -> None:
        super().__init__(code)
        self.response = {
            "Error": {"Code": code},
            "ResponseMetadata": {"HTTPStatusCode": status},
        }


class FakeS3Client:
    """In-memory S3-compatible client for testing S3BlobStore without boto3."""

    def __init__(self, *, page_size: int = 2) -> None:
        self.objects: dict[tuple[str, str], dict[str, Any]] = {}
        self.page_size = page_size

    def put_object(
        self,
        *,
        Bucket: str,
        Key: str,
        Body: bytes,
        ContentType: str = "application/octet-stream",
        Metadata: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        self.objects[(Bucket, Key)] = {
            "Body": bytes(Body),
            "ContentType": ContentType,
            "Metadata": dict(Metadata or {}),
        }
        return {"ETag": hashlib.sha256(Body).hexdigest()}

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise _FakeS3Error("NoSuchKey", 404)
        return {
            "Body": io.BytesIO(entry["Body"]),
            "ContentType": entry["ContentType"],
            "ContentLength": len(entry["Body"]),
            "Metadata": dict(entry["Metadata"]),
        }

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        entry = self.objects.get((Bucket, Key))
        if entry is None:
            raise _FakeS3Error("404", 404)
        return {
            "ContentType": entry["ContentType"],
            "ContentLength": len(entry["Body"]),
            "Metadata": dict(entry["Metadata"]),
        }

    def delete_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        self.objects.pop((Bucket, Key), None)
        return {}

    def list_objects_v2(
        self,
        *,
        Bucket: str,
        Prefix: str = "",
        ContinuationToken: str | None = None,
    ) -> dict[str, Any]:
        matching = sorted(
            key for (b, key) in self.objects if b == Bucket and key.startswith(Prefix)
        )
        start = int(ContinuationToken) if ContinuationToken is not None else 0
        page = matching[start : start + self.page_size]
        next_idx = start + len(page)
        truncated = next_idx < len(matching)
        resp: dict[str, Any] = {
            "Contents": [{"Key": k} for k in page],
            "IsTruncated": truncated,
        }
        if truncated:
            resp["NextContinuationToken"] = str(next_idx)
        return resp


def _make_store(kind: str, tmp_path: Path) -> BlobStore:
    if kind == "local":
        return LocalBlobStore(tmp_path / "blobs")
    if kind == "memory":
        return MemoryBlobStore()
    if kind == "s3":
        return S3BlobStore("kalos-test-bucket", prefix="env/prod", client=FakeS3Client())
    raise AssertionError(kind)


@pytest.mark.parametrize("kind", ["local", "memory", "s3"])
def test_blob_store_crud_and_listing(kind: str, tmp_path: Path) -> None:
    store = _make_store(kind, tmp_path)
    assert isinstance(store, BlobStore)

    payload = b"hello, kalos bioprocess!"
    meta = store.put("acme", "uploads/run1.csv", payload, content_type="text/csv")
    assert isinstance(meta, BlobMeta)
    assert meta.tenant == "acme"
    assert meta.key == "uploads/run1.csv"
    assert meta.size_bytes == len(payload)
    assert meta.sha256 == hashlib.sha256(payload).hexdigest()
    assert meta.content_type == "text/csv"

    assert store.exists("acme", "uploads/run1.csv") is True
    assert store.exists("acme", "uploads/missing.csv") is False
    assert store.head("acme", "uploads/run1.csv") == meta
    assert store.head("acme", "uploads/missing.csv") is None
    assert store.get("acme", "uploads/run1.csv") == payload

    store.put("acme", "uploads/run2.csv", b"row1,row2")
    store.put("acme", "snapshots/s1.json", b"{}")
    assert store.list_keys("acme") == [
        "snapshots/s1.json",
        "uploads/run1.csv",
        "uploads/run2.csv",
    ]
    assert store.list_keys("acme", prefix="uploads/") == [
        "uploads/run1.csv",
        "uploads/run2.csv",
    ]

    assert store.delete("acme", "uploads/run1.csv") is True
    assert store.delete("acme", "uploads/run1.csv") is False
    assert store.exists("acme", "uploads/run1.csv") is False
    with pytest.raises(BlobNotFoundError):
        store.get("acme", "uploads/run1.csv")


@pytest.mark.parametrize("kind", ["local", "memory", "s3"])
def test_tenant_isolation(kind: str, tmp_path: Path) -> None:
    store = _make_store(kind, tmp_path)
    store.put("tenant_a", "shared/key.bin", b"secret-a")
    store.put("tenant_b", "shared/key.bin", b"secret-b")

    assert store.get("tenant_a", "shared/key.bin") == b"secret-a"
    assert store.get("tenant_b", "shared/key.bin") == b"secret-b"
    assert store.list_keys("tenant_a") == ["shared/key.bin"]
    assert store.list_keys("tenant_c") == []

    assert store.delete("tenant_a", "shared/key.bin") is True
    assert store.exists("tenant_a", "shared/key.bin") is False
    assert store.exists("tenant_b", "shared/key.bin") is True
    assert store.get("tenant_b", "shared/key.bin") == b"secret-b"


@pytest.mark.parametrize("kind", ["local", "memory", "s3"])
@pytest.mark.parametrize(
    "bad_key",
    [
        "",
        "../escape.bin",
        "a/../../escape.bin",
        "/leading/slash.bin",
        "trailing/slash/",
        "double//slash.bin",
        "dot/./segment.bin",
        "back\\slash.bin",
        "nul\x00byte.bin",
        "ctrl\nchar.bin",
        "x" * 513,
    ],
)
def test_key_validation_rejects_traversal_and_invalid_chars(
    kind: str, bad_key: str, tmp_path: Path
) -> None:
    store = _make_store(kind, tmp_path)
    with pytest.raises(BlobValidationError):
        store.put("acme", bad_key, b"data")
    with pytest.raises(BlobValidationError):
        store.get("acme", bad_key)


@pytest.mark.parametrize("kind", ["local", "memory", "s3"])
@pytest.mark.parametrize("bad_tenant", ["", "../evil", "a/b", "acme bio", "t\x001"])
def test_tenant_validation_rejects_invalid_ids(
    kind: str, bad_tenant: str, tmp_path: Path
) -> None:
    store = _make_store(kind, tmp_path)
    with pytest.raises(BlobValidationError):
        store.put(bad_tenant, "ok.bin", b"data")


def test_local_blob_store_corruption_detection_and_atomic_write(tmp_path: Path) -> None:
    store = LocalBlobStore(tmp_path / "blobs")
    store.put("acme", "jobs/input.bin", b"original-bytes")

    # No leftover temp files
    data_dir = tmp_path / "blobs" / "data" / "acme" / "jobs"
    assert [p.name for p in data_dir.iterdir()] == ["input.bin"]

    # Mutate stored bytes directly on disk -> BlobIntegrityError
    (data_dir / "input.bin").write_bytes(b"corrupted-byte")
    with pytest.raises(BlobIntegrityError):
        store.get("acme", "jobs/input.bin")

    # Overwriting heals atomically
    store.put("acme", "jobs/input.bin", b"healed")
    assert store.get("acme", "jobs/input.bin") == b"healed"

    # Corrupting metadata JSON -> BlobIntegrityError
    meta_file = tmp_path / "blobs" / "meta" / "acme" / "jobs" / "input.bin.json"
    meta_file.write_text("{not-json", encoding="utf-8")
    with pytest.raises(BlobIntegrityError):
        store.get("acme", "jobs/input.bin")


def test_s3_blob_store_corruption_and_prefix(tmp_path: Path) -> None:
    fake = FakeS3Client(page_size=1)
    store = S3BlobStore("my-bucket", prefix="/kalos/blobs/", client=fake)
    store.put("acme", "a/1.bin", b"one")
    store.put("acme", "a/2.bin", b"two")
    store.put("acme", "b/3.bin", b"three")

    assert ("my-bucket", "kalos/blobs/acme/a/1.bin") in fake.objects
    assert store.list_keys("acme", prefix="a/") == ["a/1.bin", "a/2.bin"]

    # Tamper with stored S3 object body without updating kalos-sha256 metadata
    fake.objects[("my-bucket", "kalos/blobs/acme/a/1.bin")]["Body"] = b"tampered"
    with pytest.raises(BlobIntegrityError):
        store.get("acme", "a/1.bin")


def test_blob_store_from_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("KALOS_BLOB_STORE", raising=False)
    default_store = blob_store_from_env(tmp_path)
    assert isinstance(default_store, LocalBlobStore)

    monkeypatch.setenv("KALOS_BLOB_STORE", "memory")
    mem_store = blob_store_from_env(tmp_path)
    assert isinstance(mem_store, MemoryBlobStore)

    monkeypatch.setenv("KALOS_BLOB_STORE", "s3")
    monkeypatch.delenv("KALOS_S3_BUCKET", raising=False)
    with pytest.raises(ValueError, match="KALOS_S3_BUCKET"):
        blob_store_from_env(tmp_path)

    # Inject a fake boto3 module so S3 factory path is tested without installing boto3
    fake_client = FakeS3Client()
    fake_boto3 = types.ModuleType("boto3")
    fake_boto3.client = lambda service, **kwargs: fake_client  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
    monkeypatch.setenv("KALOS_S3_BUCKET", "kalos-prod")
    monkeypatch.setenv("KALOS_S3_PREFIX", "tenant-blobs")
    s3_store = blob_store_from_env(tmp_path)
    assert isinstance(s3_store, S3BlobStore)
    assert s3_store.bucket == "kalos-prod"
    assert s3_store.prefix == "tenant-blobs"

    monkeypatch.setenv("KALOS_BLOB_STORE", "gcs")
    with pytest.raises(ValueError, match="unsupported KALOS_BLOB_STORE"):
        blob_store_from_env(tmp_path)
