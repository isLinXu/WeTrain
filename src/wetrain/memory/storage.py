"""Pluggable storage backend abstraction for WeTrain.

Provides a Protocol-based storage interface so that checkpoints, memory,
and artifacts can be persisted to local filesystem, S3, GCS, or any
custom backend without changing core logic.

Built-in backends:
- ``LocalStorageBackend``: local filesystem (default, backward-compatible).
- ``InMemoryStorageBackend``: in-memory dict for testing and sandboxing.
"""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from ._atomic_io import atomic_write_bytes


def _s3_object_missing(error: Exception) -> bool:
    """Recognize service object absence, never infer it from error text."""
    try:
        from botocore.exceptions import ClientError
    except ImportError:
        return False
    if not isinstance(error, ClientError):
        return False
    code = error.response.get("Error", {}).get("Code")
    # HeadObject uses generic 404; an explicit NoSuchBucket is configuration
    # failure and must not be mistaken for a missing checkpoint object.
    return code in ("NoSuchKey", "NotFound", "404")


def _gcs_object_missing(error: Exception) -> bool:
    try:
        from google.api_core.exceptions import NotFound
    except ImportError:
        return False
    return isinstance(error, NotFound)


class StorageBackend(ABC):
    """Abstract base class for storage backends.

    All methods operate on opaque ``key`` strings. The backend is responsible
    for mapping keys to its internal storage layout (file paths, S3 keys, etc.).
    """

    @abstractmethod
    def save(self, key: str, data: bytes) -> str:
        """Persist raw bytes under the given key.

        Returns the resolved storage URI/path for verification.
        """

    @abstractmethod
    def load(self, key: str) -> bytes | None:
        """Load bytes; only confirmed absence returns None. Other errors raise."""

    @abstractmethod
    def delete(self, key: str) -> bool:
        """Delete a key; False means confirmed absence, other failures raise.

        Idempotent services such as S3 may acknowledge deletion of absent keys
        with True. No read-before-delete existence guarantee is provided.
        """

    @abstractmethod
    def list_keys(self, prefix: str = "") -> list[str]:
        """List all keys with the given prefix."""

    @abstractmethod
    def exists(self, key: str) -> bool:
        """Check existence; False means confirmed absence, other failures raise."""

    def save_json(self, key: str, obj: dict[str, Any]) -> str:
        """Convenience: serialize a dict to JSON and save."""
        return self.save(key, json.dumps(obj, indent=2, sort_keys=True).encode("utf-8"))

    def load_json(self, key: str) -> dict[str, Any] | None:
        """Convenience: load and deserialize JSON."""
        data = self.load(key)
        if data is None:
            return None
        payload = json.loads(data.decode("utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"Stored JSON must be an object: {key}")
        return payload


class LocalStorageBackend(StorageBackend):
    """Local filesystem storage backend.

    Keys are mapped to file paths under a root directory.
    For example, key ``"checkpoints/step-00001"`` maps to
    ``<root>/checkpoints/step-00001.json``.
    """

    def __init__(self, root: str | Path, *, extension: str = ".json") -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.extension = extension

    def _resolve(self, key: str) -> Path:
        path = self.root / key
        if not path.suffix:
            path = path.with_suffix(self.extension)
        return path

    def save(self, key: str, data: bytes) -> str:
        path = self._resolve(key)
        atomic_write_bytes(path, data)
        return str(path)

    def load(self, key: str) -> bytes | None:
        path = self._resolve(key)
        try:
            return path.read_bytes()
        except FileNotFoundError:
            return None

    def delete(self, key: str) -> bool:
        path = self._resolve(key)
        try:
            path.unlink()
        except FileNotFoundError:
            return False
        return True

    def list_keys(self, prefix: str = "") -> list[str]:
        keys: list[str] = []
        if not self.root.exists():
            return keys
        for path in sorted(self.root.rglob("*")):
            if not path.is_file():
                continue
            if path.name.startswith(".wetrain-") and path.name.endswith(".tmp"):
                continue
            rel = str(path.relative_to(self.root))
            key = rel
            if key.endswith(self.extension):
                key = key[: -len(self.extension)]
            if prefix and not key.startswith(prefix) and not rel.startswith(prefix):
                continue
            keys.append(key)
        return keys

    def exists(self, key: str) -> bool:
        try:
            self._resolve(key).stat()
        except FileNotFoundError:
            return False
        return True


class InMemoryStorageBackend(StorageBackend):
    """In-memory storage backend for testing and sandboxing."""

    def __init__(self) -> None:
        self._store: dict[str, bytes] = {}

    def save(self, key: str, data: bytes) -> str:
        self._store[key] = data
        return f"memory://{key}"

    def load(self, key: str) -> bytes | None:
        return self._store.get(key)

    def delete(self, key: str) -> bool:
        return self._store.pop(key, None) is not None

    def list_keys(self, prefix: str = "") -> list[str]:
        if not prefix:
            return sorted(self._store.keys())
        return sorted(k for k in self._store if k.startswith(prefix))

    def exists(self, key: str) -> bool:
        return key in self._store

    def clear(self) -> None:
        """Remove all stored data."""
        self._store.clear()


class S3StorageBackend(StorageBackend):
    """Amazon S3 storage backend.

    Requires ``boto3`` to be installed. Keys are mapped to S3 object keys
    under a configurable bucket and prefix.

    Usage::

        backend = S3StorageBackend(bucket="my-wetrain", prefix="experiments/")
        backend.save("checkpoints/step-00001", data)
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        endpoint_url: str | None = None,
        region_name: str | None = None,
        profile_name: str | None = None,
    ) -> None:
        self.bucket = bucket
        self.prefix = prefix.rstrip("/") + "/" if prefix else ""
        self._endpoint_url = endpoint_url
        self._region_name = region_name
        self._profile_name = profile_name
        self._client = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                import boto3
            except ImportError as exc:
                raise ImportError(
                    "boto3 is required for S3StorageBackend. "
                    "Install it with: pip install 'wetrain[storage-s3]' (or pip install boto3)"
                ) from exc
            session_kwargs: dict[str, Any] = {}
            if self._profile_name:
                session_kwargs["profile_name"] = self._profile_name
            if self._region_name:
                session_kwargs["region_name"] = self._region_name
            session = boto3.Session(**session_kwargs)
            client_kwargs: dict[str, Any] = {}
            if self._endpoint_url:
                client_kwargs["endpoint_url"] = self._endpoint_url
            self._client = session.client("s3", **client_kwargs)
        return self._client

    def _s3_key(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def save(self, key: str, data: bytes) -> str:
        s3_key = self._s3_key(key)
        self._get_client().put_object(Bucket=self.bucket, Key=s3_key, Body=data)
        return f"s3://{self.bucket}/{s3_key}"

    def load(self, key: str) -> bytes | None:
        s3_key = self._s3_key(key)
        client = self._get_client()
        try:
            response = client.get_object(Bucket=self.bucket, Key=s3_key)
        except Exception as exc:
            if _s3_object_missing(exc):
                return None
            raise
        # Once headers are received, stream failures are never object absence.
        body = response["Body"]
        try:
            data = cast(bytes, body.read())
        except BaseException:
            try:
                body.close()
            except Exception:
                pass  # Cleanup must not replace the original stream error.
            raise
        else:
            body.close()
            return data

    def delete(self, key: str) -> bool:
        s3_key = self._s3_key(key)
        client = self._get_client()
        try:
            client.delete_object(Bucket=self.bucket, Key=s3_key)
            return True
        except Exception as exc:
            if _s3_object_missing(exc):
                return False
            raise

    def list_keys(self, prefix: str = "") -> list[str]:
        full_prefix = self._s3_key(prefix)
        keys: list[str] = []
        paginator = self._get_client().get_paginator("list_objects_v2")
        for page in paginator.paginate(Bucket=self.bucket, Prefix=full_prefix):
            for obj in page.get("Contents", []):
                key = obj["Key"]
                # Strip the configured prefix to return relative keys
                if key.startswith(self.prefix):
                    key = key[len(self.prefix):]
                keys.append(key)
        return sorted(keys)

    def exists(self, key: str) -> bool:
        s3_key = self._s3_key(key)
        client = self._get_client()
        try:
            client.head_object(Bucket=self.bucket, Key=s3_key)
            return True
        except Exception as exc:
            if _s3_object_missing(exc):
                return False
            raise


class GCSStorageBackend(StorageBackend):
    """Google Cloud Storage backend.

    Requires ``google-cloud-storage`` to be installed.

    Usage::

        backend = GCSStorageBackend(bucket="my-wetrain", prefix="experiments/")
        backend.save("checkpoints/step-00001", data)
    """

    def __init__(
        self,
        bucket: str,
        prefix: str = "",
        *,
        project: str | None = None,
        credentials: Any = None,
    ) -> None:
        self.bucket_name = bucket
        self.prefix = prefix.rstrip("/") + "/" if prefix else ""
        self._project = project
        self._credentials = credentials
        self._client: Any | None = None
        self._bucket: Any | None = None

    def _get_bucket(self) -> Any:
        if self._client is None:
            try:
                from google.cloud import storage as gcs
            except ImportError as exc:
                raise ImportError(
                    "google-cloud-storage is required for GCSStorageBackend. "
                    "Install it with: pip install 'wetrain[storage-gcs]' "
                    "(or pip install google-cloud-storage)"
                ) from exc
            client_kwargs: dict[str, Any] = {}
            if self._project:
                client_kwargs["project"] = self._project
            if self._credentials:
                client_kwargs["credentials"] = self._credentials
            self._client = gcs.Client(**client_kwargs)
            self._bucket = self._client.bucket(self.bucket_name)
        return self._bucket

    def _gcs_key(self, key: str) -> str:
        return f"{self.prefix}{key}"

    def save(self, key: str, data: bytes) -> str:
        gcs_key = self._gcs_key(key)
        blob = self._get_bucket().blob(gcs_key)
        blob.upload_from_string(data)
        return f"gs://{self.bucket_name}/{gcs_key}"

    def load(self, key: str) -> bytes | None:
        gcs_key = self._gcs_key(key)
        blob = self._get_bucket().blob(gcs_key)
        try:
            return cast(bytes, blob.download_as_bytes())
        except Exception as exc:
            if _gcs_object_missing(exc):
                return None
            raise

    def delete(self, key: str) -> bool:
        gcs_key = self._gcs_key(key)
        blob = self._get_bucket().blob(gcs_key)
        try:
            blob.delete()
            return True
        except Exception as exc:
            if _gcs_object_missing(exc):
                return False
            raise

    def list_keys(self, prefix: str = "") -> list[str]:
        full_prefix = self._gcs_key(prefix)
        keys: list[str] = []
        for blob in self._get_bucket().list_blobs(prefix=full_prefix):
            key = blob.name
            if key.startswith(self.prefix):
                key = key[len(self.prefix):]
            keys.append(key)
        return sorted(keys)

    def exists(self, key: str) -> bool:
        gcs_key = self._gcs_key(key)
        blob = self._get_bucket().blob(gcs_key)
        try:
            return cast(bool, blob.exists())
        except Exception as exc:
            if _gcs_object_missing(exc):
                return False
            raise


@dataclass
class StorageConfig:
    """Configuration for storage backend selection."""

    backend_type: str = "local"  # "local", "memory"/"in_memory", "s3", "gcs"
    root: str = ".wetrain"  # For local backend
    bucket: str = ""  # For S3/GCS backend
    prefix: str = ""  # For S3/GCS backend
    endpoint_url: str | None = None  # For S3-compatible (MinIO, etc.)
    region_name: str | None = None  # For S3 backend
    profile_name: str | None = None  # For S3 backend
    project: str | None = None  # For GCS backend
    extension: str = ".json"  # File extension for local backend

    def create_backend(self) -> StorageBackend:
        """Factory method: create the appropriate backend from this config."""
        backend_type = normalize_backend_type(self.backend_type)
        if backend_type == "local":
            return LocalStorageBackend(self.root, extension=self.extension)
        if backend_type == "memory":
            return InMemoryStorageBackend()
        if backend_type == "s3":
            if not self.bucket:
                raise ValueError("StorageConfig.bucket is required for backend_type='s3'.")
            return S3StorageBackend(
                bucket=self.bucket,
                prefix=self.prefix,
                endpoint_url=self.endpoint_url,
                region_name=self.region_name,
                profile_name=self.profile_name,
            )
        if backend_type == "gcs":
            if not self.bucket:
                raise ValueError("StorageConfig.bucket is required for backend_type='gcs'.")
            return GCSStorageBackend(
                bucket=self.bucket,
                prefix=self.prefix,
                project=self.project,
            )
        raise ValueError(
            f"Unknown storage backend type: {self.backend_type!r}. "
            "Supported: 'local', 'memory' (alias 'in_memory'), 's3', 'gcs'."
        )


def normalize_backend_type(backend_type: str) -> str:
    """Normalize user-facing backend aliases to canonical names."""
    alias = {
        "in_memory": "memory",
        "in-memory": "memory",
        "mem": "memory",
        "fs": "local",
        "filesystem": "local",
        "file": "local",
    }
    key = backend_type.strip().lower()
    return alias.get(key, key)
