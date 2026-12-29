"""Unit tests for cloud storage backends (mocked clients) and config aliases."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from wetrain import InMemoryStorageBackend, StorageConfig, normalize_backend_type
from wetrain.memory.storage import GCSStorageBackend, S3StorageBackend


def test_normalize_backend_aliases() -> None:
    assert normalize_backend_type("in_memory") == "memory"
    assert normalize_backend_type("IN-MEMORY") == "memory"
    assert normalize_backend_type("filesystem") == "local"
    assert normalize_backend_type("s3") == "s3"


def test_storage_config_in_memory_alias() -> None:
    backend = StorageConfig(backend_type="in_memory").create_backend()
    assert isinstance(backend, InMemoryStorageBackend)


def test_storage_config_requires_bucket_for_cloud() -> None:
    with pytest.raises(ValueError, match="bucket"):
        StorageConfig(backend_type="s3").create_backend()
    with pytest.raises(ValueError, match="bucket"):
        StorageConfig(backend_type="gcs").create_backend()


def test_s3_backend_crud_with_mock_client() -> None:
    backend = S3StorageBackend(bucket="demo", prefix="exp/")
    client = MagicMock()
    body = MagicMock()
    body.read.return_value = b'{"ok": true}'
    client.get_object.return_value = {"Body": body}
    client.get_paginator.return_value.paginate.return_value = [
        {"Contents": [{"Key": "exp/checkpoints/step-1"}, {"Key": "exp/other"}]}
    ]
    backend._client = client

    uri = backend.save("checkpoints/step-1", b'{"ok": true}')
    assert uri.startswith("s3://demo/exp/checkpoints/step-1")
    client.put_object.assert_called_once()
    assert backend.load("checkpoints/step-1") == b'{"ok": true}'
    assert backend.exists("checkpoints/step-1") is True
    assert "checkpoints/step-1" in backend.list_keys("checkpoints/")
    assert backend.delete("checkpoints/step-1") is True


def test_s3_backend_import_error_message() -> None:
    backend = S3StorageBackend(bucket="demo")
    backend._client = None
    import builtins

    real_import = builtins.__import__

    def _import(name: str, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if name == "boto3" or str(name).startswith("boto3."):
            raise ImportError("missing boto3")
        return real_import(name, *args, **kwargs)

    with patch("builtins.__import__", side_effect=_import):
        with pytest.raises(ImportError, match="storage-s3"):
            backend._get_client()


def test_gcs_backend_crud_with_mock_bucket() -> None:
    backend = GCSStorageBackend(bucket="demo", prefix="exp/")
    bucket = MagicMock()
    blob = MagicMock()
    blob.download_as_bytes.return_value = b"abc"
    blob.exists.return_value = True
    blob.name = "exp/checkpoints/step-1"
    bucket.blob.return_value = blob
    bucket.list_blobs.return_value = [blob]
    backend._client = object()
    backend._bucket = bucket

    uri = backend.save("checkpoints/step-1", b"abc")
    assert uri.startswith("gs://demo/exp/checkpoints/step-1")
    assert backend.load("checkpoints/step-1") == b"abc"
    assert backend.exists("checkpoints/step-1") is True
    assert backend.list_keys("checkpoints/") == ["checkpoints/step-1"]
    assert backend.delete("checkpoints/step-1") is True
