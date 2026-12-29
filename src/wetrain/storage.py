"""Compatibility re-export shim for wetrain.memory.storage."""

from __future__ import annotations

from .memory.storage import (
    GCSStorageBackend,
    InMemoryStorageBackend,
    LocalStorageBackend,
    S3StorageBackend,
    StorageBackend,
    StorageConfig,
    normalize_backend_type,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "GCSStorageBackend",
    "InMemoryStorageBackend",
    "LocalStorageBackend",
    "S3StorageBackend",
    "StorageBackend",
    "StorageConfig",
    "normalize_backend_type",
]

_warn_flat_shim_import("wetrain.storage", "wetrain.memory.storage")
del _warn_flat_shim_import
