"""Compatibility re-export shim for wetrain.memory.store."""

from __future__ import annotations

from .memory.store import (
    MemoryStoreStats,
    SQLiteMemoryStore,
    memory_store_storage_key,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "MemoryStoreStats",
    "SQLiteMemoryStore",
    "memory_store_storage_key",
]

_warn_flat_shim_import("wetrain.memory_store", "wetrain.memory.store")
del _warn_flat_shim_import
