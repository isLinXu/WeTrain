"""Compatibility re-export shim for wetrain.memory.export."""

from __future__ import annotations

from .memory.export import (
    MemoryGraphExporter,
    MemoryGraphExternalExport,
    MemoryVectorDocument,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "MemoryGraphExporter",
    "MemoryGraphExternalExport",
    "MemoryVectorDocument",
]

_warn_flat_shim_import("wetrain.memory_export", "wetrain.memory.export")
del _warn_flat_shim_import
