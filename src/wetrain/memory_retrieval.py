"""Compatibility re-export shim for wetrain.memory.retrieval."""

from __future__ import annotations

from .memory.retrieval import (
    ContextualMemoryRetriever,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "ContextualMemoryRetriever",
]

_warn_flat_shim_import("wetrain.memory_retrieval", "wetrain.memory.retrieval")
del _warn_flat_shim_import
