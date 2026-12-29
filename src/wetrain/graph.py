"""Compatibility re-export shim for wetrain.core.graph."""

from __future__ import annotations

from .core.graph import (
    Graph,
    GraphEdge,
    GraphNode,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "Graph",
    "GraphEdge",
    "GraphNode",
]

_warn_flat_shim_import("wetrain.graph", "wetrain.core.graph")
del _warn_flat_shim_import
