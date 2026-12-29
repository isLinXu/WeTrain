"""Compatibility re-export shim for wetrain.ops.decorators."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.decorators import (
    AgentLike,
    autotrain,
    observe,
)

__all__ = [
    "AgentLike",
    "autotrain",
    "observe",
]

_warn_flat_shim_import("wetrain.decorators", "wetrain.ops.decorators")
del _warn_flat_shim_import
