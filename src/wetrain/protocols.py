"""Compatibility re-export shim for wetrain.core.protocols."""

from __future__ import annotations

from .core.protocols import (
    DistributedCheckpointCoordinator,
    MutationProvider,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "DistributedCheckpointCoordinator",
    "MutationProvider",
]

_warn_flat_shim_import("wetrain.protocols", "wetrain.core.protocols")
del _warn_flat_shim_import
