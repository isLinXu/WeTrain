"""Compatibility re-export shim for wetrain.core.training_loop."""

from __future__ import annotations

from .core.training_loop import (
    TrainingLoop,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "TrainingLoop",
]

_warn_flat_shim_import("wetrain.training_loop", "wetrain.core.training_loop")
del _warn_flat_shim_import
