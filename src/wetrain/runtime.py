"""Compatibility re-export shim for wetrain.core.runtime."""

from __future__ import annotations

from .core.runtime import (
    Runtime,
    RuntimeContext,
    RuntimeResult,
    StepFn,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "Runtime",
    "RuntimeContext",
    "RuntimeResult",
    "StepFn",
]

_warn_flat_shim_import("wetrain.runtime", "wetrain.core.runtime")
del _warn_flat_shim_import
