"""Compatibility re-export shim for wetrain.core.runtime_types."""

from __future__ import annotations

from .core.runtime_types import (
    RuntimeContext,
    RuntimeResult,
    StepFn,
    TrainingLoopRuntime,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "RuntimeContext",
    "RuntimeResult",
    "StepFn",
    "TrainingLoopRuntime",
]

_warn_flat_shim_import("wetrain.runtime_types", "wetrain.core.runtime_types")
del _warn_flat_shim_import
