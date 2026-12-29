"""Compatibility re-export shim for wetrain.core.bridge."""

from __future__ import annotations

from .core.bridge import (
    TERMINAL_STATUSES,
    BridgeStepResult,
    GenericTrainingBridge,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "BridgeStepResult",
    "GenericTrainingBridge",
    "TERMINAL_STATUSES",
]

_warn_flat_shim_import("wetrain.bridge", "wetrain.core.bridge")
del _warn_flat_shim_import
