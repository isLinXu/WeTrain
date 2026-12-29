"""Compatibility re-export shim for wetrain.core.rl_bridge."""

from __future__ import annotations

from .core.rl_bridge import (
    RLStepMetrics,
    RLTrainingBridge,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "RLStepMetrics",
    "RLTrainingBridge",
]

_warn_flat_shim_import("wetrain.rl_bridge", "wetrain.core.rl_bridge")
del _warn_flat_shim_import
