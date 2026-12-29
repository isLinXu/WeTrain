"""Compatibility re-export shim for wetrain.core.execution."""

from __future__ import annotations

from .core.execution import (
    DeepSpeedZeROConfig,
    ExecutionConfig,
    FSDPConfig,
    GradientCheckpointingConfig,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "DeepSpeedZeROConfig",
    "ExecutionConfig",
    "FSDPConfig",
    "GradientCheckpointingConfig",
]

_warn_flat_shim_import("wetrain.execution", "wetrain.core.execution")
del _warn_flat_shim_import
