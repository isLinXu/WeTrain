"""Compatibility re-export shim for wetrain.memory.task_profile."""

from __future__ import annotations

from .memory.task_profile import (
    TaskProfile,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "TaskProfile",
]

_warn_flat_shim_import("wetrain.task_profile", "wetrain.memory.task_profile")
del _warn_flat_shim_import
