"""Compatibility re-export shim for wetrain.core.goal."""

from __future__ import annotations

from .core.goal import (
    Goal,
    _finite_metric_value,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "Goal",
    "_finite_metric_value",
]

_warn_flat_shim_import("wetrain.goal", "wetrain.core.goal")
del _warn_flat_shim_import
