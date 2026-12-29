"""Compatibility re-export shim for wetrain.memory.replay."""

from __future__ import annotations

from .memory.replay import (
    ReplayComparison,
    ReplayEngine,
    ReplayFrame,
    ReplayMetricSummary,
    ReplayView,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "ReplayComparison",
    "ReplayEngine",
    "ReplayFrame",
    "ReplayMetricSummary",
    "ReplayView",
]

_warn_flat_shim_import("wetrain.replay", "wetrain.memory.replay")
del _warn_flat_shim_import
