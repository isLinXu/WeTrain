"""Compatibility re-export shim for wetrain.memory.reporting."""

from __future__ import annotations

from .memory.reporting import (
    RunReport,
    build_report,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "RunReport",
    "build_report",
]

_warn_flat_shim_import("wetrain.reporting", "wetrain.memory.reporting")
del _warn_flat_shim_import
