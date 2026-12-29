"""Compatibility re-export shim for wetrain.ops.readiness_checks."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.readiness_checks import (
    ProductionReadinessChecker,
)

__all__ = [
    "ProductionReadinessChecker",
]

_warn_flat_shim_import("wetrain.readiness_checks", "wetrain.ops.readiness_checks")
del _warn_flat_shim_import
