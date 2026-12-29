"""Compatibility re-export shim for wetrain.ops.readiness."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.readiness import (
    ProductionReadinessChecker,
    ProductionReadinessIssue,
    ProductionReadinessReport,
)

__all__ = [
    "ProductionReadinessChecker",
    "ProductionReadinessIssue",
    "ProductionReadinessReport",
]

_warn_flat_shim_import("wetrain.readiness", "wetrain.ops.readiness")
del _warn_flat_shim_import
