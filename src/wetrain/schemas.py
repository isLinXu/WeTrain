"""Compatibility re-export shim for wetrain.core.schemas."""

from __future__ import annotations

from .core.schemas import (
    DataLayer,
    DiagnosticsLayer,
    MetricsLayer,
    OptimizationLayer,
    RepresentationLayer,
    RuntimeLayer,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "DataLayer",
    "DiagnosticsLayer",
    "MetricsLayer",
    "OptimizationLayer",
    "RepresentationLayer",
    "RuntimeLayer",
]

_warn_flat_shim_import("wetrain.schemas", "wetrain.core.schemas")
del _warn_flat_shim_import
