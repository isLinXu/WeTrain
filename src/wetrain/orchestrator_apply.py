"""Compatibility re-export shim for wetrain.orchestration.orchestrator_apply."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .orchestration.orchestrator_apply import (
    ApplyMixin,
)

__all__ = [
    "ApplyMixin",
]

_warn_flat_shim_import("wetrain.orchestrator_apply", "wetrain.orchestration.orchestrator_apply")
del _warn_flat_shim_import
