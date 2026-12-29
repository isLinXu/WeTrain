"""Compatibility re-export shim for wetrain.governance.step_validation."""

from __future__ import annotations

from .governance.step_validation import (
    step_sync_marker,
    validate_step_index,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "validate_step_index",
    "step_sync_marker",
]

_warn_flat_shim_import("wetrain.step_validation", "wetrain.governance.step_validation")
del _warn_flat_shim_import
