"""Compatibility re-export shim for wetrain.governance.control_validation."""

from __future__ import annotations

from .governance.control_validation import (
    normalize_data_weights,
    normalize_native_control_value,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "normalize_data_weights",
    "normalize_native_control_value",
]

_warn_flat_shim_import("wetrain.control_validation", "wetrain.governance.control_validation")
del _warn_flat_shim_import
