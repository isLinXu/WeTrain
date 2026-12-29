"""Compatibility re-export shim for wetrain.core.runtime_fields."""

from __future__ import annotations

from .core.runtime_fields import (
    init_runtime_derived_fields,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "init_runtime_derived_fields",
]

_warn_flat_shim_import("wetrain.runtime_fields", "wetrain.core.runtime_fields")
del _warn_flat_shim_import
