"""Compatibility re-export shim for wetrain.core.runtime_core."""

from __future__ import annotations

from .core.runtime_core import (
    _RuntimeCore,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "_RuntimeCore",
]

_warn_flat_shim_import("wetrain.runtime_core", "wetrain.core.runtime_core")
del _warn_flat_shim_import
