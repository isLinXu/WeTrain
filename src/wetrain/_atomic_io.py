"""Compatibility re-export shim for wetrain.memory._atomic_io."""

from __future__ import annotations

import os

from .memory._atomic_io import (
    atomic_write_bytes,
)
from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import

__all__ = [
    "atomic_write_bytes",
    "os",
]

_warn_flat_shim_import("wetrain._atomic_io", "wetrain.memory._atomic_io")
del _warn_flat_shim_import
