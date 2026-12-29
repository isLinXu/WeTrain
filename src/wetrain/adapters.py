"""Compatibility re-export shim for wetrain.ops.adapters."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .ops.adapters import (
    AdapterSpec,
    LoRALinear,
)

__all__ = [
    "AdapterSpec",
    "LoRALinear",
]

_warn_flat_shim_import("wetrain.adapters", "wetrain.ops.adapters")
del _warn_flat_shim_import
