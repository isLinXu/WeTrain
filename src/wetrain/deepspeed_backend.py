"""Compatibility re-export shim for wetrain.torch.deepspeed_backend."""

from __future__ import annotations

from .ops._deprecation import warn_flat_shim_import as _warn_flat_shim_import
from .torch.deepspeed_backend import (
    DeepSpeedRuntimeAdapter,
)

__all__ = [
    "DeepSpeedRuntimeAdapter",
]

_warn_flat_shim_import("wetrain.deepspeed_backend", "wetrain.torch.deepspeed_backend")
del _warn_flat_shim_import
